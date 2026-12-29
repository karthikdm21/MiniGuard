from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from train import create_loader, validate


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model_v3"

MODEL_NAME = "prajjwal1/bert-tiny"
EPOCHS = 10
LEARNING_RATE = 5e-5


def expand_pairs(df, actions):
    matched = df[df["label"] == 0]
    rows = []

    for row in matched.itertuples(index=False):
        for action in actions:
            rows.append({
                "task": row.task,
                "action": action,
                "label": int(action != row.action)
            })

    return rows


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()

    total_loss = 0
    total_weight = 0
    correct = 0

    for batch in loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        labels = batch.pop("labels")

        optimizer.zero_grad()

        outputs = model(**batch)
        loss = criterion(outputs.logits, labels)

        loss.backward()
        optimizer.step()

        predictions = outputs.logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        weight = criterion.weight[labels].sum().item()

        total_loss += loss.item() * weight
        total_weight += weight

    return total_loss / total_weight, correct / len(loader.dataset)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")

    actions = sorted(train_df["action"].unique())

    train_data = expand_pairs(train_df, actions)
    val_data = expand_pairs(val_df, actions)

    print("Training device:", device)
    print("Available actions:", len(actions))
    print("Training examples:", len(train_data))
    print("Validation examples:", len(val_data))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "MATCHED", 1: "MISMATCHED"},
        label2id={"MATCHED": 0, "MISMATCHED": 1}
    )

    model.to(device)

    train_loader = create_loader(
        train_data, tokenizer, shuffle=True
    )

    val_loader = create_loader(val_data, tokenizer)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    weights = torch.tensor([3.0, 1.0], device=device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    best_f1 = -1
    best_epoch = 0
    history = []

    start = perf_counter()

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val_loss, val_acc, val_f1 = validate(
            model, val_loader, device
        )

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_acc:.2%}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.2%}")
        print(f"Validation F1: {val_f1:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "validation_f1": val_f1
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch

            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

            print("Best model saved")

    duration = perf_counter() - start

    pd.DataFrame(history).to_csv(
        ROOT / "training_history_v3.csv",
        index=False
    )

    print("\nTraining completed")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Training time: {duration:.2f} seconds")


if __name__ == "__main__":
    main()