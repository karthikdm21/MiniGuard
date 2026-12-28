from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model_v2"

MODEL_NAME = "prajjwal1/bert-tiny"

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 5e-5
MAX_LENGTH = 128


def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)
    return df.to_dict("records")


def create_loader(dataset, tokenizer, shuffle=False):

    def collate_batch(batch):
        tasks = [row["task"] for row in batch]
        actions = [row["action"] for row in batch]
        labels = [row["label"] for row in batch]

        inputs = tokenizer(
            tasks,
            actions,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs["labels"] = torch.tensor(
            labels, dtype=torch.long
        )

        return inputs

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate_batch
    )


def train_epoch(model, loader, optimizer, device):

    model.train()

    total_loss = 0
    correct = 0

    for batch in loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss
        loss.backward()

        optimizer.step()

        predictions = outputs.logits.argmax(dim=1)

        correct += (
            predictions == batch["labels"]
        ).sum().item()

        total_loss += loss.item() * len(batch["labels"])

    size = len(loader.dataset)

    return total_loss / size, correct / size


@torch.no_grad()
def validate(model, loader, device):

    model.eval()

    total_loss = 0
    predictions = []
    actual = []

    for batch in loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)

        total_loss += outputs.loss.item() * len(batch["labels"])

        predicted = outputs.logits.argmax(dim=1)

        predictions.extend(predicted.cpu().tolist())
        actual.extend(batch["labels"].cpu().tolist())

    loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(actual, predictions)

    f1 = f1_score(
        actual,
        predictions,
        average="macro"
    )

    return loss, accuracy, f1


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "MATCHED", 1: "MISMATCHED"},
        label2id={"MATCHED": 0, "MISMATCHED": 1}
    )

    model.to(device)

    train_data = load_data("train.csv")
    val_data = load_data("validation.csv")

    train_loader = create_loader(
        train_data, tokenizer, shuffle=True
    )

    val_loader = create_loader(val_data, tokenizer)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("Training examples:", len(train_data))
    print("Validation examples:", len(val_data))
    print("Batches per epoch:", len(train_loader))

    best_f1 = -1
    best_epoch = 0

    history = []

    start = perf_counter()

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, device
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
        ROOT / "training_history.csv",
        index=False
    )

    print("\nTraining completed")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Training time: {duration:.2f} seconds")


if __name__ == "__main__":
    main()