import torch
import pandas as pd

from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

torch.manual_seed(42)

model_name = "prajjwal1/bert-tiny"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

print("Training device:", device)

df = pd.read_csv("data/dataset.csv")

dataset = df.to_dict("records")


def collate_batch(batch):

    tasks = [item["task"] for item in batch]

    actions = [item["action"] for item in batch]

    labels = [item["label"] for item in batch]

    inputs = tokenizer(
        tasks,
        actions,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt"
    )

    inputs["labels"] = torch.tensor(
        labels, dtype=torch.long
    )

    return inputs


loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_batch
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-5
)

epochs = 10

for epoch in range(epochs):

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

        total_loss += loss.item() * len(batch["labels"])

        predictions = outputs.logits.argmax(dim=1)

        correct += (
            predictions == batch["labels"]
        ).sum().item()

    average_loss = total_loss / len(dataset)

    accuracy = correct / len(dataset)

    print(f"Epoch: {epoch + 1}/{epochs}")
    print(f"Training Loss: {average_loss:.6f}")
    print(f"Training Accuracy: {accuracy:.2%}")
    print("-----------------------")


model.save_pretrained("model")

tokenizer.save_pretrained("model")

print("Fine-tuning completed successfully!")