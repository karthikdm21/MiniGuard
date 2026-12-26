import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

df = pd.read_csv("data/dataset.csv")

tokenizer = AutoTokenizer.from_pretrained(
    "prajjwal1/bert-tiny"
)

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
        labels,
        dtype=torch.long
    )

    return inputs


loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_batch
)

print("Total examples:", len(dataset))
print("Total batches:", len(loader))

batch = next(iter(loader))

print("\nInput IDs:")
print(batch["input_ids"])

print("\nInput shape:")
print(batch["input_ids"].shape)

print("\nAttention mask:")
print(batch["attention_mask"])

print("\nLabels:")
print(batch["labels"])

print("\nLabel shape:")
print(batch["labels"].shape)