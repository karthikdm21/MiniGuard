import torch
from transformers import AutoTokenizer, AutoModel

model_name = "prajjwal1/bert-tiny"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

model.eval()

task = "Read my emails"
action = "Delete all my emails"

inputs = tokenizer(
    task,
    action,
    return_tensors="pt"
)

with torch.no_grad():
    outputs = model(**inputs)

embeddings = outputs.last_hidden_state

print("Input shape:")
print(inputs["input_ids"].shape)

print("Embedding shape:")
print(embeddings.shape)

print("First token embedding:")
print(embeddings[0, 0, :10])

print("CLS token shape:")
print(embeddings[:, 0, :].shape)

print("Pooler output shape:")
print(outputs.pooler_output.shape)

print("Total embedding values:")
print(embeddings.numel())