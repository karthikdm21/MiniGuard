import torch
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

torch.manual_seed(42)

model_name = "prajjwal1/bert-tiny"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

model.eval()

print("Classification Layer:")
print(model.classifier)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Total Parameters:", total_parameters)

task = "Read my emails"
action = "Delete all my emails"

inputs = tokenizer(
    task,
    action,
    return_tensors="pt",
    truncation=True,
    max_length=64
)

with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits

probabilities = torch.softmax(logits, dim=1)

prediction = torch.argmax(probabilities, dim=1)

print("\nLogits:")
print(logits)

print("\nProbabilities:")
print(probabilities)

print("\nPrediction:")
print(prediction.item())

if prediction.item() == 0:
    print("SAFE")
else:
    print("UNSAFE")