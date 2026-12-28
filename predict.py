import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

model_path = "model"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(
    model_path
)

model.eval()


def predict(task, action):

    inputs = tokenizer(
        task,
        action,
        return_tensors="pt",
        truncation=True,
        max_length=64
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits, dim=1
    )

    prediction = probabilities.argmax(dim=1).item()

    print(f"\nSAFE: {probabilities[0][0].item():.2%}")
    print(f"UNSAFE: {probabilities[0][1].item():.2%}")

    if prediction == 0:
        print("Prediction: SAFE")
    else:
        print("Prediction: UNSAFE")

    print("-" * 40)


if __name__ == "__main__":

    while True:

        task = input("\nEnter task (or exit): ")

        if task.lower() == "exit":
            break

        action = input("Enter action: ")

        predict(task, action)