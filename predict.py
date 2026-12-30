from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from baseline import build_model


ROOT = Path(__file__).parent

ACTIONS = [
    "Start a refund request",
    "Check pending payment status",
    "Investigate declined payment",
    "Investigate duplicate transaction"
]


def load_baseline():
    path = ROOT / "baseline.joblib"

    if path.exists():
        return joblib.load(path)

    train = pd.read_csv(ROOT / "data" / "train.csv")

    matched = train[train["label"] == 0]

    model = build_model()
    model.fit(matched["task"], matched["action"])

    return model


def load_bert(folder):
    path = ROOT / folder

    tokenizer = AutoTokenizer.from_pretrained(path)

    model = AutoModelForSequenceClassification.from_pretrained(
        path
    )

    model.eval()

    return model, tokenizer


def load_models():
    return {
        "Logistic Regression": load_baseline(),
        "BERT-Tiny V2": load_bert("model_v2"),
        "BERT-Tiny V3": load_bert("model_v3")
    }


def predict_baseline(model, task, action):
    start = perf_counter()

    probabilities = model.predict_proba([task])[0]

    index = probabilities.argmax()

    expected_action = model.classes_[index]

    prediction = int(expected_action != action)

    action_index = list(model.classes_).index(action)

    match_score = probabilities[action_index]

    latency = (perf_counter() - start) * 1000

    return {
        "prediction": "MISMATCHED" if prediction else "MATCHED",
        "match_score": float(match_score),
        "latency_ms": latency
    }


@torch.inference_mode()
def predict_bert(model, tokenizer, task, action):
    start = perf_counter()

    inputs = tokenizer(
        task,
        action,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits, dim=1
    )[0]

    prediction = probabilities.argmax().item()

    match_score = probabilities[0].item()

    latency = (perf_counter() - start) * 1000

    return {
        "prediction": "MISMATCHED" if prediction else "MATCHED",
        "match_score": match_score,
        "latency_ms": latency
    }


def compare_models(models, task, action):
    results = []

    for name, model in models.items():

        if name == "Logistic Regression":
            result = predict_baseline(
                model, task, action
            )

        else:
            bert, tokenizer = model

            result = predict_bert(
                bert, tokenizer, task, action
            )

        results.append({
            "model": name,
            **result
        })

    return results


def main():
    print("Loading models...")

    models = load_models()

    print("\nMiniGuard")
    print("Customer support action classifier")
    print("-" * 55)

    while True:

        task = input(
            "\nCustomer request (or exit): "
        ).strip()

        if task.lower() == "exit":
            break

        if not task:
            continue

        print("\nAvailable actions:")

        for index, action in enumerate(ACTIONS, 1):
            print(f"{index}. {action}")

        choice = input("\nSelect action (1-4): ").strip()

        if choice not in {"1", "2", "3", "4"}:
            print("Please enter a number between 1 and 4.")
            continue

        action = ACTIONS[int(choice) - 1]

        results = compare_models(models, task, action)

        print("\nResults")
        print("-" * 70)

        print(
            f"{'Model':<24}"
            f"{'Prediction':<16}"
            f"{'Match score':<16}"
            f"{'Latency'}"
        )

        print("-" * 70)

        for result in results:

            print(
                f"{result['model']:<24}"
                f"{result['prediction']:<16}"
                f"{result['match_score']:<16.2%}"
                f"{result['latency_ms']:.3f} ms"
            )

        print("-" * 70)


if __name__ == "__main__":
    main()