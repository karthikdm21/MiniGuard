from pathlib import Path

import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from baseline import build_model


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model_v2"
RESULTS_DIR = ROOT / "results"


def evaluate_baseline(train, test):

    matched = train[train["label"] == 0]

    model = build_model()

    model.fit(matched["task"], matched["action"])

    return model


def predict_baseline(model, df):

    actions = model.predict(df["task"])

    return (
        actions != df["action"].to_numpy()
    ).astype(int)


@torch.no_grad()
def predict_bert(model, tokenizer, df):

    model.eval()

    predictions = []

    for start in range(0, len(df), 32):

        batch = df.iloc[start:start + 32]

        inputs = tokenizer(
            batch["task"].tolist(),
            batch["action"].tolist(),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        outputs = model(**inputs)

        predicted = outputs.logits.argmax(dim=1)

        predictions.extend(predicted.tolist())

    return predictions


def evaluate(name, actual, predictions):

    accuracy = accuracy_score(actual, predictions)

    f1 = f1_score(
        actual,
        predictions,
        average="macro"
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    )

    print(f"\n{name}")
    print("-" * 45)

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro F1: {f1:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        actual,
        predictions,
        labels=[0, 1],
        target_names=["MATCHED", "MISMATCHED"],
        digits=4,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(matrix)

    return {
        "model": name,
        "accuracy": accuracy,
        "macro_f1": f1,
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0])
    }


def create_challenge_set(test, actions):

    rows = []

    matched = test[test["label"] == 0]

    for row in matched.itertuples(index=False):

        for action in actions:

            rows.append({
                "task": row.task,
                "action": action,
                "label": int(action != row.action),
                "category": row.category
            })

    return pd.DataFrame(rows)


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    print("Test examples:", len(test))

    baseline = evaluate_baseline(train, test)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    bert = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    baseline_predictions = predict_baseline(
        baseline, test
    )

    bert_predictions = predict_bert(
        bert, tokenizer, test
    )

    results = []

    results.append(evaluate(
        "Logistic Regression",
        test["label"],
        baseline_predictions
    ))

    results.append(evaluate(
        "BERT-Tiny",
        test["label"],
        bert_predictions
    ))

    test["baseline_prediction"] = baseline_predictions
    test["bert_prediction"] = bert_predictions

    test.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False
    )

    errors = test[
        test["label"] != test["bert_prediction"]
    ]

    errors.to_csv(
        RESULTS_DIR / "bert_errors.csv",
        index=False
    )

    print("\nBERT incorrect predictions:", len(errors))

    actions = sorted(train["action"].unique())

    challenge = create_challenge_set(test, actions)

    print("\nAll-action evaluation")
    print("Challenge examples:", len(challenge))

    challenge_baseline = predict_baseline(
        baseline, challenge
    )

    challenge_bert = predict_bert(
        bert, tokenizer, challenge
    )

    results.append(evaluate(
        "Logistic Regression - All Actions",
        challenge["label"],
        challenge_baseline
    ))

    results.append(evaluate(
        "BERT-Tiny - All Actions",
        challenge["label"],
        challenge_bert
    ))

    challenge["baseline_prediction"] = challenge_baseline
    challenge["bert_prediction"] = challenge_bert

    challenge.to_csv(
        RESULTS_DIR / "challenge_predictions.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        RESULTS_DIR / "evaluation_metrics.csv",
        index=False
    )

    print("\nEvaluation completed.")
    print("Results saved in the results folder.")


if __name__ == "__main__":
    main()