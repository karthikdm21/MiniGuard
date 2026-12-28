import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


DATA_DIR = Path(__file__).parent / "data"


def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    return train, validation


def build_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])


def main():
    train, validation = load_data()

    matched = train[train["label"] == 0]

    model = build_model()

    start = time.perf_counter()

    model.fit(matched["task"], matched["action"])

    training_time = time.perf_counter() - start

    predicted_actions = model.predict(validation["task"])

    predictions = (
        predicted_actions != validation["action"].to_numpy()
    ).astype(int)

    actual = validation["label"]

    accuracy = accuracy_score(actual, predictions)

    print("TF-IDF + Logistic Regression")
    print("-" * 40)

    print(f"Training time: {training_time:.4f} seconds")
    print(f"Validation accuracy: {accuracy:.2%}")

    print("\nClassification Report:")

    print(classification_report(
        actual,
        predictions,
        target_names=["MATCHED", "MISMATCHED"],
        digits=4,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predictions))

    results = validation.copy()

    results["prediction"] = predictions
    results["predicted_action"] = predicted_actions

    errors = results[
        results["label"] != results["prediction"]
    ]

    print("\nIncorrect predictions:", len(errors))

    print("\nSample errors:")

    print(errors[
        ["task", "action", "label", "prediction"]
    ].head(5).to_string(index=False))


if __name__ == "__main__":
    main()