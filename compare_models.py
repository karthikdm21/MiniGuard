import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from evaluate import (
    ROOT,
    DATA_DIR,
    RESULTS_DIR,
    evaluate_baseline,
    predict_baseline,
    predict_bert,
    evaluate,
    create_challenge_set
)


def load_bert(folder):
    path = ROOT / folder

    tokenizer = AutoTokenizer.from_pretrained(path)

    model = AutoModelForSequenceClassification.from_pretrained(
        path
    )

    model.eval()

    return model, tokenizer


def compare(df, dataset_name, baseline, models):

    results = []

    actual = df["label"]

    predictions = predict_baseline(baseline, df)

    result = evaluate(
        "Logistic Regression",
        actual,
        predictions
    )

    result["dataset"] = dataset_name
    results.append(result)

    output = df.copy()

    output["baseline_prediction"] = predictions

    for name, (model, tokenizer) in models.items():

        predictions = predict_bert(
            model,
            tokenizer,
            df
        )

        result = evaluate(
            name,
            actual,
            predictions
        )

        result["dataset"] = dataset_name

        results.append(result)

        output[name] = predictions

    output.to_csv(
        RESULTS_DIR / f"{dataset_name}_comparison.csv",
        index=False
    )

    return results


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")

    test = pd.read_csv(DATA_DIR / "test.csv")

    actions = sorted(train["action"].unique())

    challenge = create_challenge_set(test, actions)

    baseline = evaluate_baseline(train, test)

    models = {
        "BERT-Tiny V2": load_bert("model_v2"),
        "BERT-Tiny V3": load_bert("model_v3")
    }

    print("Standard test examples:", len(test))
    print("Challenge examples:", len(challenge))

    print("\nSTANDARD EVALUATION")

    results = compare(
        test,
        "standard",
        baseline,
        models
    )

    print("\nALL-ACTION EVALUATION")

    results.extend(
        compare(
            challenge,
            "challenge",
            baseline,
            models
        )
    )

    summary = pd.DataFrame(results)

    summary.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\nFinal comparison")
    print("-" * 80)

    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()