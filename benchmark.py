from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from baseline import build_model


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model_v2"
RESULTS_DIR = ROOT / "results"


def load_baseline():

    train = pd.read_csv(DATA_DIR / "train.csv")

    matched = train[train["label"] == 0]

    model = build_model()

    model.fit(
        matched["task"],
        matched["action"]
    )

    return model


def predict_baseline(model, task, action):

    expected_action = model.predict([task])[0]

    return int(expected_action != action)


@torch.inference_mode()
def predict_bert(model, tokenizer, task, action):

    inputs = tokenizer(
        task,
        action,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    outputs = model(**inputs)

    return outputs.logits.argmax(dim=1).item()


def benchmark(predict, samples, repeats=3):

    latencies = []

    for task, action in samples[:20]:
        predict(task, action)

    for _ in range(repeats):

        for task, action in samples:

            start = perf_counter()

            predict(task, action)

            elapsed = perf_counter() - start

            latencies.append(elapsed * 1000)

    return {
        "mean_latency_ms": np.mean(latencies),
        "p50_latency_ms": np.percentile(latencies, 50),
        "p95_latency_ms": np.percentile(latencies, 95),
        "requests_per_second": 1000 / np.mean(latencies)
    }


def get_folder_size(folder):

    size = sum(
        file.stat().st_size
        for file in folder.rglob("*")
        if file.is_file()
    )

    return size / (1024 ** 2)


def print_results(name, metrics):

    print(f"\n{name}")
    print("-" * 40)

    print(
        f"Mean latency: "
        f"{metrics['mean_latency_ms']:.4f} ms"
    )

    print(
        f"P50 latency: "
        f"{metrics['p50_latency_ms']:.4f} ms"
    )

    print(
        f"P95 latency: "
        f"{metrics['p95_latency_ms']:.4f} ms"
    )

    print(
        f"Requests per second: "
        f"{metrics['requests_per_second']:.2f}"
    )

    print(
        f"Model size: "
        f"{metrics['model_size_mib']:.3f} MiB"
    )


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    test = pd.read_csv(DATA_DIR / "test.csv")

    samples = list(zip(
        test["task"],
        test["action"]
    ))

    print("Benchmark device: CPU")
    print("Batch size: 1")
    print("Test samples:", len(samples))
    print("Requests per model:", len(samples) * 3)

    results = []

    baseline = load_baseline()

    baseline_path = ROOT / "baseline.joblib"

    joblib.dump(baseline, baseline_path)

    baseline_metrics = benchmark(
        lambda task, action: predict_baseline(
            baseline, task, action
        ),
        samples
    )

    baseline_metrics["model_size_mib"] = (
        baseline_path.stat().st_size / (1024 ** 2)
    )

    print_results(
        "Logistic Regression",
        baseline_metrics
    )

    results.append({
        "model": "Logistic Regression",
        **baseline_metrics
    })

    models = {
        "BERT-Tiny V2": ROOT / "model_v2",
        "BERT-Tiny V3": ROOT / "model_v3"
    }

    for name, folder in models.items():

        tokenizer = AutoTokenizer.from_pretrained(
            folder
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            folder
        )

        model.eval()

        metrics = benchmark(
            lambda task, action: predict_bert(
                model,
                tokenizer,
                task,
                action
            ),
            samples
        )

        metrics["model_size_mib"] = get_folder_size(
            folder
        )

        print_results(name, metrics)

        results.append({
            "model": name,
            **metrics
        })

    summary = pd.DataFrame(results)

    summary.to_csv(
        RESULTS_DIR / "benchmark.csv",
        index=False
    )

    print("\nFinal benchmark comparison")
    print("-" * 80)

    print(summary.round(4).to_string(index=False))

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()