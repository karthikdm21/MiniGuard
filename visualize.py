from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "assets"

PLOTS.mkdir(exist_ok=True)

COLORS = ["#334155", "#94A3B8", "#0F766E"]

MODELS = [
    "Logistic Regression",
    "BERT-Tiny V2",
    "BERT-Tiny V3"
]

plt.rcParams.update({
    "figure.figsize": (10, 5.5),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "font.size": 11,
    "text.color": "#1E293B",
    "axes.labelcolor": "#475569",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "legend.frameon": False
})


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOTS / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved {filename}")


def plot_accuracy(df):

    data = df.pivot(
        index="model",
        columns="dataset",
        values="accuracy"
    ).reindex(MODELS)

    x = np.arange(len(MODELS))
    width = 0.32

    fig, ax = plt.subplots()

    standard = ax.bar(
        x - width / 2,
        data["standard"] * 100,
        width,
        label="Standard test",
        color="#334155"
    )

    challenge = ax.bar(
        x + width / 2,
        data["challenge"] * 100,
        width,
        label="All-action challenge",
        color="#0F766E"
    )

    ax.bar_label(standard, fmt="%.2f%%", padding=4)
    ax.bar_label(challenge, fmt="%.2f%%", padding=4)

    ax.set_title("Classification accuracy", loc="left", pad=20)
    ax.set_ylabel("Accuracy (%)")

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)

    ax.set_ylim(0, 120)

    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

    ax.legend(loc="upper right", ncol=2)

    save_plot("accuracy_comparison.png")


def plot_latency(df):

    data = df.set_index("model").reindex(MODELS)

    x = np.arange(len(MODELS))
    width = 0.32

    fig, ax = plt.subplots()

    mean = ax.bar(
        x - width / 2,
        data["mean_latency_ms"],
        width,
        label="Mean latency",
        color="#334155"
    )

    p95 = ax.bar(
        x + width / 2,
        data["p95_latency_ms"],
        width,
        label="P95 latency",
        color="#0F766E"
    )

    ax.bar_label(mean, fmt="%.3f", padding=4)
    ax.bar_label(p95, fmt="%.3f", padding=4)

    ax.set_title("CPU inference latency", loc="left", pad=20)
    ax.set_ylabel("Latency (ms)")

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)

    ax.margins(y=0.25)

    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

    ax.legend(loc="upper left")

    save_plot("latency_comparison.png")


def plot_false_negatives(df):

    data = df[df["dataset"] == "challenge"]

    data = data.set_index("model").reindex(MODELS)

    fig, ax = plt.subplots()

    bars = ax.barh(
        MODELS,
        data["false_negatives"],
        color=COLORS,
        height=0.5
    )

    ax.bar_label(bars, padding=6, fontsize=12)

    ax.set_title(
        "Missed mismatches on the all-action challenge",
        loc="left",
        pad=20
    )

    ax.set_xlabel("False negatives out of 480 mismatched actions")

    ax.invert_yaxis()
    ax.margins(x=0.15)

    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)

    save_plot("false_negatives.png")


def plot_training():

    v2 = pd.read_csv(ROOT / "training_history.csv")
    v3 = pd.read_csv(ROOT / "training_history_v3.csv")

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, data, title in zip(
        axes,
        [v2, v3],
        ["BERT-Tiny V2", "BERT-Tiny V3"]
    ):

        ax.plot(
            data["epoch"],
            data["train_accuracy"] * 100,
            marker="o",
            linewidth=2,
            color="#334155",
            label="Training"
        )

        ax.plot(
            data["epoch"],
            data["validation_accuracy"] * 100,
            marker="o",
            linewidth=2,
            color="#0F766E",
            label="Validation"
        )

        ax.set_title(title, loc="left", pad=15)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")

        ax.set_ylim(50, 102)
        ax.set_xticks(data["epoch"])

        ax.grid(alpha=0.15)

        ax.legend()

    save_plot("training_curves.png")


def main():

    comparison = pd.read_csv(
        RESULTS / "model_comparison.csv"
    )

    benchmark = pd.read_csv(
        RESULTS / "benchmark.csv"
    )

    plot_accuracy(comparison)
    plot_latency(benchmark)
    plot_false_negatives(comparison)
    plot_training()

    print("\nAll visualisations generated successfully.")


if __name__ == "__main__":
    main()