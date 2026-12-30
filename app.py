from pathlib import Path

import pandas as pd
import streamlit as st

from predict import ACTIONS, load_models, compare_models


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"


st.set_page_config(
    page_title="MiniGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #182230;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 3.5rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        color: #172B3A !important;
        letter-spacing: -0.5px;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    [data-testid="stMetricValue"] {
        color: #0F766E;
        font-weight: 600;
    }

    [data-testid="stMetricLabel"] p {
        color: #475569;
    }

    .stButton > button {
        background-color: #0F766E;
        color: white;
        border: none;
        border-radius: 8px;
        height: 46px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #115E59;
        color: white;
    }

    [data-testid="stTabs"] button {
        font-weight: 500;
    }

    .eyebrow {
        color: #0F766E;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .subtitle {
        color: #64748B;
        font-size: 16px;
        margin-bottom: 28px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def get_results():
    comparison = pd.read_csv(
        RESULTS / "model_comparison.csv"
    )

    benchmark = pd.read_csv(
        RESULTS / "benchmark.csv"
    )

    return comparison, benchmark


def show_prediction():

    st.subheader("Evaluate an agent action")

    st.caption(
        "Enter a customer request and select the action "
        "the support agent intends to perform."
    )

    task = st.text_area(
        "Customer request",
        value="I was charged twice for the same order",
        height=120
    )

    action = st.selectbox(
        "Proposed agent action",
        ACTIONS,
        index=3
    )

    if st.button("Run comparison", use_container_width=True):

        if not task.strip():
            st.warning("Enter a customer request.")
            return

        with st.spinner("Evaluating models..."):

            try:
                models = get_models()

                results = compare_models(
                    models,
                    task.strip(),
                    action
                )

            except (OSError, FileNotFoundError) as error:
                st.error(
                    "Model files are unavailable. "
                    "Check the local model folders."
                )
                st.code(str(error))
                return

        st.divider()

        st.subheader("Model predictions")

        columns = st.columns(3)

        for column, result in zip(columns, results):

            with column:

                with st.container(border=True):

                    st.markdown(
                        f"**{result['model']}**"
                    )

                    if result["prediction"] == "MATCHED":
                        st.success("MATCHED")
                    else:
                        st.error("MISMATCHED")

                    score = result["match_score"]

                    st.write(f"Match score: {score:.2%}")

                    st.progress(float(score))

                    st.caption(
                        f"Inference time: "
                        f"{result['latency_ms']:.3f} ms"
                    )

        predictions = {
            result["prediction"]
            for result in results
        }

        if len(predictions) == 1:
            st.info("All three models agree.")
        else:
            st.warning(
                "The models disagree. Human review is recommended."
            )

        st.caption(
            "Match scores come from different classification "
            "methods and are not directly comparable."
        )


def show_benchmarks():

    comparison, benchmark = get_results()

    st.subheader("Model performance")

    dataset = st.radio(
        "Evaluation dataset",
        ["standard", "challenge"],
        format_func=lambda x: {
            "standard": "Standard evaluation",
            "challenge": "All-action evaluation"
        }[x],
        horizontal=True
    )

    selected = comparison[
        comparison["dataset"] == dataset
    ].copy()

    selected = selected.merge(
        benchmark,
        on="model"
    )

    table = pd.DataFrame({
        "Model": selected["model"],
        "Accuracy": selected["accuracy"].map(
            lambda x: f"{x:.2%}"
        ),
        "Macro F1": selected["macro_f1"].round(4),
        "False negatives": selected["false_negatives"],
        "Mean latency (ms)": selected[
            "mean_latency_ms"
        ].round(4),
        "P95 latency (ms)": selected[
            "p95_latency_ms"
        ].round(4),
        "Size (MiB)": selected[
            "model_size_mib"
        ].round(3)
    })

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "CPU benchmark with batch size 1 and "
        "960 measured requests per model."
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.image(
            str(ASSETS / "accuracy_comparison.png"),
            use_container_width=True
        )

    with right:
        st.image(
            str(ASSETS / "latency_comparison.png"),
            use_container_width=True
        )

    st.image(
        str(ASSETS / "false_negatives.png"),
        use_container_width=True
    )

    st.image(
        str(ASSETS / "training_curves.png"),
        use_container_width=True
    )


def show_findings():

    st.subheader("Research question")

    st.write(
        "Can a fine-tuned compact transformer outperform "
        "a traditional machine learning classifier when "
        "checking customer support actions?"
    )

    st.divider()

    st.subheader("Dataset")

    st.write(
        "MiniGuard uses four payment-related intents from "
        "the BANKING77 dataset. Customer queries are paired "
        "with programmatically constructed agent actions."
    )

    st.markdown(
        """
        - Refund requests
        - Pending card payments
        - Declined card payments
        - Duplicate transactions
        """
    )

    st.subheader("Training experiments")

    st.markdown(
        """
        **Logistic Regression**

        A TF-IDF classifier predicts the expected action
        from the customer request.

        **BERT-Tiny V2**

        A 4.38M-parameter transformer fine-tuned on 1,048
        instruction-action pairs.

        **BERT-Tiny V3**

        The same architecture retrained on 2,096 pairs using
        exhaustive negative sampling and weighted cross-entropy.
        """
    )

    st.divider()

    st.subheader("Key findings")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "V2 challenge accuracy",
        "82.97%"
    )

    col2.metric(
        "V3 challenge accuracy",
        "95.62%"
    )

    col3.metric(
        "Fewer false negatives",
        "80.37%"
    )

    st.write(
        "Retraining reduced missed action mismatches "
        "from 107 to 21. Logistic Regression remained "
        "the fastest and most accurate model in this experiment."
    )

    st.subheader("Observed failure")

    st.code(
        "Customer: My transaction is pending\\n"
        "Action: Investigate duplicate transaction"
    )

    st.write(
        "Both transformer models incorrectly accepted this "
        "action, while Logistic Regression rejected it."
    )

    st.subheader("Limitations")

    st.markdown(
        """
        - Only four customer intents are supported.
        - Action labels are generated programmatically.
        - Ambiguous requests may contain multiple intentions.
        - V3 was developed after inspecting V2 test failures.
        - Results require confirmation on fresh independent data.
        - Model predictions do not establish authorisation.
        """
    )


def main():

    st.markdown(
        '<div class="eyebrow">APPLIED MACHINE LEARNING</div>',
        unsafe_allow_html=True
    )

    st.title("MiniGuard")

    st.markdown(
        """
        <div class="subtitle">
        Comparing lightweight models for customer support
        action verification.
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Models compared", "3")
    col2.metric("Customer intents", "4")
    col3.metric("V3 training pairs", "2,096")
    col4.metric("Challenge pairs", "640")

    st.write("")

    prediction, benchmarks, findings = st.tabs([
        "Live prediction",
        "Benchmarks",
        "Research findings"
    ])

    with prediction:
        show_prediction()

    with benchmarks:
        show_benchmarks()

    with findings:
        show_findings()

    st.divider()

    st.caption(
        "MiniGuard · Karthik D Maganur · Experimental research project"
    )

    st.markdown(
        "[View source code](https://github.com/karthikdm21/MiniGuard)"
    )


if __name__ == "__main__":
    main()