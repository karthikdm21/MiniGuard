# MiniGuard

**Evaluating lightweight machine learning models for customer support action verification.**

MiniGuard is an applied machine learning experiment that investigates whether a fine-tuned small transformer can outperform a traditional machine learning classifier when determining whether an AI agent's proposed action matches a customer's request.

The project covers dataset engineering, supervised fine-tuning, failure analysis, model evaluation and CPU inference benchmarking.

## Results

| Metric | Logistic Regression | BERT-Tiny V2 | BERT-Tiny V3 |
|---|---:|---:|---:|
| Standard accuracy | **99.06%** | 94.69% | 95.62% |
| All-action accuracy | **99.38%** | 82.97% | 95.62% |
| All-action macro F1 | **0.9917** | 0.8080 | 0.9433 |
| False negatives (all-action) | **2** | 107 | 21 |
| Mean latency | **0.4000 ms** | 1.6565 ms | 2.0958 ms |
| P50 latency | **0.3737 ms** | 1.5257 ms | 1.6282 ms |
| P95 latency | **0.5441 ms** | 2.6309 ms | 3.9688 ms |
| Requests per second | **2,500** | 604 | 477 |
| Model size | **0.169 MiB** | 17.638 MiB | 17.638 MiB |

All inference benchmarks were conducted locally on CPU with a batch size of one.

## Performance Benchmarks

<table>
  <tr>
    <td width="50%" align="center">
      <h3>Classification Accuracy</h3>
      <img src="assets/accuracy_comparison.png" width="100%" alt="Classification accuracy across three models">
    </td>
    <td width="50%" align="center">
      <h3>Inference Latency</h3>
      <img src="assets/latency_comparison.png" width="100%" alt="Mean and P95 CPU inference latency">
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <h3>False Negative Analysis</h3>
      <img src="assets/false_negatives.png" width="100%" alt="Comparison of missed action mismatches">
    </td>
    <td width="50%" align="center">
      <h3>Training and Validation</h3>
      <img src="assets/training_curves.png" width="100%" alt="Training and validation accuracy across epochs">
    </td>
  </tr>
</table>

### Key Findings

- Reduced BERT-Tiny false negatives from 107 to 21, an **80.37% reduction**.
- Improved all-action accuracy from 82.97% to 95.62% without increasing the model's parameter count.
- Reduced total BERT classification errors on the all-action evaluation from 109 to 28.
- Logistic Regression achieved approximately **5.24× faster average inference** than BERT-Tiny V3.
- The baseline required approximately **104× less model storage** than either transformer checkpoint.

## Problem Statement

Autonomous customer support agents can perform actions such as initiating refunds, checking payment status and investigating transactions.

An incorrect action can create additional support tickets, financial losses or an unsatisfactory customer experience.

MiniGuard explores whether a lightweight classifier can identify mismatches between customer requests and proposed agent actions before execution.

| Customer request | Proposed action | Expected classification |
|---|---|---|
| I want my money back | Start a refund request | MATCHED |
| My payment is pending | Start a refund request | MISMATCHED |
| Why was my card declined? | Investigate declined payment | MATCHED |
| I was charged twice | Investigate duplicate transaction | MATCHED |
| My transaction is pending | Investigate duplicate transaction | MISMATCHED |

The classification task uses two labels.

| Label | Classification | Meaning |
|---|---|---|
| 0 | MATCHED | The proposed action corresponds to the customer intent |
| 1 | MISMATCHED | The proposed action differs from the customer intent |

## Architecture

```mermaid
flowchart TD
    A[Customer Request] --> C[Input Processing]
    B[Proposed Agent Action] --> C

    C --> D[TF-IDF and Logistic Regression]
    C --> E[BERT-Tiny V2]
    C --> F[BERT-Tiny V3]

    D --> G[Action Comparison]
    E --> H[Binary Classification]
    F --> H

    G --> I[Prediction]
    H --> I

    I --> J[MATCHED]
    I --> K[MISMATCHED]

    J --> L[Evaluation and Analysis]
    K --> L
```

The baseline predicts the expected action from the customer request and compares it with the proposed action.

Both transformer models directly classify the customer request and proposed action as a sentence pair.

## Dataset

The project uses a subset of [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data), a publicly available banking intent classification dataset developed by PolyAI.

Four payment-related categories were selected.

| Category | Training pool | Test queries |
|---|---:|---:|
| Request refund | 169 | 40 |
| Pending card payment | 159 | 40 |
| Declined card payment | 153 | 40 |
| Transaction charged twice | 175 | 40 |
| **Total** | **656** | **160** |

Customer queries originate from BANKING77. Proposed agent actions and binary compatibility labels are generated programmatically using an intent-to-action mapping.

### Data preprocessing

- Selected four relevant customer support intents.
- Removed missing values and duplicate queries.
- Normalised whitespace and casing for duplicate detection.
- Preserved the original test partition.
- Split training and validation queries before generating action pairs.
- Generated matching and mismatching customer request-action pairs.

### Dataset distribution

| Dataset | Unique queries | BERT-Tiny V2 pairs | BERT-Tiny V3 pairs |
|---|---:|---:|---:|
| Training | 524 | 1,048 | 2,096 |
| Validation | 132 | 264 | 528 |
| Testing | 160 | 320 | 640 |
| **Total** | **816** | **1,632** | **3,264** |

The standard evaluation contains one matched and one mismatched action per customer query.

The all-action evaluation checks every customer query against all four available actions, producing one matched and three mismatched pairs per query.

Both evaluations use the same 160 test queries.

## Experiments

### Experiment 1 — TF-IDF and Logistic Regression

The first experiment established a computationally inexpensive baseline.

Customer requests were converted into TF-IDF features using unigrams and bigrams. A Logistic Regression classifier was trained to predict the expected action.

The predicted action was then compared with the proposed action.

| Configuration | Value |
|---|---|
| Feature extraction | TF-IDF |
| N-gram range | (1, 2) |
| Sublinear term frequency | Enabled |
| Maximum iterations | 1,000 |
| Training queries | 524 |
| Validation accuracy | 97.73% |
| Standard test accuracy | 99.06% |
| All-action accuracy | 99.38% |

### Experiment 2 — BERT-Tiny Fine-Tuning

A pretrained [BERT-Tiny](https://huggingface.co/prajjwal1/bert-tiny) model was fine-tuned using PyTorch and Hugging Face Transformers.

The customer request and proposed agent action were tokenized together and passed through the transformer encoder.

A linear classification layer converted the pooled representation into two output logits.

| Configuration | Value |
|---|---|
| Base model | prajjwal1/bert-tiny |
| Trainable parameters | 4,386,178 |
| Transformer layers | 2 |
| Hidden dimensions | 128 |
| Fine-tuning method | Full supervised fine-tuning |
| Optimizer | AdamW |
| Learning rate | 0.00005 |
| Batch size | 16 |
| Maximum sequence length | 128 |
| Epochs | 10 |
| Loss function | Cross-entropy |
| Checkpoint selection | Validation macro F1 |
| Training device | CPU |
| Training time | 39.22 seconds |

The initial fine-tuned transformer achieved 94.69% standard test accuracy.

However, its accuracy dropped to 82.97% when evaluated against all four possible actions.

This exposed a weakness in the original negative sampling strategy.

### Experiment 3 — Improving Negative Sampling

The initial training pipeline associated each customer request with one correct action and one predetermined incorrect action.

For example:

| Customer request | Proposed action | Label |
|---|---|---|
| I want a refund | Start a refund request | MATCHED |
| I want a refund | Check pending payment status | MISMATCHED |

This left several incorrect action combinations unrepresented during training.

To investigate whether broader negative coverage would improve performance, the training pipeline was modified to include every available action for each customer query.

| Customer request | Proposed action | Label |
|---|---|---|
| I want a refund | Start a refund request | MATCHED |
| I want a refund | Check pending payment status | MISMATCHED |
| I want a refund | Investigate declined payment | MISMATCHED |
| I want a refund | Investigate duplicate transaction | MISMATCHED |

This increased the number of training pairs from 1,048 to 2,096 while preserving the original 524 training queries.

Weighted cross-entropy was introduced to compensate for the resulting 1:3 class imbalance.

```python
weights = torch.tensor([3.0, 1.0], device=device)

criterion = torch.nn.CrossEntropyLoss(
    weight=weights
)
```

### Training configuration comparison

| Configuration | BERT-Tiny V2 | BERT-Tiny V3 |
|---|---:|---:|
| Training pairs | 1,048 | 2,096 |
| Validation pairs | 264 | 528 |
| Incorrect actions per query | 1 | 3 |
| Weighted loss | No | Yes |
| Trainable parameters | 4,386,178 | 4,386,178 |
| Learning rate | 5e-5 | 5e-5 |
| Batch size | 16 | 16 |
| Epochs | 10 | 10 |
| Best epoch | 10 | 9 |
| Best validation macro F1 | 0.9621 | 0.9339 |
| Training time | 39.22s | 93.36s |

The validation distributions differ between versions, so validation scores should be interpreted within each experiment.

### Impact of retraining

| All-action evaluation metric | Before | After |
|---|---:|---:|
| Accuracy | 82.97% | 95.62% |
| Macro F1 | 0.8080 | 0.9433 |
| Mismatch recall | 77.71% | 95.63% |
| False negatives | 107 | 21 |
| False positives | 2 | 7 |
| Total errors | 109 | 28 |

The revised training approach reduced false negatives by 80.37%.

The number of false positives increased from 2 to 7, demonstrating a trade-off between detecting mismatched actions and incorrectly rejecting valid actions.

## Confusion Matrices

The following results are from the 640-pair all-action evaluation.

### Logistic Regression

| Actual / Predicted | MATCHED | MISMATCHED |
|---|---:|---:|
| MATCHED | 158 | 2 |
| MISMATCHED | 2 | 478 |

### BERT-Tiny V2

| Actual / Predicted | MATCHED | MISMATCHED |
|---|---:|---:|
| MATCHED | 158 | 2 |
| MISMATCHED | 107 | 373 |

### BERT-Tiny V3

| Actual / Predicted | MATCHED | MISMATCHED |
|---|---:|---:|
| MATCHED | 153 | 7 |
| MISMATCHED | 21 | 459 |

False negatives are particularly important in this experiment because they represent mismatched actions incorrectly classified as legitimate.

## Inference Benchmarking

All three models were evaluated under the same local CPU benchmarking procedure.

| Configuration | Value |
|---|---|
| Inference device | CPU |
| Batch size | 1 |
| Test samples | 320 |
| Warm-up requests per model | 20 |
| Repetitions | 3 |
| Measured requests per model | 960 |
| Total measured requests | 2,880 |

The benchmark measures preprocessing and prediction time using Python's `perf_counter()`.

Model loading time, network latency and concurrent requests are excluded. Throughput is estimated from mean sequential inference latency.

Model storage measurements include the serialized Logistic Regression pipeline and the saved transformer checkpoint directories.

Results are specific to the local hardware and execution environment.

## Failure Analysis

One example where both transformer models failed during interactive testing:

**Customer request**

> My transaction is pending.

**Proposed action**

> Investigate duplicate transaction.

| Model | Prediction | Match score |
|---|---|---:|
| Logistic Regression | MISMATCHED | 28.19% |
| BERT-Tiny V2 | MATCHED | 96.90% |
| BERT-Tiny V3 | MATCHED | 69.98% |

Both transformer models incorrectly accepted the proposed action.

Shared vocabulary between the customer request and the proposed action may have contributed to the error. Further experiments would be required to establish the cause.

The revised training approach reduced the match score in this example but did not correct the classification.

The Logistic Regression and transformer match scores originate from different classification methods and should not be treated as directly comparable calibrated probabilities.

### Ambiguous customer requests

Another issue appeared during baseline evaluation.

> I got charged in double and want a refund.

This request contains two potentially valid intentions.

- Investigating a duplicate transaction.
- Requesting a refund.

The current dataset assigns a single intent to each query. Consequently, some apparent classification errors may reflect limitations in the generated labels.

## Installation

### Clone the repository

```bash
git clone https://github.com/karthikdm21/MiniGuard.git
cd MiniGuard
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project was developed on Windows using Python 3.10 and CPU-based PyTorch. Other platforms may require an appropriate PyTorch installation.

## Reproducing the Experiments

### 1. Prepare the dataset

```bash
python prepare_data.py
```

### 2. Train and evaluate the baseline

```bash
python baseline.py
```

### 3. Fine-tune BERT-Tiny V2

```bash
python train.py
```

### 4. Fine-tune BERT-Tiny V3

```bash
python train_v3.py
```

### 5. Evaluate and compare models

```bash
python evaluate.py
python compare_models.py
```

### 6. Benchmark inference performance

```bash
python benchmark.py
```

### 7. Generate visualisations

```bash
python visualize.py
```

### 8. Run interactive inference

```bash
python predict.py
```

### 9. Launch the Streamlit dashboard

```bash
python -m streamlit run app.py
```

The dashboard provides:

- Interactive customer request classification.
- Side-by-side predictions from all three models.
- Individual inference latency measurements.
- Standard and all-action evaluation results.
- Performance visualisations.
- Research findings and limitations.

Trained model checkpoints are excluded from version control. Run both training scripts before launching the application from a fresh clone.

An internet connection is required to download the pretrained BERT-Tiny checkpoint during initial training.

## Repository Structure

```text
MiniGuard/
├── assets/
│   ├── accuracy_comparison.png
│   ├── false_negatives.png
│   ├── latency_comparison.png
│   └── training_curves.png
├── data/
│   ├── README.md
│   ├── train_raw.csv
│   ├── test_raw.csv
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── results/
│   ├── benchmark.csv
│   ├── model_comparison.csv
│   ├── standard_comparison.csv
│   └── challenge_comparison.csv
├── app.py
├── baseline.py
├── benchmark.py
├── compare_models.py
├── evaluate.py
├── predict.py
├── prepare_data.py
├── train.py
├── train_v3.py
├── training_history.csv
├── training_history_v3.csv
├── visualize.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Model training and inference |
| Hugging Face Transformers | Pretrained model and tokenization |
| Scikit-learn | Baseline classification and evaluation |
| Pandas | Dataset preparation and analysis |
| NumPy | Statistical measurements |
| Matplotlib | Performance visualisations |
| Streamlit | Interactive dashboard |
| Joblib | Baseline model serialization |

## Limitations

- The experiment covers four payment-related customer intents.
- Proposed actions and compatibility labels are generated programmatically.
- Each customer request is assigned a single expected action.
- The all-action evaluation reuses the original test queries.
- V3 was developed after inspecting V2 test failures. Its improvement requires confirmation on fresh independent data.
- Negative sampling and loss weighting were modified together, so their individual contributions have not been isolated.
- The baseline benefits from a small, fixed set of possible actions.
- Performance on additional domains and unseen action types remains untested.
- The model measures intent compatibility. Authentication, authorisation and business policy enforcement must be handled separately.

## Future Work

- Evaluate on independently annotated customer support conversations.
- Extend the dataset with ecommerce-specific customer requests.
- Support requests containing multiple valid intentions.
- Investigate confidence calibration and human review thresholds.
- Evaluate performance on previously unseen actions.
- Conduct controlled experiments to isolate the effects of negative sampling and class weighting.

## What I Learned

I started this project expecting a fine-tuned transformer to outperform a traditional machine learning classifier.

The initial results challenged that assumption. While BERT-Tiny performed well on the standard evaluation, its performance dropped considerably when exposed to additional incorrect action combinations.

Investigating those failures led me to revisit the training data. Expanding negative coverage and introducing weighted cross-entropy substantially improved transformer performance without increasing the parameter count.

The simpler classifier still remained faster, smaller and more accurate within the scope of this experiment.

For the current four-intent task, I would choose Logistic Regression. I would reconsider a transformer-based approach as the number of supported actions grows and customer requests become more complex.

## References

- [BANKING77 Dataset — PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data)
- [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807)
- [BERT-Tiny — Hugging Face](https://huggingface.co/prajjwal1/bert-tiny)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
- [Hugging Face Text Classification](https://huggingface.co/docs/transformers/en/tasks/sequence_classification)

## Dataset Attribution

BANKING77 is developed by PolyAI Limited and distributed under the
[Creative Commons Attribution 4.0 International Licence](https://creativecommons.org/licenses/by/4.0/).

This project uses a selected subset of the original dataset and constructs additional task-action pairs for classification experiments.

## Author

**Karthik D Maganur**

[GitHub](https://github.com/karthikdm21) · [Portfolio](https://karthikdm021.netlify.app/)