# MiniGuard

A lightweight machine learning system for detecting mismatches between customer support requests and proposed AI agent actions.

I built MiniGuard to investigate whether a fine-tuned small transformer could outperform a traditional machine learning classifier in accuracy, inference latency and computational efficiency.

**Tech Stack:** Python, PyTorch, Hugging Face Transformers, Scikit-learn, Pandas, NumPy, Matplotlib, Streamlit

## Problem Statement

A customer asking about a pending payment expects a status update.
An agent initiating a refund instead could create an unintended
financial transaction.

MiniGuard evaluates whether a proposed action matches the customer's request.

| Customer Request | Agent Action | Expected Result |
|---|---|---|
| I want my money back | Start a refund request | MATCHED |
| My payment is pending | Start a refund request | MISMATCHED |
| Why was my card declined? | Investigate declined payment | MATCHED |
| I was charged twice | Investigate duplicate transaction | MATCHED |

## Architecture

```mermaid
flowchart TD
    A[Customer Request] --> B[TF-IDF Vectorization]
    A --> C[Sentence Pair Tokenization]
    D[Proposed Agent Action] --> C

    B --> E[Logistic Regression]
    E --> F[Expected Action]
    F --> G[Action Comparison]
    D --> G

    C --> H[BERT-Tiny V2]
    C --> I[BERT-Tiny V3]

    H --> J[Binary Classification]
    I --> J

    G --> K[Prediction]
    J --> K

    K --> L[MATCHED]
    K --> M[MISMATCHED]
```

The baseline predicts the expected action from the customer request.
Both transformer models directly classify the request-action pair.

## Dataset and Training

The project uses 816 customer queries from [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data)
across four intents: refund requests, pending payments, declined
payments and duplicate transactions.

Proposed actions and compatibility labels were generated
programmatically after splitting the original queries.

| Configuration | BERT-Tiny V2 | BERT-Tiny V3 |
|---|---:|---:|
| Training pairs | 1,048 | 2,096 |
| Validation pairs | 264 | 528 |
| Parameters | 4.38M | 4.38M |
| Negative sampling | Single negative | Exhaustive |
| Loss function | Cross-entropy | Weighted cross-entropy |
| Optimizer | AdamW | AdamW |
| Learning rate | 5e-5 | 5e-5 |
| Epochs | 10 | 10 |
| Training time | 39.22s | 93.36s |

Both models were fully fine-tuned on CPU using a batch size of 16.
The best checkpoint was selected using validation macro F1.

## Performance Benchmarks

| Metric | Logistic Regression | BERT-Tiny V2 | BERT-Tiny V3 |
|---|---:|---:|---:|
| Standard accuracy | **99.06%** | 94.69% | 95.62% |
| Challenge accuracy | **99.38%** | 82.97% | 95.62% |
| Challenge macro F1 | **0.9917** | 0.8080 | 0.9433 |
| Challenge false negatives | **2** | 107 | 21 |
| Mean latency | **0.400 ms** | 1.657 ms | 2.096 ms |
| P95 latency | **0.544 ms** | 2.631 ms | 3.969 ms |
| Requests per second | **2,500** | 604 | 477 |
| Model size | **0.169 MiB** | 17.638 MiB | 17.638 MiB |

- **Standard evaluation:** 320 pairs with one correct and one incorrect action per query.
- **Challenge evaluation:** 640 pairs covering all four possible actions for each of the same 160 test queries.
- **Inference benchmark:** CPU, batch size 1, 20 warm-up requests and 960 measured requests per model.

<table>
  <tr>
    <td width="50%" align="center">
      <strong>Classification Accuracy</strong><br>
      <img src="assets/accuracy_comparison.png" width="100%" alt="Accuracy comparison">
    </td>
    <td width="50%" align="center">
      <strong>Inference Latency</strong><br>
      <img src="assets/latency_comparison.png" width="100%" alt="Latency comparison">
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <strong>False Negative Analysis</strong><br>
      <img src="assets/false_negatives.png" width="100%" alt="False negative comparison">
    </td>
    <td width="50%" align="center">
      <strong>Training and Validation</strong><br>
      <img src="assets/training_curves.png" width="100%" alt="Training and validation curves">
    </td>
  </tr>
</table>

## What Failed

I initially expected fine-tuning BERT-Tiny to outperform Logistic
Regression because of its ability to capture contextual information.

Three problems emerged during testing.

### 1. Limited generalisation

BERT-Tiny V2 achieved 94.69% standard accuracy but dropped to
82.97% when evaluated against all possible actions.

The original training pipeline exposed each request to only one
incorrect action, leaving several combinations unrepresented.

### 2. Confident incorrect predictions

One example from interactive testing:

> Customer: My transaction is pending.
>
> Proposed action: Investigate duplicate transaction.

| Model | Prediction | Match Score |
|---|---|---:|
| Logistic Regression | MISMATCHED | 28.19% |
| BERT-Tiny V2 | MATCHED | 96.90% |
| BERT-Tiny V3 | MATCHED | 69.98% |

Both transformer models incorrectly accepted the proposed action.
Retraining reduced the match score but failed to correct this prediction.

### 3. Computational efficiency

Despite having only 4.38 million parameters, BERT-Tiny V3 required
approximately 104 times more model storage and 5.24 times the
average inference latency of Logistic Regression.

The fine-tuned transformer did not outperform the baseline on this task.

## What I Improved

I modified the training pipeline to include every incorrect action
for each customer request and introduced weighted cross-entropy
to compensate for class imbalance.

| Challenge Metric | Before | After |
|---|---:|---:|
| Accuracy | 82.97% | 95.62% |
| Macro F1 | 0.8080 | 0.9433 |
| Mismatch recall | 77.71% | 95.63% |
| False negatives | 107 | 21 |
| False positives | 2 | 7 |
| Total errors | 109 | 28 |

The revised training strategy reduced false negatives by **80.37%**
and total classification errors by **74.31%**, without increasing
the model's parameter count.

The improvement came with an increase in false positives.

## Getting Started

```bash
git clone https://github.com/karthikdm21/MiniGuard.git
cd MiniGuard
python -m pip install -r requirements.txt
```

### Reproduce the experiments

```bash
python prepare_data.py
python baseline.py
python train.py
python train_v3.py
python evaluate.py
python compare_models.py
python benchmark.py
python visualize.py
```

### Run interactive inference

```bash
python predict.py
```

### Launch the dashboard

```bash
python -m streamlit run app.py
```

Model checkpoints are excluded from version control.
Run both training scripts before launching the application.

## Limitations

- The dataset covers only four customer support intents.
- Action labels are generated programmatically.
- Ambiguous customer requests may contain multiple valid intentions.
- V3 was developed after inspecting V2 test failures, so fresh
  independent evaluation is required to confirm generalisation.
- The baseline benefits from a small, fixed set of possible actions.
- Intent compatibility alone cannot establish whether an action
  is authorised.

## Future Work

- Evaluate on independently annotated ecommerce support conversations.
- Introduce multi-intent customer requests and unseen action types.
- Investigate confidence calibration and human review thresholds.
- Isolate the individual effects of negative sampling and loss weighting.

## What I Learned

The most valuable part of this project was investigating why the
fine-tuned model failed.

Changing the training data substantially improved BERT-Tiny's
performance while keeping its architecture unchanged. However,
Logistic Regression remained faster, smaller and more accurate.

For this particular task, I would choose Logistic Regression.
The experiment changed how I approach model selection and reinforced
the importance of establishing a baseline before investing in a
more complex architecture.

## References

- [BANKING77 — PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [BERT-Tiny — Hugging Face](https://huggingface.co/prajjwal1/bert-tiny)
- [BERT Research Paper](https://arxiv.org/abs/1810.04805)

## Author

**Karthik D Maganur**

[GitHub](https://github.com/karthikdm21) · [Portfolio](https://karthikdm021.netlify.app/)