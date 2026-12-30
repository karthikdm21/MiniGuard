# MiniGuard

A lightweight classifier for detecting mismatches between customer 
support requests and proposed agent actions.

I built MiniGuard to investigate whether fine-tuning a small transformer 
could outperform a traditional machine learning classifier on a 
constrained customer support task.

The most interesting result was that Logistic Regression consistently 
outperformed both fine-tuned transformer versions while requiring 
significantly less computation.

## Results

| Metric | TF-IDF + Logistic Regression | BERT-Tiny V2 | BERT-Tiny V3 |
|---|---:|---:|---:|
| Standard accuracy | 99.06% | 94.69% | 95.62% |
| All-action accuracy | 99.38% | 82.97% | 95.62% |
| All-action macro F1 | 0.9917 | 0.8080 | 0.9433 |
| All-action false negatives | 2 | 107 | 21 |
| Mean latency | 0.400 ms | 1.657 ms | 2.096 ms |
| P95 latency | 0.544 ms | 2.631 ms | 3.969 ms |
| Requests per second | 2,500 | 604 | 477 |
| Model size | 0.169 MiB | 17.638 MiB | 17.638 MiB |

![Accuracy comparison](assets/accuracy_comparison.png)

## Problem

Consider a customer reporting that their card payment is pending.

A support agent could check the payment status or initiate a refund.
Both actions relate to payments, but only the first directly matches
the customer's request.

MiniGuard takes a customer request and a proposed action as inputs
and classifies the pair as MATCHED or MISMATCHED.

| Customer request | Proposed action | Expected label |
|---|---|---|
| I want my money back | Start a refund request | MATCHED |
| My payment is pending | Start a refund request | MISMATCHED |
| Why was my card declined? | Investigate declined payment | MATCHED |
| I was charged twice | Investigate duplicate transaction | MATCHED |

## Dataset

The project uses four intent categories from
[BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data).

- Refund requests
- Pending card payments
- Declined card payments
- Duplicate transactions

Customer queries come from the original dataset. Proposed actions
and binary labels are generated programmatically using an
intent-to-action mapping.

The original test partition is preserved. Training and validation
queries are separated before generating action pairs to reduce
data leakage.

| Split | Unique queries | V2 pairs | V3 pairs |
|---|---:|---:|---:|
| Training | 524 | 1,048 | 2,096 |
| Validation | 132 | 264 | 528 |
| Testing | 160 | 320 | 640 |

The standard evaluation contains one matched and one mismatched
action per query. The all-action evaluation checks every query
against all four available actions.

## Experiments

### 1. TF-IDF and Logistic Regression

The baseline uses unigram and bigram TF-IDF features to predict
the expected action from a customer request.

The predicted action is compared with the proposed action to
determine whether they match.

### 2. Fine-tuning BERT-Tiny

I fine-tuned a pretrained
[BERT-Tiny](https://huggingface.co/prajjwal1/bert-tiny)
model using PyTorch and Hugging Face Transformers.

The model receives the customer request and proposed action as a
sentence pair and directly predicts their compatibility.

| Hyperparameter | Value |
|---|---|
| Parameters | 4,386,178 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Batch size | 16 |
| Epochs | 10 |
| Maximum sequence length | 128 |
| Checkpoint selection | Validation macro F1 |
| Training device | CPU |

The initial transformer achieved 94.69% accuracy on the standard
test set. Accuracy dropped to 82.97% when evaluated against every
available action.

### 3. Improving negative sampling

The original training pipeline paired each customer request with
only one incorrect action. This left several incorrect combinations
unrepresented during training.

I retrained BERT-Tiny using all three incorrect actions for each
customer request and introduced weighted cross-entropy loss to
account for the resulting class imbalance.

| Metric | Before | After |
|---|---:|---:|
| Training pairs | 1,048 | 2,096 |
| All-action accuracy | 82.97% | 95.62% |
| All-action macro F1 | 0.8080 | 0.9433 |
| False negatives | 107 | 21 |
| False positives | 2 | 7 |

The revised training approach reduced false negatives by 80.37%
without increasing the model's parameter count.

False positives increased from 2 to 7, demonstrating a trade-off
between detecting mismatches and incorrectly rejecting valid actions.

![False negative comparison](assets/false_negatives.png)

## Training curves

![Training and validation curves](assets/training_curves.png)

The best checkpoint was selected using validation macro F1.

V2 reached its best checkpoint at epoch 10, while V3 reached its
best checkpoint at epoch 9.

The two versions use different validation pair distributions.

## Inference benchmarking

![Latency comparison](assets/latency_comparison.png)

All three models were benchmarked locally on CPU using the same
320 test pairs.

| Configuration | Value |
|---|---|
| Batch size | 1 |
| Warm-up requests | 20 per model |
| Measured requests | 960 per model |
| Repetitions | 3 |

Measurements include text preprocessing and model inference.
Model loading and network latency are excluded.

The Logistic Regression baseline achieved approximately 5.24 times
lower mean inference latency and required roughly 104 times less
storage than BERT-Tiny V3.

These measurements are specific to the local benchmark environment.

## Failure analysis

One example where both transformer models failed:

**Customer request**

> My transaction is pending.

**Proposed action**

> Investigate duplicate transaction.

| Model | Prediction | Match score |
|---|---|---:|
| Logistic Regression | MISMATCHED | 28.19% |
| BERT-Tiny V2 | MATCHED | 96.90% |
| BERT-Tiny V3 | MATCHED | 69.98% |

Both transformer versions incorrectly accepted the proposed action.
The revised training strategy reduced the match score but did not
correct the prediction.

The baseline and transformer scores originate from different
classification methods and are not directly comparable as calibrated
probabilities.

## Installation

```bash
git clone https://github.com/karthikdm21/MiniGuard.git
cd MiniGuard
python -m venv venv
```

Activate the virtual environment.

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproducing the experiments

Prepare the dataset:

```bash
python prepare_data.py
```

Train the baseline:

```bash
python baseline.py
```

Fine-tune both transformer versions:

```bash
python train.py
python train_v3.py
```

Evaluate and compare the models:

```bash
python evaluate.py
python compare_models.py
python benchmark.py
python visualize.py
```

Run interactive inference:

```bash
python predict.py
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

Model checkpoints are excluded from Git. Run the training scripts
before launching the application from a fresh clone.

## Repository structure

| File | Purpose |
|---|---|
| prepare_data.py | Dataset cleaning and pair generation |
| baseline.py | TF-IDF and Logistic Regression |
| train.py | Initial BERT-Tiny fine-tuning |
| train_v3.py | Exhaustive negative sampling and weighted loss |
| evaluate.py | Classification metrics and error analysis |
| compare_models.py | Three-model evaluation |
| benchmark.py | CPU latency and storage benchmarking |
| visualize.py | Experiment visualisations |
| predict.py | Interactive inference |
| app.py | Streamlit dashboard |
| data/ | Source and processed datasets |
| results/ | Evaluation and benchmark outputs |
| assets/ | Generated performance graphs |

## Limitations

- The experiment covers four banking-related intents.
- Proposed actions and binary labels are generated automatically.
- Some customer queries contain multiple valid intentions.
- The all-action evaluation reuses the standard test queries.
- V3 was developed after inspecting V2 test failures, so the
  improvement requires confirmation on fresh independent data.
- The baseline has a structural advantage in a closed set of four
  possible actions.
- Predictions measure intent compatibility. Actual authorisation,
  identity verification and business policy checks must be handled
  separately.

## What I learned

The biggest improvement came from changing how training examples
were constructed.

Expanding the negative examples substantially improved transformer
performance. However, the simpler classifier remained more accurate,
faster and smaller on this particular task.

For the current four-intent use case, I would choose Logistic
Regression and reconsider a transformer-based approach when the
action space becomes larger or more complex.

## Technologies

Python, PyTorch, Hugging Face Transformers, Scikit-learn, Pandas,
NumPy, Matplotlib and Streamlit.

## Acknowledgements

- [BANKING77 — PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data)
- [BERT-Tiny — Prajjwal Bhargava](https://huggingface.co/prajjwal1/bert-tiny)
- BANKING77 is distributed under the
  [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/).

## Author

Karthik D Maganur

[GitHub](https://github.com/karthikdm21) ·
[Portfolio](https://karthikdm021.netlify.app/)