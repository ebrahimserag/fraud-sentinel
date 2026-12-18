# Fraud Sentinel — fraud detection with an economics-driven threshold

Machine Learning course project. A model is trained on the Kaggle *Credit Card Fraud Detection* dataset,
and the decision threshold is chosen by **expected money**, not by accuracy.

The app is a single page, top to bottom:

1. **Upload & detect** — upload a CSV of transactions (`Time`, `V1…V28`, `Amount`, optional `Class`); the
   model scores every row and the flagged ones appear in the review queue with the amount at stake, plus
   the full results as a downloadable CSV. Without a file the queue shows twelve example rows from the
   held-out test set.
2. **What the model does on data it never saw** — rows scored, flagged for review, frauds caught and the
   review bill, then the precision-recall curve with the shipped threshold marked on it.
3. **Why this threshold: the money** — move the cost of a missed fraud and the cost of a manual review and
   the optimal threshold, the total cost and the saving move with them, followed by what that means for the
   bank, the cardholder and the regulator.

## Run it

- **Windows:** double-click `run_local.bat` — it creates `.venv`, installs `requirements.txt`, opens
  <http://localhost:8501>.
- **macOS / Linux:** `./run_local.sh`
- **Hosted:** the Streamlit Community Cloud link shared with the submission.

The app reads the trained artifacts in `artifacts/`, so it starts without the raw dataset and without
retraining.

## Results (held-out test split: 56,962 transactions, 98 frauds)

| Metric | Value |
|---|---|
| PR-AUC (average precision) | 0.730 |
| ROC-AUC | 0.960 |
| Threshold (chosen on validation by minimum expected cost) | 0.672 |
| Recall at that threshold | 84.7 % (83 / 98 frauds caught) |
| Precision | 52.5 % |
| False alarms | 75 of 56,962 (0.13 %) |
| Cost of doing nothing | $10,645 |
| Cost with the model | $2,172 |
| **Money saved per 100,000 transactions** | **$14,875** |

Models compared on validation PR-AUC: logistic regression 0.683 vs gradient boosting 0.702 — the boosted
model is shipped.

## The economics

- **False negative** — a fraud approved. Cost = the transaction amount (average fraud in training: **$122.21**).
- **False positive** — a genuine transaction reviewed. Cost = analyst time and customer friction, **$2.00**.

Total cost = Σ(amount of missed fraud) + (#false alarms × review cost). The shipped threshold is the argmin
of that function on the validation split; the test split is used once, to measure.

## Stakeholders

- **Bank** — carries the fraud loss and pays the review team; the cost curve is its operating decision.
- **Cardholder** — every false alarm is a declined payment, which is why a review is not priced at zero.
- **Regulator** — the decision must be explainable and auditable: which threshold, on what data, with what
  measured error rates. The cost model is that documentation.

## Files

```
app.py                            the Streamlit app (one page)
train.py                          full training pipeline (rebuilds every artifact)
fetch_data.py                     dataset download
fraud_sentinel_colab.ipynb        the same pipeline as a Colab notebook, with its outputs and charts
شرح_النوتبوك_سطر_بسطر.pdf          line-by-line explanation of the notebook, in Arabic
شرح_النوتبوك_سطر_بسطر.md           the same explanation as editable text
artifacts/                        trained model + metrics used by the app
.streamlit/config.toml            light cream/caramel theme
run_local.bat / run_local.sh      one-command local launcher
requirements.txt
```

No secrets, no credentials, no raw dataset in this project.
