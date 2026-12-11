# 🛡️ Fraud Sentinel — credit-card fraud detection with an economics-driven threshold

A Machine Learning course project. A model is trained on the Kaggle *Credit Card Fraud
Detection* dataset, and the decision threshold is chosen by **expected money**, not by accuracy.
The same interface runs hosted on Streamlit Community Cloud and locally on a normal machine.

- **Live app:** (see the link shared with the submission)
- **Dataset:** Kaggle — [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`mlg-ulb`), 284,807 transactions, 492 frauds (0.1727%)
- **Model:** gradient-boosted trees (`HistGradientBoostingClassifier`, class-weighted)

## Run it locally (Windows, one command)

Double-click **`run_local.bat`**. It creates a local virtual environment, installs the
requirements on the first run, opens the browser and starts the app on
<http://localhost:8501>. macOS/Linux: `./run_local.sh`.

The app reads the trained artifacts in `artifacts/`, so it starts without the raw dataset
and without retraining.

## Results (held-out test split, 56,962 transactions, 98 frauds)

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

Baseline comparison on the validation split: logistic regression PR-AUC 0.683 vs
gradient boosting 0.702 — the boosted model is the one shipped.

## Charts in the app

The **Data analysis** page carries the analysis, all drawn from the same numbers the notebook prints:
class imbalance as counts and as a share of the dataset, the amount distribution for fraud versus normal,
a correlation heatmap of the features most correlated with fraud, the amount distribution before and after
robust scaling, and the effect of each resampling strategy on the training set (with the PR-AUC each one buys).
The **Model performance** page carries the precision-recall curve and the confusion matrix at the chosen threshold.

## The economics

Two errors, two prices:

- **False negative** — a fraud approved. Cost = the transaction amount (average fraud in the
  training data: **$122.21**), charged back plus investigation.
- **False positive** — a genuine transaction sent to review. Cost = analyst time and customer
  friction, taken as **$2.00** per review.

Total cost = Σ(amount of missed fraud) + (#false alarms × review cost). The threshold shipped
is the argmin of that function on the validation split; the test split is only ever used to
measure the result once.

## Stakeholders

- **The bank** — carries the fraud loss and pays the review team. Wants recall high and the
  review queue short. The cost curve is its operating decision.
- **The cardholder** — wants stolen money back and wants to stop being declined at the till.
  Every false alarm is a declined payment, which is why the review cost is not zero.
- **The regulator** — needs the decision to be explainable and auditable: which threshold, on
  what data, with what measured error rates, and why that threshold. The cost model in the app
  is that documentation.

## Pipeline

1. **Data** — `python fetch_data.py` downloads `creditcard.csv` (not committed: 102 MB).
2. **Analysis** — class balance, amount distribution per class, fraud rate by hour of day.
3. **Preprocessing** — stratified 60/20/20 split; robust scaling of `Time` and `Amount`
   (V1–V28 are already PCA-centred); class imbalance handled with class weights rather than
   synthetic oversampling, so no artificial rows enter training.
4. **Models** — logistic regression vs gradient-boosted trees, compared on validation PR-AUC.
5. **Decision** — threshold = argmin expected cost on validation.
6. **Deploy** — artifacts + app pushed to GitHub, hosted on Streamlit Community Cloud.

`train.py` reproduces every artifact in `artifacts/` (model, metadata, metrics, test scores,
sample transactions) from the CSV.

## Repository layout

```
app.py                        Streamlit app (dark UI, 5 pages)
train.py                      full training pipeline (rebuilds every artifact)
fraud_sentinel_colab.ipynb    the same pipeline as a Colab notebook, with charts
fetch_data.py                 dataset download
artifacts/                    trained model + metrics used by the app
.streamlit/config.toml        dark theme
run_local.bat / run_local.sh  one-command local launcher
requirements.txt
```

No secrets, no credentials, no raw dataset in this repository.
