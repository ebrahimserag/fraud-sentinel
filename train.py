import json, os, numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix, precision_recall_curve)

OUT = "/downloads/fraud/artifacts"
os.makedirs(OUT, exist_ok=True)
CSV = "/downloads/fraud/creditcard.csv"

df = pd.read_csv(CSV)
print("shape", df.shape)
print("columns", list(df.columns))
vc = df["Class"].value_counts().to_dict()
print("class_counts", vc)
n = len(df); nfraud = int(df["Class"].sum())
print("fraud_rate_pct", round(100*nfraud/n, 4))

# ---------- EDA aggregates ----------
amount_stats = {
    "legit_mean": float(df.loc[df.Class==0,"Amount"].mean()),
    "legit_median": float(df.loc[df.Class==0,"Amount"].median()),
    "fraud_mean": float(df.loc[df.Class==1,"Amount"].mean()),
    "fraud_median": float(df.loc[df.Class==1,"Amount"].median()),
    "fraud_sum": float(df.loc[df.Class==1,"Amount"].sum()),
    "total_sum": float(df["Amount"].sum()),
    "fraud_max": float(df.loc[df.Class==1,"Amount"].max()),
}
df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)
hour = df.groupby("Hour")["Class"].agg(["count","sum"]).reset_index()
hour["fraud_rate"] = hour["sum"]/hour["count"]
hour_agg = hour.to_dict(orient="records")

# ---------- features ----------
FEATS = ["Time"] + [f"V{i}" for i in range(1,29)] + ["Amount"]
X = df[FEATS].copy()
y = df["Class"].astype(int).values

X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)  # 60/20/20
print("split", X_train.shape, X_val.shape, X_test.shape, "frauds", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()))

scaler = RobustScaler()
cols_scale = ["Time","Amount"]
scaler.fit(X_train[cols_scale])
def transform(d):
    d = d.copy()
    d[cols_scale] = scaler.transform(d[cols_scale])
    return d.values.astype(np.float32)
Xtr, Xva, Xte = transform(X_train), transform(X_val), transform(X_test)

models = {}
models["logreg"] = LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs", n_jobs=1)
models["hgb"] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                               early_stopping=True, validation_fraction=0.15,
                                               class_weight="balanced", random_state=42)

results = {}
fitted = {}
for name, m in models.items():
    m.fit(Xtr, y_train)
    p = m.predict_proba(Xva)[:,1]
    ap = average_precision_score(y_val, p); roc = roc_auc_score(y_val, p)
    results[name] = {"val_pr_auc": float(ap), "val_roc_auc": float(roc)}
    fitted[name] = m
    print("model", name, results[name])

best = max(results, key=lambda k: results[k]["val_pr_auc"])
print("best_model", best)
model = fitted[best]
p_val = model.predict_proba(Xva)[:,1]
p_test = model.predict_proba(Xte)[:,1]

# ---------- economics ----------
FN_COST = float(df.loc[(df.Class==1), "Amount"].mean())   # average loss on a missed fraud
FP_COST = 2.0                                             # cost of manually reviewing one flagged transaction
print("fn_cost", round(FN_COST,2), "fp_cost", FP_COST)

def total_cost(y_true, proba, thr, fn_cost=FN_COST, fp_cost=FP_COST):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    amount = X_test["Amount"].values
    missed = amount[(y_true==1) & (pred==0)].sum()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                cost=float(missed + fp*fp_cost), missed_amount=float(missed),
                review_cost=float(fp*fp_cost))

grid = np.linspace(0.0, 1.0, 501)
val_costs = [total_cost(y_val, p_val, t)["cost"] for t in grid]
best_thr = float(grid[int(np.argmin(val_costs))])
print("chosen_threshold", best_thr)

# cost of doing nothing (approve all) on test
amount_test = X_test["Amount"].values
cost_nothing = float(amount_test[y_test==1].sum())
res_test = total_cost(y_test, p_test, best_thr)
res_test_all = total_cost(y_test, p_test, 0.0)
res_test["pr_auc"] = float(average_precision_score(y_test, p_test))
res_test["roc_auc"] = float(roc_auc_score(y_test, p_test))
res_test["precision"] = float(precision_score(y_test, (p_test>=best_thr).astype(int)))
res_test["recall"] = float(recall_score(y_test, (p_test>=best_thr).astype(int)))
res_test["f1"] = float(f1_score(y_test, (p_test>=best_thr).astype(int)))
res_test["cost_do_nothing"] = cost_nothing
res_test["savings"] = cost_nothing - res_test["cost"]
res_test["n_test"] = int(len(y_test)); res_test["n_fraud_test"] = int(y_test.sum())
res_test["fraud_caught"] = res_test["tp"]
res_test["per_100k_cost"] = res_test["cost"] / len(y_test) * 100000
res_test["per_100k_nothing"] = cost_nothing / len(y_test) * 100000
res_test["per_100k_savings"] = res_test["savings"] / len(y_test) * 100000
print(json.dumps(res_test, indent=2))

# ---------- persist ----------
joblib.dump(model, f"{OUT}/model.joblib", compress=3)
json.dump({
    "model_name": best, "features": FEATS, "scaled_cols": cols_scale,
    "scaler_center": scaler.center_.tolist(), "scaler_scale": scaler.scale_.tolist(),
    "threshold": best_thr, "fn_cost": FN_COST, "fp_cost": FP_COST,
}, open(f"{OUT}/model_meta.json","w"), indent=2)

json.dump({
    "dataset": {"rows": int(n), "frauds": nfraud, "legit": int(n-nfraud),
                "fraud_rate_pct": round(100*nfraud/n,4),
                "train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test)),
                "train_frauds": int(y_train.sum()), "val_frauds": int(y_val.sum()), "test_frauds": int(y_test.sum())},
    "amounts": amount_stats, "hour": hour_agg,
    "models": results, "best_model": best,
    "threshold": best_thr, "fn_cost": FN_COST, "fp_cost": FP_COST,
    "test": res_test,
}, open(f"{OUT}/metrics.json","w"), indent=2)

np.savez_compressed(f"{OUT}/test_scores.npz", proba=p_test.astype(np.float32),
                    y=y_test.astype(np.uint8), amount=amount_test.astype(np.float32))

# small sample of real transactions for the app's scorer
rng = np.random.default_rng(7)
idx_f = np.where(y_test==1)[0]; idx_l = np.where(y_test==0)[0]
pick = np.concatenate([rng.choice(idx_f, size=min(120, len(idx_f)), replace=False),
                       rng.choice(idx_l, size=900, replace=False)])
sample = X_test.iloc[pick].copy()
sample["Class"] = y_test[pick]
sample.to_csv(f"{OUT}/sample_transactions.csv", index=False)
print("sample_rows", len(sample), "fraud_rows", int(sample.Class.sum()))
print("DONE")
