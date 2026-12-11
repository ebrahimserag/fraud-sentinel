"""Rebuild artifacts with the full metrics schema (charts data) - same pipeline as the Colab notebook."""
import json, os, numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

OUT = "artifacts"; os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("creditcard.csv")
n, nfraud = len(df), int(df["Class"].sum())
df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)
FEATS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
X, y = df[FEATS].copy(), df["Class"].astype(int).values
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=.25, stratify=y_tmp, random_state=42)
SCALED = ["Time", "Amount"]
scaler = RobustScaler().fit(X_train[SCALED])
def prep(d):
    d = d.copy(); d[SCALED] = scaler.transform(d[SCALED]); return d.values.astype(np.float32)
Xtr, Xva, Xte = prep(X_train), prep(X_val), prep(X_test)

corr_target = df[FEATS].corrwith(df["Class"]).sort_values(key=abs, ascending=False)

# resampling experiment
rows = []
def cnt(yy): return int((yy == 0).sum()), int((yy == 1).sum())
strat = {"No resampling (raw)": (Xtr, y_train, dict(class_weight=None)),
         "Class weights (no new rows)": (Xtr, y_train, dict(class_weight="balanced"))}
Xu, yu = RandomUnderSampler(sampling_strategy=0.1, random_state=42).fit_resample(Xtr, y_train)
strat["Random undersampling 10:1"] = (Xu, yu, dict(class_weight=None))
Xs, ys = SMOTE(sampling_strategy=0.1, random_state=42, k_neighbors=5).fit_resample(Xtr, y_train)
strat["SMOTE 10:1 (synthetic)"] = (Xs, ys, dict(class_weight=None))
for name, (A, b, kw) in strat.items():
    l0, l1 = cnt(b)
    m = LogisticRegression(max_iter=1000, **kw).fit(A, b)
    ap = average_precision_score(y_val, m.predict_proba(Xva)[:, 1])
    rows.append({"strategy": name, "train_legit": l0, "train_fraud": l1, "val_pr_auc": round(float(ap), 4)})
    print(name, l0, l1, round(ap, 4))

scores, fitted = {}, {}
for name, m in {"logreg": LogisticRegression(class_weight="balanced", max_iter=2000),
                "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                                      early_stopping=True, validation_fraction=0.15,
                                                      class_weight="balanced", random_state=42)}.items():
    m.fit(Xtr, y_train); p = m.predict_proba(Xva)[:, 1]
    scores[name] = {"val_pr_auc": float(average_precision_score(y_val, p)), "val_roc_auc": float(roc_auc_score(y_val, p))}
    fitted[name] = m
best = max(scores, key=lambda k: scores[k]["val_pr_auc"]); model = fitted[best]
print("best", best, scores)

FN_COST = float(df.loc[df.Class == 1, "Amount"].mean()); FP_COST = 2.0
p_val, p_test = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
def econ(yt, pr, amt, thr):
    pred = (pr >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    missed = float(amt[(yt == 1) & (pred == 0)].sum())
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), missed_amount=missed,
                review_cost=float(fp*FP_COST), cost=missed+fp*FP_COST,
                recall=float(tp/max(tp+fn, 1)), precision=float(tp/max(tp+fp, 1)))
grid = np.linspace(0, 1, 501)
THR = float(grid[int(np.argmin([econ(y_val, p_val, X_val["Amount"].values, t)["cost"] for t in grid]))])
amount_test = X_test["Amount"].values
res = econ(y_test, p_test, amount_test, THR)
res.update(pr_auc=float(average_precision_score(y_test, p_test)), roc_auc=float(roc_auc_score(y_test, p_test)),
           precision=float(precision_score(y_test, (p_test >= THR).astype(int))),
           recall=float(recall_score(y_test, (p_test >= THR).astype(int))),
           f1=float(f1_score(y_test, (p_test >= THR).astype(int))))
do_nothing = float(amount_test[y_test == 1].sum())
res.update(cost_do_nothing=do_nothing, savings=do_nothing-res["cost"], n_test=int(len(y_test)),
           n_fraud_test=int(y_test.sum()), fraud_caught=res["tp"],
           per_100k_cost=res["cost"]/len(y_test)*100000,
           per_100k_savings=(do_nothing-res["cost"])/len(y_test)*100000)
print("THR", THR, json.dumps(res, indent=1))

joblib.dump(model, f"{OUT}/model.joblib", compress=3)
json.dump({"model_name": best, "features": FEATS, "scaled_cols": SCALED,
           "scaler_center": scaler.center_.tolist(), "scaler_scale": scaler.scale_.tolist(),
           "threshold": THR, "fn_cost": FN_COST, "fp_cost": FP_COST}, open(f"{OUT}/model_meta.json", "w"), indent=2)

def hist(v, bins=40, clip=None):
    v = np.asarray(v, dtype=float)
    if clip is not None: v = np.clip(v, None, clip)
    c, e = np.histogram(v, bins=bins)
    return {"centers": ((e[:-1]+e[1:])/2).round(4).tolist(), "counts": c.tolist()}

hour = df.groupby("Hour")["Class"].agg(["count", "sum"]).reset_index(); hour["fraud_rate"] = hour["sum"]/hour["count"]
cf = list(corr_target.head(12).index); corr_full = df[cf+["Amount", "Class"]].corr().round(4)
metrics = {
  "dataset": {"rows": int(n), "frauds": nfraud, "legit": int(n-nfraud), "fraud_rate_pct": round(100*nfraud/n, 4),
              "train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test)),
              "train_frauds": int(y_train.sum()), "val_frauds": int(y_val.sum()), "test_frauds": int(y_test.sum())},
  "amounts": {"legit_mean": float(df.loc[df.Class==0,"Amount"].mean()), "legit_median": float(df.loc[df.Class==0,"Amount"].median()),
              "fraud_mean": float(df.loc[df.Class==1,"Amount"].mean()), "fraud_median": float(df.loc[df.Class==1,"Amount"].median()),
              "fraud_sum": float(df.loc[df.Class==1,"Amount"].sum()), "total_sum": float(df.Amount.sum()),
              "fraud_max": float(df.loc[df.Class==1,"Amount"].max())},
  "hour": hour.to_dict(orient="records"),
  "hist_amount": {"legit": hist(np.log1p(df.loc[df.Class==0,"Amount"]), 40), "fraud": hist(np.log1p(df.loc[df.Class==1,"Amount"]), 40)},
  "corr": {"features": list(corr_full.columns), "values": corr_full.values.tolist(),
           "target_corr": corr_target.head(12).round(4).to_dict()},
  "scaling": {"amount_raw": hist(X_train["Amount"], 40, clip=500), "amount_scaled": hist(Xtr[:, FEATS.index("Amount")], 40),
              "center": dict(zip(SCALED, scaler.center_.round(4).tolist())), "scale": dict(zip(SCALED, scaler.scale_.round(4).tolist()))},
  "resample": {"strategies": rows, "shipped": "class weights (no synthetic rows)"},
  "models": scores, "best_model": best, "threshold": THR, "fn_cost": FN_COST, "fp_cost": FP_COST, "test": res}
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)
np.savez_compressed(f"{OUT}/test_scores.npz", proba=p_test.astype(np.float32), y=y_test.astype(np.uint8), amount=amount_test.astype(np.float32))
rng = np.random.default_rng(7)
idx_f, idx_l = np.where(y_test == 1)[0], np.where(y_test == 0)[0]
pick = np.concatenate([rng.choice(idx_f, min(120, len(idx_f)), replace=False), rng.choice(idx_l, 900, replace=False)])
samp = X_test.iloc[pick].copy(); samp["Class"] = y_test[pick]
samp.to_csv(f"{OUT}/sample_transactions.csv", index=False)
print("artifacts written")
