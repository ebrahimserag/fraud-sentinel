# ---- 10. SAVE ARTEFACTS (for GitHub + Streamlit) -----------------------------
OUT = "/content/artifacts"; os.makedirs(OUT, exist_ok=True)
joblib.dump(model, f"{OUT}/model.joblib", compress=3)
json.dump({"model_name": best, "features": FEATS, "scaled_cols": SCALED,
           "scaler_center": scaler.center_.tolist(), "scaler_scale": scaler.scale_.tolist(),
           "threshold": THR, "fn_cost": FN_COST, "fp_cost": FP_COST},
          open(f"{OUT}/model_meta.json", "w"), indent=2)

def hist(values, bins=40, clip=None):
    v = np.asarray(values, dtype=float)
    if clip is not None:
        v = np.clip(v, None, clip)
    c, e = np.histogram(v, bins=bins)
    return {"centers": ((e[:-1]+e[1:])/2).round(4).tolist(), "counts": c.tolist()}

hour = df.groupby("Hour")["Class"].agg(["count", "sum"]).reset_index()
hour["fraud_rate"] = hour["sum"]/hour["count"]
corr_feats = list(corr_target.head(12).index)
corr_full = df[corr_feats + ["Amount", "Class"]].corr().round(4)

metrics_json = {
  "dataset": {"rows": int(n), "frauds": nfraud, "legit": int(n-nfraud),
              "fraud_rate_pct": round(100*nfraud/n, 4),
              "train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test)),
              "train_frauds": int(y_train.sum()), "val_frauds": int(y_val.sum()),
              "test_frauds": int(y_test.sum())},
  "amounts": {"legit_mean": float(df.loc[df.Class==0,"Amount"].mean()),
              "legit_median": float(df.loc[df.Class==0,"Amount"].median()),
              "fraud_mean": float(df.loc[df.Class==1,"Amount"].mean()),
              "fraud_median": float(df.loc[df.Class==1,"Amount"].median()),
              "fraud_sum": float(df.loc[df.Class==1,"Amount"].sum()),
              "total_sum": float(df.Amount.sum()),
              "fraud_max": float(df.loc[df.Class==1,"Amount"].max())},
  "hour": hour.to_dict(orient="records"),
  "hist_amount": {"legit": hist(np.log1p(df.loc[df.Class==0,"Amount"]), 40),
                  "fraud": hist(np.log1p(df.loc[df.Class==1,"Amount"]), 40)},
  "corr": {"features": list(corr_full.columns), "values": corr_full.values.tolist(),
           "target_corr": corr_target.head(12).round(4).to_dict()},
  "scaling": {"amount_raw": hist(X_train["Amount"], 40, clip=500),
              "amount_scaled": hist(Xtr[:, FEATS.index("Amount")], 40),
              "center": dict(zip(SCALED, scaler.center_.round(4).tolist())),
              "scale": dict(zip(SCALED, scaler.scale_.round(4).tolist()))},
  "resample": {"strategies": rows, "shipped": "class weights (no synthetic rows)"},
  "models": scores, "best_model": best, "threshold": THR,
  "fn_cost": FN_COST, "fp_cost": FP_COST, "test": res}
json.dump(metrics_json, open(f"{OUT}/metrics.json", "w"), indent=2)

np.savez_compressed(f"{OUT}/test_scores.npz", proba=p_test.astype(np.float32),
                    y=y_test.astype(np.uint8), amount=amount_test.astype(np.float32))
rng = np.random.default_rng(7)
idx_f, idx_l = np.where(y_test == 1)[0], np.where(y_test == 0)[0]
pick = np.concatenate([rng.choice(idx_f, min(120, len(idx_f)), replace=False),
                       rng.choice(idx_l, 900, replace=False)])
samp = X_test.iloc[pick].copy(); samp["Class"] = y_test[pick]
samp.to_csv(f"{OUT}/sample_transactions.csv", index=False)
for f in sorted(os.listdir(OUT)):
    print(f"  {f:26s} {os.path.getsize(os.path.join(OUT, f)):,} bytes")
