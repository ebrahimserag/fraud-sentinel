# ---- 8. THRESHOLD CHOSEN ON MONEY --------------------------------------------
FN_COST = float(df.loc[df.Class == 1, "Amount"].mean())   # a missed fraud costs its amount
FP_COST = 2.0                                             # a false alarm costs one review
print(f"cost of a missed fraud ${FN_COST:,.2f} | cost of one review ${FP_COST:,.2f}")
p_val, p_test = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]

def econ(y_true, proba, amount, thr, fn_cost=FN_COST, fp_cost=FP_COST):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    missed = float(amount[(y_true == 1) & (pred == 0)].sum())
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), missed_amount=missed,
                review_cost=float(fp*fp_cost), cost=missed+fp*fp_cost,
                recall=float(tp/max(tp+fn, 1)), precision=float(tp/max(tp+fp, 1)))

grid = np.linspace(0, 1, 501)
val_cost = [econ(y_val, p_val, X_val["Amount"].values, t)["cost"] for t in grid]
THR = float(grid[int(np.argmin(val_cost))])
print(f"threshold that minimises expected cost on validation: {THR:.3f}")

plt.figure(figsize=(9, 4))
plt.plot(grid, val_cost, color="#a78bfa", lw=2)
plt.axvline(THR, color="#34d399", ls="--", label=f"chosen threshold {THR:.3f}")
plt.xlabel("decision threshold"); plt.ylabel("expected cost on validation (USD)")
plt.title("Expected cost vs threshold — the threshold is where money is minimised")
plt.legend()
plt.tight_layout(); plt.savefig("/content/fig6_cost_curve.png", dpi=115, facecolor="#0b1020"); plt.show()
