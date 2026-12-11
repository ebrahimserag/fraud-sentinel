# ---- 9. TEST-SET EVALUATION: PR curve + confusion matrix ---------------------
amount_test = X_test["Amount"].values
res = econ(y_test, p_test, amount_test, THR)
res.update(pr_auc=float(average_precision_score(y_test, p_test)),
           roc_auc=float(roc_auc_score(y_test, p_test)),
           precision=float(precision_score(y_test, (p_test >= THR).astype(int))),
           recall=float(recall_score(y_test, (p_test >= THR).astype(int))),
           f1=float(f1_score(y_test, (p_test >= THR).astype(int))))
do_nothing = float(amount_test[y_test == 1].sum())
res.update(cost_do_nothing=do_nothing, savings=do_nothing-res["cost"], n_test=int(len(y_test)),
           n_fraud_test=int(y_test.sum()), fraud_caught=res["tp"],
           per_100k_cost=res["cost"]/len(y_test)*100000,
           per_100k_savings=(do_nothing-res["cost"])/len(y_test)*100000)
for k, v in res.items():
    print(f"{k:18s} {v:,.4f}" if isinstance(v, float) else f"{k:18s} {v}")

prec, rec, _ = precision_recall_curve(y_test, p_test)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].plot(rec, prec, color="#22d3ee", lw=2.2, label=f"model (PR-AUC {res['pr_auc']:.3f})")
ax[0].axhline(y_test.mean(), color="#64748b", ls="--", label=f"random guess ({y_test.mean():.4f})")
ax[0].scatter([res["recall"]], [res["precision"]], color="#fb7185", zorder=5, s=90, label="operating point")
ax[0].set_xlabel("recall — share of frauds caught")
ax[0].set_ylabel("precision — share of flags that are fraud")
ax[0].set_title("Precision-recall curve on the held-out test split"); ax[0].legend(fontsize=8)

cmx = np.array([[res["tn"], res["fp"]], [res["fn"], res["tp"]]])
ax[1].imshow(cmx, cmap="YlGnBu")
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["predicted legit", "predicted fraud"])
ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["actually legit", "actually fraud"])
for i in range(2):
    for j in range(2):
        ax[1].text(j, i, f"{cmx[i,j]:,}", ha="center", va="center", fontsize=16,
                   color="#0b1020" if cmx[i,j] > cmx.max()/2 else "#e2e8f0")
ax[1].set_title(f"Confusion matrix at the money-chosen threshold ({THR:.3f})")
plt.tight_layout(); plt.savefig("/content/fig7_pr_and_confusion.png", dpi=115, facecolor="#0b1020"); plt.show()
