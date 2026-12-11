# ---- 6. RESAMPLING EXPERIMENT (what it does to the training set) -------------
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

def counts(yy): return int((yy == 0).sum()), int((yy == 1).sum())

strategies = {}
strategies["No resampling (raw)"]        = (Xtr, y_train, dict(class_weight=None))
strategies["Class weights (no new rows)"] = (Xtr, y_train, dict(class_weight="balanced"))
us = RandomUnderSampler(sampling_strategy=0.1, random_state=42)
Xu, yu = us.fit_resample(Xtr, y_train)
strategies["Random undersampling 10:1"]  = (Xu, yu, dict(class_weight=None))
sm = SMOTE(sampling_strategy=0.1, random_state=42, k_neighbors=5)
Xs, ys = sm.fit_resample(Xtr, y_train)
strategies["SMOTE 10:1 (synthetic)"]     = (Xs, ys, dict(class_weight=None))

rows = []
for name, (Xs_, ys_, kw) in strategies.items():
    l0, l1 = counts(ys_)
    m = LogisticRegression(max_iter=1000, **kw).fit(Xs_, ys_)
    ap = average_precision_score(y_val, m.predict_proba(Xva)[:, 1])
    rows.append({"strategy": name, "train_legit": l0, "train_fraud": l1, "val_pr_auc": round(float(ap), 4)})
    print(f"{name:32s} legit {l0:>7,} fraud {l1:>6,}  val PR-AUC {ap:.4f}")
resample_df = pd.DataFrame(rows)

fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
xs = np.arange(len(resample_df))
ax[0].bar(xs-.2, resample_df.train_legit, width=.4, color="#22d3ee", label="legitimate")
ax[0].bar(xs+.2, resample_df.train_fraud, width=.4, color="#fb7185", label="fraud")
ax[0].set_yscale("log"); ax[0].set_xticks(xs)
ax[0].set_xticklabels(resample_df.strategy, rotation=18, ha="right", fontsize=8)
ax[0].set_title("Effect of each strategy on the TRAINING set")
ax[0].set_ylabel("rows (log scale)"); ax[0].legend()
for i, (l0, l1) in enumerate(zip(resample_df.train_legit, resample_df.train_fraud)):
    ax[0].text(i-.2, l0*1.3, f"{l0:,}", ha="center", fontsize=7, color="#94a3b8")
    ax[0].text(i+.2, l1*1.3, f"{l1:,}", ha="center", fontsize=7, color="#94a3b8")
ax[1].bar(xs, resample_df.val_pr_auc, color="#a78bfa")
ax[1].set_xticks(xs); ax[1].set_xticklabels(resample_df.strategy, rotation=18, ha="right", fontsize=8)
ax[1].set_title("Validation PR-AUC per strategy (logistic regression)")
ax[1].set_ylabel("PR-AUC")
for i, v in enumerate(resample_df.val_pr_auc):
    ax[1].text(i, v+.004, f"{v:.3f}", ha="center", fontsize=8, color="#e2e8f0")
plt.tight_layout(); plt.savefig("/content/fig5_resampling.png", dpi=115, facecolor="#0b1020"); plt.show()
resample_df
