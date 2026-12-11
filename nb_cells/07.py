# ---- 5. PREPROCESSING: split + scaling, with before/after --------------------
X, y = df[FEATS].copy(), df["Class"].astype(int).values
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=.25, stratify=y_tmp, random_state=42)
print("train", X_train.shape, "| val", X_val.shape, "| test", X_test.shape)
print("frauds -> train", int(y_train.sum()), "| val", int(y_val.sum()), "| test", int(y_test.sum()))

SCALED = ["Time", "Amount"]          # V1-V28 are already PCA components from the bank
scaler = RobustScaler().fit(X_train[SCALED])
def prep(d):
    d = d.copy()
    d[SCALED] = scaler.transform(d[SCALED])
    return d.values.astype(np.float32)
Xtr, Xva, Xte = prep(X_train), prep(X_val), prep(X_test)

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].hist(X_train["Amount"].clip(upper=500), bins=60, color="#fb7185", alpha=.8)
ax[0].set_title("BEFORE scaling — amount (clipped at $500)")
ax[0].set_xlabel("amount in USD"); ax[0].set_ylabel("transactions")
ax[1].hist(Xtr[:, FEATS.index("Amount")], bins=60, color="#34d399", alpha=.85)
ax[1].set_title("AFTER robust scaling — (x - median) / IQR")
ax[1].set_xlabel("scaled amount"); ax[1].set_ylabel("transactions")
plt.tight_layout(); plt.savefig("/content/fig4_scaling.png", dpi=115, facecolor="#0b1020"); plt.show()
print("robust centre (median):", dict(zip(SCALED, np.round(scaler.center_, 3))))
print("robust scale (IQR)     :", dict(zip(SCALED, np.round(scaler.scale_, 3))))
