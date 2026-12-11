# ---- 7. MODELS ---------------------------------------------------------------
scores, fitted = {}, {}
for name, m in {
    "logreg": LogisticRegression(class_weight="balanced", max_iter=2000),
    "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                          early_stopping=True, validation_fraction=0.15,
                                          class_weight="balanced", random_state=42),
}.items():
    m.fit(Xtr, y_train)
    p = m.predict_proba(Xva)[:, 1]
    scores[name] = {"val_pr_auc": float(average_precision_score(y_val, p)),
                    "val_roc_auc": float(roc_auc_score(y_val, p))}
    fitted[name] = m
    print(f"{name:8s} PR-AUC {scores[name]['val_pr_auc']:.4f}   ROC-AUC {scores[name]['val_roc_auc']:.4f}")
best = max(scores, key=lambda k: scores[k]["val_pr_auc"])
model = fitted[best]
print("shipped model:", best)
