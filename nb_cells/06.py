# ---- 4. ANALYSIS: correlation heatmap ----------------------------------------
FEATS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
corr_target = df[FEATS].corrwith(df["Class"]).sort_values(key=abs, ascending=False)
top = list(corr_target.head(12).index)
cm = df[top + ["Amount", "Class"]].corr()
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.columns, fontsize=8)
for i in range(len(cm)):
    for j in range(len(cm)):
        v = cm.values[i, j]
        if abs(v) >= .25:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > .55 else "#0b1020")
ax.set_title("Correlation heatmap — the 12 features most correlated with fraud, plus Amount and the target")
plt.colorbar(im, fraction=.046, label="Pearson correlation")
plt.tight_layout(); plt.savefig("/content/fig3_correlation.png", dpi=115, facecolor="#0b1020"); plt.show()
print("strongest features vs fraud:\n", corr_target.head(6).round(3).to_string())
