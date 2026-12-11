# ---- 2. ANALYSIS: class imbalance --------------------------------------------
df = pd.read_csv(CSV)
n, nfraud = len(df), int(df["Class"].sum())
print("shape:", df.shape, "| missing values:", int(df.isna().sum().sum()))
print(f"legit: {n-nfraud:,} | fraud: {nfraud:,} | fraud rate: {100*nfraud/n:.4f}%")
print(df.groupby("Class")["Amount"].describe()[["mean","50%","max"]].round(2))
df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
bars = ax[0].bar(["Legitimate (0)", "Fraud (1)"], [n-nfraud, nfraud], color=["#22d3ee", "#fb7185"])
ax[0].set_yscale("log")
ax[0].set_title("Class imbalance — number of transactions (log scale)")
ax[0].set_ylabel("transactions")
for b, v in zip(bars, [n-nfraud, nfraud]):
    ax[0].text(b.get_x()+b.get_width()/2, v*1.2, f"{v:,}", ha="center", color="#e2e8f0", fontsize=10)
ax[1].pie([n-nfraud, nfraud],
          labels=[f"Legitimate\n{100*(n-nfraud)/n:.3f}%", f"Fraud\n{100*nfraud/n:.3f}%"],
          colors=["#22d3ee", "#fb7185"], startangle=90, textprops={"color": "#e2e8f0"})
ax[1].set_title("Class imbalance — share of the dataset")
plt.tight_layout(); plt.savefig("/content/fig1_class_imbalance.png", dpi=115, facecolor="#0b1020"); plt.show()
