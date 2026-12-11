# ---- 3. ANALYSIS: amount distribution, fraud vs normal -----------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].hist(np.log1p(df.loc[df.Class==0, "Amount"]), bins=70, color="#22d3ee", alpha=.75, label="Legitimate")
ax[0].hist(np.log1p(df.loc[df.Class==1, "Amount"]), bins=70, color="#fb7185", alpha=.85, label="Fraud")
ax[0].set_title("Transaction amount — log(1 + amount)")
ax[0].set_xlabel("log(1 + amount in USD)"); ax[0].set_ylabel("transactions"); ax[0].legend()
bp = ax[1].boxplot([df.loc[df.Class==0, "Amount"], df.loc[df.Class==1, "Amount"]],
                   labels=["Legitimate", "Fraud"], patch_artist=True, widths=.5)
for patch, c in zip(bp["boxes"], ["#22d3ee", "#fb7185"]):
    patch.set_facecolor(c); patch.set_alpha(.6)
ax[1].set_yscale("symlog")
ax[1].set_title("Amount spread by class (symlog scale)"); ax[1].set_ylabel("amount in USD")
plt.tight_layout(); plt.savefig("/content/fig2_amounts.png", dpi=115, facecolor="#0b1020"); plt.show()
print("mean amount — legit ${:,.2f} | fraud ${:,.2f}".format(
    df.loc[df.Class==0, "Amount"].mean(), df.loc[df.Class==1, "Amount"].mean()))
