# ---- 11. COPY ARTEFACTS TO DRIVE ---------------------------------------------
from google.colab import drive
drive.mount("/content/drive")
import shutil
DEST = "/content/drive/MyDrive/Fraud_Sentinel_artifacts"
os.makedirs(DEST, exist_ok=True)
for f in os.listdir(OUT):
    shutil.copy(os.path.join(OUT, f), DEST)
for png in ["fig1_class_imbalance", "fig2_amounts", "fig3_correlation", "fig4_scaling",
            "fig5_resampling", "fig6_cost_curve", "fig7_pr_and_confusion"]:
    shutil.copy(f"/content/{png}.png", DEST)
open(os.path.join(DEST, "DONE.txt"), "w").write(json.dumps(
    {"threshold": THR, "pr_auc": res["pr_auc"], "recall": res["recall"], "precision": res["precision"],
     "savings": res["savings"], "per_100k_savings": res["per_100k_savings"],
     "files": sorted(os.listdir(DEST))}, indent=2))
print("copied to", DEST)
print(sorted(os.listdir(DEST)))
print("PIPELINE FINISHED")
