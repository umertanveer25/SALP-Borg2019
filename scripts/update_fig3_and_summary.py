"""Generate updated Fig 3 (N=29 confusion matrix & 8-model performance) from borg_2019_29d_ml_reqdur.json."""
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\local_ml")
FIG_OUT = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\kaggle_borg_v2\figures")
ART_FIG = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\figures\fig3_confusion.png")

data = json.load(open(BASE / "borg_2019_29d_ml_reqdur.json", "r", encoding="utf-8"))
results = data["results"]
summary = data["summary"]

# Mean normalized confusion matrix for XGB (best 29-day model: 79.72% +/- 1.38%)
cms_norm = []
for r in results:
    cm = np.array(r["XGB"]["cm"], dtype=float)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    cms_norm.append(cm / row_sum)
cm_mean = np.mean(cms_norm, axis=0) * 100.0

# Per-model stats check
models = ["LR", "RF", "HGB", "LGBM", "XGB", "CatBoost", "MLP", "Ensemble4"]
print("=== VERIFIED 29-DAY TABLE ===")
for m in models:
    accs = [r[m]["acc"] * 100 for r in results]
    s = summary[m]
    print(
        f"| **{m}** | {s['acc'][0]:.2f}% ± {s['acc'][1]:.2f}% | "
        f"{s['macro_f1'][0]:.2f}% ± {s['macro_f1'][1]:.2f}% | "
        f"{s['bal_acc'][0]:.2f}% ± {s['bal_acc'][1]:.2f}% | "
        f"{s['train_s'][0]:.1f} ± {s['train_s'][1]:.1f} | "
        f"{s['infer_us'][0]:.2f} ± {s['infer_us'][1]:.2f} | "
        f"min={min(accs):.1f}%, max={max(accs):.1f}% |"
    )

print("\nXGB Mean Normalized Confusion Matrix (%):")
for row in cm_mean:
    print("  ", [round(float(x), 2) for x in row])

# Plot Fig 3 matching paper styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#37474F",
    "axes.linewidth": 0.9,
})
NAVY = "#1B4F72"
TEAL = "#17A589"
DARK = "#1C2833"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=300)
fig.patch.set_facecolor("white")

im = ax1.imshow(cm_mean, cmap="Blues", vmin=0, vmax=92)
for i in range(4):
    for j in range(4):
        val = cm_mean[i, j]
        ax1.text(j, i, f"{val:.1f}%", ha="center", va="center",
                 color="white" if val > 48 else DARK, fontsize=9.2, fontweight="bold")
ax1.set_xticks(range(4)); ax1.set_yticks(range(4))
ax1.set_xticklabels(["C1", "C2", "C3", "C4"]); ax1.set_yticklabels(["C1", "C2", "C3", "C4"])
ax1.set_xlabel("Predicted Class", fontsize=10.0, color=DARK)
ax1.set_ylabel("True Class (Day d+1)", fontsize=10.0, color=DARK)
ax1.set_title("(a) XGBoost Mean Normalized Confusion Matrix (N=29)", fontsize=10.6, fontweight="bold", color=DARK, pad=10)
ax1.spines["top"].set_visible(True); ax1.spines["right"].set_visible(True)

short_names = ["LR", "RF", "HGB", "LGBM", "XGB", "CatBoost", "MLP", "Ens4"]
acc_m = [summary[m]["acc"][0] for m in models]
acc_ci = [summary[m]["acc"][1] for m in models]
f1_m = [summary[m]["macro_f1"][0] for m in models]
f1_ci = [summary[m]["macro_f1"][1] for m in models]

xm = np.arange(len(models))
b1 = ax2.bar(xm - 0.19, acc_m, 0.36, yerr=acc_ci, capsize=3.0, color=NAVY, label="Accuracy (%)")
b2 = ax2.bar(xm + 0.19, f1_m, 0.36, yerr=f1_ci, capsize=3.0, color=TEAL, label="Macro-F1 (%)")
for b, v, c in zip(b1, acc_m, acc_ci):
    ax2.text(b.get_x() + b.get_width() / 2, v + c + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=DARK)
for b, v, c in zip(b2, f1_m, f1_ci):
    ax2.text(b.get_x() + b.get_width() / 2, v + c + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=DARK)

ax2.axhline(70.0, color="#C0392B", linestyle="--", linewidth=1.1, alpha=0.85, label="70% Target Floor")
ax2.set_xticks(xm); ax2.set_xticklabels(short_names, fontsize=9.0, rotation=12)
ax2.set_ylim(0, 96); ax2.set_ylabel("Score (%)", fontsize=10.0, color=DARK)
ax2.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
ax2.set_title("(b) Submission-Time ML Performance (N=29, Mean ± 95% CI)", fontsize=10.6, fontweight="bold", color=DARK, pad=10)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.4)

plt.tight_layout(pad=1.6)
fig.savefig(FIG_OUT / "salp_fig3_confusion.png", dpi=600, bbox_inches="tight")
fig.savefig(FIG_OUT / "salp_fig3_confusion.pdf", bbox_inches="tight")
plt.close(fig)
shutil.copy2(FIG_OUT / "salp_fig3_confusion.png", ART_FIG)
print("Saved updated Fig 3 PNG/PDF and copied to artifact figures.")
