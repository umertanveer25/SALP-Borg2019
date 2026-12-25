"""Generate publication-grade Figure 7 (ML Ablation & Feature Importance) and Figure 8 (k=2..6 & Policy Ablation)."""
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ML_JSON = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\local_ml\borg_2019_29d_ablation_stats.json")
V2_JSON = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\kaggle_borg_v2\borg_2019_v2_summary.json")
FIG_OUT = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\kaggle_borg_v2\figures")
ART_FIG = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\figures")

abl_data = json.load(open(ML_JSON, "r", encoding="utf-8"))
v2_data = json.load(open(V2_JSON, "r", encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#37474F",
    "axes.linewidth": 0.9,
})
NAVY = "#1B4F72"
TEAL = "#17A589"
CORAL = "#C0392B"
AMBER = "#D68910"
DARK = "#1C2833"

# =========================================================
# Figure 7: 29-Day ML Feature Ablation & Top-12 Importances
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), dpi=300)
fig.patch.set_facecolor("white")

vkeys = ["A_SubOnly", "AB_Sub+Sibling", "AC_Sub+HistPriors", "ABC_Full"]
vlbls = ["Sub-Only\n(22 feat.)", "+ Sibling\nFeedback (37)", "+ Hist.\nPriors (67)", "Full Causal\nSALP (82)"]
abl = abl_data["ablation_summary"]
acc_m = [abl[k]["acc"][0] for k in vkeys]
acc_ci = [abl[k]["acc"][1] for k in vkeys]
f1_m = [abl[k]["macro_f1"][0] for k in vkeys]
f1_ci = [abl[k]["macro_f1"][1] for k in vkeys]

x = np.arange(len(vkeys))
b1 = ax1.bar(x - 0.18, acc_m, 0.35, yerr=acc_ci, capsize=3.5, color=NAVY, label="Accuracy (%)")
b2 = ax1.bar(x + 0.18, f1_m, 0.35, yerr=f1_ci, capsize=3.5, color=TEAL, label="Macro-F1 (%)")
for b, v, c in zip(b1, acc_m, acc_ci):
    ax1.text(b.get_x() + b.get_width() / 2, v + c + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK)
for b, v, c in zip(b2, f1_m, f1_ci):
    ax1.text(b.get_x() + b.get_width() / 2, v + c + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK)

ax1.axhline(70.0, color=CORAL, linestyle="--", linewidth=1.1, alpha=0.85, label="70% Target Floor")
ax1.set_xticks(x); ax1.set_xticklabels(vlbls, fontsize=8.8)
ax1.set_ylim(66, 85); ax1.set_ylabel("Score (%)", fontsize=10.0, color=DARK)
ax1.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
ax1.set_title("(a) 29-Day XGBoost Feature Ablation (Mean ± 95% CI)", fontsize=10.5, fontweight="bold", color=DARK, pad=10)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.3)

top12 = abl_data["top_features"][:12][::-1]
fnames = [f["name"] for f in top12]
fvals = [f["importance"] * 100.0 for f in top12]
colors = [TEAL if ("_p_c" in n or "done" in n) else NAVY for n in fnames]
y_pos = np.arange(len(fnames))
bars = ax2.barh(y_pos, fvals, height=0.68, color=colors)
for b, v in zip(bars, fvals):
    ax2.text(v + 0.35, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color=DARK)
ax2.set_yticks(y_pos); ax2.set_yticklabels(fnames, fontsize=8.4)
ax2.set_xlim(0, max(fvals) + 4.5)
ax2.set_xlabel("29-Day Mean XGBoost Gain Importance (%)", fontsize=9.8, color=DARK)
ax2.xaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
ax2.set_title("(b) Top-12 Causal Features Driving Classification", fontsize=10.5, fontweight="bold", color=DARK, pad=10)

plt.tight_layout(pad=1.6)
fig.savefig(FIG_OUT / "salp_fig7_ablation_importance.png", dpi=600, bbox_inches="tight")
fig.savefig(FIG_OUT / "salp_fig7_ablation_importance.pdf", bbox_inches="tight")
plt.close(fig)
shutil.copy2(FIG_OUT / "salp_fig7_ablation_importance.png", ART_FIG / "fig7_ablation_importance.png")

# =========================================================
# Figure 8: Cluster k=2..6 Justification & Scheduler Ablation
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), dpi=300)
fig.patch.set_facecolor("white")

ks = [d["k"] for d in abl_data["k_selection"]]
sils = [d["silhouette"] for d in abl_data["k_selection"]]
dbs = [d["davies_bouldin"] for d in abl_data["k_selection"]]

l1 = ax1.plot(ks, sils, marker="o", lw=2.2, ms=7, color=NAVY, label="Silhouette Score (higher better)")
ax1.scatter([4], [sils[2]], s=130, color=TEAL, zorder=6, edgecolor="white", linewidth=1.5)
ax1.annotate(f"Optimal k=4\n(Sil={sils[2]:.4f})", xy=(4, sils[2]), xytext=(3.15, 0.3495),
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=8.4, fontweight="bold", color=TEAL, ha="center")
ax1.set_xticks(ks); ax1.set_xlabel("Number of Workload Clusters (k)", fontsize=10.0, color=DARK)
ax1.set_ylabel("Silhouette Score", fontsize=10.0, color=NAVY)
ax1.set_ylim(0.312, 0.355)
ax1.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)

ax1_r = ax1.twinx()
l2 = ax1_r.plot(ks, dbs, marker="s", lw=1.8, ls="--", ms=6, color=AMBER, label="Davies-Bouldin (lower better)")
ax1_r.set_ylabel("Davies-Bouldin Index", fontsize=10.0, color=AMBER)
ax1_r.set_ylim(1.00, 1.25)
ax1_r.spines["top"].set_visible(False)
lines = l1 + l2
ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.2)
ax1.set_title("(a) Cluster Count Selection on [req_cpu, req_mem, dur]", fontsize=10.5, fontweight="bold", color=DARK, pad=10)

# Panel (b): Scheduler Component Ablation at 75% load (N=29)
pol_order = ["FF", "SALP-Q", "SALP-P", "SALP-A", "SALP-QA", "SALP-PA", "SALP-PA-Q", "SALP-A-Tuned"]
p75 = v2_data["sim"]["0.75"]["pol"]
de_m = [p75[p]["dE_vs_FF_pct"][0] for p in pol_order]
de_ci = [p75[p]["dE_vs_FF_pct"][1] for p in pol_order]
epc_m = [p75[p]["EPC"][0] for p in pol_order]

xp = np.arange(len(pol_order))
bar_cols = ["#95A5A6" if v >= 0 else TEAL for v in de_m]
bars = ax2.bar(xp, de_m, 0.56, yerr=de_ci, capsize=3.0, color=bar_cols, edgecolor="#37474F", linewidth=0.6)
ax2.axhline(0.0, color=DARK, linewidth=0.9)
for b, v, c, ep in zip(bars, de_m, de_ci, epc_m):
    yy = v + c + 0.35 if v >= 0 else v - c - 0.55
    va = "bottom" if v >= 0 else "top"
    ax2.text(b.get_x() + b.get_width() / 2, yy, f"{v:+.2f}%\n(EPC {ep:.2f})", ha="center", va=va, fontsize=7.0, fontweight="bold", color=DARK)

ax2.set_xticks(xp); ax2.set_xticklabels(pol_order, fontsize=8.2, rotation=20)
ax2.set_ylim(-11.8, 4.2)
ax2.set_ylabel("Energy Change vs FF (%)", fontsize=10.0, color=DARK)
ax2.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
ax2.set_title("(b) Scheduler Component Ablation (75% Load, N=29)", fontsize=10.5, fontweight="bold", color=DARK, pad=10)

plt.tight_layout(pad=1.6)
fig.savefig(FIG_OUT / "salp_fig8_k_policy_ablation.png", dpi=600, bbox_inches="tight")
fig.savefig(FIG_OUT / "salp_fig8_k_policy_ablation.pdf", bbox_inches="tight")
plt.close(fig)
shutil.copy2(FIG_OUT / "salp_fig8_k_policy_ablation.png", ART_FIG / "fig8_k_policy_ablation.png")
print("SAVED Fig 7 & Fig 8 PNG/PDF and copied to artifacts/figures.")
