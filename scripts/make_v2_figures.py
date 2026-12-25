"""Generate publication-grade 600 DPI PNG + vector PDF Figures 2, 3, 4, 5 from real 29-day Borg 2019 v2 data."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V2_DIR = r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\kaggle_borg_v2"
FIG_DIR = os.path.join(V2_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

summary = json.load(open(os.path.join(V2_DIR, "borg_2019_v2_summary.json"), encoding="utf-8"))
unified = json.load(open(os.path.join(V2_DIR, "borg_2019_v2_unified_results.json"), encoding="utf-8"))
pairs = unified["results"]
N = len(pairs)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DARK = "#1A2530"
SLATE = "#6A7B91"
TEAL = "#137A76"
NAVY = "#163A5F"
AMBER = "#D97706"
CORAL = "#C0392B"


def save_both(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, stem + ".pdf"), format="pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, stem + ".png"), format="png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =========================================================
# Figure 2: Workload Skew (N=29) + 31-Day Trace Dynamics
# =========================================================
from scipy import stats
task_shares = np.array([np.array(r["class_count"], float) / sum(r["class_count"]) * 100.0 for r in pairs])
cpuh_shares = np.array([np.array(r["class_cpuh_share"], float) * 100.0 for r in pairs])
t_crit = float(stats.t.ppf(0.975, df=N - 1))
tm, tci = task_shares.mean(0), t_crit * task_shares.std(0, ddof=1) / np.sqrt(N)
cm, cci = cpuh_shares.mean(0), t_crit * cpuh_shares.std(0, ddof=1) / np.sqrt(N)
durs = [summary["class_desc"][str(c)]["dur_med_min"] for c in range(4)]

DAILY_TASKS = np.array([
    40000, 16159, 19170, 40000, 27840, 24069, 30744, 34459, 24932, 15912,
    36721, 17072, 37642, 25058, 21866, 20730, 28651, 24520, 11206, 13410,
    9346, 15476, 13622, 10258, 40000, 20187, 40000, 28020, 26945, 22036, 8714
], float)
DAILY_JOBS = np.array([
    2149, 1557, 2088, 1834, 1324, 1711, 1684, 1819, 1511, 1302,
    1179, 1311, 2010, 1343, 1282, 1391, 1445, 968, 956, 1159,
    1199, 1200, 1212, 1244, 1173, 1287, 1353, 1580, 1656, 1580, 1425
], float)
DAYS = np.arange(31)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
fig.patch.set_facecolor("white")
x = np.arange(4); w = 0.36
b1 = ax1.bar(x - w / 2, tm, w, yerr=tci, capsize=3.5, color=SLATE, error_kw=dict(ecolor=DARK, lw=1.1), label="Share of Tasks (%)")
b2 = ax1.bar(x + w / 2, cm, w, yerr=cci, capsize=3.5, color=TEAL, error_kw=dict(ecolor=DARK, lw=1.1), label="Share of CPU-Hours (%)")
for bar, val, ci in zip(b1, tm, tci):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + ci + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, color=DARK, fontweight="bold")
for bar, val, ci in zip(b2, cm, cci):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + ci + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, color=DARK, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([f"C{c+1}\n(med {durs[c]:.0f}m)" for c in range(4)], fontsize=9.0, color=DARK)
ax1.set_xlabel("K-Means Size Class (k = 4)", fontsize=10.0, color=DARK, labelpad=6)
ax1.set_ylabel("Percentage Share (%)", fontsize=10.0, color=DARK)
ax1.set_ylim(0, 108)
ax1.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax1.set_axisbelow(True)
ax1.set_title(f"(a) Task vs. CPU-Hour Skew (Borg 2019, N={N} Pairs)", fontsize=11.0, fontweight="bold", color=DARK, pad=10)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.8)

ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)
l1 = ax2.plot(DAYS, DAILY_TASKS / 1e3, color=TEAL, marker="o", markersize=4.2, lw=1.8, label="Daily Tasks (Left Axis)", zorder=4)
ax2.fill_between(DAYS, 0, DAILY_TASKS / 1e3, color=TEAL, alpha=0.09, zorder=2)
l2 = ax2_r.plot(DAYS, DAILY_JOBS / 1e3, color=DARK, ls="--", marker="o", markersize=3.5, lw=1.35, label="Active Jobs (Right Axis)", zorder=3)
mean_k = DAILY_TASKS.mean() / 1e3
ax2.axhline(mean_k, color="#78909C", ls=":", lw=1.1, zorder=2)
ax2.text(20.0, mean_k + 1.4, f"Mean: {mean_k:.1f}k tasks/day", fontsize=8.2, color="#37474F", ha="center",
         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)
ax2.annotate("40k cap\n(Days 0, 3, 24, 26)", xy=(24, 40.0), xytext=(18.5, 43.5),
             arrowprops=dict(arrowstyle="->", color="#546E7A", lw=0.9), fontsize=8.2, color=DARK, ha="center")
ax2.annotate("Min: 8.7k tasks\n(Day 30)", xy=(30, 8.714), xytext=(24.8, 3.8),
             arrowprops=dict(arrowstyle="->", color="#546E7A", lw=0.9), fontsize=8.2, color=DARK, ha="center")
ax2.set_xlim(-0.6, 30.6); ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
ax2.set_ylim(0, 50); ax2_r.set_ylim(0, 3.0)
ax2.set_xlabel("Day of Trace (Days 0\u201330)", fontsize=10.0, color=DARK, labelpad=6)
ax2.set_ylabel("Daily Tasks (\u00d7 10\u00b3)", fontsize=10.0, color=DARK)
ax2_r.set_ylabel("Active Jobs (\u00d7 10\u00b3)", fontsize=10.0, color=DARK)
ax2.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax2.set_axisbelow(True)
ax2.set_title("(b) Daily Trace Dynamics (Days 0\u201330, clusterdata_2019_a)", fontsize=11.0, fontweight="bold", color=DARK, pad=10)
lines = l1 + l2
ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.5)
plt.tight_layout(pad=1.6)
save_both(fig, "salp_fig2_workload_29d")

# =========================================================
# Figure 3: Confusion Matrix & Classifier Comparison (N=29)
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)
fig.patch.set_facecolor("white")
cm_mat = np.array(summary["cm_mean_norm"], float) * 100.0
im = ax1.imshow(cm_mat, cmap="Blues", vmin=0, vmax=80)
for i in range(4):
    for j in range(4):
        val = cm_mat[i, j]
        ax1.text(j, i, f"{val:.1f}%", ha="center", va="center",
                 color="white" if val > 42 else DARK, fontsize=9.2, fontweight="bold")
ax1.set_xticks(range(4)); ax1.set_yticks(range(4))
ax1.set_xticklabels(["C1", "C2", "C3", "C4"]); ax1.set_yticklabels(["C1", "C2", "C3", "C4"])
ax1.set_xlabel("Predicted Class", fontsize=10.0, color=DARK)
ax1.set_ylabel("True Class (Day d+1)", fontsize=10.0, color=DARK)
ax1.set_title("(a) Mean Normalized Confusion Matrix (N=29)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
ax1.spines["top"].set_visible(True); ax1.spines["right"].set_visible(True)

ml_names = ["LR", "RF", "HGB", "MLP"]
acc_m = [summary["ml"][m]["acc"][0] * 100 for m in ml_names]
acc_ci = [summary["ml"][m]["acc"][1] * 100 for m in ml_names]
f1_m = [summary["ml"][m]["macro_f1"][0] * 100 for m in ml_names]
f1_ci = [summary["ml"][m]["macro_f1"][1] * 100 for m in ml_names]
xm = np.arange(4)
b1 = ax2.bar(xm - 0.18, acc_m, 0.35, yerr=acc_ci, capsize=3.5, color=NAVY, label="Accuracy (%)")
b2 = ax2.bar(xm + 0.18, f1_m, 0.35, yerr=f1_ci, capsize=3.5, color=TEAL, label="Macro-F1 (%)")
for b, v, c in zip(b1, acc_m, acc_ci):
    ax2.text(b.get_x() + b.get_width() / 2, v + c + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=DARK)
for b, v, c in zip(b2, f1_m, f1_ci):
    ax2.text(b.get_x() + b.get_width() / 2, v + c + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=DARK)
ax2.set_xticks(xm); ax2.set_xticklabels(ml_names, fontsize=9.5)
ax2.set_ylim(0, 78); ax2.set_ylabel("Score (%)", fontsize=10.0, color=DARK)
ax2.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax2.set_axisbelow(True)
ax2.set_title("(b) Submission-Time ML Performance (Mean \u00b1 95% CI)", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.8)
plt.tight_layout(pad=1.6)
save_both(fig, "salp_fig3_confusion")

# =========================================================
# Figure 4: Policy Comparison Across 55%, 75%, 90% Load
# =========================================================
loads = ["0.55", "0.75", "0.9"]
load_lbls = ["55%", "75%", "90%"]
pols = ["FF", "BF", "PA", "OC", "SALP-PA-Q", "SALP-A-Tuned"]
cols = ["#7A8288", "#4A6FA5", AMBER, CORAL, TEAL, NAVY]

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
fig.patch.set_facecolor("white")
panels = [
    (axes[0, 0], "dE_vs_FF_pct", 1.0, "\u0394Energy vs. FF (%)", "(a) Energy Change vs. First Fit (Lower = Better)"),
    (axes[0, 1], "mean_slowdown", 1.0, "Mean Slowdown", "(b) Mean Task Slowdown (Lower = Better)"),
    (axes[1, 0], "slav", 100.0, "SLA Violation Rate (%)", "(c) SLA Violation Rate (Lower = Better)"),
    (axes[1, 1], "EPC", 1.0, "EPC Index", "(d) Energy\u2013Performance\u2013Cost Index (Lower = Better)"),
]
xl = np.arange(len(loads))
bw = 0.13
for ax, key, scale, ylabel, title in panels:
    for j, (p, col) in enumerate(zip(pols, cols)):
        vals = [summary["sim"][L]["pol"][p][key][0] * scale for L in loads]
        errs = [summary["sim"][L]["pol"][p][key][1] * scale for L in loads]
        offset = (j - (len(pols) - 1) / 2.0) * bw
        bars = ax.bar(xl + offset, vals, bw, yerr=errs, capsize=2.0, color=col,
                      error_kw=dict(ecolor=DARK, lw=0.8))
        if ax is axes[0, 0]:
            bars[0].set_label(p)
    if key == "dE_vs_FF_pct":
        ax.axhline(0, color=DARK, lw=0.9)
    ax.set_xticks(xl); ax.set_xticklabels(load_lbls, fontsize=9.5)
    ax.set_xlabel("Cluster Allocation Level", fontsize=9.5, color=DARK)
    ax.set_ylabel(ylabel, fontsize=9.5, color=DARK)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=DARK, pad=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax.set_axisbelow(True)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, facecolor="white", edgecolor="#D0D8E0",
           fontsize=8.8, bbox_to_anchor=(0.5, 1.02))
plt.tight_layout(rect=[0, 0, 1, 0.96], pad=1.6)
save_both(fig, "salp_fig4_policies_load")

# =========================================================
# Figure 5: Day-by-Day Stability Across All 29 Pairs (75% Load)
# =========================================================
fig, ax = plt.subplots(figsize=(13.0, 4.6), dpi=300)
fig.patch.set_facecolor("white")
pids = [r["pair_id"] for r in pairs]
ff75 = np.array([r["sim"]["0.75"]["res"]["FF"]["energy_kwh"] for r in pairs])
for p, col, ls, mk in [
    ("OC", CORAL, "--", "s"),
    ("PA", AMBER, ":", "^"),
    ("SALP-PA-Q", TEAL, "-", "o"),
    ("SALP-A-Tuned", NAVY, "-", "D"),
]:
    pe = np.array([r["sim"]["0.75"]["res"][p]["energy_kwh"] for r in pairs])
    de = 100.0 * (pe - ff75) / ff75
    ax.plot(pids, de, color=col, linestyle=ls, marker=mk, markersize=4.5, lw=1.6, label=f"{p} (mean {de.mean():+.2f}%)")
ax.axhline(0, color=DARK, lw=1.0)
ax.set_xticks(pids)
ax.set_xlabel("Borg 2019 Day-Pair (Pair 1 = Day 1\u21922 ... Pair 29 = Day 29\u219230)", fontsize=10.0, color=DARK)
ax.set_ylabel("\u0394Energy vs. First Fit (%)", fontsize=10.0, color=DARK)
ax.set_title("Per-Day Energy Savings Stability Across All 29 Google Borg 2019 Day-Pairs (75% Load)", fontsize=11.0, fontweight="bold", color=DARK, pad=10)
ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax.set_axisbelow(True)
ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.6)
plt.tight_layout(pad=1.2)
save_both(fig, "salp_fig5_day_stability")
print("SAVED ALL 4 FIGURES IN:", FIG_DIR)
