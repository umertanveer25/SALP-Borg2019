"""Build all 8 publication-grade figures (600 DPI PNG + Vector PDF) for SALP-Borg2019."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
RES_DIR = REPO / "results"
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Nature / Okabe-Ito colorblind-safe palette
NAVY = "#154360"
TEAL = "#0E8A78"
BLUE = "#2E86C1"
CORAL = "#C0392B"
AMBER = "#D68910"
PURPLE = "#7D3C98"
SLATE = "#7F8C8D"
DARK = "#17202A"
MUTED = "#4A5568"
GRID = "#CFD8DC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#37474F",
    "axes.linewidth": 0.9,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------
# FIGURE 1: 4-Stage SALP Architecture & Workflow
# ---------------------------------------------------------
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(16, 9.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 92)
    ax.axis("off")

    def card(x, y, w, h, badge=None, fc="#F4F8FB", ec="#7D95AB", lw=1.25):
        shadow = FancyBboxPatch((x + 0.45, y - 0.45), w, h, boxstyle="round,pad=0.0,rounding_size=1.3",
                                facecolor="#E6EEF5", edgecolor="none", zorder=1)
        ax.add_patch(shadow)
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.3",
                             facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(box)
        if badge:
            c = Circle((x + 0.4, y + h - 0.4), 1.95, facecolor=TEAL, edgecolor="white", linewidth=1.3, zorder=5)
            ax.add_patch(c)
            ax.text(x + 0.4, y + h - 0.45, badge, color="white", fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=6)

    def pill(x, y, w, h, label, fs=7.7, bold=False, fc="#E4EFF7", ec="#A3B9CC", tc=DARK):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.75",
                           facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, label, color=tc, fontsize=fs, fontweight="bold" if bold else "normal",
                ha="center", va="center", zorder=4)

    def arrow(p1, p2, ls="-", lw=1.4, col="#374C5E"):
        a = FancyArrowPatch(p1, p2, arrowstyle="-|>,head_length=4.6,head_width=2.8",
                            linestyle=ls, linewidth=lw, color=col, zorder=4)
        ax.add_patch(a)

    stages = [
        (20.0, "1", "Stage 1: Trace Ingestion &\nCausal Feature Extraction", 4, 36),
        (61.0, "2", "Stage 2: Size-Class &\nWorkload Modeling", 44, 78),
        (105.0, "3", "Stage 3: Size- & Lifetime-Aware\nPlacement Engine", 88, 122),
        (143.0, "4", "Stage 4: Evaluation &\nStatistical Validation", 130, 156),
    ]
    for cx, num, title, x0, x1 in stages:
        ax.add_patch(Circle((cx, 87.2), 2.15, facecolor=NAVY, edgecolor="none", zorder=5))
        ax.text(cx, 87.15, num, color="white", fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=6)
        ax.text(cx, 81.2, title, color=DARK, fontsize=10.0, fontweight="bold", ha="center", va="center", linespacing=1.25)
        ax.plot([x0 + 1, x1 - 1], [76.2, 76.2], color="#CBD8E3", linewidth=1.1)

    # Stage 1
    card(4, 51, 32, 21, badge="1a")
    ax.text(20.5, 68.2, "Google Borg 2019 Trace", color=DARK, fontsize=10.0, fontweight="bold", ha="center", va="center")
    ax.text(20.5, 64.3, "(clusterdata_2019_a,\n31 Days / 29 Day-Pairs)", color=MUTED, fontsize=8.1, ha="center", va="center", linespacing=1.25)
    pill(6.2, 57.2, 13.0, 3.6, "collection_events", fs=7.5)
    pill(20.8, 57.2, 13.0, 3.6, "instance_events", fs=7.5)
    pill(6.2, 52.6, 13.0, 3.6, "instance_usage", fs=7.5)
    pill(20.8, 52.6, 13.0, 3.6, "machine_events", fs=7.5)

    arrow((20, 51), (20, 44.2))
    ax.text(21.0, 47.6, "Raw Traces", color=DARK, fontsize=8.2, ha="left", va="center")

    card(4, 6, 32, 38, badge="1b")
    ax.text(20.0, 40.8, "Causal Feature Builder (82-D)", color=DARK, fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(20.0, 37.8, "(Days 0..d \u2192 Day d+1)", color=MUTED, fontsize=8.4, ha="center", va="center")
    for yy, txt in [
        (33.5, "\u2022 CPU & Memory requests (req_cpu, req_mem)"),
        (29.7, "\u2022 Cyclical arrival time & inter-arrival gaps"),
        (25.9, "\u2022 Scheduling, scaling & priority flags"),
        (21.4, "\u2022 Multi-day hierarchical target encoding\n  (user, logic, req_tier, collection_id)"),
        (13.8, "\u2022 Same-day completed-sibling feedback\n  (end_time < arrival)"),
    ]:
        ax.text(5.8, yy, txt, color=DARK, fontsize=7.8, ha="left", va="top", linespacing=1.3)

    # Stage 2
    card(44, 46, 34, 22.5, badge="2a")
    ax.text(61.0, 65.2, "Size-Class & Lifetime Prediction", color=DARK, fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(61.0, 61.9, "Rolling 6-Day Causal Window \u2192 Day d+1", color=MUTED, fontsize=7.9, ha="center", va="center")
    for i, m in enumerate(["LR", "RF", "HGB", "MLP"]):
        pill(46.2 + i * 7.6, 54.6, 6.8, 4.3, m, fs=7.8, bold=True)
    for i, m in enumerate(["LGBM", "XGB", "CatBoost", "Ens4"]):
        is_best = m == "XGB"
        pill(46.2 + i * 7.6, 48.6, 6.8, 4.3, m, fs=7.5, bold=True,
             fc="#D1F2EB" if is_best else "#E4EFF7", ec=TEAL if is_best else "#A3B9CC", tc=NAVY if is_best else DARK)
    ax.text(61.0, 43.2, "Predicted Size Classes (XGB: 79.72%)", color=TEAL, fontsize=8.1, fontweight="bold", ha="center", va="center")

    card(44, 14, 34, 20, badge="2b")
    ax.text(61.0, 30.3, "Size & Demand Clustering", color=DARK, fontsize=10.0, fontweight="bold", ha="center", va="center")
    ax.text(61.0, 26.6, "Optimal k = 4 (Peak Silhouette = 0.3464)", color=MUTED, fontsize=8.0, ha="center", va="center")
    pill(46.5, 18.0, 29.0, 5.2, "K-Means (k=4) [req_cpu, req_mem, dur]", fs=7.8, bold=True)
    ax.text(61.0, 11.4, "Demand & Size Tiers (C1\u2013C4)", color=MUTED, fontsize=8.1, ha="center", va="center")

    ax.plot([36, 40], [25, 25], color="#374C5E", linewidth=1.4, zorder=4)
    ax.plot([40, 40], [25, 58], color="#374C5E", linewidth=1.4, zorder=4)
    arrow((40, 58), (43.8, 58))
    arrow((40, 25), (43.8, 25))
    ax.text(40.0, 41.5, "Extracted\nFeatures", color=DARK, fontsize=8.0, ha="center", va="center", linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"), zorder=5)

    ax.plot([78, 82], [58, 58], color="#374C5E", linewidth=1.4, zorder=4)
    ax.plot([78, 82], [25, 25], color="#374C5E", linewidth=1.4, zorder=4)
    ax.plot([82, 82], [25, 58], color="#374C5E", linewidth=1.4, zorder=4)
    arrow((82, 56), (87.8, 56))
    ax.text(82.0, 40.5, "Predicted\nClasses &\nSize Tiers", color=DARK, fontsize=7.9, ha="center", va="center", linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"), zorder=5)

    # Stage 3
    for xx, lbl in [(94.5, "Predicted\nClass"), (105.0, "Resource\nDemand"), (115.5, "Cluster\nState")]:
        ax.text(xx, 71.2, lbl, color=DARK, fontsize=7.8, ha="center", va="center", linespacing=1.15)
        arrow((xx, 68.3), (xx, 65.2))

    card(88, 47, 34, 18, badge="3a", fc="#EDF6F5", ec=TEAL)
    ax.text(105.0, 61.5, "SALP Scheduler", color=NAVY, fontsize=10.2, fontweight="bold", ha="center", va="center")
    pill(90.5, 54.3, 13.8, 4.3, "SALP-A-Tuned", fs=8.0, bold=True, fc="#D1F2EB", ec=TEAL)
    pill(105.7, 54.3, 13.8, 4.3, "SALP++", fs=8.0, bold=True, fc="#D1F2EB", ec=TEAL)
    pill(98.1, 48.8, 13.8, 4.3, "SALP-PA-Q", fs=8.0, bold=True, fc="#D1F2EB", ec=TEAL)

    arrow((100.5, 47.0), (100.5, 38.2))
    arrow((104.5, 38.2), (104.5, 47.0))
    ax.text(106.0, 42.6, "Real-time utilization &\nremaining-lifetime state", color=DARK, fontsize=7.7, ha="left", va="center", linespacing=1.18)

    card(88, 21, 34, 17, badge="3b")
    ax.text(105.5, 34.3, "Heterogeneous Server Pool", color=DARK, fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(105.0, 29.8, "CPU & Memory capacity", color=MUTED, fontsize=8.1, ha="center", va="center")
    ax.text(105.0, 26.6, "Active task remaining lifetimes", color=MUTED, fontsize=8.1, ha="center", va="center")
    ax.text(105.0, 23.4, "Nonlinear server power model", color=MUTED, fontsize=8.1, ha="center", va="center")

    card(88, 4, 34, 13.5, badge="3c")
    ax.text(105.0, 14.8, "Baselines & SOTA Comparison", color=DARK, fontsize=9.3, fontweight="bold", ha="center", va="center")
    for i, b in enumerate(["FF", "BF", "WF", "PA", "OC"]):
        pill(90.5 + i * 5.9, 9.6, 5.2, 3.4, b, fs=7.7, bold=True)
    pill(89.6, 5.2, 10.6, 3.4, "BackFillMe'25", fs=7.2, bold=True)
    pill(100.8, 5.2, 10.2, 3.4, "LAVA'24/25", fs=7.2, bold=True)
    pill(111.6, 5.2, 8.8, 3.4, "Oracle", fs=7.3, bold=True)
    arrow((94.0, 17.5), (94.0, 20.8), ls="--", lw=1.2)

    # Stage 4
    arrow((122, 56), (129.8, 56))
    ax.text(125.9, 58.6, "Execution\nTraces", color=DARK, fontsize=8.0, ha="center", va="center", linespacing=1.15)
    card(130, 39, 26, 27, badge="4a")
    ax.text(143.0, 62.0, "Performance & Energy\nMetrics", color=DARK, fontsize=9.6, fontweight="bold", ha="center", va="center", linespacing=1.2)
    for i, m in enumerate(["Energy Consumption (kWh)", "Mean Slowdown", "SLAV (SLA Violation Rate)", "EPC Index (Energy\u2013Perf.\u2013Cost)"]):
        pill(131.6, 53.5 - i * 4.5, 22.8, 3.6, m, fs=7.4, fc="#FFFFFF", ec="#B8CAD8")

    arrow((143.0, 39), (143.0, 32.2))
    card(130, 7, 26, 25, badge="4b")
    ax.text(143.0, 28.5, "Statistical Verification", color=DARK, fontsize=9.6, fontweight="bold", ha="center", va="center")
    for yy, txt in [
        (23.8, "\u2022 29 Day-Pairs Evaluation"),
        (19.6, "\u2022 95% Student-t CI (df=28)"),
        (15.4, "\u2022 Paired Wilcoxon\n  Signed-Rank Test"),
        (9.8, "\u2022 Holm-Bonferroni (p_H)"),
    ]:
        ax.text(131.8, yy, txt, color=DARK, fontsize=8.0, ha="left", va="center", linespacing=1.25)

    plt.tight_layout(pad=0.3)
    save_both(fig, "fig1_workflow")


# ---------------------------------------------------------
# FIGURE 2: Workload Skew & 31-Day Trace Dynamics
# ---------------------------------------------------------
def make_fig2(summary: dict, pairs: list) -> None:
    N = len(pairs)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    x = np.arange(4); w = 0.36
    b1 = ax1.bar(x - w / 2, tm, w, yerr=tci, capsize=3.5, color=SLATE, error_kw=dict(ecolor=DARK, lw=1.0), label="Share of Tasks (%)")
    b2 = ax1.bar(x + w / 2, cm, w, yerr=cci, capsize=3.5, color=TEAL, error_kw=dict(ecolor=DARK, lw=1.0), label="Share of CPU-Hours (%)")
    for bar, val, ci in zip(b1, tm, tci):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + ci + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, color=DARK, fontweight="bold")
    for bar, val, ci in zip(b2, cm, cci):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + ci + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, color=DARK, fontweight="bold")
    ax1.annotate("Heavy-tail dominance:\n26.4% tasks \u2192 68.6% CPU-h", xy=(3 + w / 2, cm[3] + 6), xytext=(1.55, 86),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=8.4, fontweight="bold", color=TEAL,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F8F5", edgecolor=TEAL, lw=0.8))
    ax1.set_xticks(x); ax1.set_xticklabels([f"C{c+1}\n(med {durs[c]:.0f}m)" for c in range(4)], fontsize=9.0, color=DARK)
    ax1.set_xlabel("K-Means Workload Size Class (k = 4)", fontsize=10.0, color=DARK, labelpad=6)
    ax1.set_ylabel("Percentage Share (%)", fontsize=10.0, color=DARK)
    ax1.set_ylim(0, 108)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.set_title(f"(a) Task vs. CPU-Hour Skew (Borg 2019, N={N} Pairs)", loc="left", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.6)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
    l1 = ax2.plot(DAYS, DAILY_TASKS / 1e3, color=TEAL, marker="o", markersize=4.2, lw=1.9, label="Daily Tasks (Left Axis)", zorder=4)
    ax2.fill_between(DAYS, 0, DAILY_TASKS / 1e3, color=TEAL, alpha=0.09, zorder=2)
    l2 = ax2_r.plot(DAYS, DAILY_JOBS / 1e3, color=NAVY, ls="--", marker="s", markersize=3.3, lw=1.35, label="Active Jobs (Right Axis)", zorder=3)
    mean_k = DAILY_TASKS.mean() / 1e3
    ax2.axhline(mean_k, color="#607D8B", ls=":", lw=1.2, zorder=2)
    ax2.text(16.0, mean_k + 1.5, f"Mean: {mean_k:.1f}k tasks/day", fontsize=8.2, color=DARK, ha="center",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9), zorder=5)
    ax2.annotate("40k sampling cap\n(Days 0, 3, 24, 26)", xy=(24, 40.0), xytext=(19.2, 44.2),
                 arrowprops=dict(arrowstyle="->", color="#546E7A", lw=0.9), fontsize=8.0, color=DARK, ha="center")
    ax2.annotate("Min: 8.7k (Day 30)", xy=(30, 8.714), xytext=(24.2, 3.6),
                 arrowprops=dict(arrowstyle="->", color="#546E7A", lw=0.9), fontsize=8.0, color=DARK, ha="center")
    ax2.set_xlim(-0.6, 30.6); ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax2.set_ylim(0, 50); ax2_r.set_ylim(0, 3.0)
    ax2.set_xlabel("Day of Trace (Days 0\u201330)", fontsize=10.0, color=DARK, labelpad=6)
    ax2.set_ylabel("Daily Tasks (\u00d7 10\u00b3)", fontsize=10.0, color=DARK)
    ax2_r.set_ylabel("Active Jobs (\u00d7 10\u00b3)", fontsize=10.0, color=NAVY)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax2.set_axisbelow(True)
    ax2.set_title("(b) Daily Trace Dynamics (Days 0\u201330, clusterdata_2019_a)", loc="left", fontsize=10.8, fontweight="bold", color=DARK, pad=10)
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.4)
    plt.tight_layout(pad=1.6)
    save_both(fig, "fig2_workload_29d")


# ---------------------------------------------------------
# FIGURE 3: Confusion Matrix (with colorbar) & 8-Model ML
# ---------------------------------------------------------
def make_fig3(ml_data: dict) -> None:
    results, summary = ml_data["results"], ml_data["summary"]
    cms_norm = []
    for r in results:
        cm = np.array(r["XGB"]["cm"], float)
        rs = cm.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        cms_norm.append(cm / rs)
    cm_mean = np.mean(cms_norm, axis=0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.32]})
    fig.patch.set_facecolor("white")

    im = ax1.imshow(cm_mean, cmap="Blues", vmin=0, vmax=95)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=9.0, color=DARK)
    for i in range(4):
        for j in range(4):
            val = cm_mean[i, j]
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center",
                     color="white" if val > 48 else DARK, fontsize=9.2, fontweight="bold")
    ax1.set_xticks(range(4)); ax1.set_yticks(range(4))
    ax1.set_xticklabels(["C1", "C2", "C3", "C4"]); ax1.set_yticklabels(["C1", "C2", "C3", "C4"])
    ax1.set_xlabel("Predicted Class", fontsize=10.0, color=DARK)
    ax1.set_ylabel("True Class (Day d+1)", fontsize=10.0, color=DARK)
    ax1.set_title("(a) XGBoost Mean Confusion Matrix (N=29)", loc="left", fontsize=10.6, fontweight="bold", color=DARK, pad=10)

    models = ["LR", "RF", "HGB", "LGBM", "XGB", "CatBoost", "MLP", "Ensemble4"]
    short = ["LR", "RF", "HGB", "LGBM", "XGB", "CatBoost", "MLP", "Ens4"]
    acc_m = [summary[m]["acc"][0] for m in models]
    acc_ci = [summary[m]["acc"][1] for m in models]
    f1_m = [summary[m]["macro_f1"][0] for m in models]
    f1_ci = [summary[m]["macro_f1"][1] for m in models]

    xm = np.arange(len(models))
    b1 = ax2.bar(xm - 0.19, acc_m, 0.36, yerr=acc_ci, capsize=3.0, color=NAVY, error_kw=dict(ecolor=DARK, lw=0.9), label="Accuracy (%)")
    b2 = ax2.bar(xm + 0.19, f1_m, 0.36, yerr=f1_ci, capsize=3.0, color=TEAL, error_kw=dict(ecolor=DARK, lw=0.9), label="Macro-F1 (%)")
    for idx, (b, v, c) in enumerate(zip(b1, acc_m, acc_ci)):
        ax2.text(b.get_x() + b.get_width() / 2, v + c + 1.0, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color=NAVY if idx == 4 else DARK)
    for b, v, c in zip(b2, f1_m, f1_ci):
        ax2.text(b.get_x() + b.get_width() / 2, v + c + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DARK)
    ax2.axhline(70.0, color=CORAL, ls="--", lw=1.2, label="70% Target Floor")
    ax2.annotate("Best: XGB 79.72% \u00b1 1.38%\n(29/29 pairs \u2265 70.2%)", xy=(4 - 0.19, acc_m[4] + acc_ci[4] + 3.5),
                 xytext=(2.1, 90.0), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1),
                 fontsize=8.1, fontweight="bold", color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor=NAVY, lw=0.8))
    ax2.set_xticks(xm); ax2.set_xticklabels(short, fontsize=9.0, rotation=12)
    ax2.set_ylim(0, 99); ax2.set_ylabel("Score (%)", fontsize=10.0, color=DARK)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Submission-Time ML Performance (N=29, Mean \u00b1 95% CI)", loc="left", fontsize=10.6, fontweight="bold", color=DARK, pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.4)
    plt.tight_layout(pad=1.6)
    save_both(fig, "fig3_confusion")


# ---------------------------------------------------------
# FIGURE 4: Policy Comparison Across 55%, 75%, 90% Load
# ---------------------------------------------------------
def make_fig4(summary: dict) -> None:
    loads = ["0.55", "0.75", "0.9"]
    load_lbls = ["55%", "75%", "90%"]
    pols = ["FF", "BF", "PA", "OC", "SALP-PA-Q", "SALP-A-Tuned"]
    cols = [SLATE, BLUE, AMBER, CORAL, TEAL, NAVY]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=300)
    fig.patch.set_facecolor("white")
    panels = [
        (axes[0, 0], "dE_vs_FF_pct", 1.0, "\u0394Energy vs. FF (%)", "(a) Energy Change vs. First Fit (Lower = Better)"),
        (axes[0, 1], "mean_slowdown", 1.0, "Mean Slowdown", "(b) Mean Task Slowdown (Lower = Better)"),
        (axes[1, 0], "slav", 100.0, "SLA Violation Rate (%)", "(c) SLA Violation Rate (Lower = Better)"),
        (axes[1, 1], "EPC", 1.0, "EPC Index", "(d) Energy\u2013Performance\u2013Cost Index (Lower = Better)"),
    ]
    xl = np.arange(len(loads)); bw = 0.13
    for ax, key, scale, ylabel, title in panels:
        for j, (p, col) in enumerate(zip(pols, cols)):
            vals = [summary["sim"][L]["pol"][p][key][0] * scale for L in loads]
            errs = [summary["sim"][L]["pol"][p][key][1] * scale for L in loads]
            offset = (j - (len(pols) - 1) / 2.0) * bw
            bars = ax.bar(xl + offset, vals, bw, yerr=errs, capsize=2.0, color=col, error_kw=dict(ecolor=DARK, lw=0.8))
            if ax is axes[0, 0]:
                bars[0].set_label(p)
        if key == "dE_vs_FF_pct":
            ax.axhline(0, color=DARK, lw=0.9)
        ax.set_xticks(xl); ax.set_xticklabels(load_lbls, fontsize=9.5)
        ax.set_xlabel("Cluster Allocation Level", fontsize=9.5, color=DARK)
        ax.set_ylabel(ylabel, fontsize=9.5, color=DARK)
        ax.set_title(title, loc="left", fontsize=10.4, fontweight="bold", color=DARK, pad=8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, facecolor="white", edgecolor="#D0D8E0",
               fontsize=8.8, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.96], pad=1.6)
    save_both(fig, "fig4_policies_load")


# ---------------------------------------------------------
# FIGURE 5: Per-Day Energy Stability Across 29 Pairs
# ---------------------------------------------------------
def make_fig5(pairs: list) -> None:
    fig, ax = plt.subplots(figsize=(13.4, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    pids = [r["pair_id"] for r in pairs]
    ff75 = np.array([r["sim"]["0.75"]["res"]["FF"]["energy_kwh"] for r in pairs])
    ax.axhspan(-15, 0, color="#E8F8F5", alpha=0.45, zorder=0)
    for p, col, ls, mk in [
        ("OC", CORAL, "--", "s"),
        ("PA", AMBER, ":", "^"),
        ("SALP-PA-Q", TEAL, "-", "o"),
        ("SALP-A-Tuned", NAVY, "-", "D"),
    ]:
        pe = np.array([r["sim"]["0.75"]["res"][p]["energy_kwh"] for r in pairs])
        de = 100.0 * (pe - ff75) / ff75
        ax.plot(pids, de, color=col, linestyle=ls, marker=mk, markersize=4.5, lw=1.75, label=f"{p} (mean {de.mean():+.2f}%)")
    ax.axhline(0, color=DARK, lw=1.0)
    ax.text(21.5, -14.3, "Energy Savings Region (\u0394E < 0% vs. FF)", fontsize=8.3, fontweight="bold", color=TEAL,
            ha="center", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=TEAL, lw=0.7, alpha=0.9))
    ax.set_xticks(pids)
    ax.set_xlabel("Borg 2019 Day-Pair (Pair 1 = Day 1\u21922 ... Pair 29 = Day 29\u219230)", fontsize=10.0, color=DARK)
    ax.set_ylabel("\u0394Energy vs. First Fit (%)", fontsize=10.0, color=DARK)
    ax.set_title("Per-Day Energy Savings Stability Across All 29 Google Borg 2019 Day-Pairs (75% Load)", loc="left", fontsize=11.0, fontweight="bold", color=DARK, pad=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.6)
    plt.tight_layout(pad=1.2)
    save_both(fig, "fig5_day_stability")


# ---------------------------------------------------------
# FIGURE 6: Direct 29-Day SOTA Comparison
# ---------------------------------------------------------
def make_fig6(sota: dict) -> None:
    loads = ["0.55", "0.75", "0.9"]
    sota_pols = ["OC", "BackFillMe", "LAVA", "SALP-PA-Q", "SALP-A-Tuned", "SALP++"]
    sota_cols = [CORAL, AMBER, PURPLE, TEAL, NAVY, "#1ABC9C"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), dpi=300)
    fig.patch.set_facecolor("white")
    xl = np.arange(3); bw = 0.13
    specs = [
        (axes[0], "dE_vs_FF_pct", 1.0, "\u0394Energy vs. FF (%)", "(a) Energy vs. First Fit (p_H = 0.0000)"),
        (axes[1], "slav", 100.0, "SLA Violation Rate (%)", "(b) SLA Violation Rate (Lower = Better)"),
        (axes[2], "EPC", 1.0, "EPC Index", "(c) EPC Index (Lower = Better)"),
    ]
    for ax, key, scale, ylab, title in specs:
        for j, (p, col) in enumerate(zip(sota_pols, sota_cols)):
            vals = [sota["sim"][L]["pol"][p][key][0] * scale for L in loads]
            errs = [sota["sim"][L]["pol"][p][key][1] * scale for L in loads]
            off = (j - (len(sota_pols) - 1) / 2.0) * bw
            bars = ax.bar(xl + off, vals, bw, yerr=errs, capsize=2.0, color=col, error_kw=dict(ecolor=DARK, lw=0.8))
            if ax is axes[0]:
                bars[0].set_label(p)
        if key == "dE_vs_FF_pct":
            ax.axhline(0, color=DARK, lw=0.9)
        ax.set_xticks(xl); ax.set_xticklabels(["55%", "75%", "90%"])
        ax.set_xlabel("Allocation Level", fontsize=9.5, color=DARK)
        ax.set_ylabel(ylab, fontsize=9.5, color=DARK)
        ax.set_title(title, loc="left", fontsize=10.3, fontweight="bold", color=DARK, pad=8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, facecolor="white", edgecolor="#D0D8E0",
               fontsize=8.6, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.94], pad=1.4)
    save_both(fig, "fig6_sota_29d")


# ---------------------------------------------------------
# FIGURE 7: 29-Day Feature Ablation & Top-12 Importances
# ---------------------------------------------------------
def make_fig7(abl_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    vkeys = ["A_SubOnly", "AB_Sub+Sibling", "AC_Sub+HistPriors", "ABC_Full"]
    vlbls = ["Sub-Only\n(22 feat.)", "+ Sibling\nFeedback (37)", "+ Hist.\nPriors (67)", "Full Causal\nSALP (82)"]
    abl = abl_data["ablation_summary"]
    acc_m = [abl[k]["acc"][0] for k in vkeys]
    acc_ci = [abl[k]["acc"][1] for k in vkeys]
    f1_m = [abl[k]["macro_f1"][0] for k in vkeys]
    f1_ci = [abl[k]["macro_f1"][1] for k in vkeys]

    x = np.arange(len(vkeys))
    b1 = ax1.bar(x - 0.18, acc_m, 0.35, yerr=acc_ci, capsize=3.5, color=NAVY, error_kw=dict(ecolor=DARK, lw=0.9), label="Accuracy (%)")
    b2 = ax1.bar(x + 0.18, f1_m, 0.35, yerr=f1_ci, capsize=3.5, color=TEAL, error_kw=dict(ecolor=DARK, lw=0.9), label="Macro-F1 (%)")
    for b, v, c in zip(b1, acc_m, acc_ci):
        ax1.text(b.get_x() + b.get_width() / 2, v + c + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK)
    for b, v, c in zip(b2, f1_m, f1_ci):
        ax1.text(b.get_x() + b.get_width() / 2, v + c + 0.35, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK)
    ax1.axhline(70.0, color=CORAL, ls="--", lw=1.2, label="70% Target Floor")
    ax1.set_xticks(x); ax1.set_xticklabels(vlbls, fontsize=8.8)
    ax1.set_ylim(66, 85); ax1.set_ylabel("Score (%)", fontsize=10.0, color=DARK)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) 29-Day XGBoost Feature Ablation (Mean \u00b1 95% CI)", loc="left", fontsize=10.5, fontweight="bold", color=DARK, pad=10)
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
    ax2.set_xlim(0, max(fvals) + 4.8)
    ax2.set_xlabel("29-Day Mean XGBoost Gain Importance (%)", fontsize=9.8, color=DARK)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Top-12 Causal Features Driving Classification", loc="left", fontsize=10.5, fontweight="bold", color=DARK, pad=10)
    plt.tight_layout(pad=1.6)
    save_both(fig, "fig7_ablation_importance")


# ---------------------------------------------------------
# FIGURE 8: Cluster k=2..6 & Scheduler Component Ablation
# ---------------------------------------------------------
def make_fig8(abl_data: dict, v2_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    ks = [d["k"] for d in abl_data["k_selection"]]
    sils = [d["silhouette"] for d in abl_data["k_selection"]]
    dbs = [d["davies_bouldin"] for d in abl_data["k_selection"]]

    l1 = ax1.plot(ks, sils, marker="o", lw=2.2, ms=7, color=NAVY, label="Silhouette Score (higher better)")
    ax1.scatter([4], [sils[2]], s=140, color=TEAL, zorder=6, edgecolor="white", linewidth=1.6)
    ax1.annotate(f"Optimal k=4\n(Sil={sils[2]:.4f})", xy=(4, sils[2]), xytext=(3.15, 0.3495),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=8.4, fontweight="bold", color=TEAL, ha="center")
    ax1.set_xticks(ks); ax1.set_xlabel("Number of Workload Clusters (k)", fontsize=10.0, color=DARK)
    ax1.set_ylabel("Silhouette Score", fontsize=10.0, color=NAVY)
    ax1.set_ylim(0.312, 0.355)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(ks, dbs, marker="s", lw=1.8, ls="--", ms=6, color=AMBER, label="Davies\u2013Bouldin (lower better)")
    ax1_r.set_ylabel("Davies\u2013Bouldin Index", fontsize=10.0, color=AMBER)
    ax1_r.set_ylim(1.00, 1.25)
    ax1_r.spines["top"].set_visible(False)
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D8E0", fontsize=8.2)
    ax1.set_title("(a) Cluster Count Selection on [req_cpu, req_mem, dur]", loc="left", fontsize=10.5, fontweight="bold", color=DARK, pad=10)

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
    ax2.yaxis.grid(True, linestyle="--", alpha=0.4, color=GRID); ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Scheduler Component Ablation (75% Load, N=29)", loc="left", fontsize=10.5, fontweight="bold", color=DARK, pad=10)
    plt.tight_layout(pad=1.6)
    save_both(fig, "fig8_k_policy_ablation")


def main() -> None:
    v2_sum = json.load(open(RES_DIR / "borg_2019_v2_summary.json", encoding="utf-8"))
    v2_uni = json.load(open(RES_DIR / "borg_2019_v2_unified_results.json", encoding="utf-8"))
    ml_data = json.load(open(RES_DIR / "borg_2019_29d_ml_reqdur.json", encoding="utf-8"))
    sota_data = json.load(open(RES_DIR / "borg_2019_sota_29d_summary.json", encoding="utf-8"))
    abl_data = json.load(open(RES_DIR / "borg_2019_29d_ablation_stats.json", encoding="utf-8"))

    make_fig1()
    make_fig2(v2_sum, v2_uni["results"])
    make_fig3(ml_data)
    make_fig4(v2_sum)
    make_fig5(v2_uni["results"])
    make_fig6(sota_data)
    make_fig7(abl_data)
    make_fig8(abl_data, v2_sum)
    print("Built all 8 figures (PNG 600 DPI + Vector PDF) in:", FIG_DIR)


if __name__ == "__main__":
    main()
