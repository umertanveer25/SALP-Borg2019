"""Generate an ultra-sharp, publication-grade SALP workflow diagram (PNG + vector PDF)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

OUT_DIR = r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp"
OUT_PNG = os.path.join(OUT_DIR, "salp_workflow_diagram.png")
OUT_PDF = os.path.join(OUT_DIR, "salp_workflow_diagram.pdf")

# Palette (clean IEEE/ACM slate-navy + teal-blue)
NAVY = "#163A5F"
TEAL = "#1F6F8B"
BORDER = "#7D95AB"
BORDER_SUB = "#9BB0C1"
BG_CARD = "#F3F8FC"
BG_PILL = "#E3EEF7"
BG_STAGE3 = "#EEF5FA"
TEXT_DARK = "#12202E"
TEXT_MUTED = "#3E5366"
ARROW_COL = "#374C5E"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

fig, ax = plt.subplots(figsize=(16, 9.2), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_xlim(0, 160)
ax.set_ylim(0, 92)
ax.axis("off")


def card(x, y, w, h, badge=None, fc=BG_CARD, ec=BORDER, lw=1.3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=1.3",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(box)
    if badge:
        c = Circle((x + 0.3, y + h - 0.3), 1.9, facecolor=TEAL, edgecolor="white", linewidth=1.2, zorder=5)
        ax.add_patch(c)
        ax.text(x + 0.3, y + h - 0.35, badge, color="white", fontsize=8.5, fontweight="bold",
                ha="center", va="center", zorder=6)


def pill(x, y, w, h, label, fs=7.8, bold=False, fc=BG_PILL, ec="#A8BDD0"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.7",
        facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=3,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, label, color=TEXT_DARK, fontsize=fs,
            fontweight="bold" if bold else "normal", ha="center", va="center", zorder=4)


def arrow(p1, p2, rad=0.0, ls="-", lw=1.35, col=ARROW_COL, zorder=4):
    a = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        linestyle=ls, linewidth=lw, color=col, zorder=zorder,
    )
    ax.add_patch(a)


# ---------------------------------------------------------
# Stage Headers (1..4)
# ---------------------------------------------------------
stages = [
    (20.0, "1", "Stage 1: Trace Ingestion &\nCausal Feature Extraction", 4, 36),
    (61.0, "2", "Stage 2: Lifetime &\nWorkload Modeling", 44, 78),
    (105.0, "3", "Stage 3: Size- & Lifetime-Aware\nPlacement Engine", 88, 122),
    (143.0, "4", "Stage 4: Evaluation &\nStatistical Validation", 130, 156),
]
for cx, num, title, x0, x1 in stages:
    c = Circle((cx, 87.2), 2.1, facecolor=NAVY, edgecolor="none", zorder=5)
    ax.add_patch(c)
    ax.text(cx, 87.15, num, color="white", fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(cx, 81.2, title, color=TEXT_DARK, fontsize=10.0, fontweight="bold", ha="center", va="center", linespacing=1.25)
    ax.plot([x0 + 1, x1 - 1], [76.2, 76.2], color="#D2DEE8", linewidth=1.0)

# ---------------------------------------------------------
# STAGE 1: 1a & 1b
# ---------------------------------------------------------
card(4, 51, 32, 21, badge="1a")
ax.text(20.5, 68.2, "Google Borg 2019 Trace", color=TEXT_DARK, fontsize=10.0, fontweight="bold", ha="center", va="center")
ax.text(20.5, 64.3, "(clusterdata_2019_a,\n31 Days / 29 Day-Pairs)", color=TEXT_MUTED, fontsize=8.1,
        ha="center", va="center", linespacing=1.25)
pill(6.2, 57.2, 13.0, 3.6, "collection_events", fs=7.5)
pill(20.8, 57.2, 13.0, 3.6, "instance_events", fs=7.5)
pill(6.2, 52.6, 13.0, 3.6, "instance_usage", fs=7.5)
pill(20.8, 52.6, 13.0, 3.6, "machine_events", fs=7.5)

arrow((20, 51), (20, 44.2))
ax.text(21.0, 47.6, "Raw Traces", color=TEXT_DARK, fontsize=8.2, fontweight="normal", ha="left", va="center")

card(4, 6, 32, 38, badge="1b")
ax.text(20.0, 40.8, "Causal Feature Builder", color=TEXT_DARK, fontsize=10.0, fontweight="bold", ha="center", va="center")
ax.text(20.0, 37.8, "(Days 0..d \u2192 Day d+1)", color=TEXT_MUTED, fontsize=8.5, ha="center", va="center")

b1_items = [
    (33.5, "\u2022 CPU & Memory requests (req_cpu, req_mem)"),
    (29.7, "\u2022 Cyclical arrival time & inter-arrival gaps"),
    (25.9, "\u2022 Scheduling, scaling & priority flags"),
    (21.4, "\u2022 Multi-day hierarchical target encoding\n  (user, logic, req_tier, collection_id)"),
    (13.8, "\u2022 Same-day completed-sibling feedback\n  (end_time < arrival)"),
]
for yy, txt in b1_items:
    ax.text(5.8, yy, txt, color=TEXT_DARK, fontsize=7.8, ha="left", va="top", linespacing=1.3)

# ---------------------------------------------------------
# STAGE 2: 2a & 2b
# ---------------------------------------------------------
card(44, 46, 34, 22.5, badge="2a")
ax.text(61.0, 65.2, "Size-Class & Lifetime Prediction", color=TEXT_DARK, fontsize=9.8, fontweight="bold", ha="center", va="center")
ax.text(61.0, 61.9, "Rolling 6-Day Causal Window \u2192 Day d+1", color=TEXT_MUTED, fontsize=7.9, ha="center", va="center")
for i, m in enumerate(["LR", "RF", "HGB", "MLP"]):
    pill(46.2 + i * 7.6, 54.6, 6.8, 4.3, m, fs=7.8, bold=True)
for i, m in enumerate(["LGBM", "XGB", "CatBoost", "Ens4"]):
    pill(46.2 + i * 7.6, 48.6, 6.8, 4.3, m, fs=7.5, bold=True, fc="#D6EAF8" if m == "XGB" else BG_PILL, ec="#5DADE2" if m == "XGB" else "#A8BDD0")
ax.text(61.0, 43.2, "Predicted Size Classes (XGB: 79.7%)", color=TEXT_MUTED, fontsize=8.0, ha="center", va="center")

card(44, 14, 34, 20, badge="2b")
ax.text(61.0, 30.3, "Size & Demand Clustering", color=TEXT_DARK, fontsize=10.0, fontweight="bold", ha="center", va="center")
ax.text(61.0, 26.6, "Workload Tiering", color=TEXT_MUTED, fontsize=8.3, ha="center", va="center")
pill(46.5, 18.0, 29.0, 5.2, "K-Means (k=4) [req_cpu, req_mem, dur]", fs=7.8, bold=True)
ax.text(61.0, 11.4, "Demand & Size Tiers", color=TEXT_MUTED, fontsize=8.1, ha="center", va="center")

# Arrows 1b -> 2a & 2b
ax.plot([36, 40], [25, 25], color=ARROW_COL, linewidth=1.35, zorder=4)
ax.plot([40, 40], [25, 58], color=ARROW_COL, linewidth=1.35, zorder=4)
arrow((40, 58), (43.8, 58))
arrow((40, 25), (43.8, 25))
ax.text(40.0, 41.5, "Extracted\nFeatures", color=TEXT_DARK, fontsize=8.0, fontweight="normal",
        ha="center", va="center", linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"), zorder=5)

# Merged arrows 2a & 2b -> 3a
ax.plot([78, 82], [58, 58], color=ARROW_COL, linewidth=1.35, zorder=4)
ax.plot([78, 82], [25, 25], color=ARROW_COL, linewidth=1.35, zorder=4)
ax.plot([82, 82], [25, 58], color=ARROW_COL, linewidth=1.35, zorder=4)
arrow((82, 56), (87.8, 56))
ax.text(82.0, 40.5, "Predicted\nLifetimes &\nSize Tiers", color=TEXT_DARK, fontsize=7.9, fontweight="normal",
        ha="center", va="center", linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"), zorder=5)

# ---------------------------------------------------------
# STAGE 3: 3a, 3b, 3c
# ---------------------------------------------------------
top_inputs = [(94.5, "Predicted\nLifetime"), (105.0, "Resource\nDemand"), (115.5, "Cluster\nState")]
for xx, lbl in top_inputs:
    ax.text(xx, 71.2, lbl, color=TEXT_DARK, fontsize=7.8, fontweight="normal", ha="center", va="center", linespacing=1.15)
    arrow((xx, 68.3), (xx, 65.2))

card(88, 47, 34, 18, badge="3a", fc=BG_STAGE3)
ax.text(105.0, 61.5, "SALP Scheduler", color=TEXT_DARK, fontsize=10.2, fontweight="bold", ha="center", va="center")
pill(90.5, 54.3, 13.8, 4.3, "SALP-A-Tuned", fs=8.0, bold=True)
pill(105.7, 54.3, 13.8, 4.3, "SALP-PA", fs=8.0, bold=True)
pill(98.1, 48.8, 13.8, 4.3, "SALP-PA-Q", fs=8.0, bold=True)

# Clean single bidirectional feedback between 3a and 3b
arrow((100.5, 47.0), (100.5, 38.2))
arrow((104.5, 38.2), (104.5, 47.0))
ax.text(106.0, 42.6, "Real-time utilization &\nremaining-lifetime state", color=TEXT_DARK, fontsize=7.7,
        ha="left", va="center", linespacing=1.18)

card(88, 21, 34, 17, badge="3b")
ax.text(105.5, 34.3, "Heterogeneous Server Pool", color=TEXT_DARK, fontsize=9.8, fontweight="bold", ha="center", va="center")
ax.text(105.0, 29.8, "CPU & Memory capacity", color=TEXT_MUTED, fontsize=8.1, ha="center", va="center")
ax.text(105.0, 26.6, "Active task remaining lifetimes", color=TEXT_MUTED, fontsize=8.1, ha="center", va="center")
ax.text(105.0, 23.4, "Power consumption model", color=TEXT_MUTED, fontsize=8.1, ha="center", va="center")

card(88, 4, 34, 13.5, badge="3c")
ax.text(105.0, 14.8, "Baselines for Comparison", color=TEXT_DARK, fontsize=9.3, fontweight="bold", ha="center", va="center")
for i, b in enumerate(["FF", "BF", "WF", "PA", "OC"]):
    pill(90.5 + i * 5.9, 9.6, 5.2, 3.4, b, fs=7.7, bold=True)
pill(89.6, 5.2, 10.6, 3.4, "BackFillMe'25", fs=7.2, bold=True)
pill(100.8, 5.2, 10.2, 3.4, "LAVA'24/25", fs=7.2, bold=True)
pill(111.6, 5.2, 8.8, 3.4, "Oracle", fs=7.3, bold=True)

# Connect 3c -> 3b (dashed) so baselines are not floating
arrow((94.0, 17.5), (94.0, 20.8), ls="--", lw=1.2)

# ---------------------------------------------------------
# STAGE 4: 4a & 4b
# ---------------------------------------------------------
arrow((122, 56), (129.8, 56))
ax.text(125.9, 58.6, "Execution\nTraces", color=TEXT_DARK, fontsize=8.0, fontweight="normal",
        ha="center", va="center", linespacing=1.15)

card(130, 39, 26, 27, badge="4a")
ax.text(143.0, 62.0, "Performance & Energy\nMetrics", color=TEXT_DARK, fontsize=9.6, fontweight="bold",
        ha="center", va="center", linespacing=1.2)
metrics = [
    "Energy Consumption (kWh)",
    "Mean Slowdown",
    "SLAV (SLA Violation Rate)",
    "EPC Index (Energy\u2013Perf.\u2013Cost)",
]
for i, m in enumerate(metrics):
    pill(131.6, 53.5 - i * 4.5, 22.8, 3.6, m, fs=7.4, fc="#F9FCFF", ec="#B8CAD8")

arrow((143.0, 39), (143.0, 32.2))

card(130, 7, 26, 25, badge="4b")
ax.text(143.0, 28.5, "Statistical Verification", color=TEXT_DARK, fontsize=9.6, fontweight="bold", ha="center", va="center")
stats_items = [
    (23.8, "\u2022 29 Day-Pairs Evaluation"),
    (19.6, "\u2022 95% Confidence Interval (CI)"),
    (15.4, "\u2022 Paired Wilcoxon\n  Signed-Rank Test"),
    (9.8,  "\u2022 Holm-Bonferroni Correction"),
]
for yy, txt in stats_items:
    ax.text(131.8, yy, txt, color=TEXT_DARK, fontsize=8.0, ha="left", va="center", linespacing=1.25)

plt.tight_layout(pad=0.3)
fig.savefig(OUT_PDF, format="pdf", bbox_inches="tight", facecolor="white")
fig.savefig(OUT_PNG, format="png", dpi=600, bbox_inches="tight", facecolor="white")
print("SAVED:", OUT_PNG, OUT_PDF)
