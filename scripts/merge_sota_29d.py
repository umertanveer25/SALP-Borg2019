"""Merge all 29-day SOTA comparison shards, run Wilcoxon + Holm-Bonferroni, write report, and plot Figure 6."""
import glob
import json
import os
import numpy as np
from scipy.stats import wilcoxon, t as tdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOTA_DIR = r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\kaggle_sota_29d"
SHARDS = sorted(glob.glob(os.path.join(SOTA_DIR, "outputs", "salp-sota-*", "borg_sota_*.json")))

by_pid = {}
for fn in SHARDS:
    for r in json.load(open(fn, encoding="utf-8"))["results"]:
        by_pid[r["pair_id"]] = r

pairs = [by_pid[pid] for pid in sorted(by_pid)]
assert len(pairs) == 29 and [p["pair_id"] for p in pairs] == list(range(1, 30)), f"Got {len(pairs)} pairs"
N = len(pairs)


def ci(x):
    x = np.asarray(x, float)
    return [float(x.mean()), float(tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))]


def holm(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(m, float)
    rmax = 0.0
    for rank, i in enumerate(idx):
        rmax = max(rmax, min(1.0, pvals[i] * (m - rank)))
        adj[i] = rmax
    return adj


loads = ["0.55", "0.75", "0.9"]
pols = ["FF", "OC", "BackFillMe", "LAVA", "SALP-PA-Q", "SALP-A-Tuned", "SALP++"]
metrics = list(pairs[0]["sim"]["0.75"]["res"]["FF"].keys())

summary = {"n_pairs": N, "sim": {}}
for L in loads:
    ff_e = np.array([r["sim"][L]["res"]["FF"]["energy_kwh"] for r in pairs], float)
    ff_uc = np.array([r["sim"][L]["res"]["FF"]["user_cost"] for r in pairs], float)
    ff_sl = np.array([r["sim"][L]["res"]["FF"]["mean_slowdown"] for r in pairs], float)
    pol_out = {}
    for p in pols:
        pol_out[p] = {m: ci([r["sim"][L]["res"][p][m] for r in pairs]) for m in metrics}
        pe = np.array([r["sim"][L]["res"][p]["energy_kwh"] for r in pairs], float)
        puc = np.array([r["sim"][L]["res"][p]["user_cost"] for r in pairs], float)
        psl = np.array([r["sim"][L]["res"][p]["mean_slowdown"] for r in pairs], float)
        pol_out[p]["dE_vs_FF_pct"] = ci(100.0 * (pe - ff_e) / ff_e)
        pol_out[p]["EPC"] = ci((pe / ff_e) * (puc / ff_uc) * (psl / ff_sl))

    wil = {}
    for tgt in ["SALP-PA-Q", "SALP-A-Tuned", "SALP++"]:
        wil[tgt] = {}
        te = np.array([r["sim"][L]["res"][tgt]["energy_kwh"] for r in pairs], float)
        tsl = np.array([r["sim"][L]["res"][tgt]["mean_slowdown"] for r in pairs], float)
        raw_p, bkeys = [], []
        for b in ["FF", "OC", "BackFillMe", "LAVA"]:
            be = np.array([r["sim"][L]["res"][b]["energy_kwh"] for r in pairs], float)
            bsl = np.array([r["sim"][L]["res"][b]["mean_slowdown"] for r in pairs], float)
            diff = 100.0 * (te - be) / be
            wins = int(np.sum(te < be))
            sl_diff = 100.0 * (tsl - bsl) / bsl
            try:
                pv = float(wilcoxon(te, be, alternative="two-sided").pvalue)
            except ValueError:
                pv = 1.0
            wil[tgt][b] = {"dE_pct": float(diff.mean()), "dSlow_pct": float(sl_diff.mean()), "p": pv, "wins": wins}
            raw_p.append(pv); bkeys.append(b)
        for k, ap in zip(bkeys, holm(raw_p)):
            wil[tgt][k]["p_holm"] = float(ap)
    summary["sim"][L] = {"pol": pol_out, "wilcoxon": wil}

json.dump(summary, open(os.path.join(SOTA_DIR, "borg_2019_sota_29d_summary.json"), "w", encoding="utf-8"), indent=2)

md = [f"# 29-Day SOTA & Zakarya Comparison on Real Google Borg 2019 (N = {N} Day-Pairs)\n"]
for L, ll in [("0.55", "55%"), ("0.75", "75%"), ("0.9", "90%")]:
    md.append(f"## {ll} Allocation Level\n")
    md.append("| Policy | Energy (kWh) | ΔE vs FF (%) | Mean Slowdown | P99 Slowdown | SLAV (%) | Mean Wait (s) | EPC Index |")
    md.append("|---|---|---|---|---|---|---|---|")
    for p in pols:
        v = summary["sim"][L]["pol"][p]
        md.append(f"| {p} | {v['energy_kwh'][0]:.1f} ± {v['energy_kwh'][1]:.1f} | {v['dE_vs_FF_pct'][0]:+.2f} ± {v['dE_vs_FF_pct'][1]:.2f} | {v['mean_slowdown'][0]:.3f} | {v['p99_slowdown'][0]:.2f} | {100*v['slav'][0]:.2f} | {v['mean_wait_s'][0]:.0f} | {v['EPC'][0]:.3f} |")
    md.append("\n### Paired Wilcoxon + Holm-Bonferroni Energy Tests (N = 29)\n")
    md.append("| Proposed | vs FF | vs OC (`CoLocateMe`) | vs BackFillMe (2025) | vs LAVA (2024/25) |")
    md.append("|---|---|---|---|---|")
    for tgt in ["SALP-PA-Q", "SALP-A-Tuned", "SALP++"]:
        w = summary["sim"][L]["wilcoxon"][tgt]
        cells = [f"{w[b]['dE_pct']:+.2f}% (p_H={w[b]['p_holm']:.4f}, {w[b]['wins']}/29)" for b in ["FF", "OC", "BackFillMe", "LAVA"]]
        md.append(f"| {tgt} | " + " | ".join(cells) + " |")
    md.append("")

rep_path = os.path.join(SOTA_DIR, "borg_2019_sota_29d_report.md")
open(rep_path, "w", encoding="utf-8").write("\n".join(md))

# Plot Figure 6: Head-to-Head SOTA Comparison at 55%, 75%, 90%
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
DARK = "#1A2530"
sota_pols = ["OC", "BackFillMe", "LAVA", "SALP-PA-Q", "SALP-A-Tuned", "SALP++"]
sota_cols = ["#C0392B", "#E67E22", "#8E44AD", "#137A76", "#163A5F", "#0D9488"]

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=300)
fig.patch.set_facecolor("white")
xl = np.arange(3); bw = 0.13
specs = [
    (axes[0], "dE_vs_FF_pct", 1.0, "\u0394Energy vs. FF (%)", "(a) Energy vs. First Fit (Lower = Better)"),
    (axes[1], "slav", 100.0, "SLA Violation Rate (%)", "(b) SLA Violation Rate (Lower = Better)"),
    (axes[2], "EPC", 1.0, "EPC Index", "(c) EPC Index (Lower = Better)"),
]
for ax, key, scale, ylab, title in specs:
    for j, (p, col) in enumerate(zip(sota_pols, sota_cols)):
        vals = [summary["sim"][L]["pol"][p][key][0] * scale for L in loads]
        errs = [summary["sim"][L]["pol"][p][key][1] * scale for L in loads]
        off = (j - (len(sota_pols) - 1) / 2.0) * bw
        bars = ax.bar(xl + off, vals, bw, yerr=errs, capsize=2.0, color=col, error_kw=dict(ecolor=DARK, lw=0.8))
        if ax is axes[0]:
            bars[0].set_label(p)
    if key == "dE_vs_FF_pct":
        ax.axhline(0, color=DARK, lw=0.9)
    ax.set_xticks(xl); ax.set_xticklabels(["55%", "75%", "90%"])
    ax.set_xlabel("Allocation Level", fontsize=9.5, color=DARK)
    ax.set_ylabel(ylab, fontsize=9.5, color=DARK)
    ax.set_title(title, fontsize=10.4, fontweight="bold", color=DARK, pad=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#B0BEC5"); ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, facecolor="white", edgecolor="#D0D8E0",
           fontsize=8.6, bbox_to_anchor=(0.5, 1.03))
plt.tight_layout(rect=[0, 0, 1, 0.94], pad=1.4)
fig.savefig(os.path.join(SOTA_DIR, "salp_fig6_sota_29d.pdf"), format="pdf", bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(SOTA_DIR, "salp_fig6_sota_29d.png"), format="png", dpi=600, bbox_inches="tight", facecolor="white")
print("DONE SOTA 29D ->", rep_path)
