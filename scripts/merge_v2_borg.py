"""Merge all 29 real Google Borg 2019 v2 day-pairs, run Wilcoxon + Holm-Bonferroni, and write unified summary + tables."""
import glob
import json
import os
import numpy as np
from scipy.stats import wilcoxon, t as tdist

V2_DIR = r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\kaggle_borg_v2"
SHARDS = (
    sorted(glob.glob(os.path.join(V2_DIR, "outputs", "salp-v2-acct*", "borg_v2_acct*.json")))
    + sorted(glob.glob(os.path.join(V2_DIR, "outputs_rem", "salp-v2-rem*", "borg_v2_rem*.json")))
)

by_pid = {}
for fn in SHARDS:
    for r in json.load(open(fn, encoding="utf-8"))["results"]:
        by_pid[r["pair_id"]] = r

pairs = [by_pid[pid] for pid in sorted(by_pid)]
assert len(pairs) == 29 and [p["pair_id"] for p in pairs] == list(range(1, 30)), f"Got {len(pairs)} pairs: {sorted(by_pid)}"

N = len(pairs)
out = {"n_pairs": N, "source": "Google Borg 2019 (clusterdata_2019_a, v2)"}


def ci(x):
    x = np.asarray(x, float)
    return [float(x.mean()), float(tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))]


def holm_bonferroni(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(m, float)
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, pvals[i] * (m - rank))
        running_max = max(running_max, val)
        adj[i] = running_max
    return adj


# 1. Classes & ML
out["silhouette"] = ci([r["silhouette"] for r in pairs])
cc = np.array([r["class_count"] for r in pairs], float)
out["class_frac"] = (cc / cc.sum(1, keepdims=True)).mean(0).tolist()
out["class_cpuh"] = np.mean([r["class_cpuh_share"] for r in pairs], 0).tolist()
out["class_desc"] = {
    str(c): {k: float(np.mean([r["class_desc"][str(c)][k] for r in pairs])) for k in pairs[0]["class_desc"]["0"]}
    for c in range(4)
}
psi_between = []
for r in pairs:
    w = np.array(r["class_count"], float) / sum(r["class_count"])
    mu = np.array([r["class_desc"][str(c)]["psi_mean"] for c in range(4)])
    sd = np.array([r["class_desc"][str(c)]["psi_sd"] for c in range(4)])
    within = (w * sd ** 2).sum()
    between = (w * (mu - (w * mu).sum()) ** 2).sum()
    psi_between.append(between / (within + between + 1e-12))
out["psi_between_share"] = ci(psi_between)

models = list(pairs[0]["ml"].keys())
out["ml"] = {}
for m in models:
    out["ml"][m] = {k: ci([r["ml"][m][k] for r in pairs]) for k in ["acc", "macro_f1", "bal_acc", "cv_macro_f1", "train_s", "infer_us"]}
    out["ml"][m]["per_class_f1"] = np.mean([r["ml"][m]["per_class_f1"] for r in pairs], 0).tolist()
out["best_counts"] = {m: sum(r["best_model"] == m for r in pairs) for m in models}
cm_sum = sum(np.array(r["ml"][r["best_model"]]["cm"], float) for r in pairs)
out["cm_mean_norm"] = (cm_sum / cm_sum.sum(1, keepdims=True)).tolist()

# 2. Simulation metrics across loads
loads = list(pairs[0]["sim"].keys())
policies = list(pairs[0]["sim"][loads[0]]["res"].keys())
metrics = list(pairs[0]["sim"][loads[0]]["res"][policies[0]].keys())

out["sim"] = {}
for L in loads:
    H_vals = [r["sim"][L]["H"] for r in pairs]
    pol_out = {}
    ff_e = np.array([r["sim"][L]["res"]["FF"]["energy_kwh"] for r in pairs], float)
    ff_uc = np.array([r["sim"][L]["res"]["FF"]["user_cost"] for r in pairs], float)
    ff_sl = np.array([r["sim"][L]["res"]["FF"]["mean_slowdown"] for r in pairs], float)
    for p in policies:
        pol_out[p] = {m: ci([r["sim"][L]["res"][p][m] for r in pairs]) for m in metrics}
        pe = np.array([r["sim"][L]["res"][p]["energy_kwh"] for r in pairs], float)
        puc = np.array([r["sim"][L]["res"][p]["user_cost"] for r in pairs], float)
        psl = np.array([r["sim"][L]["res"][p]["mean_slowdown"] for r in pairs], float)
        pol_out[p]["dE_vs_FF_pct"] = ci(100.0 * (pe - ff_e) / ff_e)
        pol_out[p]["EPC"] = ci((pe / ff_e) * (puc / ff_uc) * (psl / ff_sl))

    # Paired Wilcoxon + Holm-Bonferroni for key SALP variants vs baselines
    wil_out = {}
    targets = [p for p in ["SALP-A", "SALP-A-Tuned", "SALP-PA", "SALP-PA-Q"] if p in policies]
    baselines = [b for b in ["FF", "BF", "WF", "PA", "OC", "CC-Global"] if b in policies]
    for tgt in targets:
        wil_out[tgt] = {}
        te = np.array([r["sim"][L]["res"][tgt]["energy_kwh"] for r in pairs], float)
        raw_p, keys = [], []
        for b in baselines:
            be = np.array([r["sim"][L]["res"][b]["energy_kwh"] for r in pairs], float)
            diff_pct = 100.0 * (te - be) / be
            wins = int(np.sum(te < be))
            try:
                stat = wilcoxon(te, be, alternative="two-sided")
                pv = float(stat.pvalue)
            except ValueError:
                pv = 1.0
            wil_out[tgt][b] = {"mean_diff_pct": float(diff_pct.mean()), "p": pv, "wins": wins}
            raw_p.append(pv)
            keys.append(b)
        adj_p = holm_bonferroni(raw_p)
        for k, ap in zip(keys, adj_p):
            wil_out[tgt][k]["p_holm"] = float(ap)

    out["sim"][L] = {"H": ci(H_vals), "pol": pol_out, "wilcoxon_energy": wil_out}

# Save JSONs
res_path = os.path.join(V2_DIR, "borg_2019_v2_unified_results.json")
sum_path = os.path.join(V2_DIR, "borg_2019_v2_summary.json")
json.dump({"n_pairs": N, "results": pairs}, open(res_path, "w", encoding="utf-8"))
json.dump(out, open(sum_path, "w", encoding="utf-8"), indent=2)

# Build Markdown report
def pm(x, d=3):
    return f"{x[0]:.{d}f} ± {x[1]:.{d}f}"

md = []
md.append(f"# Google Borg 2019 (`clusterdata_2019_a`, v2) Unified Results (N = {N} Day-Pairs)\n")
md.append(f"- **K-Means (k=4) Silhouette:** {pm(out['silhouette'])}, **Between-class ψ share:** {pm(out['psi_between_share'])}\n")
md.append("## Table 1: Workload Classes (29 Day-Pairs Mean)\n")
md.append("| Class | Share of tasks | Share of CPU-hours | Med CPU req | Med CPU use | Med Mem use | Med dur (min) | Mean ψ |")
md.append("|---|---|---|---|---|---|---|---|")
for c in range(4):
    d = out["class_desc"][str(c)]
    md.append(f"| C{c+1} | {100*out['class_frac'][c]:.1f}% | {100*out['class_cpuh'][c]:.1f}% | {d['cpu_req_med']:.4f} | {d['cpu_use_med']:.4f} | {d['mem_use_med']:.4f} | {d['dur_med_min']:.1f} | {d['psi_mean']:.3f} |")

md.append("\n## Table 2: Classifier Performance (Day d -> Day d+1, N = 29)\n")
md.append("| Model | Accuracy | Macro-F1 | Balanced Acc | CV Macro-F1 | Train (s) | Infer (µs) | Selected |")
md.append("|---|---|---|---|---|---|---|---|")
for m in models:
    v = out["ml"][m]
    md.append(f"| {m} | {pm(v['acc'])} | {pm(v['macro_f1'])} | {pm(v['bal_acc'])} | {pm(v['cv_macro_f1'])} | {pm(v['train_s'],2)} | {pm(v['infer_us'],2)} | {out['best_counts'][m]}/29 |")

md.append("\n## Table 3: Main Policy Comparison at 75% Allocation (N = 29)\n")
md.append("| Policy | Energy (kWh) | ΔE vs FF (%) | Mean Slowdown | P99 Slowdown | SLAV (%) | Mean Wait (s) | Active PMs | EPC Index |")
md.append("|---|---|---|---|---|---|---|---|---|")
P75 = out["sim"]["0.75"]["pol"]
for p in policies:
    v = P75[p]
    md.append(f"| {p} | {pm(v['energy_kwh'],1)} | {v['dE_vs_FF_pct'][0]:+.2f} ± {v['dE_vs_FF_pct'][1]:.2f} | {v['mean_slowdown'][0]:.3f} | {v['p99_slowdown'][0]:.2f} | {100*v['slav'][0]:.2f} | {v['mean_wait_s'][0]:.0f} | {v['mean_active_hosts'][0]:.1f} | {v['EPC'][0]:.3f} |")

md.append("\n## Table 4: Allocation Level Comparison (55%, 75%, 90%)\n")
md.append("| Load | PMs | Policy | ΔE vs FF (%) | Mean Slowdown | SLAV (%) | EPC Index |")
md.append("|---|---|---|---|---|---|---|")
for L, ll in [("0.55", "55%"), ("0.75", "75%"), ("0.9", "90%")]:
    for p in ["FF", "BF", "PA", "OC", "SALP-A", "SALP-A-Tuned", "SALP-PA", "SALP-PA-Q", "SALP-A-Oracle"]:
        if p in out["sim"][L]["pol"]:
            v = out["sim"][L]["pol"][p]
            md.append(f"| {ll} | {out['sim'][L]['H'][0]:.1f} | {p} | {v['dE_vs_FF_pct'][0]:+.2f} ± {v['dE_vs_FF_pct'][1]:.2f} | {v['mean_slowdown'][0]:.3f} | {100*v['slav'][0]:.2f} | {v['EPC'][0]:.3f} |")

md.append("\n## Table 5: Paired Wilcoxon + Holm-Bonferroni Energy Tests (N = 29)\n")
md.append("| Load | Policy | vs FF | vs BF | vs PA | vs OC |")
md.append("|---|---|---|---|---|---|")
for L, ll in [("0.55", "55%"), ("0.75", "75%"), ("0.9", "90%")]:
    for tgt in ["SALP-A-Tuned", "SALP-PA-Q"]:
        if tgt in out["sim"][L]["wilcoxon_energy"]:
            w = out["sim"][L]["wilcoxon_energy"][tgt]
            cells = [f"{w[b]['mean_diff_pct']:+.2f}% (p_H={w[b]['p_holm']:.4f}, {w[b]['wins']}/29)" for b in ["FF", "BF", "PA", "OC"]]
            md.append(f"| {ll} | {tgt} | " + " | ".join(cells) + " |")

rep_path = os.path.join(V2_DIR, "borg_2019_v2_report.md")
open(rep_path, "w", encoding="utf-8").write("\n".join(md) + "\n")
print("MERGED 29 PAIRS ->", sum_path, rep_path)
