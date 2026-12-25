"""Run 29-day ML Wilcoxon+Holm tests, k=2..6 cluster justification, and 29-day XGBoost feature ablation + importances."""
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from local_ml_boost_v3 import BASE, CACHE_PKL, K, add_causal_features, build_features
from run_29d_ml_c import footprint_req

FEAT_NAMES = (
    ["log_req_cpu", "log_req_mem", "log_cpu_mem_ratio", "priority_raw"]
    + [f"tier_{i}" for i in range(5)]
    + [f"sched_{i}" for i in range(4)]
    + [f"vert_scale_{i}" for i in range(4)]
    + ["has_parent", "in_alloc", "is_batch", "sin_arrival", "cos_arrival"]
    + [
        "log1p_job_idx", "log1p_job_dt_first", "log1p_job_dt_prev",
        "log1p_logic_idx", "log1p_logic_dt_prev",
        "log1p_jdone_cnt", "log1p_jdone_run", "jdone_ldur", "jdone_pc", "jdone_pm",
        "log1p_ldone_cnt", "log1p_ldone_run", "ldone_ldur", "ldone_pc", "ldone_pm",
    ]
    + [f"{pfx}_{m}" for pfx in ("user", "logic", "user_logic", "user_logic_req", "collection")
       for m in ("ldur", "pc", "pm", "rc", "rm", "p_c0", "p_c1", "p_c2", "p_c3")]
)
assert len(FEAT_NAMES) == 82, len(FEAT_NAMES)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def run_ml_wilcoxon() -> dict:
    data = json.load(open(BASE / "borg_2019_29d_ml_reqdur.json", "r", encoding="utf-8"))
    results = data["results"]
    others = ["LR", "RF", "HGB", "LGBM", "CatBoost", "MLP", "Ensemble4"]
    xgb_acc = np.array([r["XGB"]["acc"] * 100 for r in results])
    xgb_f1 = np.array([r["XGB"]["macro_f1"] * 100 for r in results])

    p_acc, p_f1, rows = [], [], []
    for m in others:
        m_acc = np.array([r[m]["acc"] * 100 for r in results])
        m_f1 = np.array([r[m]["macro_f1"] * 100 for r in results])
        _, pa = wilcoxon(xgb_acc, m_acc, alternative="two-sided", zero_method="wilcox")
        _, pf = wilcoxon(xgb_f1, m_f1, alternative="two-sided", zero_method="wilcox")
        p_acc.append(float(pa))
        p_f1.append(float(pf))
        rows.append({
            "baseline": m,
            "diff_acc": float((xgb_acc - m_acc).mean()),
            "wins_acc": int(np.sum(xgb_acc > m_acc)),
            "p_raw_acc": float(pa),
            "diff_f1": float((xgb_f1 - m_f1).mean()),
            "wins_f1": int(np.sum(xgb_f1 > m_f1)),
            "p_raw_f1": float(pf),
        })
    ph_acc = holm_bonferroni(p_acc)
    ph_f1 = holm_bonferroni(p_f1)
    for row, ha, hf in zip(rows, ph_acc, ph_f1):
        row["p_H_acc"] = float(ha)
        row["p_H_f1"] = float(hf)
    return {"reference": "XGB", "n_pairs": len(results), "comparisons": rows}


def run_k_selection(df: pd.DataFrame) -> list[dict]:
    F = footprint_req(df)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(F), size=min(60000, len(F)), replace=False)
    X_s = StandardScaler().fit_transform(F[idx])
    out = []
    for k in range(2, 7):
        km = KMeans(k, n_init=10, random_state=42).fit(X_s)
        sil = float(silhouette_score(X_s, km.labels_, sample_size=20000, random_state=42))
        db = float(davies_bouldin_score(X_s, km.labels_))
        ch = float(calinski_harabasz_score(X_s, km.labels_))
        out.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch})
        print(f"  k={k}: sil={sil:.4f} | DB={db:.4f} | CH={ch:.1f} | inertia={km.inertia_:.1f}", flush=True)
    return out


def eval_ablation_pair(df: pd.DataFrame, pair_id: int) -> dict:
    all_prior = df[df["day_idx"] <= pair_id]
    d2 = df[df["day_idx"] == pair_id + 1]
    F_tr = footprint_req(all_prior)
    sc = StandardScaler().fit(F_tr)
    km = KMeans(K, n_init=10, random_state=42).fit(sc.transform(F_tr))
    key = [np.mean(F_tr[km.labels_ == c, 0] + F_tr[km.labels_ == c, 2]) for c in range(K)]
    remap = np.argsort(np.argsort(key))
    y_all_prior = remap[km.labels_]
    y2 = remap[km.predict(sc.transform(footprint_req(d2)))]

    tr_start = max(1, pair_id - 5)
    X_tr_list, y_tr_list = [], []
    for d in range(tr_start, pair_id + 1):
        p_df = df[df["day_idx"] < d]
        c_df = df[df["day_idx"] == d]
        yp = y_all_prior[all_prior["day_idx"].to_numpy() < d]
        yc = y_all_prior[all_prior["day_idx"].to_numpy() == d]
        X_tr_list.append(build_features(p_df, yp, c_df))
        y_tr_list.append(yc)

    X_tr = np.vstack(X_tr_list)
    y_tr = np.concatenate(y_tr_list)
    X_te = build_features(all_prior, y_all_prior, d2)

    variants = {
        "A_SubOnly": np.arange(0, 22),
        "AB_Sub+Sibling": np.arange(0, 37),
        "AC_Sub+HistPriors": np.concatenate([np.arange(0, 22), np.arange(37, 82)]),
        "ABC_Full": np.arange(0, 82),
    }

    res = {"pair_id": pair_id}
    for vname, cols in variants.items():
        clf = xgb.XGBClassifier(
            n_estimators=400, learning_rate=0.04, max_depth=5, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42, eval_metric="mlogloss",
        )
        clf.fit(X_tr[:, cols], y_tr)
        p = clf.predict(X_te[:, cols])
        entry = {
            "acc": float(accuracy_score(y2, p)),
            "macro_f1": float(f1_score(y2, p, average="macro")),
            "bal_acc": float(balanced_accuracy_score(y2, p)),
        }
        if vname == "ABC_Full":
            entry["importances"] = clf.feature_importances_.astype(float).tolist()
        res[vname] = entry
    return res


def main():
    print("=== 1. 29-DAY ML WILCOXON + HOLM-BONFERRONI (XGB vs Others) ===", flush=True)
    ml_stats = run_ml_wilcoxon()
    for row in ml_stats["comparisons"]:
        print(
            f"  XGB vs {row['baseline']:10s}: dAcc={row['diff_acc']:+.2f}% ({row['wins_acc']}/29, p_H={row['p_H_acc']:.4f}) | "
            f"dF1={row['diff_f1']:+.2f}% ({row['wins_f1']}/29, p_H={row['p_H_f1']:.4f})",
            flush=True,
        )

    df = pickle.load(open(CACHE_PKL, "rb"))
    print("\n=== 2. CLUSTER COUNT JUSTIFICATION (k=2..6) ===", flush=True)
    k_stats = run_k_selection(df)

    print("\n=== 3. 29-DAY XGBOOST FEATURE ABLATION ===", flush=True)
    df = add_causal_features(df)
    ckpt_dir = BASE / "ckpt_ablation"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    all_res = []
    for pid in range(1, 30):
        cp = ckpt_dir / f"pair_{pid:02d}.json"
        if cp.exists():
            r = json.load(open(cp, "r", encoding="utf-8"))
        else:
            t0 = time.time()
            r = eval_ablation_pair(df, pid)
            json.dump(r, open(cp, "w", encoding="utf-8"))
            print(
                f"  pair {pid:2d} ({time.time()-t0:.1f}s) -> "
                f"A:{r['A_SubOnly']['acc']*100:.1f}% | AB:{r['AB_Sub+Sibling']['acc']*100:.1f}% | "
                f"AC:{r['AC_Sub+HistPriors']['acc']*100:.1f}% | Full:{r['ABC_Full']['acc']*100:.1f}%",
                flush=True,
            )
        all_res.append(r)

    vnames = ["A_SubOnly", "AB_Sub+Sibling", "AC_Sub+HistPriors", "ABC_Full"]
    t_crit = float(tdist.ppf(0.975, len(all_res) - 1))
    abl_summary = {}
    full_acc = np.array([r["ABC_Full"]["acc"] for r in all_res]) * 100
    full_f1 = np.array([r["ABC_Full"]["macro_f1"] for r in all_res]) * 100

    p_raw = []
    for v in vnames[:-1]:
        va = np.array([r[v]["acc"] for r in all_res]) * 100
        _, p = wilcoxon(full_acc, va, alternative="two-sided", zero_method="wilcox")
        p_raw.append(float(p))
    p_holm = holm_bonferroni(p_raw)

    for idx, v in enumerate(vnames):
        acc = np.array([r[v]["acc"] for r in all_res]) * 100
        f1 = np.array([r[v]["macro_f1"] for r in all_res]) * 100
        ba = np.array([r[v]["bal_acc"] for r in all_res]) * 100
        abl_summary[v] = {
            "acc": [float(acc.mean()), float(t_crit * acc.std(ddof=1) / np.sqrt(len(acc)))],
            "macro_f1": [float(f1.mean()), float(t_crit * f1.std(ddof=1) / np.sqrt(len(f1)))],
            "bal_acc": [float(ba.mean()), float(t_crit * ba.std(ddof=1) / np.sqrt(len(ba)))],
            "p_H_vs_full": float(p_holm[idx]) if idx < 3 else None,
            "wins_vs_full": int(np.sum(full_acc > acc)) if idx < 3 else None,
        }
        print(
            f"  {v:18s}: acc={abl_summary[v]['acc'][0]:.2f}% +/- {abl_summary[v]['acc'][1]:.2f}% | "
            f"F1={abl_summary[v]['macro_f1'][0]:.2f}% +/- {abl_summary[v]['macro_f1'][1]:.2f}%",
            flush=True,
        )

    imp_mean = np.mean([r["ABC_Full"]["importances"] for r in all_res], axis=0)
    top_idx = np.argsort(imp_mean)[::-1][:15]
    top_feats = [{"name": FEAT_NAMES[i], "importance": float(imp_mean[i])} for i in top_idx]
    print("\nTop-10 XGBoost Features (29-day mean gain importance):", flush=True)
    for f in top_feats[:10]:
        print(f"  {f['name']:22s}: {f['importance']:.4f}", flush=True)

    out_payload = {
        "ml_wilcoxon_holm": ml_stats,
        "k_selection": k_stats,
        "ablation_summary": abl_summary,
        "ablation_per_pair": all_res,
        "top_features": top_feats,
    }
    json.dump(out_payload, open(BASE / "borg_2019_29d_ablation_stats.json", "w", encoding="utf-8"), indent=2)
    print("\nSAVED: borg_2019_29d_ablation_stats.json", flush=True)


if __name__ == "__main__":
    main()
