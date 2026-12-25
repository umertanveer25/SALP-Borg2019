"""Run full 29-day local ML benchmark for KMeans(4) on (log req_cpu, log req_mem, log dur) with causal features."""
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from local_ml_boost_v3 import BASE, CACHE_PKL, K, add_causal_features, build_features


def footprint_req(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        np.log(df["req_cpu"].to_numpy(float)),
        np.log(df["req_mem"].to_numpy(float)),
        np.log(df["dur"].to_numpy(float)),
    ])


def eval_pair_c(df: pd.DataFrame, pair_id: int) -> dict:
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

    clfs = {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5)),
        "RF": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42),
        "HGB": HistGradientBoostingClassifier(max_iter=350, learning_rate=0.05, max_leaf_nodes=31, random_state=42),
        "LGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, max_depth=5, num_leaves=31,
                                   min_child_samples=60, colsample_bytree=0.8, subsample=0.8, n_jobs=-1, random_state=42, verbose=-1),
        "XGB": xgb.XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=5, min_child_weight=20,
                                 subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42, eval_metric="mlogloss"),
        "CatBoost": CatBoostClassifier(iterations=600, learning_rate=0.05, depth=5, l2_leaf_reg=8.0,
                                       thread_count=-1, random_seed=42, verbose=0),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64, 32), early_stopping=True, max_iter=100, tol=1e-3, random_state=42)),
    }

    res = {"pair_id": pair_id, "n_test": int(len(y2))}
    probs = {}
    for name, clf in clfs.items():
        t0 = time.time()
        clf.fit(X_tr, y_tr)
        tr_s = time.time() - t0
        t1 = time.time()
        pr = clf.predict_proba(X_te)
        inf_us = (time.time() - t1) / len(X_te) * 1e6
        probs[name] = pr
        p = np.argmax(pr, axis=1)
        res[name] = {
            "acc": float(accuracy_score(y2, p)),
            "macro_f1": float(f1_score(y2, p, average="macro")),
            "bal_acc": float(balanced_accuracy_score(y2, p)),
            "per_class_f1": [float(v) for v in f1_score(y2, p, labels=list(range(K)), average=None, zero_division=0)],
            "train_s": float(tr_s),
            "infer_us": float(inf_us),
            "cm": confusion_matrix(y2, p, labels=list(range(K))).tolist(),
        }

    ens_pr = (probs["LGBM"] + probs["XGB"] + probs["CatBoost"] + probs["HGB"]) / 4.0
    p_ens = np.argmax(ens_pr, axis=1)
    res["Ensemble4"] = {
        "acc": float(accuracy_score(y2, p_ens)),
        "macro_f1": float(f1_score(y2, p_ens, average="macro")),
        "bal_acc": float(balanced_accuracy_score(y2, p_ens)),
        "per_class_f1": [float(v) for v in f1_score(y2, p_ens, labels=list(range(K)), average=None, zero_division=0)],
        "train_s": float(sum(res[m]["train_s"] for m in ("LGBM", "XGB", "CatBoost", "HGB"))),
        "infer_us": float(sum(res[m]["infer_us"] for m in ("LGBM", "XGB", "CatBoost", "HGB"))),
        "cm": confusion_matrix(y2, p_ens, labels=list(range(K))).tolist(),
    }
    return res


def main():
    ckpt_dir = BASE / "ckpt_reqdur"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    df = pickle.load(open(CACHE_PKL, "rb"))
    df = add_causal_features(df)
    all_res = []
    for pid in range(1, 30):
        ckpt_path = ckpt_dir / f"pair_{pid:02d}.json"
        if ckpt_path.exists():
            r = json.load(open(ckpt_path, "r", encoding="utf-8"))
            all_res.append(r)
            print(
                f"pair {pid:2d} (cached) -> "
                f"LGBM:{r['LGBM']['acc']*100:.1f}% XGB:{r['XGB']['acc']*100:.1f}% "
                f"CB:{r['CatBoost']['acc']*100:.1f}% Ens4:{r['Ensemble4']['acc']*100:.1f}%",
                flush=True,
            )
            continue
        t0 = time.time()
        r = eval_pair_c(df, pid)
        json.dump(r, open(ckpt_path, "w", encoding="utf-8"))
        all_res.append(r)
        print(
            f"pair {pid:2d} ({time.time()-t0:.1f}s) -> "
            f"LGBM:{r['LGBM']['acc']*100:.1f}% XGB:{r['XGB']['acc']*100:.1f}% "
            f"CB:{r['CatBoost']['acc']*100:.1f}% Ens4:{r['Ensemble4']['acc']*100:.1f}%",
            flush=True,
        )

    models = ["LR", "RF", "HGB", "LGBM", "XGB", "CatBoost", "MLP", "Ensemble4"]
    t_crit = float(tdist.ppf(0.975, len(all_res) - 1))
    summary = {}
    print("\n=== 29-DAY MEAN +/- 95% CI (KMeans(4) on [req_cpu, req_mem, dur]) ===", flush=True)
    for m in models:
        acc = np.array([r[m]["acc"] for r in all_res]) * 100
        f1 = np.array([r[m]["macro_f1"] for r in all_res]) * 100
        ba = np.array([r[m]["bal_acc"] for r in all_res]) * 100
        ts = np.array([r[m]["train_s"] for r in all_res])
        iu = np.array([r[m]["infer_us"] for r in all_res])
        acc_ci = t_crit * acc.std(ddof=1) / np.sqrt(len(acc))
        f1_ci = t_crit * f1.std(ddof=1) / np.sqrt(len(f1))
        summary[m] = {
            "acc": [float(acc.mean()), float(acc_ci)],
            "macro_f1": [float(f1.mean()), float(f1_ci)],
            "bal_acc": [float(ba.mean()), float(t_crit * ba.std(ddof=1) / np.sqrt(len(ba)))],
            "train_s": [float(ts.mean()), float(t_crit * ts.std(ddof=1) / np.sqrt(len(ts)))],
            "infer_us": [float(iu.mean()), float(t_crit * iu.std(ddof=1) / np.sqrt(len(iu)))],
        }
        print(f"  {m:10s}: acc={acc.mean():.2f}% +/- {acc_ci:.2f}% | macro_f1={f1.mean():.2f}% +/- {f1_ci:.2f}% | train={ts.mean():.1f}s | inf={iu.mean():.2f}us", flush=True)

    json.dump({"n_pairs": len(all_res), "summary": summary, "results": all_res},
              open(BASE / "borg_2019_29d_ml_reqdur.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
