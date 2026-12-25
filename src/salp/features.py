"""Local 16-core causal ML boost v3: full Days 0..d history + (user, logic, req_bin) target encoding + shallow regularized GBDTs."""
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

BASE = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\local_ml")
CACHE_PKL = BASE / "cache" / "borg_2019_31d_raw.pkl"
K = 4


def footprint_df(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        np.log(df["psi_cpu"].to_numpy(float) * df["req_cpu"].to_numpy(float)),
        np.log(df["psi_mem"].to_numpy(float) * df["req_mem"].to_numpy(float)),
        np.log(df["dur"].to_numpy(float)),
    ])


def add_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    df = df.sort_values(["day_idx", "arrival"]).reset_index(drop=True)
    df["end_arr"] = df["arrival"] + df["dur"]
    df["ldur"] = np.log(df["dur"].to_numpy(float))
    # Quantized resource request key (exact request tier)
    rc_r = np.round(np.log2(np.maximum(df["req_cpu"].to_numpy(float), 1e-6)), 1)
    rm_r = np.round(np.log2(np.maximum(df["req_mem"].to_numpy(float), 1e-6)), 1)
    df["ulr_str"] = (
        df["user_str"].astype(str) + "|" + df["logic_str"].astype(str) + "|"
        + pd.Series(rc_r).astype(str) + "|" + pd.Series(rm_r).astype(str)
    )
    df["ul_str"] = df["user_str"].astype(str) + "|" + df["logic_str"].astype(str)

    g = df.groupby(["day_idx", "collection_id"], sort=False)
    df["job_idx_so_far"] = g.cumcount().astype(np.float32)
    df["job_dt_first"] = (df["arrival"] - g["arrival"].transform("first")).astype(np.float32)
    df["job_dt_prev"] = (df["arrival"] - g["arrival"].shift(1).fillna(df["arrival"])).astype(np.float32)

    gl = df.groupby(["day_idx", "logic_str"], sort=False)
    df["logic_idx_so_far"] = gl.cumcount().astype(np.float32)
    df["logic_dt_prev"] = (df["arrival"] - gl["arrival"].shift(1).fillna(df["arrival"])).astype(np.float32)

    n = len(df)
    arr_all = df["arrival"].to_numpy(float)
    end_all = df["end_arr"].to_numpy(float)
    ldur_all = df["ldur"].to_numpy(float)
    pc_all = df["psi_cpu"].to_numpy(float)
    pm_all = df["psi_mem"].to_numpy(float)

    for key_cols, pfx in [(["day_idx", "collection_id"], "jdone"), (["day_idx", "logic_str"], "ldone")]:
        done_cnt = np.zeros(n, dtype=np.float32)
        done_ldur = np.full(n, np.nan, dtype=np.float32)
        done_pc = np.full(n, np.nan, dtype=np.float32)
        done_pm = np.full(n, np.nan, dtype=np.float32)
        still_running = np.zeros(n, dtype=np.float32)
        for _, idxs in df.groupby(key_cols, sort=False).indices.items():
            if len(idxs) < 2:
                continue
            a = arr_all[idxs]
            e = end_all[idxs]
            order = np.argsort(e, kind="mergesort")
            es = e[order]
            cs_ld = np.cumsum(ldur_all[idxs][order])
            cs_pc = np.cumsum(pc_all[idxs][order])
            cs_pm = np.cumsum(pm_all[idxs][order])
            cnts = np.searchsorted(es, a, side="left")
            still_running[idxs] = np.maximum(0, np.arange(len(idxs)) - cnts)
            nz = cnts > 0
            if nz.any():
                c_nz = cnts[nz]
                idx_nz = idxs[nz]
                done_cnt[idx_nz] = c_nz
                done_ldur[idx_nz] = cs_ld[c_nz - 1] / c_nz
                done_pc[idx_nz] = cs_pc[c_nz - 1] / c_nz
                done_pm[idx_nz] = cs_pm[c_nz - 1] / c_nz
        df[f"{pfx}_cnt"] = done_cnt
        df[f"{pfx}_run"] = still_running
        df[f"{pfx}_ldur"] = done_ldur
        df[f"{pfx}_pc"] = done_pc
        df[f"{pfx}_pm"] = done_pm

    print(f"Prepared causal features in {time.time() - t0:.1f}s", flush=True)
    return df


def build_features(hist_df: pd.DataFrame, hist_y: np.ndarray, target_df: pd.DataFrame) -> np.ndarray:
    global_priors = np.bincount(hist_y, minlength=K).astype(float)
    global_priors /= max(global_priors.sum(), 1.0)
    g_ldur = float(hist_df["ldur"].mean())
    g_pc = float(hist_df["psi_cpu"].mean())
    g_pm = float(hist_df["psi_mem"].mean())
    g_rc = float(hist_df["req_cpu"].mean())
    g_rm = float(hist_df["req_mem"].mean())

    tmp = hist_df[["collection_id", "user_str", "logic_str", "ul_str", "ulr_str", "req_cpu", "req_mem", "psi_cpu", "psi_mem", "ldur"]].copy()
    for c in range(K):
        tmp[f"c{c}"] = (hist_y == c).astype(float)

    def agg_stats(col_name: str, alpha: float):
        grp = tmp.groupby(col_name, sort=False)
        cnt = grp["ldur"].count()
        agg = grp[["ldur", "psi_cpu", "psi_mem", "req_cpu", "req_mem", "c0", "c1", "c2", "c3"]].mean()
        n = cnt.to_numpy(float)
        w = n / (n + alpha)
        out = pd.DataFrame(index=agg.index)
        out["ldur_mean"] = w * agg["ldur"] + (1 - w) * g_ldur
        out["pc_mean"] = w * agg["psi_cpu"] + (1 - w) * g_pc
        out["pm_mean"] = w * agg["psi_mem"] + (1 - w) * g_pm
        out["rc_mean"] = w * agg["req_cpu"] + (1 - w) * g_rc
        out["rm_mean"] = w * agg["req_mem"] + (1 - w) * g_rm
        for c in range(K):
            out[f"p_c{c}"] = (cnt * agg[f"c{c}"] + alpha * global_priors[c]) / (n + alpha)
        return out

    u_tbl = agg_stats("user_str", 6.0)
    l_tbl = agg_stats("logic_str", 4.0)
    ul_tbl = agg_stats("ul_str", 3.0)
    ulr_tbl = agg_stats("ulr_str", 2.0)
    cid_tbl = agg_stats("collection_id", 2.0)
    def_v = np.array([g_ldur, g_pc, g_pm, g_rc, g_rm, *global_priors], float)

    def lookup(keys: pd.Series, tbl: pd.DataFrame, fallback: np.ndarray | None = None) -> np.ndarray:
        arr = tbl.reindex(keys.values).to_numpy(float)
        mask = np.isnan(arr[:, 0])
        if mask.any():
            arr[mask] = def_v if fallback is None else fallback[mask]
        return arr

    u_arr = lookup(target_df["user_str"], u_tbl)
    l_arr = lookup(target_df["logic_str"], l_tbl, fallback=u_arr)
    ul_arr = lookup(target_df["ul_str"], ul_tbl, fallback=l_arr)
    ulr_arr = lookup(target_df["ulr_str"], ulr_tbl, fallback=ul_arr)
    cid_arr = lookup(target_df["collection_id"], cid_tbl, fallback=ulr_arr)

    ang = 2.0 * np.pi * target_df["arrival"].to_numpy(float) / 86400.0
    rc = target_df["req_cpu"].to_numpy(float)
    rm = target_df["req_mem"].to_numpy(float)

    j_ld = np.where(np.isnan(target_df["jdone_ldur"]), cid_arr[:, 0], target_df["jdone_ldur"])
    j_pc = np.where(np.isnan(target_df["jdone_pc"]), cid_arr[:, 1], target_df["jdone_pc"])
    j_pm = np.where(np.isnan(target_df["jdone_pm"]), cid_arr[:, 2], target_df["jdone_pm"])
    l_ld = np.where(np.isnan(target_df["ldone_ldur"]), ulr_arr[:, 0], target_df["ldone_ldur"])
    l_pc = np.where(np.isnan(target_df["ldone_pc"]), ulr_arr[:, 1], target_df["ldone_pc"])
    l_pm = np.where(np.isnan(target_df["ldone_pm"]), ulr_arr[:, 2], target_df["ldone_pm"])

    X = np.column_stack([
        np.log(rc), np.log(rm), np.log(rc / np.maximum(rm, 1e-6)),
        target_df["priority_raw"].to_numpy(float),
        np.eye(5)[target_df["tier"].to_numpy(int)],
        np.eye(4)[target_df["sched"].to_numpy(int)],
        np.eye(4)[target_df["vert_scale"].to_numpy(int)],
        target_df["has_parent"].to_numpy(float),
        target_df["in_alloc"].to_numpy(float),
        target_df["is_batch"].to_numpy(float),
        np.sin(ang), np.cos(ang),
        np.log1p(target_df["job_idx_so_far"].to_numpy(float)),
        np.log1p(target_df["job_dt_first"].to_numpy(float)),
        np.log1p(target_df["job_dt_prev"].to_numpy(float)),
        np.log1p(target_df["logic_idx_so_far"].to_numpy(float)),
        np.log1p(target_df["logic_dt_prev"].to_numpy(float)),
        np.log1p(target_df["jdone_cnt"].to_numpy(float)),
        np.log1p(target_df["jdone_run"].to_numpy(float)),
        j_ld, j_pc, j_pm,
        np.log1p(target_df["ldone_cnt"].to_numpy(float)),
        np.log1p(target_df["ldone_run"].to_numpy(float)),
        l_ld, l_pc, l_pm,
        u_arr, l_arr, ul_arr, ulr_arr, cid_arr,
    ])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def eval_pair(df: pd.DataFrame, pair_id: int) -> dict:
    # Fit KMeans(4) on ALL causal prior days (0..pair_id) for maximum stability
    all_prior = df[df["day_idx"] <= pair_id]
    d2 = df[df["day_idx"] == pair_id + 1]
    F_tr = footprint_df(all_prior)
    sc = StandardScaler().fit(F_tr)
    km = KMeans(K, n_init=10, random_state=42).fit(sc.transform(F_tr))
    key = [np.mean(F_tr[km.labels_ == c, 0] + F_tr[km.labels_ == c, 2]) for c in range(K)]
    remap = np.argsort(np.argsort(key))
    y_all_prior = remap[km.labels_]
    y2 = remap[km.predict(sc.transform(footprint_df(d2)))]

    # Train on recent 6 days [max(1, pair_id-5) .. pair_id], each encoded from ALL days < d!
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

    probs = {}
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, C=0.5))
    lr.fit(X_tr, y_tr)
    probs["LR"] = lr.predict_proba(X_te)

    # Shallow regularized GBDTs so they generalize across weekend->Monday drift
    lgbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, num_leaves=15,
                              min_child_samples=120, reg_lambda=10.0, colsample_bytree=0.75,
                              subsample=0.8, n_jobs=-1, random_state=42, verbose=-1)
    lgbm.fit(X_tr, y_tr)
    probs["LGBM"] = lgbm.predict_proba(X_te)

    xgbc = xgb.XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, min_child_weight=50,
                             reg_lambda=10.0, subsample=0.8, colsample_bytree=0.75, n_jobs=-1,
                             random_state=42, eval_metric="mlogloss")
    xgbc.fit(X_tr, y_tr)
    probs["XGB"] = xgbc.predict_proba(X_te)

    cb = CatBoostClassifier(iterations=600, learning_rate=0.05, depth=4, l2_leaf_reg=15.0,
                            thread_count=-1, random_seed=42, verbose=0)
    cb.fit(X_tr, y_tr)
    probs["CatBoost"] = cb.predict_proba(X_te)

    probs["Ensemble"] = (probs["LR"] + probs["LGBM"] + probs["XGB"] + probs["CatBoost"]) / 4.0

    res = {"pair_id": pair_id}
    for name, pr in probs.items():
        p = np.argmax(pr, axis=1)
        res[name] = {
            "acc": float(accuracy_score(y2, p)),
            "macro_f1": float(f1_score(y2, p, average="macro")),
            "bal_acc": float(balanced_accuracy_score(y2, p)),
        }
    return res


def main():
    df = pickle.load(open(CACHE_PKL, "rb"))
    df = add_causal_features(df)
    pilot_ids = [5, 10, 15, 20, 25]
    all_res = []
    for pid in pilot_ids:
        t0 = time.time()
        r = eval_pair(df, pid)
        all_res.append(r)
        line = " | ".join(f"{m}:{r[m]['acc']*100:.1f}%" for m in ["LR", "LGBM", "XGB", "CatBoost", "Ensemble"])
        print(f"pair {pid:2d} ({time.time()-t0:.1f}s) -> {line}", flush=True)

    print("\n=== MEAN OVER 5 PILOT PAIRS (FULL HISTORY + ULR + CID + SHALLOW GBDT) ===", flush=True)
    for m in ["LR", "LGBM", "XGB", "CatBoost", "Ensemble"]:
        acc = np.mean([r[m]["acc"] for r in all_res]) * 100
        f1 = np.mean([r[m]["macro_f1"] for r in all_res]) * 100
        print(f"  {m:10s}: acc={acc:.2f}%  macro_f1={f1:.2f}%")
    json.dump(all_res, open(BASE / "pilot_ml_v3_results.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
