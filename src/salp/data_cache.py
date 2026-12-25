"""One-time local download & cache of Google Borg 2019 (clusterdata_2019_a, 31 days) from Google Drive."""
import concurrent.futures
import json
import os
import pickle
import shutil
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import requests

TOKEN_FILE = Path(os.path.expandvars(r"%USERPROFILE%\.kaggle\gdrive_token.json"))
OUT_DIR = Path(r"C:\Users\umert\.gemini\antigravity\brain\b4430684-c56f-4943-ab2b-22ce3dc8977c\scratch\salp\local_ml\cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PKL = OUT_DIR / "borg_2019_31d_raw.pkl"
DRIVE_FOLDER_ID = "1VZ0Y0Yiz4IEGoONlfzTf1PmpQoCUavge"

T0_US = 600_000_000
DAY_US = 86_400_000_000
N_DAYS = 31
N_IE_SHARDS = 80
N_IU_SHARDS = 160
MAX_TASKS_PER_DAY = 40000

_DRIVE_STATE = {"access_token": None, "expires": 0.0, "files": None, "lock": threading.Lock()}


def _get_drive_headers() -> dict:
    with _DRIVE_STATE["lock"]:
        if _DRIVE_STATE["access_token"] and time.time() < _DRIVE_STATE["expires"] - 60:
            return {"Authorization": f"Bearer {_DRIVE_STATE['access_token']}"}
        tok = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
        body = urllib.parse.urlencode({
            "client_id": tok["client_id"],
            "client_secret": tok["client_secret"],
            "refresh_token": tok["refresh_token"],
            "grant_type": "refresh_token",
        }).encode()
        req = urllib.request.Request("https://oauth2.googleapis.com/token", data=body, method="POST")
        res = json.loads(urllib.request.urlopen(req, timeout=30).read())
        _DRIVE_STATE["access_token"] = res["access_token"]
        _DRIVE_STATE["expires"] = time.time() + int(res.get("expires_in", 3600))
        return {"Authorization": f"Bearer {_DRIVE_STATE['access_token']}"}


def _build_drive_index() -> dict:
    files, page_token = {}, None
    q = f"'{DRIVE_FOLDER_ID}' in parents and trashed = false"
    while True:
        params = {"q": q, "fields": "nextPageToken,files(id,name,size)", "pageSize": 1000}
        if page_token:
            params["pageToken"] = page_token
        url = "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers=_get_drive_headers())
        data = json.loads(urllib.request.urlopen(req, timeout=60).read())
        for f in data.get("files", []):
            files[f["name"]] = (f["id"], int(f.get("size", 0)))
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return files


def _dl_parquet(prefix: str, idx: int, columns: list[str]) -> pd.DataFrame:
    fname = f"{prefix}-{idx:012d}.parquet.gz"
    shard_dir = OUT_DIR / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    dest = shard_dir / fname
    expected_sz = _DRIVE_STATE["files"].get(fname, (None, 0))[1]
    if dest.exists() and dest.stat().st_size > 0 and (expected_sz == 0 or dest.stat().st_size == expected_sz):
        return pd.read_parquet(dest, columns=columns)
    tmp = shard_dir / f"part_{fname}"
    gcs_url = f"https://storage.googleapis.com/clusterdata_2019_a/{fname}"
    fid = _DRIVE_STATE["files"].get(fname, (None, 0))[0]
    drive_url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media" if fid else None
    for attempt in range(4):
        try:
            url = gcs_url if attempt < 2 or not drive_url else drive_url
            hdrs = {} if url == gcs_url else _get_drive_headers()
            with requests.get(url, headers=hdrs, stream=True, timeout=(15, 30)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            shutil.move(str(tmp), str(dest))
            return pd.read_parquet(dest, columns=columns)
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return pd.DataFrame(columns=columns)


def main():
    if CACHE_PKL.exists():
        print("Cache already exists:", CACHE_PKL)
        return
    t0 = time.time()
    max_us = T0_US + N_DAYS * DAY_US
    _DRIVE_STATE["files"] = _build_drive_index()
    print(f"Indexed {len(_DRIVE_STATE['files'])} files in Google Drive", flush=True)

    def load_ce(i):
        cols = [
            "time", "collection_id", "collection_type", "user",
            "collection_logical_name", "parent_collection_id", "alloc_collection_id",
            "vertical_scaling", "scheduler",
        ]
        df = _dl_parquet("collection_events", i, cols)
        df = df[(df["collection_type"] == 0) & (df["time"] <= max_us)]
        return df.drop_duplicates("collection_id")

    print("Downloading 25 collection_events shards...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        ce_df = pd.concat(list(ex.map(load_ce, range(25))), ignore_index=True).drop_duplicates("collection_id")
    ce_meta = ce_df.set_index("collection_id")[
        ["user", "collection_logical_name", "parent_collection_id", "alloc_collection_id", "vertical_scaling", "scheduler"]
    ]
    del ce_df
    print(f"  collection_events mapped: {len(ce_meta)} jobs in {time.time() - t0:.1f}s", flush=True)

    def load_ie(i):
        df = _dl_parquet(
            "instance_events", i,
            ["time", "type", "collection_id", "instance_index", "scheduling_class", "collection_type", "priority", "resource_request"],
        )
        df = df[(df["collection_type"] == 0) & (df["time"] >= T0_US) & (df["time"] <= max_us)]
        if df.empty:
            return df
        rr = df["resource_request"].tolist()
        df = df.drop(columns=["resource_request", "collection_type"]).copy()
        df["req_cpu"] = [float(x["cpus"]) if isinstance(x, dict) and x.get("cpus") is not None else np.nan for x in rr]
        df["req_mem"] = [float(x["memory"]) if isinstance(x, dict) and x.get("memory") is not None else np.nan for x in rr]
        return df

    ts = time.time()
    print(f"Downloading {N_IE_SHARDS} instance_events shards...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        ie_df = pd.concat(list(ex.map(load_ie, range(N_IE_SHARDS))), ignore_index=True)
    print(f"  instance_events rows: {len(ie_df)} in {time.time() - ts:.1f}s", flush=True)

    starts = ie_df[ie_df["type"].isin([0, 3])].sort_values("time").drop_duplicates(["collection_id", "instance_index"], keep="first")
    starts = starts[(starts["req_cpu"] > 1e-6) & (starts["req_mem"] > 1e-6) & (starts["req_cpu"] <= 1.0) & (starts["req_mem"] <= 1.0)]
    ends = ie_df[ie_df["type"].isin([4, 5, 6, 7, 8])].sort_values("time").drop_duplicates(["collection_id", "instance_index"], keep="first")
    del ie_df

    tasks = starts.merge(
        ends[["collection_id", "instance_index", "time"]].rename(columns={"time": "end_time"}),
        on=["collection_id", "instance_index"],
        how="inner",
    )
    tasks["dur"] = (tasks["end_time"] - tasks["time"]) / 1e6
    tasks = tasks[(tasks["dur"] >= 5.0) & (tasks["dur"] <= 72000.0)].copy()

    task_cids = set(tasks["collection_id"].to_numpy())
    task_keys = set(zip(tasks["collection_id"].to_numpy(), tasks["instance_index"].to_numpy()))

    def load_iu(i):
        df = _dl_parquet("instance_usage", i, ["start_time", "collection_id", "instance_index", "average_usage"])
        df = df[(df["start_time"] >= T0_US) & (df["start_time"] <= max_us) & (df["collection_id"].isin(task_cids))]
        if df.empty:
            return pd.DataFrame(columns=["collection_id", "instance_index", "use_cpu", "use_mem"])
        mask = [k in task_keys for k in zip(df["collection_id"].to_numpy(), df["instance_index"].to_numpy())]
        df = df[mask]
        if df.empty:
            return pd.DataFrame(columns=["collection_id", "instance_index", "use_cpu", "use_mem"])
        au = df["average_usage"].tolist()
        return pd.DataFrame({
            "collection_id": df["collection_id"].to_numpy(),
            "instance_index": df["instance_index"].to_numpy(),
            "use_cpu": [float(x["cpus"]) if isinstance(x, dict) and x.get("cpus") is not None else np.nan for x in au],
            "use_mem": [float(x["memory"]) if isinstance(x, dict) and x.get("memory") is not None else np.nan for x in au],
        }).dropna()

    ts = time.time()
    print(f"Downloading {N_IU_SHARDS} instance_usage shards...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        iu_df = pd.concat(list(ex.map(load_iu, range(N_IU_SHARDS))), ignore_index=True)
    iu_agg = iu_df.groupby(["collection_id", "instance_index"], as_index=False)[["use_cpu", "use_mem"]].mean()
    del iu_df
    print(f"  instance_usage matched tasks: {len(iu_agg)} in {time.time() - ts:.1f}s", flush=True)

    tasks = tasks.merge(iu_agg, on=["collection_id", "instance_index"], how="inner")
    tasks = tasks.merge(ce_meta, on="collection_id", how="left")
    tasks["user_str"] = tasks["user"].fillna("unknown").astype(str)
    tasks["logic_str"] = tasks["collection_logical_name"].fillna(tasks["user_str"]).astype(str)
    tasks["has_parent"] = (tasks["parent_collection_id"].fillna(0) != 0).astype(np.float32)
    tasks["in_alloc"] = (tasks["alloc_collection_id"].fillna(0) != 0).astype(np.float32)
    tasks["vert_scale"] = np.clip(tasks["vertical_scaling"].fillna(0).astype(int), 0, 3).astype(np.int8)
    tasks["is_batch"] = (tasks["scheduler"].fillna(0) == 1).astype(np.float32)
    tasks["day_idx"] = ((tasks["time"] - T0_US) // DAY_US).astype(np.int16)
    tasks["arrival"] = (((tasks["time"] - T0_US) % DAY_US) / 1e6).astype(np.float32)
    tasks["psi_cpu"] = np.clip(tasks["use_cpu"] / tasks["req_cpu"], 0.02, 1.15).astype(np.float32)
    tasks["psi_mem"] = np.clip(tasks["use_mem"] / tasks["req_mem"], 0.02, 1.00).astype(np.float32)
    tasks["dur"] = np.clip(tasks["dur"], 30.0, 72000.0).astype(np.float32)
    tasks["sched"] = np.clip(tasks["scheduling_class"].fillna(0).astype(int), 0, 3).astype(np.int8)

    prio = tasks["priority"].fillna(0).astype(int).to_numpy()
    tier = np.zeros(len(prio), dtype=np.int8)
    tier[(prio >= 100) & (prio <= 115)] = 1
    tier[(prio >= 116) & (prio <= 119)] = 2
    tier[(prio >= 120) & (prio <= 359)] = 3
    tier[prio >= 360] = 4
    tasks["tier"] = tier
    tasks["priority_raw"] = prio.astype(np.float32)

    keep_cols = [
        "day_idx", "arrival", "collection_id", "instance_index", "user_str", "logic_str",
        "req_cpu", "req_mem", "psi_cpu", "psi_mem", "dur",
        "tier", "priority_raw", "sched", "vert_scale", "has_parent", "in_alloc", "is_batch",
    ]
    tasks = tasks[keep_cols].sort_values(["day_idx", "arrival"]).reset_index(drop=True)
    # Apply MAX_TASKS_PER_DAY per day
    tasks = tasks.groupby("day_idx", group_keys=False).head(MAX_TASKS_PER_DAY).reset_index(drop=True)

    with open(CACHE_PKL, "wb") as f:
        pickle.dump(tasks, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"SAVED LOCAL CACHE ({len(tasks)} rows, {CACHE_PKL.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
