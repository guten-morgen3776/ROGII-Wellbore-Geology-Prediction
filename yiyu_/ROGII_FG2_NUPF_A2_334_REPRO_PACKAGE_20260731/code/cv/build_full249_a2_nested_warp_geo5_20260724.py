#!/usr/bin/env python3
"""Launch / assemble outer5×inner4 nested WARP path drifts for A2.

Uses patched train_ema.py --fold <inner> --also-exclude-fold <outer>.
Predictions are absolute TVT; converted to drift via well last_tvt from cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
WARP_PKG = ROOT / "teammate_warp_exp207/exp207_warp_raw_train/EXP/exp207"
WARP_PY = Path("/usr/local/bin/python3")
if not WARP_PY.exists():
    WARP_PY = ROOT / ".venv_gbdt/bin/python"
CACHE = OOF / "warp_exp207/gr_features_cache.pkl"
GLOBAL_DRIFT = OOF / "OOF_exp265/warp_d.npy"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
FOLD_MAP = OOF / "geo_kmeans_5fold.csv"
DEFAULT_OUT = OOF / "full249_whs_a2_nested_paths_geo5_20260724"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def launch(args: argparse.Namespace) -> None:
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    warp_out = out / "warp_runs"
    warp_out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    if not CACHE.exists():
        raise SystemExit(f"missing WARP cache {CACHE}")

    jobs = []
    for outer in range(5):
        for inner in range(5):
            if inner == outer:
                continue
            jobs.append((outer, inner))

    # Round-robin GPUs (default single GPU 0).
    gpus = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    if not gpus:
        gpus = [0]

    procs: list[subprocess.Popen] = []
    meta = []
    for idx, (outer, inner) in enumerate(jobs):
        gpu = gpus[idx % len(gpus)]
        tag = f"outer{outer}_inner{inner}"
        log = out / "logs" / f"warp_{tag}.log"
        env = os.environ.copy()
        env["ROGII_WARP_CACHE"] = str(CACHE)
        env["ROGII_WARP_OUT"] = str(warp_out)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["OMP_NUM_THREADS"] = "1"
        env["ROGII_WARP_NUM_WORKERS"] = str(args.num_workers)
        env["ROGII_WARP_PREFETCH"] = "4"
        cmd = [
            str(WARP_PY), "-u", str(WARP_PKG / "train_ema.py"),
            "--fold", str(inner),
            "--also-exclude-fold", str(outer),
            "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--decay", "0.999",
            "--batch", str(args.batch),
        ]
        # Bound concurrency to number of GPUs.
        while sum(1 for p in procs if p.poll() is None) >= len(gpus):
            time.sleep(5)
        print(f"[warp-nested] launch {tag} gpu={gpu}", flush=True)
        with open(log, "w") as fh:
            p = subprocess.Popen(cmd, cwd=str(WARP_PKG), env=env, stdout=fh, stderr=subprocess.STDOUT)
        procs.append(p)
        meta.append({"outer": outer, "inner": inner, "gpu": gpu, "pid": p.pid, "log": str(log)})
        (out / "warp_launch_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    rc = 0
    for p, m in zip(procs, meta):
        code = p.wait()
        m["returncode"] = code
        print(f"[warp-nested] finished outer{m['outer']} inner{m['inner']} rc={code}", flush=True)
        if code != 0:
            rc = code
    (out / "warp_launch_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if rc != 0:
        raise SystemExit(rc)


def assemble(args: argparse.Namespace) -> None:
    out = args.out_dir
    warp_out = out / "warp_runs"
    wells = joblib.load(CACHE)
    by = {w["wid"]: w for w in wells}
    canon = pd.read_parquet(CANON, columns=["id", "well", "fold"])
    n = len(canon)
    global_drift = np.load(GLOBAL_DRIFT).astype(np.float64)
    if global_drift.shape != (n,):
        raise RuntimeError("warp global drift shape mismatch")
    fm = canon["fold"].to_numpy(np.int8)
    # Map canonical rows -> well and offset within well unknown segment.
    well_ids = canon["well"].astype(str).to_numpy()
    # Build per-well row slices on canonical frame.
    slices = {}
    start = 0
    for wid, g in pd.Series(well_ids).groupby(well_ids, sort=False):
        end = start + len(g)
        slices[str(wid)] = (start, end)
        start = end
    if start != n:
        raise RuntimeError("canonical well coverage mismatch")

    nested = np.full((5, n), np.nan, np.float64)
    for outer in range(5):
        nested[outer, fm == outer] = global_drift[fm == outer]
        for inner in range(5):
            if inner == outer:
                continue
            tag = f"outer{outer}_inner{inner}"
            pack_path = warp_out / f"oof_raw_{tag}.npz"
            if not pack_path.exists():
                raise FileNotFoundError(pack_path)
            pack = np.load(pack_path, allow_pickle=True)
            wids = pack["wid"].astype(str)
            pred_abs = pack["pred"].astype(np.float64)
            counts = pack["n"].astype(np.int64)
            cursor = 0
            for wid, cnt in zip(wids, counts):
                w = by[wid]
                last = float(w["last_tvt"])
                seg = pred_abs[cursor: cursor + int(cnt)] - last
                cursor += int(cnt)
                s, e = slices[wid]
                if e - s != int(cnt):
                    raise RuntimeError(f"{tag} {wid}: length mismatch {e-s} vs {cnt}")
                if int(w["fold"]) != inner:
                    raise RuntimeError(f"{tag} {wid}: fold gate")
                nested[outer, s:e] = seg
            if cursor != len(pred_abs):
                raise RuntimeError(f"{tag}: pred cursor mismatch")
        if not np.isfinite(nested[outer]).all():
            raise RuntimeError(f"outer{outer}: NaNs in nested WARP")

    np.save(out / "warp_nested_by_outer.npy", nested.astype(np.float32))
    report = {
        "protocol": "nested_outer5_inner4_warp_path",
        "epochs": args.epochs,
        "patience": args.patience,
        "artifact": str(out / "warp_nested_by_outer.npy"),
        "sha256": sha256(out / "warp_nested_by_outer.npy"),
        "fold_sha256": sha256(FOLD_MAP),
    }
    (out / "SUMMARY_warp_nested.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cmd", choices=("launch", "assemble", "launch_and_assemble"), default="launch_and_assemble")
    ap.add_argument("--gpus", type=str, default="0", help="comma-separated GPU ids")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=16)
    args = ap.parse_args()
    if args.cmd in ("launch", "launch_and_assemble"):
        launch(args)
    if args.cmd in ("assemble", "launch_and_assemble"):
        assemble(args)


if __name__ == "__main__":
    main()
