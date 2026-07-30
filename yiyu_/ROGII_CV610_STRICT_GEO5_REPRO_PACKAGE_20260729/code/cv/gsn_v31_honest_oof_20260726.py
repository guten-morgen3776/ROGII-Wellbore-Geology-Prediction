#!/usr/bin/env python3
"""Honest geo_kmeans 5-fold OOF for GSN wody v3.1 checkpoints (inference only).

Clone of the honest GSN OOF path in cv/oof_exp265_blend_geo_kmeans_20260723.py
(build_gs_oof), with weights swapped to the kaggle_infer_v3.1 bundle:
  /root/rogii/teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1/weights/fold_{k}_best.pth
Fold-k validation wells (geo_kmeans_5fold.csv) are predicted with fold_k_best.pth,
identical protocol: future_only_unknown_segment + private_safe, decode=argmin,
batch_size=1, drift = pred_tvt - last known TVT_input.

Outputs (NEW dir): /root/rogii/OOF/gsn_v31_honest_oof_geo5_20260726/
  fold_{k}_pred.parquet, gsn_v31_d.npy (canonical Xy row order, 3,783,989 rows),
  meta.json, SUMMARY.json

Run: /usr/local/bin/python3 cv/gsn_v31_honest_oof_20260726.py --devices 0,1,2,3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path("/root/rogii")
FOLD_CSV = ROOT / "OOF/geo_kmeans_5fold.csv"
XY = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache/Xy.parquet"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction"
GS_WEIGHTS = ROOT / "teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1/weights"
OUT_DIR = ROOT / "OOF/gsn_v31_honest_oof_geo5_20260726"
GSN_D_REF = ROOT / "OOF/OOF_exp265/gsn_d.npy"
CANON = ROOT / "experiments/repro_1086"

# CPU budget: <=60 new cores. 4 concurrent fold jobs x 14 dataloader workers = 56.
os.environ.setdefault("ROGII_GS_NUM_WORKERS", "14")


def diagnose(wells: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    rmse = float(np.sqrt(np.mean(err * err)))
    df = pd.DataFrame({"well": wells, "e2": err * err})
    mw = float(np.sqrt(df.groupby("well")["e2"].mean()).mean())
    return {"rmse": rmse, "mean_per_well_rmse": mw}


def load_fold_map() -> dict[str, int]:
    fm = pd.read_csv(FOLD_CSV)
    return {str(r.well_id): int(r.fold) for r in fm.itertuples(index=False)}


def _setup_gs():
    code = ROOT / "teammate_wody/rogii_wody/ROGII"
    sys.path.insert(0, str(ROOT / "cv"))
    sys.path.insert(0, str(code))
    from physical_typewell_cv_patch import install_fixed_fold_splits

    install_fixed_fold_splits(FOLD_CSV)
    from config.cnn_sdf_config import Config
    from src.dataset import WellboreSDFDataset, list_well_cv_splits
    from src.infer import _build_submission_rows, _decode_tvt_to_original
    from src.model import GeoSteerNet
    from src.seed import seed_everything

    Config.TRAIN_DIR = DATA / "train"
    Config.TEST_DIR = DATA / "test"
    Config.CV_SPLIT_STRATEGY = "typewell_group"
    return {
        "Config": Config,
        "WellboreSDFDataset": WellboreSDFDataset,
        "list_well_cv_splits": list_well_cv_splits,
        "decode": _decode_tvt_to_original,
        "submit_rows": _build_submission_rows,
        "GeoSteerNet": GeoSteerNet,
        "seed_everything": seed_everything,
    }


def _batch_item(batch: dict, i: int) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v[i : i + 1]
        elif isinstance(v, (list, tuple)):
            out[k] = v[i : i + 1]
        else:
            out[k] = v
    return out


def run_gs_fold(fold: int, device: str, batch_size: int = 1) -> pd.DataFrame:
    gs = _setup_gs()
    Config = gs["Config"]
    Config.DEVICE = device
    gs["seed_everything"]()

    well_files = sorted(Config.TRAIN_DIR.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    splits = gs["list_well_cv_splits"](well_files, train_dir=Config.TRAIN_DIR)
    _, va_idx = splits[fold]
    val_files = [well_files[i] for i in va_idx]

    fmap = load_fold_map()
    got = {p.name.split("__")[0] for p in val_files}
    expect = {w for w, f in fmap.items() if f == fold}
    if got != expect:
        raise RuntimeError(
            f"fold{fold} val mismatch: got={len(got)} expect={len(expect)} "
            f"inter={len(got & expect)}"
        )

    ckpt = GS_WEIGHTS / f"fold_{fold}_best.pth"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model = gs["GeoSteerNet"]().to(device)
    model.output_type = ["inference"]
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    ds = gs["WellboreSDFDataset"](well_files=val_files, is_train=False)
    nw = int(os.environ.get("ROGII_GS_NUM_WORKERS", "14") or "14")
    loader_kw = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=device.startswith("cuda"),
    )
    if nw > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 4
    loader = DataLoader(ds, **loader_kw)

    rows_all: list[dict] = []
    csv_cache: dict[str, pd.DataFrame] = {}
    file_i = 0
    use_amp = device.startswith("cuda")

    for batch in loader:
        bsz = int(batch["h_ps"].shape[0])
        batch_dev = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            out = model(batch_dev)
        sdf_np = out["sdf"].float().cpu().numpy()
        seg_np = out["seg"].float().cpu().numpy()

        for bi in range(bsz):
            wf = val_files[file_i]
            file_i += 1
            well_name = wf.name.split("__")[0]
            if well_name not in csv_cache:
                csv_cache[well_name] = pd.read_csv(wf)
            df = csv_cache[well_name]
            one_cpu = {
                k: (v.cpu() if torch.is_tensor(v) else v)
                for k, v in _batch_item(batch, bi).items()
            }
            pred_tvt = gs["decode"](
                one_cpu, sdf_np[bi, 0], seg_np[bi, 0], df, decode="argmin"
            )
            rows = gs["submit_rows"](well_name, df, pred_tvt)
            known = pd.to_numeric(df["TVT_input"], errors="coerce").dropna()
            last_tvt = float(known.iloc[-1]) if len(known) else 0.0
            for r in rows:
                r["drift"] = float(r["tvt"]) - last_tvt
                r["fold"] = fold
            rows_all.extend(rows)

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return pd.DataFrame(rows_all)


def _gs_fold_worker(fold: int, gpu_index: str) -> tuple[int, str, float]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    t0 = time.time()
    part = OUT_DIR / f"fold_{fold}_pred.parquet"
    pred = run_gs_fold(fold, device="cuda:0", batch_size=1)
    wells = {sid.rsplit("_", 1)[0] for sid in pred["id"].astype(str)}
    fmap = load_fold_map()
    wrong = sum(1 for w in wells if fmap.get(w) != fold)
    if wrong:
        raise RuntimeError(f"fold{fold} has {wrong} wells with wrong fold map")
    pred.to_parquet(part, index=False)
    return fold, str(part), time.time() - t0


def build_oof(devices: list[str], force: bool = False) -> np.ndarray:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    xy = pd.read_parquet(XY, columns=["id", "well", "target"])
    id_to_pos = {str(i): k for k, i in enumerate(xy["id"].astype(str))}
    oof_path = OUT_DIR / "gsn_v31_d.npy"
    meta_path = OUT_DIR / "meta.json"

    if oof_path.exists() and meta_path.exists() and not force:
        print(f"[gs-v31] reuse {oof_path}", flush=True)
        return np.load(oof_path).astype(np.float64)

    gpu_ids = [d.split(":")[1] if d.startswith("cuda:") else d for d in devices] or ["0"]

    pending = []
    for fold in range(5):
        part = OUT_DIR / f"fold_{fold}_pred.parquet"
        if part.exists() and not force:
            print(f"[gs-v31] reuse fold{fold} n={len(pd.read_parquet(part))}", flush=True)
        else:
            pending.append(fold)

    if pending:
        print(f"[gs-v31] parallel folds={pending} gpus={gpu_ids} weights={GS_WEIGHTS}", flush=True)
        i = 0
        while i < len(pending):
            wave = pending[i : i + len(gpu_ids)]
            with ProcessPoolExecutor(max_workers=len(wave)) as ex:
                futs = [
                    ex.submit(_gs_fold_worker, fold, gpu_ids[j % len(gpu_ids)])
                    for j, fold in enumerate(wave)
                ]
                for fut in as_completed(futs):
                    fold, path, el = fut.result()
                    print(f"[gs-v31] fold{fold} wrote {path} ({el:.0f}s)", flush=True)
            i += len(gpu_ids)

    fold_metas = []
    for fold in range(5):
        pred = pd.read_parquet(OUT_DIR / f"fold_{fold}_pred.parquet")
        m = pred.merge(xy, on="id", how="inner")
        met = diagnose(
            m["well"].astype(str).to_numpy(),
            m["target"].to_numpy(np.float64),
            m["drift"].to_numpy(np.float64),
        )
        fold_metas.append({"fold": fold, "n_rows": int(len(pred)), "n_aligned": int(len(m)), **met})
        print(f"[gs-v31] fold{fold} xy-rmse={met['rmse']:.4f}", flush=True)

    oof = np.full(len(xy), np.nan, dtype=np.float64)
    for fold in range(5):
        pred = pd.read_parquet(OUT_DIR / f"fold_{fold}_pred.parquet")
        for sid, drift in zip(pred["id"].astype(str), pred["drift"].to_numpy(np.float64)):
            pos = id_to_pos.get(sid)
            if pos is not None:
                oof[pos] = drift
    miss = int(np.isnan(oof).sum())
    if miss:
        raise RuntimeError(f"GSN v3.1 OOF missing {miss} Xy rows")
    overall = diagnose(xy["well"].astype(str).to_numpy(), xy["target"].to_numpy(np.float64), oof)
    np.save(oof_path, oof.astype(np.float32))
    meta = {
        "protocol": "geo_kmeans_5fold + future_only_unknown_segment + private_safe",
        "weights": str(GS_WEIGHTS),
        "weights_manifest": str(GS_WEIGHTS.parent / "manifest.json"),
        "fold_map": str(FOLD_CSV),
        "decode": "argmin",
        "overall": overall,
        "folds": fold_metas,
        "missing_rows": miss,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print("[gs-v31] overall", overall, flush=True)
    return oof


def summarize(oof: np.ndarray) -> dict:
    truth = np.load(CANON / "truth.npy").astype(np.float64)
    wells = np.load(CANON / "wells.npy", allow_pickle=True).astype(str)
    folds = np.load(CANON / "folds.npy").astype(np.int64)
    assert len(oof) == len(truth) == 3_783_989, f"canonical shape mismatch: {len(oof)}"
    assert np.isfinite(oof).all(), "non-finite values in gsn_v31_d"

    gsn_d = np.load(GSN_D_REF).astype(np.float64)
    avg = 0.5 * gsn_d + 0.5 * oof

    solo = diagnose(wells, truth, oof)
    gsn_old = diagnose(wells, truth, gsn_d)
    avg_cv = diagnose(wells, truth, avg)
    corr = float(np.corrcoef(oof, gsn_d)[0, 1])

    per_fold = []
    for f in range(5):
        m = folds == f
        per_fold.append(
            {
                "fold": f,
                "rmse_v31": float(np.sqrt(np.mean((oof[m] - truth[m]) ** 2))),
                "rmse_gsn_d": float(np.sqrt(np.mean((gsn_d[m] - truth[m]) ** 2))),
                "rmse_avg5050": float(np.sqrt(np.mean((avg[m] - truth[m]) ** 2))),
            }
        )

    summary = {
        "arm": "gsn_v31_d (wody kaggle_infer_v3.1 checkpoints, honest geo_kmeans 5-fold OOF)",
        "protocol": "geo_kmeans_5fold + future_only_unknown_segment + private_safe",
        "weights": str(GS_WEIGHTS),
        "fold_map": str(FOLD_CSV),
        "n_rows": int(len(oof)),
        "solo_cv": solo,
        "gsn_d_reference_cv": gsn_old,
        "avg5050_gsn_d_cv": avg_cv,
        "pearson_vs_gsn_d": corr,
        "per_fold": per_fold,
        "paths": {
            "gsn_v31_d": str(OUT_DIR / "gsn_v31_d.npy"),
            "gsn_d_ref": str(GSN_D_REF),
            "fold_parquets": str(OUT_DIR / "fold_{k}_pred.parquet"),
        },
    }
    (OUT_DIR / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="0,1,2,3", help="comma-separated GPU ids")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        oof = np.load(OUT_DIR / "gsn_v31_d.npy").astype(np.float64)
    else:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
        oof = build_oof(devices, force=args.force)
    summarize(oof)


if __name__ == "__main__":
    main()
