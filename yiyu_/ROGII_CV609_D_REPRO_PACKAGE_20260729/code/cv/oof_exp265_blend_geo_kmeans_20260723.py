#!/usr/bin/env python3
"""OOF_exp265: geo_kmeans 4-arm convex blend (full249/warp/hmm/gsn).

Weights (teammate exp265):
  full249=0.40, WARP=0.05, HMM=0.15, GSN=0.40

protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
GSN Xy drift OOF is rebuilt with geo_kmeans fold map + OOF/geosteernet weights.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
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
OUT = ROOT / "OOF/OOF_exp265"
GS_WEIGHTS = ROOT / "OOF/geosteernet"
GS_OOF_DIR = OUT / "geosteernet_xy_oof_honest"

# Prefer honest full249 symlink; fall back to dated tree.
FULL249_CANDIDATES = [
    ROOT / "OOF/full249_geo5fold_current/oof/oof.npy",
    ROOT / "OOF/full249_geo5fold_current/models/oof.npy",
    ROOT / "OOF/full249/oof.npy",
]
WARP_DRIFT = ROOT / "OOF/warp_exp207/oof_drift.npy"
HMM_OOF = ROOT / "OOF/hmm_exp224/oof.npy"

W_F249, W_WARP, W_HMM, W_SDF = 0.40, 0.05, 0.15, 0.40


def diagnose(wells: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    rmse = float(np.sqrt(np.mean(err * err)))
    df = pd.DataFrame({"well": wells, "e2": err * err})
    mw = float(np.sqrt(df.groupby("well")["e2"].mean()).mean())
    return {"rmse": rmse, "mean_per_well_rmse": mw}


def load_fold_map() -> dict[str, int]:
    fm = pd.read_csv(FOLD_CSV)
    return {str(r.well_id): int(r.fold) for r in fm.itertuples(index=False)}


def resolve_full249() -> Path:
    for p in FULL249_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("full249 oof.npy not found under OOF/full249*")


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
    nw = int(os.environ.get("ROGII_GS_NUM_WORKERS", "16") or "16")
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


def _gs_fold_worker(fold: int, gpu_index: str) -> tuple[int, str]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    part = GS_OOF_DIR / f"fold_{fold}_pred.parquet"
    pred = run_gs_fold(fold, device="cuda:0", batch_size=1)
    wells = {sid.rsplit("_", 1)[0] for sid in pred["id"].astype(str)}
    fmap = load_fold_map()
    wrong = sum(1 for w in wells if fmap.get(w) != fold)
    if wrong:
        raise RuntimeError(f"fold{fold} has {wrong} wells with wrong fold map")
    pred.to_parquet(part, index=False)
    return fold, str(part)


def build_gs_oof(devices: list[str], force: bool = False) -> np.ndarray:
    GS_OOF_DIR.mkdir(parents=True, exist_ok=True)
    xy = pd.read_parquet(XY, columns=["id", "well", "target"])
    id_to_pos = {str(i): k for k, i in enumerate(xy["id"].astype(str))}
    oof_path = GS_OOF_DIR / "oof_drift.npy"
    meta_path = GS_OOF_DIR / "meta.json"

    if oof_path.exists() and meta_path.exists() and not force:
        print(f"[gs] reuse {oof_path}", flush=True)
        return np.load(oof_path).astype(np.float64)

    if force:
        for p in GS_OOF_DIR.glob("fold_*_pred.parquet"):
            p.unlink()

    gpu_ids = []
    for d in devices:
        if d.startswith("cuda:"):
            gpu_ids.append(d.split(":")[1])
        else:
            gpu_ids.append(d)
    if not gpu_ids:
        gpu_ids = ["0"]

    pending = []
    for fold in range(5):
        part = GS_OOF_DIR / f"fold_{fold}_pred.parquet"
        if part.exists() and not force:
            print(f"[gs] reuse fold{fold} n={len(pd.read_parquet(part))}", flush=True)
        else:
            pending.append(fold)

    if pending:
        print(f"[gs] parallel folds={pending} gpus={gpu_ids} weights={GS_WEIGHTS}", flush=True)
        i = 0
        while i < len(pending):
            wave = pending[i : i + len(gpu_ids)]
            with ProcessPoolExecutor(max_workers=len(wave)) as ex:
                futs = [
                    ex.submit(_gs_fold_worker, fold, gpu_ids[j % len(gpu_ids)])
                    for j, fold in enumerate(wave)
                ]
                for fut in as_completed(futs):
                    fold, path = fut.result()
                    print(f"[gs] fold{fold} wrote {path}", flush=True)
            i += len(gpu_ids)

    fold_metas = []
    for fold in range(5):
        pred = pd.read_parquet(GS_OOF_DIR / f"fold_{fold}_pred.parquet")
        m = pred.merge(xy, on="id", how="inner")
        met = diagnose(
            m["well"].astype(str).to_numpy(),
            m["target"].to_numpy(np.float64),
            m["drift"].to_numpy(np.float64),
        )
        fold_metas.append({"fold": fold, "n_rows": int(len(pred)), "n_aligned": int(len(m)), **met})
        print(f"[gs] fold{fold} xy-rmse={met['rmse']:.4f}", flush=True)

    oof = np.full(len(xy), np.nan, dtype=np.float64)
    for fold in range(5):
        pred = pd.read_parquet(GS_OOF_DIR / f"fold_{fold}_pred.parquet")
        for sid, drift in zip(pred["id"].astype(str), pred["drift"].to_numpy(np.float64)):
            pos = id_to_pos.get(sid)
            if pos is not None:
                oof[pos] = drift
    miss = int(np.isnan(oof).sum())
    if miss:
        raise RuntimeError(f"GSN OOF missing {miss} Xy rows")
    overall = diagnose(xy["well"].astype(str).to_numpy(), xy["target"].to_numpy(np.float64), oof)
    np.save(oof_path, oof.astype(np.float32))
    meta = {
        "protocol": "geo_kmeans_5fold + future_only_unknown_segment + private_safe",
        "weights": str(GS_WEIGHTS),
        "fold_map": str(FOLD_CSV),
        "decode": "argmin",
        "overall": overall,
        "folds": fold_metas,
        "missing_rows": miss,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    np.save(GS_WEIGHTS / "oof_drift_honest.npy", oof.astype(np.float32))
    (GS_WEIGHTS / "oof_drift_honest_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("[gs] overall", overall, flush=True)
    return oof


def blend_cv(gs_oof: np.ndarray) -> dict:
    xy = pd.read_parquet(XY, columns=["well", "target"])
    wells = xy["well"].astype(str).to_numpy()
    y = xy["target"].to_numpy(np.float64)
    fmap = load_fold_map()
    well_fold = np.array([fmap[w] for w in wells], dtype=np.int32)

    full_path = resolve_full249()
    full = np.load(full_path).astype(np.float64)
    hmm = np.load(HMM_OOF).astype(np.float64)
    warp = np.load(WARP_DRIFT).astype(np.float64)
    gs = gs_oof.astype(np.float64)

    for name, arr in [("full249", full), ("hmm", hmm), ("warp", warp), ("gsn", gs)]:
        if len(arr) != len(y):
            raise RuntimeError(f"{name} len {len(arr)} != Xy {len(y)}")

    assert abs(W_F249 + W_WARP + W_HMM + W_SDF - 1.0) < 1e-12
    blend = (W_F249 * full + W_WARP * warp + W_HMM * hmm + W_SDF * gs).astype(np.float64)

    arms = {
        "full249": full,
        "warp_exp207": warp,
        "hmm_exp224": hmm,
        "geosteernet": gs,
        "blend_exp265_wts": blend,
    }
    rows = []
    for name, arr in arms.items():
        met = diagnose(wells, y, arr)
        fold_rmses = []
        for f in range(5):
            m = well_fold == f
            fold_rmses.append(float(np.sqrt(np.mean((arr[m] - y[m]) ** 2))))
        rows.append(
            {
                "arm": name,
                "rmse": met["rmse"],
                "mean_per_well_rmse": met["mean_per_well_rmse"],
                **{f"fold{f}": fold_rmses[f] for f in range(5)},
            }
        )
        print(f"[{name}] rmse={met['rmse']:.4f} mean/well={met['mean_per_well_rmse']:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "blend_oof.npy", blend.astype(np.float32))
    np.save(OUT / "full249_d.npy", full.astype(np.float32))
    np.save(OUT / "warp_d.npy", warp.astype(np.float32))
    np.save(OUT / "hmm_d.npy", hmm.astype(np.float32))
    np.save(OUT / "gsn_d.npy", gs.astype(np.float32))
    pd.DataFrame(rows).to_csv(OUT / "arm_and_blend_cv.csv", index=False)

    names = list(arms.keys())
    corr = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            corr.loc[a, b] = float(np.corrcoef(arms[a], arms[b])[0, 1])
    corr.to_csv(OUT / "arm_corr.csv")

    summary = {
        "protocol": "geo_kmeans_5fold + future_only_unknown_segment + private_safe",
        "weights": {"full249": W_F249, "warp": W_WARP, "hmm": W_HMM, "gsn": W_SDF},
        "paths": {
            "full249": str(full_path),
            "warp": str(WARP_DRIFT),
            "hmm": str(HMM_OOF),
            "gsn": str(GS_OOF_DIR / "oof_drift.npy"),
            "blend": str(OUT / "blend_oof.npy"),
        },
        "fold_map": str(FOLD_CSV),
        "arms": rows,
        "blend": rows[-1],
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[blend]", summary["blend"], flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="0", help="comma-separated GPU ids for GSN OOF")
    ap.add_argument("--force-gs", action="store_true")
    ap.add_argument("--skip-gs", action="store_true", help="reuse existing honest GSN OOF only")
    ap.add_argument("--blend-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]

    if args.blend_only or args.skip_gs:
        oof_path = GS_OOF_DIR / "oof_drift.npy"
        if not oof_path.exists():
            raise FileNotFoundError(oof_path)
        gs = np.load(oof_path).astype(np.float64)
    else:
        gs = build_gs_oof(devices, force=args.force_gs)
    blend_cv(gs)


if __name__ == "__main__":
    main()
