#!/usr/bin/env python3
"""exp242: yiyu の full249 特徴生成パイプラインをローカルで動かす。

source (`yiyu_/full249/public_xgb_train19_source.py`) は無改変。
manifest.json と一致する環境フラグを import 前に設定し、`_build_imputers` +
`_build_full` を呼んで train 773 井の 249 特徴を作り parquet に保存する。

使い方:
  # スモーク(先頭 N 井)
  EXP/exp008/.venv/bin/python EXP/exp242/run_features.py --max-wells 8 --out smoke
  # 773 井フル
  EXP/exp008/.venv/bin/python EXP/exp242/run_features.py --out full
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SOURCE_PATH = REPO / "yiyu_" / "full249" / "public_xgb_train19_source.py"
INPUT_DIR = REPO / "input"          # 直下に train/ test/
OUT_ROOT = REPO / "EXP" / "exp242" / "artifacts"


def configure_env(n_jobs: int, max_wells: int) -> None:
    """repro の configure_public_train19_env と同じフラグ(= manifest の recipe)。"""
    env = {
        "MODE": "train",
        "DATA_DIR": str(INPUT_DIR),
        "N_JOBS": str(n_jobs),
        "LOG_WELL_EVERY": "25",
        # --- manifest.json public_train19_feature_env と一致させる ---
        "LIKPF_MSEED": "8",
        "MULTISCALE": "0",
        "POSTERIOR": "0",
        "DIPFUSE": "0",
        "TRAJ": "0",
        "LINMDZ": "0",
        "GRFEATS2": "0",
        "PMF": "1",
        "REPSECTION": "0",
        "SELFCORR": "0",
        "GEOSPECTRUM": "0",
        "RATEFEAT": "0",
        "DETERMINISTIC": "0",
        "EVALCAL": "0",
        "GLOBALDECODE": "0",
        "GEOPEARSON": "0",
        "NMODES": "3",
        "MODESK": "1",
        "MODECONF": "1",
        "PNS": "48",
        "PNP": "400",
    }
    if int(max_wells) > 0:
        env["SMOKE_WELLS"] = str(max_wells)
    else:
        os.environ.pop("SMOKE_WELLS", None)
    for k, v in env.items():
        os.environ[k] = str(v)


def load_source():
    # 実名 import。yiyu_/full249 を sys.path に入れることで、joblib worker
    # (macOS は spawn = 新規プロセス) も `import public_xgb_train19_source` で
    # 再ロードでき、pub.genphys_one の unpickle が通る。
    # 注意: env は import 前に configure_env 済みであること(module-level が env を読む)。
    src_dir = str(SOURCE_PATH.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import public_xgb_train19_source as module  # noqa: E402
    return module


def install_max_well_patch(pub, max_wells: int) -> None:
    """repro.py の install_max_well_patch を verbatim 移植。
    SMOKE_WELLS env は N_EST しか制御しないため、井数を絞るにはこのモンキーパッチが必須。
    build_dataset / build_all / add_phys_feats を先頭 limit 井に制限する。"""
    if int(max_wells) <= 0:
        return
    limit = int(max_wells)

    def build_dataset_limited(d, is_train):
        paths = sorted(Path(d).glob("*__horizontal_well.csv"))
        if is_train:
            paths = paths[:limit]
        parts = [pub.build_well(p, is_train) for p in paths]
        return pd.concat([r for r in parts if r is not None], ignore_index=True)

    def limited_paths(d, is_train):
        paths = sorted(Path(d).glob("*__horizontal_well.csv"))
        if is_train:
            paths = paths[:limit]
        return paths

    def add_surface_limited(base_df, d, SI, is_train):
        parts = [pub.build_surface_feats(p, SI, is_train) for p in limited_paths(d, is_train)]
        sf = pd.concat([p for p in parts if p is not None], ignore_index=True)
        return base_df.merge(sf, on="id", how="left")

    def add_meta_limited(base_df, d):
        is_train = "train" in str(d)
        parts = [pub.build_feats_meta(p) for p in limited_paths(d, is_train)]
        mf = pd.concat([p for p in parts if p is not None], ignore_index=True)
        return base_df.merge(mf, on="id", how="left")

    def add_dip_limited(base_df, d, DF, is_train):
        parts = [pub.build_feats_dip(p, DF, is_train) for p in limited_paths(d, is_train)]
        df = pd.concat([p for p in parts if p is not None], ignore_index=True)
        return base_df.merge(df, on="id", how="left")

    def build_all_limited(d, is_train, SI, DFIELD):
        tag = "train" if is_train else "test"
        t0 = time.time()
        print(f"[{tag}] limited build_all start: {d} max_wells={limit}", flush=True)
        df = build_dataset_limited(d, is_train)
        print(f"[{tag}] limited base/PF/beam/NCC/spatial done: {df.shape} ({time.time() - t0:.0f}s)", flush=True)
        df = add_surface_limited(df, d, SI, is_train)
        df = add_meta_limited(df, d)
        df = add_dip_limited(df, d, DFIELD, is_train)
        out = df.drop(columns=[c for c in ("m_curv", "m_dxy_dmd") if c in df.columns])
        print(f"[{tag}] limited build_all done: {out.shape} ({time.time() - t0:.0f}s)", flush=True)
        return out

    def add_phys_limited(base_df, d, DF=None, is_train=False):
        from joblib import Parallel, delayed

        paths = sorted(Path(d).glob("*__horizontal_well.csv"))
        if "train" in str(d):
            paths = paths[:limit]
        sdip_map = {}
        if os.environ.get("DIPFUSE", "0") == "1" and DF is not None:
            for p in paths:
                wid, sd = pub._sdip_one(str(p), DF, is_train)
                if sd is not None:
                    sdip_map[wid] = sd

        def wid_of(path: Path) -> str:
            return Path(path).stem.replace("__horizontal_well", "")

        parts = Parallel(n_jobs=int(os.environ.get("N_JOBS", "4")), prefer="processes")(
            delayed(pub.genphys_one)(str(p), sdip_map.get(wid_of(p))) for p in paths
        )
        pf = pd.concat([p for p in parts if p is not None], ignore_index=True)
        merged = base_df.merge(pf, on="id", how="left")
        assert len(merged) == len(base_df), f"{len(merged)} vs {len(base_df)}"
        return pub._add_modeconf_features(merged)

    pub.build_dataset = build_dataset_limited
    pub.build_all = build_all_limited
    pub.add_phys_feats = add_phys_limited


ID_COLS = {"well", "id", "target"}


def feature_columns(df):
    cols = [c for c in df.columns if c not in ID_COLS]
    leaks = [c for c in cols if any(s in c.lower() for s in ("truth", "oracle", "target"))]
    if leaks:
        raise ValueError(f"leaky feature columns: {leaks[:20]}")
    return cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wells", type=int, default=0, help="0=全773井, >0=先頭N井スモーク")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--out", default="full", help="出力サブフォルダ名 (artifacts/<out>/)")
    args = ap.parse_args()

    configure_env(args.n_jobs, args.max_wells)
    t0 = time.time()
    pub = load_source()
    install_max_well_patch(pub, args.max_wells)
    print(f"[env] KAGGLE={pub.KAGGLE} DATA={pub.DATA} PF_N={pub.PF_N} ANCC_N={pub.ANCC_N} "
          f"SMOKE_WELLS={pub.SMOKE_WELLS} max_wells={args.max_wells} _PF_SEEDS={pub._PF_SEEDS}", flush=True)

    out_dir = OUT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    si, dfield = pub._build_imputers(t0)
    print(f"[imputers] built ({time.time()-t0:.1f}s)", flush=True)
    df = pub._build_full(pub.DATA / "train", True, si, dfield, t0, "train")
    feats = feature_columns(df)

    print(f"[done] rows={len(df):,} wells={df['well'].nunique()} feats={len(feats)} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)

    keep = feats + ["target", "well", "id"]
    xy_path = out_dir / "Xy.parquet"
    df[keep].to_parquet(xy_path, index=False)
    (out_dir / "features.json").write_text(json.dumps(feats, indent=2) + "\n")
    meta = {
        "n_rows": int(len(df)),
        "n_wells": int(df["well"].nunique()),
        "n_features": int(len(feats)),
        "elapsed_sec": round(time.time() - t0, 1),
        "max_wells": int(args.max_wells),
        "source": str(SOURCE_PATH),
    }
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[saved] {xy_path}  feats={len(feats)}", flush=True)


if __name__ == "__main__":
    main()
