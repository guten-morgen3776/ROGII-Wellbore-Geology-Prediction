#!/usr/bin/env python3
"""exp289 — Kaggle が吐いた 4ファミリ path から UPF10 の 10列を組み立てる.

Kaggle(GPU)  : upf_family_paths_outer{k}.npy  … shape (4, 3783989) float32
ローカル(ここ): + base_pred(exp270 full249_geo OOF) + pf_ancc_d(v5na の既存列) → 10列

定義の出典(1行ずつ突き合わせた):
  yiyu build_upf10_strict_geo5_20260729.py の make_sidecar
  = ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731/code/cv/build_upf10_strict_geo5_20260729.py:113-179

★10列のうち 8列は path だけで作れる。ローカル資産が要るのは 2列だけ:
  upf_level_vs_full249_base = upf_level_d − 井平均(base_pred)
  upf_level_vs_pf_ancc      = upf_level_d − 井平均(pf_ancc_d)

train_upf.py から import して使う(単体実行すると入力の検査だけ行う)。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parent.parent
PKG_CODE = REPO / "yiyu_" / "ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731" / "code" / "upf_fg2_deploy"
PATHS_DIR = E / "results-18"                        # ← Kaggle 出力(2026-07-31 実行分)
FULL249_GEO = REPO / "EXP" / "exp270" / "artifacts" / "main" / "oof_geo.npz"

N_ROWS = 3783989

FEATURES = [
    "upf_path_d", "upf_level_d", "upf_level_vs_full249_base",
    "upf_level_vs_pf_ancc", "upf_mode_std", "upf_mode_range",
    "upf_entropy", "upf_top_prob", "upf_top2_gap_ft", "upf_neartie_10_25",
]
# yiyu FAMILIES の事前重み(1/6, 1/6, 1/3, 1/3)を正規化したもの
PRIORS = np.asarray([1 / 6, 1 / 6, 1 / 3, 1 / 3], dtype=np.float64)
PRIORS = PRIORS / PRIORS.sum()

# path だけで作れる列 / ローカル資産が要る列
COLS_PATH_ONLY = [c for c in FEATURES if c not in
                  ("upf_level_vs_full249_base", "upf_level_vs_pf_ancc")]


def _cluster_modes_fn():
    """yiyu の _cluster_modes をそのまま使う(自前実装しない)."""
    sys.path.insert(0, str(PKG_CODE))
    from upf_online_legacy import _cluster_modes  # noqa: E402
    return _cluster_modes


def load_paths(outer: int, paths_dir: Path = PATHS_DIR) -> np.ndarray:
    p = paths_dir / f"upf_family_paths_outer{outer}.npy"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} が無い。Kaggle NB(EXP/exp289/kaggle/build_upf_paths_kaggle.ipynb)の出力を "
            f"{paths_dir} に置くこと。")
    src = np.load(p)
    if src.shape != (4, N_ROWS):
        raise RuntimeError(f"shape 不正 {src.shape} != (4, {N_ROWS})")
    if not np.isfinite(src).all():
        raise RuntimeError(f"outer{outer}: 非有限値がある")
    return src


def load_base_pred() -> np.ndarray:
    """upf_level_vs_full249_base の base。我々の full249 は exp270 geo OOF(7.9543)."""
    z = np.load(FULL249_GEO, allow_pickle=True)
    base = z["oof"].astype(np.float64)
    if len(base) != N_ROWS:
        raise RuntimeError(f"full249_geo の行数 {len(base)} != {N_ROWS}")
    return base


def build_upf10(
    source: np.ndarray,
    well: np.ndarray,
    base_pred: np.ndarray,
    pf_ancc: np.ndarray,
) -> pd.DataFrame:
    """(4, N) の生 path から UPF10 の DataFrame を作る(make_sidecar と同一手順)."""
    cluster_modes = _cluster_modes_fn()
    n = source.shape[1]
    for name, arr in (("well", well), ("base_pred", base_pred), ("pf_ancc", pf_ancc)):
        if len(arr) != n:
            raise RuntimeError(f"{name} の長さ {len(arr)} != {n}")

    src = np.asarray(source, dtype=np.float64)
    out = np.zeros((n, len(FEATURES)), dtype=np.float32)
    out[:, 0] = (PRIORS @ src).astype(np.float32)          # upf_path_d

    base_pred = np.asarray(base_pred, dtype=np.float64)
    pf = np.asarray(pf_ancc, dtype=np.float64)
    codes, uniq = pd.factorize(np.asarray(well).astype(str), sort=False)

    for w in range(len(uniq)):
        pos = np.flatnonzero(codes == w)
        paths = src[:, pos]
        levels = paths.mean(axis=1)
        upf_level = float(PRIORS @ levels)

        mode_levels, mode_probs = cluster_modes(levels, PRIORS, 6.0)
        order = np.argsort(mode_probs)[::-1]
        mode_levels, mode_probs = mode_levels[order], mode_probs[order]

        if len(mode_probs) > 1:
            top2_gap = float(abs(mode_levels[0] - mode_levels[1]))
            near_tie = float(10.0 <= top2_gap <= 25.0
                             and mode_probs[1] >= 0.60 * mode_probs[0]
                             and mode_probs[1] >= 0.20)
        else:
            top2_gap, near_tie = 0.0, 0.0

        mode_std = float(np.sqrt(np.sum(mode_probs * (mode_levels - upf_level) ** 2)))
        entropy = 0.0 if len(mode_probs) <= 1 else float(
            -np.sum(mode_probs * np.log(np.maximum(mode_probs, 1e-12))) / np.log(len(mode_probs)))
        csum = np.cumsum(mode_probs)
        keep = (mode_probs > 0.03) | (csum <= 0.95)
        if len(keep):
            keep[0] = True
        kept = mode_levels[keep] if np.any(keep) else mode_levels[:1]
        mode_range = float(np.max(kept) - np.min(kept)) if len(kept) else 0.0

        out[pos, 1:] = np.asarray([
            upf_level,
            upf_level - float(np.mean(base_pred[pos])),
            upf_level - float(np.mean(pf[pos])),
            mode_std, mode_range, entropy,
            mode_probs[0] if len(mode_probs) else 1.0,
            top2_gap, near_tie,
        ], dtype=np.float32)[None, :]

    if not np.isfinite(out).all():
        raise RuntimeError("UPF10 に非有限値が出た")
    return pd.DataFrame(out, columns=FEATURES)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Kaggle 出力の検査(単体実行時)")
    ap.add_argument("--paths-dir", type=Path, default=PATHS_DIR)
    ap.add_argument("--outers", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args(argv)

    print(f"[check] paths_dir = {a.paths_dir}")
    arrs = {}
    for o in a.outers:
        src = load_paths(o, a.paths_dir)
        arrs[o] = src
        x = src[:, ::997].astype(np.float64)
        print(f"  outer{o}: shape={src.shape} mean={x.mean():+8.3f} std={x.std():7.3f}")

    # outer 間で差が出ているか = fold 除外が効いているか
    import itertools
    for i, j in itertools.combinations(sorted(arrs), 2):
        d = arrs[i][:, ::997].astype(np.float64) - arrs[j][:, ::997].astype(np.float64)
        rms = float(np.sqrt((d ** 2).mean()))
        flag = "OK" if rms > 1e-6 else "⚠ 同一(fold 除外が効いていない)"
        print(f"  outer{i} vs outer{j}: RMS diff = {rms:.4f}  {flag}")

    base = load_base_pred()
    print(f"[check] full249_geo base_pred rows={len(base)} mean={base.mean():+.3f}")
    print("[check] pf_ancc_d は train_upf.py 側で work.pf_ancc_d から渡す(単体では検査しない)")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
