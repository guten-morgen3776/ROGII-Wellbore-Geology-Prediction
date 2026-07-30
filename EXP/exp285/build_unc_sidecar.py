#!/usr/bin/env python3
"""exp285 EXT-A — confidence(不確実性)4列を sdf_avg sidecar に追記した 21列版を作る。

★trainer は fork しない。`read_sidecar(..., prefix="sdf_")` は sidecar の全列を
  そのまま特徴にするので、**sidecar に列を足すだけ**で 411 → 415列になる。

採用列(すべて **復号ハイパラフリー**。savgol/penalty/0.5-0.5 のような 773-OOF 調整値を含まない):
  conf_seg_peak   … max_t seg[t,h]           CNN セグメンテーションの確信度  (増分R² +0.0260)
  conf_seg_ent    … 列方向 seg の正規化エントロピー(多峰/曖昧)              (+0.0255)
  conf_ver_gap    … |v3.1 argmin − v3.51 argmin| (ft) 版間不一致 ★2版でしか作れない (+0.0154)
  conf_seg_npeak  … seg > 0.5*peak の連結成分数(ゴースト本数)               (+0.0078)
  → prefix 後の列名は sdf_conf_*

★sdf_cell_std(増分R² +0.0229)は 15セルの std で argmin_sg / vit_best / fused を含む =
  773-OOF で調整された復号が混ざるので**採らない**(処置側だけに選択バイアスが乗るのを避ける)。

対照(U0): 同じ 4列を **井内 circular shift** した値で作る。
  周辺分布・井内自己相関・frac との行レベル相関は保存され、
  「自井のその点の誤差との対応」だけが壊れる → 「4列足したこと自体」の効果を測る対照になる。
  (井をまたぐ shuffle だと frac との相互作用構造まで壊れ、対照として強すぎる)

出力: artifacts/sidecars/sdf_avgunc_sg_path_features.parquet  (21列, U1 用)
      artifacts/sidecars/sdf_avgctl_sg_path_features.parquet  (21列, U0 用)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
ART = REPO / "EXP/exp285/artifacts"
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
BASE = ART / "sidecars" / "sdf_avg_sg_path_features.parquet"
N = 3_783_989
SEED = 20260729

CONF = {
    "conf_seg_peak": ("map", "sdfmap_seg_peak"),
    "conf_seg_ent": ("map", "sdfmap_seg_ent"),
    "conf_ver_gap": ("dis", "sdf_abs_ver_gap"),
    "conf_seg_npeak": ("map", "sdfmap_seg_npeak"),
}


def within_well_roll(v: np.ndarray, inv: np.ndarray, seed: int = SEED) -> np.ndarray:
    """井ごとに circular shift(不動点を作らない)。周辺分布と井内自己相関は保存される。"""
    rng = np.random.default_rng(seed)
    out = v.copy()
    order = np.argsort(inv, kind="stable")
    bounds = np.cumsum(np.bincount(inv))
    start = 0
    for end in bounds:
        idx = order[start:end]
        m = len(idx)
        if m > 1:
            out[idx] = np.roll(v[idx], int(rng.integers(1, m)))
        start = end
    return out


def main() -> int:
    assert BASE.is_file(), f"先に STEP1 で {BASE.name} を作ること"
    base = pd.read_parquet(BASE)
    assert len(base) == N and base.shape[1] == 17, f"base shape={base.shape}"

    mp = pd.read_parquet(ART / "sdf_map_features.parquet")
    dis = pd.read_parquet(ART / "exp284_disagree.parquet")
    assert len(mp) == N and len(dis) == N

    well = pd.read_parquet(XY, columns=["well"])["well"].to_numpy(str)
    _, inv = np.unique(well, return_inverse=True)

    src = {"map": mp, "dis": dis}
    vals = {k: src[s][c].to_numpy(np.float64) for k, (s, c) in CONF.items()}

    u1 = base.copy()
    u0 = base.copy()
    for k, v in vals.items():
        u1[k] = v.astype(np.float32)
        u0[k] = within_well_roll(v, inv).astype(np.float32)

    assert list(u1.columns) == list(u0.columns) and u1.shape[1] == 21
    # 対照の健全性: 周辺分布は一致、行ごとの対応だけ壊れている
    print("対照(U0)の健全性チェック — 周辺分布は保存 / 行対応は破壊:")
    for k in CONF:
        a, b = u1[k].to_numpy(np.float64), u0[k].to_numpy(np.float64)
        print(f"  {k:16s} mean {a.mean():8.4f}/{b.mean():8.4f}  sd {a.std():7.4f}/{b.std():7.4f}"
              f"  corr(row)={np.corrcoef(a,b)[0,1]:+.4f}")
        assert abs(a.mean() - b.mean()) < 1e-6 and abs(a.std() - b.std()) < 1e-6, k

    o1 = ART / "sidecars" / "sdf_avgunc_sg_path_features.parquet"
    o0 = ART / "sidecars" / "sdf_avgctl_sg_path_features.parquet"
    u1.to_parquet(o1, index=False)
    u0.to_parquet(o0, index=False)
    (ART / "unc_sidecar_meta.json").write_text(json.dumps({
        "base": str(BASE), "n_rows": N, "n_cols": 21,
        "conf_cols": list(CONF), "sources": {k: v[1] for k, v in CONF.items()},
        "control": "within-well circular shift (no fixed point)", "seed": SEED,
        "note": "sdf_cell_std は 773-OOF 調整済の復号(argmin_sg/vit_best/fused)を含むため不採用",
    }, indent=2, ensure_ascii=False))
    print(f"\nwrote {o1.name} / {o0.name}  (21列 → 学習時 415列)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
