"""exp233: M1/M2/M3 の pooled RMSE 差を井単位 bootstrap で有意性判定。

pooled RMSE = sqrt( sum_w SSE_w / sum_w n_w ) なので、井を復元抽出して
(SSE_w, n_w) を再集計すれば pooled の井間ばらつきをそのまま反映できる。
(per-well CSV の rmse は sqrt(SSE_w/n_w) なので SSE_w = rmse^2 * n_w)
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = Path(__file__).resolve().parent

df = pd.read_csv(OUTDIR / "exp233_per_well_cv.csv")

# 各井の評価点数 n_w を train から復元
n_map = {}
for fp in sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv"))):
    w = pd.read_csv(fp, usecols=["TVT_input"])
    ti = w["TVT_input"].to_numpy()
    s = int(np.where(np.isfinite(ti))[0].max())
    n_map[os.path.basename(fp).split("__")[0]] = len(ti) - 1 - s
df["n"] = df["well"].map(n_map)
assert df["n"].notna().all()

MODELS = ["M1", "M2", "M3", "persist"]
SSE = {m: (df[f"rmse_{'persist' if m == 'persist' else m}"].to_numpy() ** 2) * df["n"].to_numpy()
       for m in MODELS}
n = df["n"].to_numpy()

pooled = {m: float(np.sqrt(SSE[m].sum() / n.sum())) for m in MODELS}
print("pooled (honest, 773):", {m: round(v, 4) for m, v in pooled.items()})

rng = np.random.default_rng(0)
B = 5000
idx = rng.integers(0, len(df), size=(B, len(df)))
boot = {m: np.sqrt(SSE[m][idx].sum(1) / n[idx].sum(1)) for m in MODELS}

print(f"\n[well-level bootstrap B={B}]  pooled RMSE の 95%CI")
for m in MODELS:
    lo, hi = np.percentile(boot[m], [2.5, 97.5])
    print(f"  {m:8s}: {pooled[m]:7.4f}  [{lo:.4f}, {hi:.4f}]")

print("\n[差分(負=左が良い) の 95%CI と P(改善)]")
for a, b in [("M1", "M2"), ("M1", "M3"), ("M2", "M3"), ("M1", "persist")]:
    d = boot[b] - boot[a]                       # b - a
    lo, hi = np.percentile(d, [2.5, 97.5])
    obs = pooled[b] - pooled[a]
    print(f"  {b} - {a}: {obs:+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]  "
          f"P({b}<{a}) = {(d < 0).mean():.3f}")

# 井単位の勝敗(テール除いた中央的な挙動も見る)
for a, b in [("M1", "M2"), ("M2", "M3")]:
    ra = df[f"rmse_{a}"].to_numpy(); rb = df[f"rmse_{b}"].to_numpy()
    print(f"\n{b} vs {a}: 改善 {int((rb < ra).sum())} / 悪化 {int((rb > ra).sum())} 井 | "
          f"median Δ {np.median(rb - ra):+.3f} ft | "
          f"worst-20井(={a}基準)の平均 {ra[np.argsort(ra)[-20:]].mean():.2f} -> {rb[np.argsort(ra)[-20:]].mean():.2f}")

# ドナー距離が遠い井での M3 劣化を確認
far = df["median_donor_dist"] > 1500
print(f"\n[ドナー遠方井 (median donor > 1500ft, n={int(far.sum())})]")
for m in ["M1", "M2", "M3"]:
    s = float(np.sqrt(SSE[m][far.to_numpy()].sum() / n[far.to_numpy()].sum()))
    print(f"  {m}: pooled {s:.4f}")
