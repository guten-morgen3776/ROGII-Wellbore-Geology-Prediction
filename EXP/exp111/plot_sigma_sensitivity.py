"""
exp111 — σ-sensitivity / n_freq-sensitivity プロット（成果物）

matrix.log（run_matrix.sh の出力）を読まず、結果ハードコードでも可だが、ここでは
results.csv（手で埋める or run_matrix から集計）を読んで描く方式にする。

results.csv の列: tag, sigma, n_freq, scope, learnable, pooled
  例:
    E0,,,raw,0,13.64
    E1,0.5,8,coords,0,...
    E1,1,8,coords,0,...
    ...
出力: ff_sigma_sensitivity.png（σ-sweep 曲線 + n_freq 別系列 + E0/UK11.16/flat 基準線）
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

CSV = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
df = pd.read_csv(CSV)

E0 = float(df.loc[df.scope == "raw", "pooled"].iloc[0])  # baseline 13.64
UK = 11.16
FLAT = 15.9099

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

# 左: σ-sweep（n_freq=8, coords）
s = df[(df.scope == "coords") & (df.n_freq == 8) & (df.learnable == 0)].sort_values("sigma")
ax[0].plot(s.sigma, s.pooled, "o-", color="crimson", lw=2, label="FF coords (n_freq=8)")
ax[0].axhline(E0, color="gray", ls="--", lw=1.5, label=f"E0 baseline (FF無, {E0:.2f})")
ax[0].axhline(UK, color="royalblue", ls=":", lw=1.5, label=f"UK-on-5fold ({UK})")
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("Gaussian FF 帯域 σ (log2)")
ax[0].set_ylabel("全773 honest CV pooled RMSE (ft)")
ax[0].set_title("E1: σ-sensitivity（FF coords, n_freq=8）")
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

# 右: n_freq-sweep（σ*, coords）+ scope ablation バー
nf = df[(df.scope == "coords") & (df.learnable == 0)].groupby("n_freq").pooled.min().reset_index()
ax[1].plot(nf.n_freq, nf.pooled, "s-", color="darkgreen", lw=2, label="FF coords (各 n_freq 最良σ)")
ax[1].axhline(E0, color="gray", ls="--", lw=1.5, label=f"E0 baseline ({E0:.2f})")
ax[1].axhline(UK, color="royalblue", ls=":", lw=1.5, label=f"UK-on-5fold ({UK})")
# scope ablation を散点で重畳（all / learnable）
for sc, mk, col, lab in [("all", "x", "purple", "FF all (誤用対照)"),
                          ("coords_learn", "^", "orange", "FF coords learnable-B")]:
    if sc == "all":
        sub = df[df.scope == "all"]
    else:
        sub = df[(df.scope == "coords") & (df.learnable == 1)]
    if len(sub):
        ax[1].scatter(sub.n_freq, sub.pooled, marker=mk, s=80, color=col, label=lab, zorder=5)
ax[1].set_xlabel("FF 周波数本数 n_freq")
ax[1].set_ylabel("pooled RMSE (ft)")
ax[1].set_title("E2/E3/E5: n_freq・scope・learnable")
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

fig.suptitle("exp111 Fourier Features σ/n_freq 感度（全773 honest CV, flat=15.9099 / UK-on-5fold=11.16）",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("ff_sigma_sensitivity.png", dpi=120)
print("[plot] wrote ff_sigma_sensitivity.png")
print(df.to_string(index=False))
