"""
exp121 — well_stepmodes.csv の井レベル分析:
  二峰率 / 罠率 / likratio が PF 失敗(rmse_pf)を予測するか? onset 前に罠が増えるか?
出力: fig2_descriptive.png, descriptive_stats.json
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP/exp121"
df = pd.read_csv(OUT / "well_stepmodes.csv")

stats = {}
for c in ["bimodal_frac", "frac_trap", "med_likratio", "mean_nmodes"]:
    rho, p = spearmanr(df[c], df["rmse_pf"], nan_policy="omit")
    stats[f"spearman_{c}_vs_rmse"] = [round(float(rho), 3), float(p)]
# onset 前の罠/二峰は乖離していない井より高い?
has_onset = df["onset"] >= 0
stats["n_onset_wells"] = int(has_onset.sum())
stats["pre_trap_onset_mean"] = float(df.loc[has_onset, "pre_trap"].mean())
stats["pre_bimodal_onset_mean"] = float(df.loc[has_onset, "pre_bimodal"].mean())
stats["frac_trap_overall_mean"] = float(df["frac_trap"].mean())
stats["bimodal_frac_overall_mean"] = float(df["bimodal_frac"].mean())

fig, ax = plt.subplots(2, 3, figsize=(16, 9))
ax[0, 0].scatter(df["frac_trap"], df["rmse_pf"], s=8, alpha=0.4)
ax[0, 0].set_xlabel("罠率 frac_trap (真より良く合う競合が近傍)"); ax[0, 0].set_ylabel("PF rmse")
ax[0, 0].set_title(f"罠率 vs 失敗  ρ={stats['spearman_frac_trap_vs_rmse'][0]}")
ax[0, 1].scatter(df["bimodal_frac"], df["rmse_pf"], s=8, alpha=0.4, c="#c0504d")
ax[0, 1].set_xlabel("二峰率(posterior)"); ax[0, 1].set_ylabel("PF rmse")
ax[0, 1].set_title(f"二峰率 vs 失敗  ρ={stats['spearman_bimodal_frac_vs_rmse'][0]}")
ax[0, 2].scatter(df["med_likratio"], df["rmse_pf"], s=8, alpha=0.4, c="#2ca02c")
ax[0, 2].set_xlabel("中央 likratio (競合/真の適合比)"); ax[0, 2].set_ylabel("PF rmse")
ax[0, 2].set_title(f"likratio vs 失敗  ρ={stats['spearman_med_likratio_vs_rmse'][0]}")

ax[1, 0].hist(df["frac_trap"], bins=40, color="#ff7f0e")
ax[1, 0].axvline(df["frac_trap"].mean(), color="k", ls="--")
ax[1, 0].set_xlabel("罠率/井"); ax[1, 0].set_title(f"罠は普遍 (平均 {df['frac_trap'].mean():.2f})")
ax[1, 1].hist(df["bimodal_frac"], bins=40, color="#6a51a3")
ax[1, 1].set_xlabel("二峰率/井"); ax[1, 1].set_title(f"posterior 二峰は稀 (平均 {df['bimodal_frac'].mean():.2f})")
# onset 周辺の pre_trap 分布
pt = df.loc[has_onset, "pre_trap"].dropna()
ax[1, 2].hist(pt, bins=20, color="#1f77b4")
ax[1, 2].axvline(stats["frac_trap_overall_mean"], color="r", ls="--", label="全体平均罠率")
ax[1, 2].set_xlabel("onset 直前40stepの罠率"); ax[1, 2].set_title("onset 前に罠は特に増えない")
ax[1, 2].legend(fontsize=8)
fig.suptitle("exp121 — 二峰/罠は普遍だが PF 失敗を *予測しない*(GR非一意は背景定数, exp097 と整合)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.98])
fig.savefig(OUT / "fig2_descriptive.png", dpi=130)
json.dump(stats, open(OUT / "descriptive_stats.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
print("saved fig2_descriptive.png, descriptive_stats.json")
