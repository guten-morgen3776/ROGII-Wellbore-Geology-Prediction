#!/usr/bin/env python3
"""exp258: ローカル配線検証の結果を可視化する。

  EXP/exp008/.venv/bin/python EXP/exp258/plot_verify.py -> exp258_verify.png

内容(全て verify_local.py で実測した値。CV/LB は Kaggle 実行後に別途追記):
  左  : アンカー構成の比較(exp255 = exp249アンカー / exp258 = exp257アンカー)
  中央: film_e6(2seed=10モデル)の井別 drift 分布 — exp257 の配線検証と bit 一致
  右  : 2 系統の WARP の役割分離(アンカー / modelb_v2 特徴)

日本語フォントは同梱 ipaexg.ttf を直接 addfont([[env-japanize-matplotlib-broken-py312]])。
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def setup_font():
    cands = glob.glob(str(ROOT / "EXP" / "exp008" / ".venv" / "lib" / "python3*" / "site-packages"
                          / "japanize_matplotlib" / "fonts" / "ipaexg.ttf")) + \
        glob.glob(str(ROOT / "**" / "ipaexg.ttf"), recursive=True)
    for p in cands:
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "IPAexGothic"
        print(f"[font] {p}")
        return True
    print("[warn] ipaexg.ttf 未検出 → 日本語が豆腐になる可能性")
    return False


setup_font()

# ---- film_e6 の井別 drift を実測(verify_local.py と同一手順)----
os.environ["ROGII_GEOM_ASSET"] = str(ROOT / "EXP" / "exp253")
os.environ["ROGII_HMM_STRICT"] = "0"
import importlib.util

spec = importlib.util.spec_from_file_location(
    "exp258_kernel", HERE / "rogii-exp258-scheme2-exp257anchor-5cand-v001.py")
K = importlib.util.module_from_spec(spec)
sys.modules["exp258_kernel"] = K
spec.loader.exec_module(K)

data_root = ROOT / "input"
wells = sorted({p.name.split("__")[0] for p in (data_root / "test").glob("*__horizontal_well.csv")})
rows = []
for w in wells:
    hw = pd.read_csv(data_root / "test" / f"{w}__horizontal_well.csv")
    n_eval = int(hw["TVT_input"].isna().sum()) if "TVT_input" in hw.columns else len(hw)
    rows.append(pd.DataFrame({"well": [w] * n_eval}))
test_df = pd.concat(rows, ignore_index=True)
drift = K.predict_geom_drift(K.find_geom_asset_root(), test_df, data_root)
wcol = test_df["well"].to_numpy()

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

# ===== 左: アンカー構成の比較 =====
ax = axes[0]
labels = ["exp255\n(exp249アンカー)", "exp258\n(exp257アンカー)"]
f249 = [0.60, 0.60]
warp = [0.20, 0.00]
geom = [0.00, 0.20]
hmm = [0.20, 0.20]
x = np.arange(2)
b1 = ax.bar(x, f249, 0.55, label="full249 (0.60)", color="#4C78A8")
b2 = ax.bar(x, warp, 0.55, bottom=f249, label="WARP exp207 (0.20)", color="#F58518")
b3 = ax.bar(x, geom, 0.55, bottom=np.array(f249) + np.array(warp),
            label="film_e6 2seed (0.20)", color="#54A24B")
b4 = ax.bar(x, hmm, 0.55, bottom=np.array(f249) + np.array(warp) + np.array(geom),
            label="HMM (0.20)", color="#B279A2")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("アンカー内の重み")
ax.set_ylim(0, 1.28)
ax.set_title("ゲート既定アンカーの構成\n★重み 0.60/0.20/0.20 は exp249 から不変", fontsize=11)
ax.legend(fontsize=8.5, loc="upper center", ncol=2)
ax.text(1, 1.03, "WARP枠だけ差替", ha="center", fontsize=9, color="#54A24B", weight="bold")
ax.grid(axis="y", alpha=0.3)

# ===== 中央: film_e6 の井別 drift 分布 =====
ax = axes[1]
data = [drift[wcol == w] for w in wells]
bp = ax.boxplot(data, labels=wells, showfliers=False, patch_artist=True)
for patch in bp["boxes"]:
    patch.set_facecolor("#54A24B")
    patch.set_alpha(0.55)
for i, d in enumerate(data, 1):
    ax.scatter([i], [d.mean()], marker="D", s=45, color="#C44E52", zorder=5,
               label="井別 mean" if i == 1 else None)
ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.6)
ax.set_ylabel("film_e6 drift [ft]")
ax.set_title("film_e6(2seed = 10モデル平均)の井別 drift\n"
             f"全体 mean={drift.mean():+.3f} / std={drift.std():.3f}(sample 3井)", fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.tick_params(axis="x", labelsize=8.5)

# ===== 右: 2 系統の WARP の役割分離 =====
ax = axes[2]
ax.axis("off")
ax.set_title("★WARP 系 2 系統の役割分離(二重計上ではない)", fontsize=11)
box_kw = dict(boxstyle="round,pad=0.55", linewidth=1.6)
ax.text(0.5, 0.90, "film_e6 2seed  (deploy_geom)", ha="center", va="center", fontsize=10.5,
        weight="bold", bbox=dict(facecolor="#E8F3E4", edgecolor="#54A24B", **box_kw))
ax.annotate("", xy=(0.5, 0.70), xytext=(0.5, 0.83),
            arrowprops=dict(arrowstyle="->", lw=1.8, color="#54A24B"))
ax.text(0.5, 0.635, "ゲート既定アンカーの 0.20 枠\n【のみ】", ha="center", va="center", fontsize=10,
        bbox=dict(facecolor="white", edgecolor="#54A24B", **box_kw))

ax.text(0.5, 0.40, "exp207 WARP  (deploy_warp)", ha="center", va="center", fontsize=10.5,
        weight="bold", bbox=dict(facecolor="#FDECDD", edgecolor="#F58518", **box_kw))
ax.annotate("", xy=(0.5, 0.205), xytext=(0.5, 0.335),
            arrowprops=dict(arrowstyle="->", lw=1.8, color="#F58518"))
ax.text(0.5, 0.135, "modelb_v2 の warp_base_d / warp_sg_*\n【のみ】アンカーには入らない",
        ha="center", va="center", fontsize=10,
        bbox=dict(facecolor="white", edgecolor="#F58518", **box_kw))
ax.text(0.5, 0.005,
        "根拠: ModelB-v2 manifest\n"
        '"Test must use ... deployed WARP path\n before generating sidecars"',
        ha="center", va="center", fontsize=8.2, style="italic", color="#555")

fig.suptitle("exp258 — Scheme2 保守ゲート × exp257 アンカー(5候補)ローカル配線検証",
             fontsize=13, weight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = HERE / "exp258_verify.png"
fig.savefig(out, dpi=140)
print(f"[plot] wrote {out}")
