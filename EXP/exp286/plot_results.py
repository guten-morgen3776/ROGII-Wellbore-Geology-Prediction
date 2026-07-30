#!/usr/bin/env python3
"""exp286 結果図 — 単体CV / SDF依存 gain / ブレンドCV の3枚."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for pat in ["/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp008/.venv/lib/python3.11/"
            "site-packages/japanize_matplotlib/fonts/ipaexg.ttf",
            "/Users/aokitenju/Library/Fonts/ipaexg.ttf",
            "/Users/aokitenju/.cache/uv/archive-v0/*/japanize_matplotlib/fonts/ipaexg.ttf"]:
    hit = glob.glob(pat)
    if hit:
        font_manager.fontManager.addfont(hit[0])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=hit[0]).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

E = Path(__file__).resolve().parent
R = json.loads((E / "artifacts" / "eval" / "eval.json").read_text())
S = json.loads((E / "artifacts" / "sdf_columns.json").read_text())
st, bl = R["standalone"], R["blend"]

fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))

# ---- (1) 単体 CV
order = [("modelb_v6arm", "v6arm\nSDF入 431", "#4c72b0"),
         ("modelb_naive", "A naive\n名前除去 392", "#dd8452"),
         ("modelb_strict", "B strict\n全除去 381", "#c44e52"),
         ("modelb_rebuilt", "C rebuilt\n再構築 386", "#55a868"),
         ("yiyu_D_strict", "yiyu D\nSDF無 354", "#8172b3"),
         ("full249", "full249\n249", "#937860")]
ks = [(k, l, c) for k, l, c in order if k in st]
v = [st[k] for k, _, _ in ks]
b = ax[0].bar(range(len(ks)), v, color=[c for _, _, c in ks])
ax[0].bar_label(b, fmt="%.4f", fontsize=10)
ax[0].set_xticks(range(len(ks)))
ax[0].set_xticklabels([l for _, l, _ in ks], fontsize=8.5, linespacing=1.3)
ax[0].axhline(st["yiyu_D_strict"], color="#8172b3", ls="--", lw=1.2, alpha=.8)
ax[0].set_ylabel("773井 honest CV (ft)")
ax[0].set_ylim(min(v) - 0.25, max(v) + 0.3)
ax[0].set_title("(1) 単体CV — SDFを抜くとどこまで落ちるか\n破線=yiyu D", fontsize=11)
ax[0].grid(axis="y", alpha=.3)

# ---- (2) SDF 依存 gain シェア
g = S.get("gain_share", {})
if g:
    parts = [g["named"] * 100, g["hidden"] * 100, (1 - g["total"]) * 100]
    lab = [f"名前に sdf\n{S['n_named']}列\n{parts[0]:.1f}%",
           f"★隠れSDF依存(集約)\n{S['n_hidden']}列\n{parts[1]:.1f}%",
           f"SDF非依存\n{S['v6arm_n_features']-S['n_sdf_dependent']}列\n{parts[2]:.1f}%"]
    ax[1].pie(parts, labels=lab, colors=["#dd8452", "#c44e52", "#cccccc"],
              startangle=90, textprops={"fontsize": 9.5},
              wedgeprops={"edgecolor": "w", "linewidth": 1.5})
    ax[1].set_title("(2) v6arm の gain のうち SDF 依存は 67.9%\n"
                    "★うち 55.5% は名前に sdf を含まない集約列", fontsize=11)

# ---- (3) ブレンド CV(GSN を yiyu 版に揃えた apples-to-apples があればそれを使う)
mg = E / "artifacts" / "eval" / "blend_matched_gsn.json"
if mg.exists():
    M = json.loads(mg.read_text())
    name = {"yiyu_D": "★yiyu D", "ours_rebuilt": "C rebuilt", "ours_strict": "B strict",
            "ours_v6arm": "v6arm(SDF入)"}
    bl = {f"{name[k]} + GSN + WARP+HMM+M2": {"cv": v["cv"]} for k, v in M.items()}
rows = [(k, v["cv"]) for k, v in bl.items()]
rows.sort(key=lambda x: x[1])
lbl = [k.replace(" + ", "\n+ ").replace("[参照] ", "★") for k, _ in rows]
cv = [c for _, c in rows]
col = ["#8172b3" if "yiyu" in k else ("#55a868" if "rebuilt" in k else
       ("#c44e52" if "strict" in k else ("#dd8452" if "naive" in k else
        ("#937860" if "full249" in k else "#4c72b0")))) for k, _ in rows]
bb = ax[2].barh(range(len(rows)), cv, color=col)
ax[2].bar_label(bb, fmt="%.4f", fontsize=9, padding=2)
ax[2].set_yticks(range(len(rows)))
ax[2].set_yticklabels(lbl, fontsize=8.2)
ax[2].invert_yaxis()
ax[2].set_xlim(min(cv) - 0.15, max(cv) + 0.25)
ax[2].set_xlabel("ブレンド後 honest CV (ft)")
ax[2].set_title("(3) 5アーム凸ブレンド(winsor+奇3次)\nGBDTアーム以外は全て同一 = 差はアームだけ", fontsize=11)
ax[2].grid(axis="x", alpha=.3)

fig.suptitle("exp286 — CNN-SDF を持たない ModelB と yiyu D アームの比較", fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = E / "exp286_nosdf_vs_D.png"
fig.savefig(out, dpi=130)
print(f"[ok] {out}")
