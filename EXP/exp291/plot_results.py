#!/usr/bin/env python3
"""exp291 — 結果を4枚のパネルで図示する(中心は「利得 vs 露出」フロンティア)."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for pat in ["/Users/aokitenju/Library/Fonts/ipaexg.ttf",
            "/Users/aokitenju/.cache/uv/archive-v0/*/japanize_matplotlib/fonts/ipaexg.ttf",
            "**/site-packages/japanize_matplotlib/fonts/ipaexg.ttf"]:
    hit = glob.glob(pat, recursive=True)
    if hit:
        font_manager.fontManager.addfont(hit[0])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=hit[0]).get_name()
        break

E = Path(__file__).resolve().parent
ART = E / "artifacts"
R = json.loads((ART / "results.json").read_text())
BT = json.loads((ART / "blend_transfer_P3.json").read_text())
LIN = json.loads((ART / "blend_linear.json").read_text())
CAL = json.loads((ART / "exposure_calibration.json").read_text())
BE = BT["breakeven_ratio"]

ORDER = ["none", "abs7", "sgn7", "raw1", "diff14", "raw15"]
ORDER = [v for v in ORDER if v != "nonechk"]
LBL = {"none": "none\n421列\n(=exp289)", "abs7": "★abs7\n428列\n|差分|のみ",
       "sgn7": "sgn7\n428列\n符号つき差分", "raw1": "raw1\n422列\n生 m2 1列",
       "diff14": "diff14\n435列\n abs+符号", "raw15": "raw15\n436列\n生+差分14"}
COL = {"none": "#888888", "abs7": "#d62728", "sgn7": "#ff7f0e", "raw1": "#2ca02c",
       "diff14": "#9467bd", "raw15": "#1f77b4"}


def cells(n_arm=4):
    return {c["variant"]: c for c in BT["cells"].values()
            if c["n_arms"] == n_arm and c["seed"] == 42 and c["variant"] != "nonechk"}


fig, ax = plt.subplots(2, 2, figsize=(16.5, 12))

# ---------------------------------------------------------------- (1) 単体 RMSE
A = ax[0, 0]
vs = [v for v in ORDER if f"{v}_s42" in R["variants"]]
vals = [R["variants"][f"{v}_s42"]["pooled_rmse"] for v in vs]
base = R["variants"]["none_s42"]["pooled_rmse"]
A.bar(range(len(vs)), vals, color=[COL[v] for v in vs])
A.axhline(base, color="k", ls="--", lw=1, label=f"基準 upf10 {base:.4f}")
A.axhline(R["v5na_reference"], color="gray", ls=":", lw=1,
          label=f"geo_v5na {R['v5na_reference']:.4f}")
for i, (v, y) in enumerate(zip(vs, vals)):
    A.text(i, y + 0.004, f"{y:.4f}\n{y-base:+.4f}", ha="center", va="bottom", fontsize=9)
A.set_xticks(range(len(vs)))
A.set_xticklabels([LBL[v] for v in vs], fontsize=8)
A.set_ylim(min(vals) - 0.06, max(vals) + 0.06)
A.set_ylabel("773 geo honest pooled RMSE (ft)")
A.set_title("① ModelB 単体 — M2 露出ラダー(seed 42)")
A.legend(fontsize=8)
A.grid(axis="y", alpha=0.3)

# ---------------------------------------------------------------- (2) ★フロンティア
A = ax[0, 1]
C4 = cells(4)
xs = np.linspace(0, 0.32, 50)
A.plot(xs, BE * xs, "k--", lw=1.5, label=f"損益分岐 傾き {BE:.3f}\n(上なら public 改善)")
A.fill_between(xs, BE * xs, 0.42, color="#2ca02c", alpha=0.08)
for v, c in C4.items():
    if v == "none":
        continue
    cand = [c["exposure"][k] for k in ("w_row_blend", "w_mag_blend",
                                       "w_propagated", "w_propagated_row")]
    w, wlo = max(cand), min(cand)
    A.errorbar(w, -c["delta_blend"], xerr=[[max(w - wlo, 0)], [0]],
               fmt="o", ms=9, color=COL.get(v, "k"), capsize=3)
    A.annotate(v, (w, -c["delta_blend"]), textcoords="offset points", xytext=(7, 4), fontsize=9)
# 参照点: 線形アーム(exp291 §5)と exp283 v6arm
for k, lbl, mk in (("5m_P3", "M2 線形アーム(5arm)", "s"), ("6_P3", "M2 線形アーム(6arm)", "s")):
    s = LIN["summary"][k]
    A.plot(s["w_m2_mean"], -s["delta_vs_4arm"], mk, ms=10, color="#8c564b")
    A.annotate(lbl, (s["w_m2_mean"], -s["delta_vs_4arm"]), textcoords="offset points",
               xytext=(-10, -14), fontsize=8, color="#8c564b")
A.plot(0.206, 0.204, "D", ms=9, color="#e377c2")
A.annotate("exp283 v6arm(単体・LB 実測)", (0.206, 0.204), textcoords="offset points",
           xytext=(-150, 6), fontsize=8, color="#e377c2")
A.set_xlabel("M2 露出 $w_{eff}$(← 誤差棒の左端 = 共線推定 $2.01·w_{row}$)")
A.set_ylabel("CV 利得 $-\\Delta$RMSE (ft)")
A.set_title("② ★利得 vs 露出フロンティア(4アーム P3)\n"
            f"緑の領域に入れば public LB 改善(必要な傾き {BE:.2f})")
A.set_xlim(0, 0.32)
A.set_ylim(0, 0.42)
A.legend(fontsize=8, loc="upper left")
A.grid(alpha=0.3)

# ---------------------------------------------------------------- (3) 転移とΔLB
A = ax[1, 0]
vs2 = [v for v in ORDER if v != "none" and v in C4]
x = np.arange(len(vs2))
d_solo = [-C4[v]["delta_solo"] for v in vs2]
d_bl = [-C4[v]["delta_blend"] for v in vs2]
A.bar(x - 0.2, d_solo, 0.4, label="単体 $-\\Delta$RMSE", color="#4c72b0")
A.bar(x + 0.2, d_bl, 0.4, label="4アーム blend $-\\Delta$RMSE", color="#dd8452")
for i, v in enumerate(vs2):
    A.text(i + 0.2, d_bl[i] + 0.002, f"転移 {C4[v]['transfer']:.2f}", ha="center", fontsize=8)
A.set_xticks(x)
A.set_xticklabels(vs2, fontsize=9)
A.set_ylabel("CV 利得 (ft)")
A.set_title("③ 単体 → ブレンドへの転移")
A.legend(fontsize=8)
A.grid(axis="y", alpha=0.3)

# ---------------------------------------------------------------- (4) LB 予測
A = ax[1, 1]
lb0 = BT["lb_anchor"]["lb"]
preds_hi = [C4[v]["lb_pred_hi_exposure"]["lb_pred"] for v in vs2]
preds_lo = [C4[v]["lb_pred_lo_exposure"]["lb_pred"] for v in vs2]
A.bar(x, preds_hi, 0.5, color=[COL[v] for v in vs2], alpha=0.85, label="露出上限(保守)")
A.plot(x, preds_lo, "kv", ms=8, label="露出下限(楽観)")
A.axhline(lb0, color="k", ls="--", lw=1.5, label=f"exp289 実測 LB {lb0}")
for i, v in enumerate(vs2):
    A.text(i, preds_hi[i] + 0.004, f"{preds_hi[i]:.3f}", ha="center", fontsize=8)
A.set_xticks(x)
A.set_xticklabels(vs2, fontsize=9)
A.set_ylabel("public LB 予測")
A.set_ylim(min(preds_lo + [lb0]) - 0.05, max(preds_hi) + 0.06)
A.set_title("④ public LB 予測(gap 一次近似。低いほど良い)")
A.legend(fontsize=8)
A.grid(axis="y", alpha=0.3)

fig.suptitle("exp291 — exp289 ModelB に M2 を「露出量を変えて」足す", fontsize=15, y=0.995)
fig.tight_layout()
out = E / "exp291_m2_exposure.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print(f"[write] {out}")
