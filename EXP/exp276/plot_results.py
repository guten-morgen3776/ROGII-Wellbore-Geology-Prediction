#!/usr/bin/env python3
"""exp276 — geo-fold 揃え ModelB 2×2 の結果を可視化。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "eval_geo.json"))
v = d["variants"]

fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))

# (1) 4 variant CV + geo線形/アンカー参照線
names = ["geo_v4\n(exp249,nosdf)", "geo_v5base\n(exp265,nosdf)", "geo_v5\n(exp265,+sdf)", "geo_v5na\n(exp249,+sdf)"]
vals = [v["geo_v4"], v["geo_v5base"], v["geo_v5"], v["geo_v5na"]]
cols = ["#999", "#4C72B0", "#55A868", "#C0392B"]
b = ax[0].bar(names, vals, color=cols, alpha=.85)
for bar, val in zip(b, vals):
    ax[0].text(bar.get_x()+bar.get_width()/2, val+0.02, f"{val:.3f}", ha="center", fontsize=10)
ax[0].axhline(6.8073, color="k", ls="--", lw=1.3, label="geo 線形ブレンド 6.8073 (exp275)")
ax[0].axhline(6.8087, color="gray", ls=":", lw=1.2, label="geo アンカー exp265 6.8087")
ax[0].set_ylim(6.5, 7.6); ax[0].set_ylabel("773 honest CV [ft] (geo_kmeans fold)")
ax[0].set_title("geo ModelB 2×2 の CV\n★最良 v5na=6.773 が線形6.807を僅か下回るのみ", fontsize=12)
ax[0].legend(fontsize=8.5, loc="upper right")

# (2) 2×2 deltas + CI
labels = ["⑦d @ exp265\n(v5−v5base)", "⑦d @ exp249\n(v5na−v4)", "交互作用\n(anchor依存性)"]
deltas = [d["d_7d_exp265"], d["d_7d_exp249"], d["interaction"]]
b7d265 = d["boot"]["⑦d @ exp265 (v5−v5base)"]
b7d249 = d["boot"]["⑦d @ exp249 (v5na−v4)"]
bint = d["boot_interaction"]
cis = [(b7d265[0], b7d265[1]), (b7d249[0], b7d249[1]), (bint[0], bint[1])]
y = np.arange(len(labels)); colc = ["#888", "#C0392B", "#8856a7"]
for i, (dl, (lo, hi)) in enumerate(zip(deltas, cis)):
    ax[1].plot([lo, hi], [i, i], color=colc[i], lw=3, alpha=.5)
    ax[1].plot(dl, i, "o", color=colc[i], ms=11)
    ax[1].text(dl, i+0.18, f"{dl:+.3f}\n[{lo:+.2f},{hi:+.2f}]", ha="center", fontsize=8.5)
ax[1].axvline(0, color="k", lw=.8)
ax[1].set_yticks(y); ax[1].set_yticklabels(labels); ax[1].invert_yaxis()
ax[1].set_xlabel("Δ RMSE [ft] (負=改善) + 95%CI")
ax[1].set_title("⑦d(sdf)は弱アンカーで有意に効き(−0.65)\n強アンカーでは非有意(−0.04)=exp265が既にsdf内包", fontsize=12)

# (3) exp269(well-fold)との対比: v5naのedgeがどれだけ縮んだか
ax[2].axis("off")
txt = (
    "★ fold揃えで v5na の「線形超え」がどれだけ縮むか\n\n"
    "  exp269 (well-fold, confound込み):\n"
    "     v5na 6.601  −  exp265 anchor 6.795  =  −0.19\n\n"
    "  exp276 (geo-fold, peer confound除去):\n"
    "     v5na 6.773  −  geo線形/anchor 6.80  =  −0.03\n\n"
    "  → exp269 の −0.19 のうち\n"
    "       ~0.16 (85%) = fold-mismatch peer confound(消えた)\n"
    "       ~0.03        = 残存(best-epoch/露出 confound込み)\n\n"
    "  ★強アンカー土台(v5base/v5)は線形を下回る\n"
    "     (GBDT再学習はアンカーを再生産できず overfit)\n\n"
    "  結論: GBDT非線形スタックの線形超えは\n"
    "         confound除去で実質ノイズに。\n"
    "         線形ブレンド(exp265/exp275, LB6.004)据え置き。"
)
ax[2].text(0.02, 0.98, txt, va="top", ha="left", fontsize=10.5,
           bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#ccc"))

plt.suptitle("exp276 — exp269 ModelB(LGBM stack)を全アーム geo_kmeans fold で再学習(confound除去)",
             fontsize=13, y=1.02)
plt.tight_layout()
out = HERE / "exp276_geo_modelb.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
