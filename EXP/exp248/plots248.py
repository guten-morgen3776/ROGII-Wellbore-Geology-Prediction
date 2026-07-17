#!/usr/bin/env python3
"""exp248: 事実だけの図(exp248_cv.png)。撤回した best52 代理の推定LB は一切載せない。

パネル:
  (1) variant 別 honest CV(full249 / base / geo / e221 / all)
  (2) 誤差分解 level/swing(full249 / UPF(exp247) / e221)= e221 の上積みは swing
  (3) GBDT が抽出する level 補正精度 corr(move, needed) = 特徴の強弱に依らず ~0.37 で頭打ち
全て 773 honest CV 上の実測値。public LB の推定は **載せない**(代理は選択バイアスで撤回、LB は要実測)。
公平難易度の検定は別図 exp248_fair_difficulty.png(fair_difficulty.py)。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

REPO = Path(__file__).resolve().parents[2]
CV = pd.read_csv(REPO / "EXP/exp248/artifacts/cv_variants.csv")
F = np.load(REPO / "EXP/exp242/artifacts/full/oof_full249.npz", allow_pickle=True)
U = np.load(REPO / "EXP/exp247/artifacts/oof_full249_upflevel.npz", allow_pickle=True)
V = np.load(REPO / "EXP/exp248/artifacts/oof_variants.npz", allow_pickle=True)

well = F["well"].astype(str); tgt = F["target"].astype(np.float64)
f249 = F["oof"].astype(np.float64)
FULL249 = dict(rmse=7.8770, level=5.8337, swing=5.2929)
UPF = dict(rmse=7.5745, level=5.4837, swing=5.2251)


def corr_move_needed(pred):
    d = pd.DataFrame({"well": well, "f": f249, "p": pred, "t": tgt})
    g = d.groupby("well", sort=False)[["f", "p", "t"]].mean()
    move = (g["p"] - g["f"]).to_numpy()      # GBDT が動かした level
    need = (g["t"] - g["f"]).to_numpy()      # 必要だった補正
    return float(np.corrcoef(move, need)[0, 1])


c_upf = corr_move_needed(U["oof"].astype(np.float64))
c_e221 = corr_move_needed(V["oof_e221"].astype(np.float64))
print(f"corr(move,needed): UPF={c_upf:.3f}  e221={c_e221:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(16, 5))

# (1) variant 別 CV
order = ["full249", "base", "geo", "e221", "all"]
vals = [FULL249["rmse"]] + [float(CV[CV.variant == v]["rmse"].iloc[0]) for v in order[1:]]
cols = ["#999", "#bbb", "#DD8452", "#C44E52", "#8172B3"]
b = ax[0].bar(np.arange(5), vals, color=cols)
ax[0].axhline(FULL249["rmse"], color="gray", ls=":", lw=1)
ax[0].set_xticks(np.arange(5)); ax[0].set_xticklabels(order)
ax[0].set_ylim(7.0, 8.05)
ax[0].set_title("(1) variant 別 honest CV(773)")
ax[0].set_ylabel("OOF pooled RMSE (ft)")
for i, v in enumerate(vals):
    dlt = v - FULL249["rmse"]
    ax[0].text(i, v + 0.01, f"{v:.3f}" + (f"\n({dlt:+.3f})" if i else ""), ha="center", fontsize=8)
ax[0].text(0.5, 0.06, "★e221 が最良(−0.54)\nall は geo が冗長で悪化", transform=ax[0].transAxes,
           ha="center", fontsize=9, bbox=dict(boxstyle="round", fc="#d9ffd9", ec="green"))

# (2) level/swing 分解
labels = ["full249", "UPF\n(exp247)", "e221\n(exp248)"]
lv = [FULL249["level"], UPF["level"], float(CV[CV.variant == "e221"]["level"].iloc[0])]
sw = [FULL249["swing"], UPF["swing"], float(CV[CV.variant == "e221"]["swing"].iloc[0])]
x = np.arange(3); w = 0.36
ax[1].bar(x - w/2, lv, w, label="level", color="#4C72B0")
ax[1].bar(x + w/2, sw, w, label="swing", color="#DD8452")
ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylim(4.5, 6.1)
ax[1].set_title("(2) 誤差分解: e221 の上積みは swing")
ax[1].set_ylabel("residual (ft)"); ax[1].legend()
for i in range(3):
    ax[1].text(i - w/2, lv[i] + .02, f"{lv[i]:.2f}", ha="center", fontsize=8)
    ax[1].text(i + w/2, sw[i] + .02, f"{sw[i]:.2f}", ha="center", fontsize=8)
ax[1].text(0.5, 0.06, "UPF: level のみ(swing −0.07)\ne221: level+swing(swing −0.36)",
           transform=ax[1].transAxes, ha="center", fontsize=9,
           bbox=dict(boxstyle="round", fc="#fff3cd", ec="#ffc107"))

# (3) level 補正精度の天井
ax[2].bar([0, 1], [c_upf, c_e221], color=["#8172B3", "#C44E52"], width=0.5)
ax[2].axhline(0.37, color="gray", ls="--", label="≈0.37 天井")
ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["UPF(弱いlevel特徴)", "e221(強いlevel特徴)"], fontsize=9)
ax[2].set_ylim(0, 0.6)
ax[2].set_title("(3) GBDT が抽出する level 補正の精度")
ax[2].set_ylabel("corr(move, 必要補正)"); ax[2].legend()
for i, v in enumerate([c_upf, c_e221]):
    ax[2].text(i, v + .02, f"{v:.3f}", ha="center", fontsize=11)
ax[2].text(0.5, 0.06, "特徴の強弱に依らず頭打ち\n= 井別 offset nugget の壁", transform=ax[2].transAxes,
           ha="center", fontsize=9, bbox=dict(boxstyle="round", fc="#ffd9d9", ec="red"))

plt.suptitle("exp248: full249 + exp221系 level特徴 の再学習(773 honest CV の実測のみ / public LB 推定は載せない)", fontsize=12)
plt.tight_layout()
out = REPO / "EXP/exp248/exp248_cv.png"
plt.savefig(out, dpi=110); print("saved", out)
