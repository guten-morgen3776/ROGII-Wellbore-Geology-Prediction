"""exp283 事前観測の可視化(計画書 §2 の根拠図)。probe_m2_decorrelation.py の実測値を図示。"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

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

OUT = Path(__file__).resolve().parent

# probe_m2_decorrelation.py の実測値(2026-07-27)
STANDALONE = [("persistence", 15.9099, None, None), ("WARP", 11.0542, 8.975, 6.454),
              ("HMM", 11.0444, 8.622, 6.902), ("M1(=exp195)", 9.7576, 7.950, 5.658),
              ("★M2", 9.3354, 7.475, 5.592), ("M3", 9.3580, 7.448, 5.665),
              ("SDF", 8.0830, 5.901, 5.524), ("full249", 7.9543, 5.937, 5.293),
              ("exp265 blend", 6.8087, 5.069, 4.546)]
CORR = [("full249", 0.592, 0.411), ("WARP", 0.508, 0.224), ("HMM", 0.241, 0.134),
        ("SDF", 0.390, 0.177), ("exp265", 0.562, 0.346)]
SLSQP = [("base4\n(=exp275)", 6.8016), ("+M2", 6.6505), ("+M3", 6.6597), ("+M2+M3", 6.6501)]
WSCAN_M2 = (0.17, 6.6746)

fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))

# (1) standalone ラダー
a = ax[0, 0]
names = [n for n, *_ in STANDALONE]
vals = [v for _, v, *_ in STANDALONE]
cols = ["#999"] + ["#7f7f7f"] * 2 + ["#1f77b4"] + ["#d62728", "#ff9896"] + ["#7f7f7f"] * 2 + ["#2ca02c"]
a.barh(range(len(names)), vals, color=cols)
a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=9)
a.invert_yaxis()
for i, v in enumerate(vals):
    a.text(v + 0.15, i, f"{v:.3f}", va="center", fontsize=8)
a.set_xlabel("773 honest pooled RMSE (ft)")
a.set_title("① M2 単体 9.335 は WARP/HMM(11.0)より強く SDF/full249(8.0)に次ぐ\n"
            "= 材料アームとして十分な強度", fontsize=10)
a.set_xlim(0, 18)

# (2) 残差相関(生 vs 縮み除去後)
a = ax[0, 1]
xs = np.arange(len(CORR))
a.bar(xs - 0.2, [r for _, r, _ in CORR], 0.4, color="#aec7e8", label="生 corr")
a.bar(xs + 0.2, [d for _, _, d in CORR], 0.4, color="#d62728", label="縮み除去後 corr (exp278方式)")
a.set_xticks(xs); a.set_xticklabels([n for n, _, _ in CORR], fontsize=9)
for i, (_, r, d) in enumerate(CORR):
    a.text(i - 0.2, r + .01, f"{r:.2f}", ha="center", fontsize=8)
    a.text(i + 0.2, d + .01, f"{d:.2f}", ha="center", fontsize=8)
a.axhline(0.5, ls="--", lw=1, color="k")
a.set_ylabel("残差相関 vs M2"); a.set_ylim(0, 0.72)
a.legend(fontsize=8)
a.set_title("② M2 は既存4アームと脱相関(縮み除去後 0.13-0.41)\n"
            "★最も近いのは full249(0.41)、最も遠いのは HMM(0.13)", fontsize=10)

# (3) 5アーム凸ブレンド(SLSQP, in-sample = 楽観上限)
a = ax[1, 0]
n2 = [n for n, _ in SLSQP]; v2 = [v for _, v in SLSQP]
b = a.bar(n2, v2, color=["#2ca02c", "#d62728", "#ff9896", "#8c564b"])
for r, v in zip(b, v2):
    a.text(r.get_x() + r.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=9)
a.axhline(6.8016, ls="--", lw=1, color="#2ca02c")
a.axhline(6.7735, ls=":", lw=1.2, color="#9467bd")
a.text(2.6, 6.7745, "geo_v5na (LGBMスタック) 6.7735", fontsize=8, color="#9467bd", ha="right")
a.set_ylim(6.62, 6.83); a.set_ylabel("773 pooled RMSE (ft)")
a.set_title(f"③ ★M2 を第5アームとして凸ブレンドに足すと −0.151\n"
            f"(w_M2=0.195。M3 の上積みは +0.000 = M2 で尽きる)", fontsize=10)

# (4) public LB の事前予測
a = ax[1, 1]
w = np.linspace(0, 0.35, 100)
cv_now, gap_now, gap_m2 = 6.7735, -0.834, +1.107
cv = cv_now - 0.151 * np.minimum(w / 0.195, 1.0)
gap = gap_now + w * (gap_m2 - gap_now)
a.plot(w, cv, color="#d62728", lw=2, label="773 honest CV (=private 期待)")
a.plot(w, cv + gap, color="#1f77b4", lw=2, label="public LB 予測 (gap 一次近似)")
a.axhline(5.939, ls="--", lw=1, color="#1f77b4")
a.text(0.005, 5.96, "現 public LB 5.939 (geo_v5na)", fontsize=8, color="#1f77b4")
a.axvline(0.195, ls=":", lw=1, color="k")
a.text(0.2, 6.9, "SLSQP w*=0.195", fontsize=8)
a.set_xlabel("M2 の実効ウェイト w"); a.set_ylabel("RMSE (ft)")
a.legend(fontsize=8)
a.set_title("④ ★事前登録した予測: CV は下がるが public LB は上がる\n"
            "M2 の gap は +1.107(public不利)、現ブレンドは −0.834(public有利)", fontsize=10)

fig.suptitle("exp283 事前観測 — exp233 M2/M3 を exp276 geo_v5na に足す価値の見積り(2026-07-27 実測)", fontsize=13)
fig.tight_layout()
p = OUT / "exp283_probe.png"
fig.savefig(p, dpi=120)
print(f"[plot] {p}")
