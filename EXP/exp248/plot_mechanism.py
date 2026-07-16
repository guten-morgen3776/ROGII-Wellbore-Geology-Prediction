#!/usr/bin/env python3
"""exp248: なぜ exp221 は UPF より CV は勝つのに public は依然転移しないか の分解図。"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

REPO = Path(__file__).resolve().parents[2]

# full249 / UPF(exp247) / e221(exp248) の level・swing・corr(move,needed)・best52Δ
labels = ["full249", "UPF(exp247)\n弱level", "e221(exp248)\n強level+shape"]
cv = [7.877, 7.574, 7.337]
level = [5.834, 5.484, 5.434]
swing = [5.293, 5.225, 4.931]
corr_mn = [None, 0.369, 0.377]     # move-needed 相関(level 補正精度)
best52_delta = [0.0, 0.324, 0.190] # public52代理 での full249 比 Δ(>0=悪化)

fig, ax = plt.subplots(1, 3, figsize=(16, 5))

# (1) level/swing 分解
x = np.arange(3); w = 0.36
ax[0].bar(x - w/2, level, w, label="level", color="#4C72B0")
ax[0].bar(x + w/2, swing, w, label="swing", color="#DD8452")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8)
ax[0].set_title("誤差分解: UPFはlevelのみ / e221はlevel+swing")
ax[0].set_ylabel("residual (ft)"); ax[0].legend()
for i in range(3):
    ax[0].text(i - w/2, level[i]+.03, f"{level[i]:.2f}", ha="center", fontsize=8)
    ax[0].text(i + w/2, swing[i]+.03, f"{swing[i]:.2f}", ha="center", fontsize=8)

# (2) level 補正精度 corr(move,needed) = 天井 ~0.37
ax[1].bar([1, 2], [corr_mn[1], corr_mn[2]], color=["#8172B3", "#C44E52"])
ax[1].set_xticks([1, 2]); ax[1].set_xticklabels(["UPF", "e221"])
ax[1].axhline(0.37, color="gray", ls="--", label="≈0.37 天井")
ax[1].set_ylim(0, 0.6)
ax[1].set_title("GBDTが抽出するlevel補正の精度\ncorr(move, 必要補正)=強弱で不変")
ax[1].set_ylabel("corr(move, needed)"); ax[1].legend()
for i, v in zip([1, 2], [corr_mn[1], corr_mn[2]]):
    ax[1].text(i, v+.02, f"{v:.3f}", ha="center", fontsize=10)

# (3) public52代理 での悪化 vs 全CV改善
cv_gain = [0.0, 7.877-7.574, 7.877-7.337]  # full CV 改善(>0=改善)
ax[2].bar(x - w/2, cv_gain, w, label="全773 CV改善", color="#55A868")
ax[2].bar(x + w/2, best52_delta, w, label="public52代理 悪化", color="#C44E52")
ax[2].axhline(0, color="k", lw=.8)
ax[2].set_xticks(x); ax[2].set_xticklabels(labels, fontsize=8)
ax[2].set_title("★CVは改善だが public代理は悪化(両者とも非転移)")
ax[2].set_ylabel("Δ RMSE (ft)"); ax[2].legend()
for i in range(3):
    ax[2].text(i - w/2, cv_gain[i]+.01, f"-{cv_gain[i]:.2f}" if cv_gain[i] else "0", ha="center", fontsize=8, color="#2a6", )
    ax[2].text(i + w/2, best52_delta[i]+.01, f"+{best52_delta[i]:.2f}" if best52_delta[i] else "0", ha="center", fontsize=8, color="#C44E52")

plt.tight_layout()
out = REPO / "EXP/exp248/exp248_mechanism.png"
plt.savefig(out, dpi=110); print("saved", out)
