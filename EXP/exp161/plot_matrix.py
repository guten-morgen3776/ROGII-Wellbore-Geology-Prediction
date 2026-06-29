"""exp161 — 上限確認の結果図。matrix_results.csv を読んでバー図にする。"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "matrix_results.csv")


def get(scheme, peer, group):
    r = df[(df.scheme == scheme) & (df.peer == peer) & (df.group == group)]
    return float(r.pooled.iloc[0]) if len(r) else np.nan


fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

# --- (1) 全773 LOO: group の honest CV(信頼できる物差し)---
ax = axes[0]
labels = ["exp029\n(base)", "+group\n(exp117)"]
vals = [get("none", "none", 0), get("none", "none", 1)]
bars = ax.bar(labels, vals, color=["#888", "#4C72B0"])
ax.axhline(15.9099, ls="--", c="r", lw=1, label="flat persistence 15.91")
ax.set_ylim(10.55, 10.70)
ax.set_ylabel("pooled RMSE (ft)")
ax.set_title("(1) 全773 LOO honest CV\ngroup augment の信頼できる物差し")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=10)
ax.legend(loc="upper right", fontsize=8)

# --- (2) spatial(クラスタ)シナリオ: peer/group/oracle ---
ax = axes[1]
cats = ["none", "geomatch", "oracle"]
g0 = [get("spatial", c, 0) for c in cats]
g1 = [get("spatial", c, 1) for c in cats]
x = np.arange(len(cats)); w = 0.38
b0 = ax.bar(x - w / 2, g0, w, label="group off", color="#888")
b1 = ax.bar(x + w / 2, g1, w, label="group on (exp161)", color="#4C72B0")
ax.set_xticks(x); ax.set_xticklabels(["peer=none\n(C0)", "peer=geomatch\n(deploy)", "peer=oracle\n(情報上限)"])
ax.set_ylabel("pooled RMSE (ft)")
ax.set_title("(2) spatial(クラスタ)シナリオ\npeer 利得 = exp047 と同型 (CV≫LB 注意)")
for bars in (b0, b1):
    for b in bars:
        v = b.get_height()
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
ax.legend(fontsize=8)

# --- (3) random(散在)シナリオ: peer の無害性 ---
ax = axes[2]
cats = ["none", "geomatch"]
g0 = [get("random", c, 0) for c in cats]
g1 = [get("random", c, 1) for c in cats]
x = np.arange(len(cats)); w = 0.38
b0 = ax.bar(x - w / 2, g0, w, label="group off", color="#888")
b1 = ax.bar(x + w / 2, g1, w, label="group on", color="#4C72B0")
ax.set_xticks(x); ax.set_xticklabels(["peer=none", "peer=geomatch"])
ax.set_ylabel("pooled RMSE (ft)")
ax.set_title("(3) random(散在)シナリオ\npeer の無害性確認")
for bars in (b0, b1):
    for b in bars:
        v = b.get_height()
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
ax.legend(fontsize=8)

fig.suptitle("exp161 — offset-UK 上限確認: exp117(group) ⊕ exp047(peer)", fontsize=13, y=1.02)
fig.tight_layout()
out = HERE / "fig_matrix.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print("wrote", out)
