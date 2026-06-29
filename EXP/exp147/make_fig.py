"""
exp147 — comparison figure: 6-stage (exp144 full64) vs 5-stage (deepest pool removed).
Run: EXP/exp008/.venv/bin/python EXP/exp147/make_fig.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
s5 = json.load(open(HERE / "retrain/pool5_full64/summary.json"))
s6 = json.load(open(ROOT / "EXP/exp144/retrain/full64/summary.json"))
gap = json.load(open(HERE / "gap_numbers.json")) if (HERE / "gap_numbers.json").exists() else None

cv6, cv5 = s6["honest_cv_tvt"], s5["honest_cv_tvt"]
f6, f5 = s6["fold_rmse_delta"], s5["fold_rmse_delta"]

n_panels = 4 if gap else 3
fig, ax = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 5.2))

# panel 1: honest CV
b = ax[0].bar(["6段\n(exp144)", "5段\n(pool削除)"], [cv6, cv5], color=["#1f77b4", "#d62728"])
ax[0].bar_label(b, fmt="%.4f", fontsize=11)
ax[0].axhline(cv6, ls="--", color="gray", alpha=0.6)
ax[0].set_ylabel("honest CV (pooled TVT RMSE, ft)")
ax[0].set_title(f"(1) honest CV  Δ={cv5-cv6:+.4f}ft\n params 399k→331k (-17%)")
ax[0].set_ylim(min(cv5, cv6) - 0.3, max(cv5, cv6) + 0.3)

# panel 2: per-fold CV (delta space)
x = np.arange(5); w = 0.38
ax[1].bar(x - w/2, f6, w, label="6段", color="#1f77b4")
ax[1].bar(x + w/2, f5, w, label="5段", color="#d62728")
ax[1].set_xticks(x); ax[1].set_xticklabels([f"f{i}" for i in range(5)])
ax[1].set_ylabel("fold val RMSE (delta, ft)"); ax[1].set_title("(2) fold別 val RMSE")
ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")

# panel 3: params
bp = ax[2].bar(["6段", "5段"], [399477/1000, 331311/1000], color=["#1f77b4", "#d62728"])
ax[2].bar_label(bp, fmt="%.0fk", fontsize=11)
ax[2].set_ylabel("パラメータ数 (×1000)"); ax[2].set_title("(3) パラメータ -17.1%")

# panel 4: overfitting gap
if gap:
    g6, g5 = gap["6stage"], gap["5stage"]
    cats = ["train", "val", "gap=val−train"]
    v6 = [g6["mean_train_rmse"], g6["mean_val_rmse"], g6["mean_gap"]]
    v5 = [g5["mean_train_rmse"], g5["mean_val_rmse"], g5["mean_gap"]]
    x = np.arange(3); w = 0.38
    b6 = ax[3].bar(x - w/2, v6, w, label="6段", color="#1f77b4")
    b5 = ax[3].bar(x + w/2, v5, w, label="5段", color="#d62728")
    ax[3].bar_label(b6, fmt="%.2f", fontsize=8); ax[3].bar_label(b5, fmt="%.2f", fontsize=8)
    ax[3].set_xticks(x); ax[3].set_xticklabels(cats, fontsize=9)
    ax[3].set_ylabel("pooled TVT RMSE (ft)")
    ax[3].set_title(f"(4) 過学習ギャップ\n gap変化(5−6)={gap['gap_change_5_minus_6']:+.3f}ft")
    ax[3].legend(); ax[3].grid(alpha=0.3, axis="y")

fig.suptitle("exp147 — 最深pool 1段削除(5段)で再学習: CV・過学習・パラメータ A/B (同一分割)", fontweight="bold")
fig.tight_layout()
fig.savefig(HERE / "exp147_compare.png", dpi=110)
print("wrote exp147_compare.png  (6stage CV=%.4f, 5stage CV=%.4f, Δ=%+.4f)" % (cv6, cv5, cv5 - cv6))
