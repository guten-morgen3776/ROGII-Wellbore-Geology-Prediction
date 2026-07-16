#!/usr/bin/env python3
"""exp247: CV分解 + full249比較 + 推定LBアンカー図。"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 日本語フォント(japanize-matplotlib はローカルpyで壊れ得るので ipaexg 直接 addfont)
try:
    import japanize_matplotlib  # noqa
except Exception:
    for cand in ["/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf",
                 str(Path.home() / "Library/Fonts/ipaexg.ttf")]:
        if Path(cand).exists():
            matplotlib.font_manager.fontManager.addfont(cand)
            matplotlib.rcParams["font.family"] = "IPAexGothic"
            break

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "EXP" / "exp247" / "artifacts"
cv = pd.read_csv(ART / "cv_summary.csv")
folds = cv[cv.fold != 0]
oof = cv[cv.fold == 0].iloc[0]

fig, ax = plt.subplots(1, 3, figsize=(16, 5))

# (1) per-fold RMSE
ax[0].bar(folds.fold.astype(int).astype(str), folds.rmse, color="#4C72B0")
ax[0].axhline(oof.rmse, color="crimson", ls="--", label=f"OOF pooled {oof.rmse:.4f}")
ax[0].set_title("exp247 full249+UPF-level  fold別 RMSE")
ax[0].set_xlabel("fold"); ax[0].set_ylabel("RMSE (drift, ft)"); ax[0].legend()
for x_, v in zip(folds.fold.astype(int), folds.rmse):
    ax[0].text(x_-1, v+0.02, f"{v:.3f}", ha="center", fontsize=8)

# (2) full249 vs full249+UPF  level/swing 分解
labels = ["RMSE", "level", "swing"]
f249 = [7.876982, 5.833680, 5.292918]      # exp242 再現値
upf = [oof.rmse, oof.level, oof.swing]
xpos = np.arange(3); w = 0.36
ax[1].bar(xpos-w/2, f249, w, label="full249 (exp242) 7.877", color="#999999")
ax[1].bar(xpos+w/2, upf, w, label=f"full249+UPF (exp247) {oof.rmse:.3f}", color="#C44E52")
ax[1].set_xticks(xpos); ax[1].set_xticklabels(labels)
ax[1].set_title("UPF-level 追加の効果 (主に level を改善)")
ax[1].set_ylabel("residual (ft)"); ax[1].legend()
for i,(a,b) in enumerate(zip(f249, upf)):
    ax[1].text(i-w/2, a+0.03, f"{a:.2f}", ha="center", fontsize=8)
    ax[1].text(i+w/2, b+0.03, f"{b:.2f}", ha="center", fontsize=8, color="#C44E52")

# (3) 推定LB: CV→LB アンカー(full249系の実測LB)
# (CV, LB, label)
pts = [
    (7.910803, 7.011, "baseline_d_v1"),
    (7.876982, 7.093, "full249 raw"),
    (7.808350, 7.044, "full249+Udeg4"),
    (7.570920, 6.858, "scheme2(UPF gate)"),
    (7.497052, 6.860, "full249_into6903"),
]
cvv = np.array([p[0] for p in pts]); lbv = np.array([p[1] for p in pts])
# 線形回帰で CV→LB
A = np.polyfit(cvv, lbv, 1)
est = np.polyval(A, oof.rmse)
xs = np.linspace(7.45, 7.95, 50)
ax[2].plot(xs, np.polyval(A, xs), color="#888", ls="--", label=f"線形fit LB={A[0]:.2f}·CV+{A[1]:.2f}")
ax[2].scatter(cvv, lbv, color="#4C72B0", zorder=3)
for c,l,t in pts:
    ax[2].annotate(t, (c,l), fontsize=7, xytext=(3,3), textcoords="offset points")
ax[2].scatter([oof.rmse],[est], color="crimson", marker="*", s=260, zorder=4,
              label=f"exp247 CV{oof.rmse:.3f} → 推定LB {est:.2f}")
ax[2].set_title("推定 public LB (full249系 実測LBアンカー)")
ax[2].set_xlabel("honest CV (OOF RMSE)"); ax[2].set_ylabel("public LB"); ax[2].legend(fontsize=8)

plt.tight_layout()
out = REPO / "EXP" / "exp247" / "exp247_cv_lb.png"
plt.savefig(out, dpi=110)
print("saved", out)
print(f"linear-fit 推定LB = {est:.3f}")
# 追加の2推定
print(f"加法(full249 gap -0.784) 推定LB = {oof.rmse - 0.784:.3f}")
print(f"乗法(full249 LB×比率) 推定LB = {7.093 * oof.rmse/7.876982:.3f}")
