"""exp162 figure: honest 773-CV decomposition of the LB-7295 public notebook vs its public LB."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.metrics import root_mean_squared_error as rmse

SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"
A = np.load(f"{SCRATCH}/sp45_full_oof.npz", allow_pickle=True)
ytrue = A["ytrue"].astype(float); base = A["base"].astype(float)
sub1 = A["sub1"].astype(float); sub2 = A["sub2"].astype(float)
blend = A["blend"].astype(float); proj = A["proj"].astype(float)
F = np.load(f"{SCRATCH}/final_blend_oof.npz", allow_pickle=True)
final = F["final"].astype(float); fle = F["fleongg"].astype(float)

rows = [
    ("flat persistence (exp001照合)", rmse(ytrue, base), "#999999"),
    ("sp45 sub_1: GBDT stack+PP", rmse(ytrue, sub1), "#6baed6"),
    ("sp45 sub_2: PF+beam+selector", rmse(ytrue, sub2), "#6baed6"),
    ("sp45: 0.3·sub1+0.7·sub2", rmse(ytrue, blend), "#3182bd"),
    ("sp45 full (+projection)", rmse(ytrue, proj), "#08519c"),
    ("fleongg (likpf stack+PP)", rmse(ytrue, fle), "#74c476"),
    ("最終 0.55·sp45+0.45·fleongg\n(honest=private相当)", rmse(ytrue, final), "#e6550d"),
]
labels = [r[0] for r in rows]; vals = [r[1] for r in rows]; cols = [r[2] for r in rows]
LB = 7.295

fig, ax = plt.subplots(figsize=(11, 6.2))
yp = np.arange(len(rows))[::-1]
ax.barh(yp, vals, color=cols, edgecolor="black", height=0.62)
for y, v in zip(yp, vals):
    ax.text(v + 0.06, y, f"{v:.3f}", va="center", fontsize=11, fontweight="bold")
ax.axvline(LB, color="red", ls="--", lw=2)
ax.text(LB, len(rows)-0.3, f"  public LB = {LB}", color="red", fontsize=11, fontweight="bold", va="top")
ax.set_yticks(yp); ax.set_yticklabels(labels, fontsize=10.5)
ax.set_xlabel("honest 773-well pooled RMSE (ft)  ← 小さいほど良い", fontsize=11)
ax.set_xlim(6.8, 16.3)
final_cv = rmse(ytrue, final)
ax.set_title(f"LB-7295 公開NB の honest CV 再構成（leak除外, 773井全)\n"
             f"最終 honest CV = {final_cv:.3f} ft  vs  public LB {LB}  →  差 {final_cv-LB:+.2f} ft は overlap-override リーク主因",
             fontsize=12)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("EXP/exp162/fig_honest_cv.png", dpi=130)
print("saved EXP/exp162/fig_honest_cv.png")
print("\n=== honest 773-CV table ===")
for l, v, _ in rows:
    print(f"  {l.splitlines()[0]:38s} {v:.4f}")
print(f"  public LB (overlap-override leak) {LB}")
