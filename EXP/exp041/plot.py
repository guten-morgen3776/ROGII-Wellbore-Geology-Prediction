"""exp041 figure (English labels; japanize not in venv)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
res = pd.read_csv(os.path.join(HERE, "combiner_results.csv"))
LIN2 = 8.6179

# ablation (from ablation.py, lam=0.5): (name, tw-OOF); Δ vs lin2 computed below
ABL = [
    ("ALL (60 feat)", 8.3492),
    ("wellfeat-only\n(no preds, gap+0.01)", 8.3636),
    ("NO-SPATIAL\n(drop x/y/iso/cloud)", 8.3326),
    ("geology+typewell", 8.4961),
    ("consistency-only", 8.3962),
    ("seedstd-only (3)", 8.6088),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

# Panel 1: lambda sweep
ax1.axhline(LIN2, color="k", ls="--", lw=1.5, label=f"deployed lin2 = {LIN2:.3f}")
ax1.plot(res.lam, res.well_oof, "o-", color="C0", label="well-fold OOF")
ax1.plot(res.lam, res.tw_oof, "s-", color="C3", label="typewell-fold OOF (honest)")
for _, r in res.iterrows():
    if r.lam in (0.5,):
        ax1.annotate(f"{r.tw_oof:.3f}\nP(gain)={r.pgain:.2f}", (r.lam, r.tw_oof),
                     textcoords="offset points", xytext=(6, 10), fontsize=9, color="C3")
ax1.set_xlabel("shrinkage λ  (0=global lin2, 1=pure GBDT)")
ax1.set_ylabel("pooled OOF RMSE (ft)")
ax1.set_title("Gated combiner beats lin2 on honest tw-fold\n(shrinkage λ=0.5 best; λ=1 overfits)")
ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

# Panel 2: ablation Δ vs lin2 (= tw-OOF - LIN2)
names = [a[0] for a in ABL]; deltas = [a[1] - LIN2 for a in ABL]
cols = ["C3" if "NO-SPATIAL" in n else ("C2" if "seedstd-only" in n else "C0") for n in names]
y = np.arange(len(names))
ax2.barh(y, deltas, color=cols)
for i, d in enumerate(deltas):
    ax2.text(d - 0.003, i, f"{d:+.3f}", va="center", ha="right", fontsize=9)
ax2.set_xlim(-0.32, 0.02)
ax2.axvline(0, color="k", lw=1)
ax2.set_yticks(y); ax2.set_yticklabels(names, fontsize=8)
ax2.invert_yaxis()
ax2.set_xlabel("Δ tw-OOF vs lin2 (ft)   (negative = gain)")
ax2.set_title("Gain survives dropping SPATIAL features (red, best)\nbut NOT from seed_std alone (green, ~0)")
ax2.grid(alpha=0.3, axis="x")

fig.suptitle("exp041: soft GATED combiner (per-well oracle weights -> GBDT on exp031 harm axes -> shrink)",
             fontsize=12, y=1.02)
fig.tight_layout()
out = os.path.join(HERE, "exp041_plot.png")
fig.savefig(out, dpi=120, bbox_inches="tight")
print("saved ->", out)
