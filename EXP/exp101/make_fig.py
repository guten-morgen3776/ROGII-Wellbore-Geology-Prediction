"""exp101 Probe 2 summary figure: corr(observed dGR, X) for 6 predictors (FULL 773)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))

# Full 773-well results (W=8ft, eval zone, both GR endpoints present).
labels = [
    "(a) GR'·dTVT\n(連鎖律=正)",
    "(b) GR'·dpos\n(posを追うと仮定)",
    "(c) GR'·(dpos-dZ)\n(=a, 数値検算)",
    "(d) -GR'·dZ\n(dZ項のみ)",
    "(e) 生 dpos",
    "(f) 生 dTVT",
]
corrs = [0.1329, 0.0310, 0.1329, 0.0499, -0.0003, -0.0039]
colors = ["#2ca02c", "#d62728", "#7f7f7f", "#ff7f0e", "#1f77b4", "#9467bd"]

fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.barh(range(len(labels)), corrs, color=colors, alpha=0.85)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=10)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("corr( 観測 ΔGR , X )", fontsize=12)
ax.set_xlim(-0.02, 0.16)
for i, (b, c) in enumerate(zip(bars, corrs)):
    ax.text(c + (0.003 if c >= 0 else -0.003), i, f"{c:+.4f}",
            va="center", ha="left" if c >= 0 else "right", fontsize=10, fontweight="bold")
ax.set_title(
    "Probe 2: ΔGR は dpos でなく dTVT を追う(GR変化はdipにブラインド)\n"
    "FULL 773井 / W=8ft / 評価ゾーン / GR両端実在 / n=1,979,439 ペア",
    fontsize=12.5)
ax.grid(axis="x", alpha=0.3)

# Annotate the key contrast.
ax.annotate(
    "(a)=(c)=0.133  ≫  (b)=0.031\n→ -dZ 項は必須。\nGR'·dpos は dGR を説明しない。\n"
    "GRはdipにブラインド(dpos=dZでGR一定)。",
    xy=(0.133, 0), xytext=(0.075, 2.6),
    fontsize=10, color="#222",
    bbox=dict(boxstyle="round", fc="#fff7e6", ec="#cc8800", alpha=0.9))

fig.tight_layout()
p = os.path.join(HERE, "fig_probe2_corr.png")
fig.savefig(p, dpi=140, bbox_inches="tight")
print(f"wrote {p}")
