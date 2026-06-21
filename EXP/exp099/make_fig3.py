"""exp099 図3 — Stage B: 逐次ML-in-PFの純粋な実力は使った測定MLを超えない(σ_m>0で単調悪化)。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
R = pd.read_csv(ROOT / "EXP/exp099/stage_b_well.csv")
def pooled(c): return float(np.sqrt(R[c].sum() / R["n"].sum()))
SIG = [1.0, 3.0, 8.0]

geo = [pooled("sse_geo0")] + [pooled(f"sse_geo_{s}") for s in SIG]
full = [pooled("sse_full0")] + [pooled(f"sse_full_{s}") for s in SIG]
xs = [0] + SIG  # σ_m→0 を x=0 に

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(xs, geo, "o-", color="#2196f3", lw=2, label=f"B-geo: 測定=exp075 (σ→0で {geo[0]:.3f})")
ax.plot(xs, full, "s-", color="#4caf50", lw=2, label=f"B-full: 測定=M1 readout (σ→0で {full[0]:.3f})")
ax.axhline(geo[0], color="#2196f3", ls=":", lw=1, alpha=0.6)
ax.axhline(full[0], color="#4caf50", ls=":", lw=1, alpha=0.6)
ax.axhline(11.31, color="#c0504d", ls="--", lw=1.2, label="正準GR-PF 11.31")
for x, g, f in zip(xs, geo, full):
    ax.text(x, g + 0.02, f"{g:.3f}", ha="center", fontsize=8, color="#1565c0")
    ax.text(x, f - 0.05, f"{f:.3f}", ha="center", va="top", fontsize=8, color="#2e7d32")
ax.annotate("σ_m→0 = ML測定そのもの\n(PFの寄与ゼロ)", xy=(0, full[0]), xytext=(1.2, 9.0),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="gray"))
ax.set_xlabel("ML測定の尤度幅 σ_m [ft]  (大きいほど運動モデルが効く)")
ax.set_ylabel("honest pooled RMSE [ft] (773)")
ax.set_title("Stage B: PFにMLを組み込んだ逐次予測の『純粋な実力』\n"
             "= 使った測定ML(10.41/9.42)に等しく、σ_m>0(運動モデル混入)で単調悪化\n"
             "→ PFのループ/運動モデルは正の寄与を一切足さない", fontsize=11, fontweight="bold")
ax.legend(fontsize=9, loc="center right"); ax.grid(alpha=0.25)
ax.set_ylim(9.0, 11.6)
fig.tight_layout(); fig.savefig(ROOT / "EXP/exp099/fig3_stage_b.png", dpi=130); plt.close(fig)
print("geo:", [round(v, 4) for v in geo]); print("full:", [round(v, 4) for v in full])
print("saved fig3_stage_b.png")
