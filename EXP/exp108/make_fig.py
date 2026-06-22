"""exp108 図 — 近傍井組み合わせ ensemble(全773 honest CV): NO-GO + 「見かけの-0.09」の正体分解"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
w = pd.read_csv(HERE / "exp108_well.csv"); n = w["n"].values
def pool(c):
    v = w[c].values; m = np.isfinite(v)
    return float(np.sqrt(np.sum(v[m] ** 2 * n[m]) / n[m].sum()))
base = pool("rmse_base_near4")

fig, ax = plt.subplots(1, 3, figsize=(19, 6))

# ① FINAL-level ensemble configs(NO-GO)
a = ax[0]
cfgs = [("base_near4", "単一nearest4\n(=exp029)"), ("near4_dir4_knerr", "near4+dir4 knerr"),
        ("near4_dir4_mean", "near4+dir4 平均"), ("kmix3456_mean", "K混合{3-6}平均"),
        ("full_mean", "full ens 平均"), ("single_near8", "単一K=8"),
        ("single_dir4", "単一dir4"), ("bag5_mean", "bagging平均")]
vals = [pool(f"rmse_{c}") for c, _ in cfgs]
order = np.argsort(vals)
cols = ["tab:green" if cfgs[i][0] == "base_near4" else ("tab:olive" if abs(vals[i]-base) <= 0.005 else "tab:red") for i in range(len(cfgs))]
a.barh([cfgs[i][1] for i in order], [vals[i] for i in order], color=[cols[i] for i in order])
a.axvline(base, color="k", ls="--", lw=.9)
for y, i in enumerate(order):
    a.text(vals[i] + 0.003, y, f"{vals[i]-base:+.4f}", va="center", fontsize=8)
a.set(title="① FINAL-level 結合: 単一nearest4に勝てない\n最善 near4+dir4 knerr=+0.0006(タイ), bagging/K混合は悪化",
      xlabel="final pooled RMSE (ft)"); a.set_xlim(10.55, 11.35)

# ② RAWUK-level: 公平damp なら純ensemblingは noise
a = ax[1]
labels = ["単一near4\n(基準)", "rawuk結合\nnear45+dir4\n(公平 mean-kmin)", "rawuk結合\nnear4+dir4\n(公平)"]
vrf = [10.6414, 10.6346, 10.6426]
b = a.bar(range(3), vrf, color=["tab:green", "tab:olive", "tab:olive"])
a.axhline(10.6414, color="k", ls="--", lw=.8)
for i, v in enumerate(vrf):
    a.text(i, v + 0.0008, f"{v:.4f}\n{v-10.6414:+.4f}", ha="center", va="bottom", fontsize=9)
a.set(title="② RAWUK(面)level 結合: damp を公平に保てば\n純 ensembling 利得は −0.007ft(ノイズ規模)",
      ylabel="pooled RMSE (ft)"); a.set_ylim(10.62, 10.66); a.set_xticks(range(3)); a.set_xticklabels(labels, fontsize=8)

# ③ 「見かけの -0.09」の正体分解(waterfall)
a = ax[2]
# base 10.6414 -> damp緩和(min-kmin, 平均なし) -0.0475 -> +averaging -0.0430 = 10.5509
steps = ["単一near4\n10.6414", "min-kmin\n(damp緩和)\n平均なし\n−0.048", "+ 面平均\n−0.043", "agent値\n10.5509"]
b0 = 10.6414; d1 = -0.0475; d2 = -0.0430
xs = [0, 1, 2, 3]
a.bar(0, b0, color="tab:green")
a.bar(1, abs(d1), bottom=b0 + d1, color="tab:red", hatch="//", label="damp緩和=exp024/027 LB非転移の罠")
a.bar(2, abs(d2), bottom=b0 + d1 + d2, color="tab:orange", label="面平均(減衰下でのみ顕在)")
a.bar(3, b0 + d1 + d2, color="tab:gray")
a.axhline(b0, color="k", ls="--", lw=.8)
a.set_xticks(xs); a.set_xticklabels(steps, fontsize=8); a.set_ylim(10.50, 10.66)
a.set(title="③ 検証agentの『−0.09 改善』の正体分解\n半分はdamp緩和(LB罠), 残りは減衰下でのみ出る面平均\n→純ensemblingでない", ylabel="pooled RMSE (ft)")
a.legend(fontsize=7.5, loc="upper right")

fig.suptitle("exp108 — 近傍井組み合わせを複数サンプリング→Kriging→結合: NO-GO。単一nearest4(10.6414)が最良。"
             "見かけの−0.09はdamp緩和(LB非転移罠)で純ensemblingは−0.007(ノイズ)。共有nugget(exp106)で平均は原理的に効かない",
             fontsize=10.5, y=1.02)
fig.tight_layout(); fig.savefig(HERE / "fig_ensemble_vs_single.png", dpi=115, bbox_inches="tight")
print("[done] fig_ensemble_vs_single.png (with decomposition)")
print(f"  base={base:.4f}  final-best={min(vals):.4f}  rawuk-fair-best=10.6346  agent(min-kmin)=10.5509  damp-only=10.5939")
