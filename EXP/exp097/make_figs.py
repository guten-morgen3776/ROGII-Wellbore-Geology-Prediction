"""exp097 図: 多峰の偏相関 / 粒子seed掃引(発散は本質的) / GR強度掃引(過剰移動はGR追従でない)。"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP/exp097"
m = pd.read_csv(OUT / "merged.csv")
sw = pd.read_csv(OUT / "particle_seed_sweep.csv")
ez = pd.read_csv(OUT / "easy_overmove.csv")

# fig1: 多峰指標の 生 vs 偏相関(persist制御)
def partial(a, ctrl, y):
    ra = m[a].values - np.polyval(np.polyfit(m[ctrl], m[a], 1), m[ctrl])
    ry = m[y].values - np.polyval(np.polyfit(m[ctrl], m[y], 1), m[ctrl])
    return stats.spearmanr(ra, ry).statistic
mets = ["frac_ambig", "n_modes", "frac_argmax_far", "gr_match_oracle", "pos_lin_resid", "persist_rmse"]
raw = [stats.spearmanr(m[p], m.frac_seed_div).statistic for p in mets]
par = [partial(p, "persist_rmse", "frac_seed_div") if p != "persist_rmse" else np.nan for p in mets]
fig, ax = plt.subplots(figsize=(10, 5.4))
x = np.arange(len(mets)); wd = 0.38
ax.bar(x - wd/2, raw, wd, label="生 ρ(frac_div)", color="#90a4ae")
ax.bar(x + wd/2, par, wd, label="偏相関 ρ(・|persist)", color="#7b3fa0")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(mets, rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Spearman ρ vs frac_seed_div(発散)")
ax.set_title("① 多峰(frac_ambig)は難易度を制御すると発散と+0.41\n(生では難易度に抑制され見えない)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.25, axis="y")
fig.tight_layout(); fig.savefig(OUT / "fig1_ambiguity_partial.png", dpi=140); plt.close(fig)

# fig2: 粒子/seed 掃引(発散は本質的)
def rms(sub, c): return float(np.sqrt(np.mean(sub[c].dropna() ** 2)))
sets = [("div>0", sw[sw.frac_seed_div > 0]), ("div>0.5", sw[sw.frac_seed_div > 0.5]), ("ctrl", sw[sw.frac_seed_div == 0])]
cfgs = ["base", "hiN", "hiS", "bothHi"]
labels = ["base\n300/32", "粒子2000\n/32", "seed128\n/300", "両方\n2000/128"]
fig, ax = plt.subplots(figsize=(9.5, 5.6))
xx = np.arange(len(cfgs)); w = 0.26
for i, (nm, sub) in enumerate(sets):
    vals = [rms(sub, c) for c in cfgs]
    ax.bar(xx + (i-1)*w, vals, w, label=f"{nm} (N={len(sub)})")
ax.set_xticks(xx); ax.set_xticklabels(labels)
ax.set_ylabel("RMSE の RMS [ft]")
ax.set_title("② 粒子6.7倍・seed4倍でも発散井は不変(~5%)\n=発散は粒子枯渇でなく本質的(尤度が誤モードを確信)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.25, axis="y")
fig.tight_layout(); fig.savefig(OUT / "fig2_compute_sweep.png", dpi=140); plt.close(fig)

# fig3: GR強度掃引 + w*
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
ax = axs[0]
gss = [1, 2, 4, 8]
for grp, col in [("easy", "#4caf50"), ("hard", "#c0504d")]:
    s = ez[ez.grp == grp]
    rmses = [rms(s, f"rmse_gs{g}") for g in gss]
    ax.plot(gss, rmses, "o-", color=col, label=f"{grp} PF")
    ax.axhline(rms(s, "rmse_persist"), color=col, ls="--", alpha=0.6, label=f"{grp} persist")
ax.set_xlabel("gs_mult(右=GRを弱める)"); ax.set_ylabel("RMSE [ft]")
ax.set_title("③ GRを弱めると易井も悪化\n=過剰移動はGR追従でない(GRは抑制側)", fontweight="bold")
ax.legend(fontsize=9); ax.grid(alpha=0.25)
ax = axs[1]
for grp, col in [("easy", "#4caf50"), ("hard", "#c0504d")]:
    s = ez[ez.grp == grp]
    ax.hist(s.w_star, bins=21, range=(0, 1), alpha=0.6, color=col, label=f"{grp} (median w*={s.w_star.median():.2f})")
ax.set_xlabel("最適縮約 w*  (1=PFそのまま, 0=persist)"); ax.set_ylabel("井数")
ax.set_title("④ 易井は w*≈0.4(persistへ寄せると改善)\n難井は w*=1.0(PFそのまま)", fontweight="bold")
ax.legend(fontsize=9); ax.grid(alpha=0.25, axis="y")
fig.tight_layout(); fig.savefig(OUT / "fig3_gr_strength_and_shrink.png", dpi=140); plt.close(fig)
print("saved fig1,2,3")
