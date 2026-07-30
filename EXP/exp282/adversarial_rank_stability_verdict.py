"""exp282 adversarial verification of reviewer claim (a):
'the 64-cell ranking does not survive a reseed; signal variance is zero'.

VERDICT: the claim is FACTUALLY CORRECT (reproduced exactly, and confirmed
empirically without simulation), but it CORROBORATES exp282's conclusion
instead of overturning it.
"""
import itertools
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import stats

R = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp282"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3, SURF = "#0b0b0b", "#52514e", "#8a8880", "#fcfcfb"

df = pd.read_csv(f"{R}/results_full.csv", dtype={"mask": str})
m = df[~df.is_repeat].reset_index(drop=True)
r = m.rmse.values
base = float(m.loc[m.cell == "cell00_000000", "rmse"].iloc[0])
gs = ["g_warporig", "g_dup", "g_spread", "g_membpath", "g_smallclus", "g_unused"]
M = m[gs].values
key = {tuple(M[i]): r[i] for i in range(64)}

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), facecolor=SURF)
for ax in axes:
    ax.set_facecolor(SURF)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK3); ax.spines[s].set_linewidth(.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.grid(color="#e6e5e0", lw=.8); ax.set_axisbelow(True)

# P1 -- empirical replicate split (no simulation needed)
ax = axes[0]
A, B = [], []
for k in key:
    if k[5] == 0:
        k1 = list(k); k1[5] = 1
        A.append(key[k]); B.append(key[tuple(k1)])
A, B = np.array(A), np.array(B)
sp = stats.spearmanr(A, B)
ax.scatter(A, B, s=46, color=S1, alpha=.8, lw=0, zorder=3)
lim = [min(A.min(), B.min()) - .004, max(A.max(), B.max()) + .004]
ax.plot(lim, lim, color=INK3, lw=1, ls="--", zorder=2)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("RMSE, 'unused' kept (ft)", color=INK2, fontsize=9.5)
ax.set_ylabel("RMSE, 'unused' dropped (ft)", color=INK2, fontsize=9.5)
ax.annotate(f"Spearman {sp.statistic:+.3f} (p={sp.pvalue:.2f})\nsame winner: NO\ntop-5 overlap 1/5",
            xy=(.04, .96), xycoords="axes fraction", va="top", fontsize=10, color=INK)
ax.set_title("1. CONFIRMED: same 32 configs, new column lottery\n   -> ranking is not reproducible",
             color=INK, fontsize=11, loc="left", pad=10)

# P2 -- variance decomposition
ax = axes[1]
sigs, labs = [], []
for gi, g in enumerate(gs):
    ds = np.array([key[k] - key[tuple(list(k[:gi]) + [0] + list(k[gi+1:]))]
                   for k in key if k[gi] == 1])
    sigs.append(ds.std(ddof=1) / np.sqrt(2)); labs.append(g[2:])
X1 = np.column_stack([np.ones(64)] + [M[:, i] * 2 - 1 for i in range(6)])
b1, *_ = np.linalg.lstsq(X1, r, rcond=None)
sig_anova = np.sqrt(((r - X1 @ b1) ** 2).sum() / 57)
y = np.arange(len(labs) + 3)
vals = sigs + [sig_anova, r.std(ddof=1), 0.008434753544157843]
lb = labs + ["ANOVA resid (57df)", "TOTAL cell sd (63df)", "seed floor used\nby exp282 (2df)"]
cols = [S1] * 6 + [S3, S2, INK3]
ax.barh(y, vals, color=cols, height=.62, zorder=3)
ax.axvline(r.std(ddof=1), color=S2, lw=1.4, ls="--", zorder=4)
ax.set_yticks(y); ax.set_yticklabels(lb, fontsize=9, color=INK2)
ax.grid(axis="y", visible=False)
for yy, v in zip(y, vals):
    ax.annotate(f"{v:.4f}", xy=(v, yy), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK)
ax.set_xlim(0, .026)
ax.set_xlabel("implied per-run lottery sigma (ft)", color=INK2, fontsize=9.5)
ax.annotate("every internal floor lands on ~0.018\n= the TOTAL cell spread\n=> signal variance is 0",
            xy=(.97, .06), xycoords="axes fraction", ha="right", fontsize=9, color=INK)
ax.set_title("2. CONFIRMED: cell spread is 100% lottery", color=INK, fontsize=11,
             loc="left", pad=10)

# P3 -- but the conclusion survives
ax = axes[2]
eff = 2 * b1[1:]
se_eff = 2 * 0.018798 / np.sqrt(64)
tot, se_tot = eff.sum(), se_eff * np.sqrt(6)
items = [("best cell (cell28)\n1-vs-1 contrast", r.min() - base, 1.96 * 0.018798 * np.sqrt(2), S3),
         ("all 139 dropped (cell63)\n1-vs-1 contrast", key[(1,)*6] - base, 1.96 * 0.018798 * np.sqrt(2), S1),
         ("411->272 additive estimate\nfrom all 64 runs", tot, 1.96 * se_tot, S2)]
yp = np.arange(len(items))[::-1]
for yy, (lab, v, e, c) in zip(yp, items):
    ax.errorbar([v], [yy], xerr=[[e], [e]], fmt="o", color=c, ecolor=c, elinewidth=2.6,
                capsize=5, ms=9, zorder=4)
    ax.annotate(f"{v:+.4f} ± {e:.4f}", xy=(v, yy), xytext=(0, 15), textcoords="offset points",
                ha="center", fontsize=9, color=INK)
ax.axvline(0, color=INK2, lw=1.2, zorder=2)
ax.axvspan(-0.03574, 0.03574, color=INK3, alpha=.16, lw=0, zorder=1)
ax.set_yticks(yp); ax.set_yticklabels([i[0] for i in items], fontsize=9, color=INK2)
ax.grid(axis="y", visible=False)
ax.set_ylim(-.7, 2.7)
ax.set_xlabel("delta RMSE vs 411-col baseline (ft), 95% CI at sigma=0.0188", color=INK2, fontsize=9.5)
ax.annotate("shaded = colsample floor exp282 already used (+-0.0357)",
            xy=(.5, .03), xycoords="axes fraction", ha="center", fontsize=8.5, color=INK2)
ax.set_title("3. NOT REFUTED: every exp282 claim still holds\n   at the honest 31-df floor",
             color=INK, fontsize=11, loc="left", pad=10)

fig.suptitle("exp282 adversarial verdict — reviewer claim (a) is CORRECT but CORROBORATES the conclusion "
             "(no improvement / 411->272 free / delta = lottery)", fontsize=12.5, color=INK, y=1.02)
fig.tight_layout()
fig.savefig(f"{R}/adversarial_rank_stability_verdict.png", dpi=150, bbox_inches="tight", facecolor=SURF)
print("saved", f"{R}/adversarial_rank_stability_verdict.png")
print("additive 411->272 = %+.5f +- %.5f (95%%CI [%+.5f, %+.5f])" % (tot, se_tot, tot-1.96*se_tot, tot+1.96*se_tot))
