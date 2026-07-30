"""exp282 adversarial check of the [major] "cell28 is the factorial model's biggest
outlier / Lenth says all 63 contrasts are noise" claim.

Verdict: every number reproduces exactly, but the claim RE-DERIVES exp282's conclusion
instead of overturning it. Produces adversarial_lenth_factorial_verdict.png.
"""
import itertools
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import stats

EXP = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp282"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"
SURF = "#fcfcfb"

df = pd.read_csv(f"{EXP}/results_full.csv"); m = df[~df.is_repeat].reset_index(drop=True)
base = float(m.loc[m.cell == "cell00_000000", "rmse"].iloc[0]); y = (m.rmse - base).values
G = ["warporig", "dup", "spread", "membpath", "smallclus", "unused"]
ZERO = {"spread", "unused"}
X1 = np.column_stack([2 * m["g_" + g].values - 1 for g in G]).astype(float)
cols, nm = [np.ones(64)], ["int"]
for k in range(1, 7):
    for c in itertools.combinations(range(6), k):
        v = np.ones(64)
        for i in c: v *= X1[:, i]
        cols.append(v); nm.append("x".join(G[i] for i in c))
Xf = np.column_stack(cols); eff = 2 * np.linalg.solve(Xf, y)[1:]; nm63 = nm[1:]
me = dict(zip(nm63, eff))
s0 = 1.5 * np.median(np.abs(eff)); pse = 1.5 * np.median(np.abs(eff[np.abs(eff) < 2.5 * s0]))
ME = stats.t.ppf(0.975, 21) * pse
SME = stats.t.ppf((1 + 0.95 ** (1 / 63)) / 2, 21) * pse
sig = 4 * pse

fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.1), facecolor=SURF)
for ax in axes:
    ax.set_facecolor(SURF)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK3); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3); ax.set_axisbelow(True)

# P1 --- three independent sigma estimates all agree; exp282's seed floor was 2x too small
ax = axes[0]; ax.grid(axis="x", color="#e6e5e0", lw=0.8)
order = np.array([n.count("x") + 1 for n in nm63])
sg = [4 * np.sqrt((eff[order >= 4] ** 2).mean()),
      4 * np.sqrt((np.array([e for n, e in zip(nm63, eff) if set(n.split("x")) <= ZERO]) ** 2).mean()),
      sig, np.std(y[1:], ddof=1),
      np.std(np.r_[base, df[df.is_repeat].rmse.values], ddof=1)]
lb = ["22 high-order (>=4-way)\ncontrasts, RMS", "3 zero-information\ncontrasts (spread/unused)",
      "Lenth  4 x PSE\n(the claim's estimate)", "raw sd of the 63 cells",
      "exp282's stated floor\nseed lottery, n=3"]
cl = [S1, S1, S2, INK3, S3]; yy = np.arange(5)[::-1]
ax.barh(yy, sg, color=cl, height=0.6, zorder=3)
for a, v in zip(yy, sg):
    ax.annotate(f"{v:.4f}", xy=(v, a), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(lb, fontsize=8.6, color=INK2)
ax.set_xlim(0, 0.0245); ax.set_xlabel("per-cell noise sd  sigma (ft)", color=INK2, fontsize=9.5)
ax.set_title("1. CLAIM CONFIRMED — sigma ~ 0.018, and exp282's\nown seed floor understated it 2x",
             color=INK, fontsize=11.5, loc="left", pad=10)

# P2 --- the internal control: the largest main effect is a zero-information group
ax = axes[1]; ax.grid(axis="y", color="#e6e5e0", lw=0.8)
v = [me[g] for g in G]
c = [S2 if g in ZERO else S1 for g in G]
xs = np.arange(6)
ax.axhspan(-ME, ME, color=INK3, alpha=0.16, lw=0, zorder=0)
ax.axhline(0, color=INK2, lw=1.0, zorder=2)
ax.bar(xs, v, color=c, width=0.62, zorder=3)
for a, b_ in zip(xs, v):
    ax.annotate(f"{b_:+.4f}", xy=(a, b_), xytext=(0, 5 if b_ > 0 else -13),
                textcoords="offset points", ha="center", fontsize=8.8, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([g + ("\n(zero info)" if g in ZERO else "") for g in G],
                                      fontsize=8.4, color=INK2)
ax.annotate(f"Lenth ME = +-{ME:.5f}\n(0 of 63 contrasts reach SME = {SME:.5f})",
            xy=(0.985, 0.05), xycoords="axes fraction", ha="right", fontsize=8.6, color=INK2)
ax.set_ylim(-0.0135, 0.0135)
ax.set_ylabel("main effect, drop - keep (ft)", color=INK2, fontsize=9.5)
ax.set_title("2. CONTROL THE CLAIM SKIPS — the LARGEST main effect\nis 'spread': 17 cols with gain=0 / split<=6",
             color=INK, fontsize=11.5, loc="left", pad=10)

# P3 --- plug the claim's own sigma into the question that matters
ax = axes[2]; ax.grid(axis="x", color="#e6e5e0", lw=0.8)
add = sum(me[g] for g in G); se = np.sqrt(6) * sig / 4
lo, hi = add - 1.96 * se, add + 1.96 * se
ax.axvline(0, color=INK2, lw=1.0, zorder=2)
ax.errorbar([add], [1.22], xerr=[[add - lo], [hi - add]], fmt="o", ms=11, color=S1,
            ecolor=S1, elinewidth=3, capsize=6, zorder=4)
ax.annotate(f"additive estimate, full 411 -> 272 prune (139 cols)\n{add:+.4f} ft   95% CI [{lo:+.4f}, {hi:+.4f}]",
            xy=(0.02, 0.99), xycoords="axes fraction", ha="left", va="top",
            fontsize=9.2, color=INK)
for j, (v_, lab, col) in enumerate([(0.0165, "seed lottery spread (identical 411 cols)", S3),
                                    (0.124, "exp280 AutoGluon CV gain", INK3),
                                    (0.231, "exp279 winsor+deshrink CV gain", INK3)]):
    ax.barh([0.60 - 0.22 * j], [v_], color=col, height=0.13, zorder=3, alpha=0.85)
    ax.annotate(f"{lab}  {v_:.3f}", xy=(v_, 0.60 - 0.22 * j), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=8.5, color=INK2)
ax.annotate(f"worst-case harm at 95% = {hi:+.4f} ft\n= smaller than re-running the SAME\n   411 cols with a different seed",
            xy=(0.02, 0.72), xycoords="axes fraction", va="top", fontsize=9.3, color=S2)
ax.set_ylim(-0.02, 1.42); ax.set_yticks([])
ax.set_xlim(-0.045, 0.335)
ax.set_xlabel("delta RMSE vs 411-col baseline (ft)", color=INK2, fontsize=9.5)
ax.set_title("3. THE CLAIM'S OWN sigma STILL SAYS 'FREE' —\nharm bounded 8-15x below working scale",
             color=INK, fontsize=11.5, loc="left", pad=10)

fig.suptitle("exp282 adversarial verdict — the Lenth/outlier claim is arithmetically exact, but it re-derives exp282's conclusion (delta = lottery noise) rather than overturning it",
             fontsize=12.3, color=INK, x=0.5, y=1.02)
fig.tight_layout()
fig.savefig(f"{EXP}/adversarial_lenth_factorial_verdict.png", dpi=150, bbox_inches="tight", facecolor=SURF)
print("saved. sigma=%.5f ME=%.5f SME=%.5f add=%+.5f CI=[%+.5f,%+.5f]" % (sig, ME, SME, add, lo, hi))
