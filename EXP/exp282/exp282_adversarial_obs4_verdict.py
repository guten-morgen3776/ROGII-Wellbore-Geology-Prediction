"""exp282 adversarial verification of the [major] selection-bias claim on cell28.

Verdict: the claim's arithmetic is exact, but it restates exp282's own conclusion
instead of overturning it. Produces exp282_adversarial_obs4_verdict.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st

EXP = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp282"

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"
SURF = "#fcfcfb"

df = pd.read_csv(f"{EXP}/results_full.csv")
m = df[~df.is_repeat].copy()
base = float(m.loc[m.cell == "cell00_000000", "rmse"].iloc[0])
m["d"] = m.rmse - base
m["ncd"] = 411 - m.n_features
nb = m[m.n_drop_groups > 0]
d = nb.d.values
eff = json.load(open(f"{EXP}/effects.json"))
reps = df[df.is_repeat]
seed_d = np.r_[0.0, (reps.rmse - base).values]

fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), facecolor=SURF)
for ax in axes:
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.set_axisbelow(True)

# --- P1: the reviewer's null, reproduced ------------------------------------
ax = axes[0]
ax.grid(axis="y", color="#e6e5e0", lw=0.8)
rng = np.random.default_rng(0)
sim = rng.normal(d.mean(), d.std(ddof=1), size=(200_000, 63)).min(axis=1)
ax.hist(sim, bins=90, color=S1, alpha=0.75, lw=0, label="null: min of 63 draws")
p = (sim <= d.min()).mean()
ax.axvline(sim.mean(), color=INK2, lw=1.8, ls="--", zorder=4)
ax.axvline(d.min(), color=S2, lw=2.4, zorder=5)
ax.annotate(f"E[min] = {sim.mean():+.5f}", xy=(sim.mean(), 0.90), xycoords=("data", "axes fraction"),
            xytext=(-8, 0), textcoords="offset points", ha="right", fontsize=9, color=INK2)
ax.annotate(f"cell28 observed\n{d.min():+.5f}\nP(min ≤ obs) = {p:.3f}",
            xy=(d.min(), 0.62), xycoords=("data", "axes fraction"), xytext=(10, 0),
            textcoords="offset points", ha="left", fontsize=9.5, color=INK)
ax.set_xlabel("min Δ RMSE over 63 cells (ft)", color=INK2, fontsize=9.5)
ax.set_ylabel("simulations", color=INK2, fontsize=9.5)
ax.set_title("1. CLAIM VERIFIED — cell28 is the median\nof a 63-way lottery, not a signal",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")

# --- P2: the control the claim ignores --------------------------------------
ax = axes[1]
ax.grid(axis="x", color="#e6e5e0", lw=0.8)
labs = ["unused single\n(39 cols, gain=0)", "spread single\n(17 cols, gain=0)",
        "63-cell mean", "ALL 139 dropped\n(411 → 272 cols)"]
vals = [eff["singles"]["unused"]["delta"], eff["singles"]["spread"]["delta"],
        d.mean(), float(m.loc[m.cell == "cell63_111111", "d"].iloc[0])]
cols = [S2, S2, INK3, S1]
y = np.arange(4)[::-1]
ax.axvspan(seed_d.min(), seed_d.max(), color=INK3, alpha=0.18, lw=0, zorder=0)
ax.barh(y, vals, color=cols, height=0.58, zorder=3)
ax.axvline(0, color=INK2, lw=1.0, zorder=4)
for yy, v in zip(y, vals):
    ax.annotate(f"{v:+.4f}", xy=(v, yy), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=9.5, color=INK)
ax.set_yticks(y)
ax.set_yticklabels(labs, fontsize=8.8, color=INK2)
ax.set_xlim(-0.004, 0.049)
ax.annotate("seed-lottery band\n(identical 411 cols)", xy=(seed_d.max(), 0.03),
            xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
            fontsize=8.2, color=INK2)
ax.set_xlabel("Δ RMSE vs 411-col baseline (ft)", color=INK2, fontsize=9.5)
ax.set_title("2. CONTROL IGNORED BY THE CLAIM — removing\nprovably-unused columns costs MORE than all 139",
             color=INK, fontsize=11.5, loc="left", pad=10)

# --- P3: no dose-response ----------------------------------------------------
ax = axes[2]
ax.grid(axis="y", color="#e6e5e0", lw=0.8)
ax.axhspan(seed_d.min(), seed_d.max(), color=INK3, alpha=0.18, lw=0, zorder=0)
ax.axhline(0, color=INK2, lw=1.0, zorder=1)
allc = nb[nb.n_drop_groups == 6].iloc[0]
c28 = nb[nb.cell == "cell28_011100"].iloc[0]
oth = nb[(nb.n_drop_groups < 6) & (nb.cell != "cell28_011100")]
ax.scatter(oth.ncd, oth.d, s=40, color=S1, alpha=0.7, lw=0, zorder=3, label="61 other cells")
ax.scatter([allc.ncd], [allc.d], s=150, color=S3, lw=2, edgecolor=SURF, zorder=5,
           label="all 139 dropped (272 cols)")
ax.scatter([c28.ncd], [c28.d], s=150, color=S2, lw=2, edgecolor=SURF, zorder=5,
           label="cell28 (the disputed 'best')")
r = st.linregress(nb.ncd, nb.d)
xs = np.array([nb.ncd.min(), nb.ncd.max()])
ax.plot(xs, r.intercept + r.slope * xs, color=INK, lw=2, zorder=4)
ax.annotate(f"slope {r.slope:+.1e} ft/col   p = {r.pvalue:.2f}   r = {r.rvalue:+.3f}",
            xy=(0.97, 0.955), xycoords="axes fraction", ha="right", va="top",
            fontsize=9.5, color=INK)
ax.annotate(f"all 139 dropped\n272 cols  {allc.d:+.4f}", xy=(allc.ncd, allc.d),
            xytext=(11, 2), textcoords="offset points", ha="left", va="center",
            fontsize=9, color=INK)
ax.annotate(f"cell28 — the disputed “best”\n{c28.d:+.4f}", xy=(c28.ncd, c28.d),
            xytext=(12, 2), textcoords="offset points", ha="left", va="center",
            fontsize=9, color=INK)
ax.annotate("shaded = seed-lottery band (identical 411 cols)",
            xy=(0.02, 0.035), xycoords="axes fraction", fontsize=8.2, color=INK2)
ax.set_ylim(-0.034, 0.068)
ax.set_xlim(-5, 182)
ax.set_xlabel("columns removed", color=INK2, fontsize=9.5)
ax.set_ylabel("Δ RMSE vs 411-col baseline (ft)", color=INK2, fontsize=9.5)
ax.set_title("3. NO dose-response — the 411→272 prune\nlands inside the seed band",
             color=INK, fontsize=11.5, loc="left", pad=10)

fig.suptitle("exp282 adversarial verdict — the selection-bias claim is arithmetically exact but RESTATES exp282's conclusion; it does not overturn it",
             fontsize=12.5, color=INK, x=0.5, y=1.01)
fig.tight_layout()
fig.savefig(f"{EXP}/exp282_adversarial_obs4_verdict.png", dpi=150,
            bbox_inches="tight", facecolor=SURF)
print("saved exp282_adversarial_obs4_verdict.png")
print("P(min<=obs)=%.4f  E[min]=%+.5f  slope p=%.3f" % (p, sim.mean(), r.pvalue))
