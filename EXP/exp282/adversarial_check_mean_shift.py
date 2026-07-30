"""exp282 adversarial check: is the +0.0196 mean shift information loss or lottery noise?

Produces adversarial_check_mean_shift.png (3 panels).
"""
import ast
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.stats as st

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
EXP = f"{ROOT}/EXP/exp282"

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"      # categorical slots 1-3
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"
SURF = "#fcfcfb"

df = pd.read_csv(f"{EXP}/results_full.csv")
m = df[~df.is_repeat].copy()
base = float(m.loc[m.cell == "cell00_000000", "rmse"].iloc[0])
m["d"] = m.rmse - base
m["ncd"] = 411 - m.n_features
nb = m[m.n_drop_groups > 0]
reps = df[df.is_repeat]
seed_d = (reps.rmse - base).values

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), facecolor=SURF)
for ax in axes:
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)

# --- P1: dose-response -------------------------------------------------------
ax = axes[0]
ax.axhspan(seed_d.min(), seed_d.max(), color=INK3, alpha=0.16, lw=0, zorder=0)
ax.axhline(0, color=INK2, lw=1.0, zorder=1)
allc = nb[nb.n_drop_groups == 6].iloc[0]
oth = nb[nb.n_drop_groups < 6]
ax.scatter(oth.ncd, oth.d, s=42, color=S1, alpha=0.75, lw=0, zorder=3,
           label="62 pruned cells")
ax.scatter([allc.ncd], [allc.d], s=140, color=S2, lw=2, edgecolor=SURF, zorder=5,
           label="all 139 dropped (272 cols)")
r = st.linregress(nb.ncd, nb.d)
xs = np.array([nb.ncd.min(), nb.ncd.max()])
ax.plot(xs, r.intercept + r.slope * xs, color=INK, lw=2, zorder=4)
ax.annotate(f"slope {r.slope:+.1e} ft/col   p={r.pvalue:.2f}",
            xy=(0.97, 0.94), xycoords="axes fraction", ha="right", va="top",
            fontsize=9.5, color=INK)
ax.annotate("seed-lottery band\n(identical 411 cols, seed 43/44)",
            xy=(0.03, 0.055), xycoords="axes fraction", fontsize=8.5, color=INK2)
ax.annotate(f"{allc.d:+.4f}", xy=(allc.ncd, allc.d), xytext=(-8, 14),
            textcoords="offset points", ha="right", fontsize=9.5, color=INK)
ax.set_xlabel("columns removed", color=INK2, fontsize=9.5)
ax.set_ylabel("Δ RMSE vs 411-col baseline (ft)", color=INK2, fontsize=9.5)
ax.set_title("1. No dose-response: removing more costs nothing",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower left",
          bbox_to_anchor=(0.0, 0.14))

# --- P2: paired main effects -------------------------------------------------
ax = axes[1]
G = ["g_warporig", "g_dup", "g_spread", "g_membpath", "g_smallclus", "g_unused"]
lut = {tuple(r[G]): r.rmse for _, r in m.iterrows()}
names, mus, ses = [], [], []
for i, c in enumerate(G):
    ds = []
    for k, v in lut.items():
        if k[i] == 1:
            k0 = list(k)
            k0[i] = 0
            ds.append(v - lut[tuple(k0)])
    ds = np.array(ds)
    names.append(c[2:])
    mus.append(ds.mean())
    ses.append(ds.std(ddof=1) / np.sqrt(len(ds)))
o = np.argsort(mus)
names = [names[i] for i in o]
mus = np.array(mus)[o]
ses = np.array(ses)[o]
ypos = np.arange(len(names))
cols = [S2 if v > 0 else S1 for v in mus]
ax.barh(ypos, mus, color=cols, height=0.62, zorder=3)
ax.errorbar(mus, ypos, xerr=ses, fmt="none", ecolor=INK2, elinewidth=1.6,
            capsize=3, zorder=4)
ax.axvline(0, color=INK2, lw=1.0, zorder=2)
ax.set_yticks(ypos)
ax.set_yticklabels(names, fontsize=9.5, color=INK2)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color="#e6e5e0", lw=0.8)
ax.set_xlim(-0.0195, 0.0175)
for y, v, se in zip(ypos, mus, ses):
    off = 8 if v > 0 else -8
    ax.annotate(f"{v:+.4f}", xy=(v + (se if v > 0 else -se), y),
                xytext=(off, 0), textcoords="offset points", va="center",
                ha="left" if v > 0 else "right", fontsize=9, color=INK)
ax.annotate("only + effect is 'spread' —\na gain=0 group pre-registered\nas the noise floor",
            xy=(0.985, 0.30), xycoords="axes fraction", ha="right", va="top",
            fontsize=8.5, color=INK2)
ax.annotate(f"sum of 6 = {mus.sum():+.4f} ft\nadditively, dropping all six IMPROVES",
            xy=(0.015, 0.985), xycoords="axes fraction", va="top",
            fontsize=9, color=INK)
ax.set_xlabel("paired main effect, 32 pairs (ft)", color=INK2, fontsize=9.5)
ax.set_title("2. Five of six groups are free or better",
             color=INK, fontsize=11.5, loc="left", pad=10)

# --- P3: per-fold delta ------------------------------------------------------
ax = axes[2]
fm = json.load(open(f"{ROOT}/EXP/exp276/foldmap_geo.json"))["fold_of"]
t = pq.read_table(f"{ROOT}/EXP/exp242/artifacts/full/Xy.parquet",
                  columns=["target", "well"])
y = t["target"].to_numpy().astype(np.float64)
fold = pd.Series(np.asarray(t["well"])).map(fm).to_numpy()


def perfold(cell):
    p = np.load(f"{EXP}/artifacts/modelb/{cell}/oof.npy").astype(np.float64)
    e = (p - y) ** 2
    return np.array([np.sqrt(e[fold == k].mean()) for k in range(5)])


b5 = perfold("cell00_000000")
series = [("272 cols (139 dropped)", perfold("cell63_111111") - b5, S2),
          ("411 cols, seed 43", perfold("cell00_000000_seed43") - b5, S1),
          ("411 cols, seed 44", perfold("cell00_000000_seed44") - b5, S3)]
w = 0.26
x = np.arange(5)
for i, (lab, v, c) in enumerate(series):
    ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=c, label=lab, zorder=3)
ax.axhline(0, color=INK2, lw=1.0, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels([f"fold {k}" for k in range(5)], fontsize=9.5, color=INK2)
ax.set_ylabel("Δ fold RMSE vs baseline (ft)", color=INK2, fontsize=9.5)
ax.set_title("3. Pruning looks exactly like a reseed",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")
ax.annotate("3 of 5 folds IMPROVE when 139 columns are removed",
            xy=(0.5, -0.20), xycoords="axes fraction", ha="center",
            fontsize=9, color=INK)

fig.suptitle("exp282 adversarial check — the +0.0196 ft mean shift is a perturbation step, not information loss",
             fontsize=13, color=INK, x=0.5, y=1.005)
fig.tight_layout()
fig.savefig(f"{EXP}/adversarial_check_mean_shift.png", dpi=150,
            bbox_inches="tight", facecolor=SURF)
print("saved")
