"""exp282 adversarial re-check of the reviewer claim:
   "all six single-group drops have Delta>0, therefore pruning costs information".

Produces adversarial_singles_all_positive.png (4 panels).
Run:  EXP/exp008/.venv/bin/python adversarial_singles_all_positive.py
"""
import glob
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.stats as st

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
EXP = f"{ROOT}/EXP/exp282"
GN = ["warporig", "dup", "spread", "membpath", "smallclus", "unused"]

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"          # validated categorical slots
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8880", "#e6e5e0"
SURF = "#fcfcfb"

# ---------------------------------------------------------------- load results
rows = []
for d in sorted(glob.glob(f"{EXP}/artifacts/modelb/cell*")):
    s = json.load(open(f"{d}/summary.json"))
    rows.append(dict(cell=os.path.basename(d), rmse=s["rmse"],
                     ndrop=len(s["dropped_cols"])))
R = pd.DataFrame(rows)
m = R[~R.cell.str.contains("seed")].copy()
m["mask"] = m.cell.str.split("_").str[1]
for i, g in enumerate(GN):
    m[g] = m["mask"].str[i].astype(int)
m["k"] = m[GN].sum(axis=1)
BASE = float(m.loc[m.cell == "cell00_000000", "rmse"].iloc[0])
m["d"] = m.rmse - BASE
seeds = R[R.cell.str.contains("seed")].rmse.values
seed_band = (min(seeds.min(), BASE), max(seeds.max(), BASE))
pruned = m[m.k > 0]
sing = {g: m[m["mask"] == "".join("1" if j == i else "0" for j in range(6))].iloc[0]
        for i, g in enumerate(GN)}

# ------------------------------------------------- per-well SSE for bootstrap
t = pq.read_table(f"{ROOT}/EXP/exp242/artifacts/full/Xy.parquet",
                  columns=["target", "well"])
y = t.column("target").to_numpy().astype(np.float64)
_, wi = np.unique(np.asarray(t.column("well").to_pylist()), return_inverse=True)
W = wi.max() + 1
cnt = np.bincount(wi, minlength=W).astype(np.float64)
base_oof = np.load(f"{EXP}/artifacts/modelb/cell00_000000/oof.npy").astype(np.float64)


def stats_for(cell):
    o = np.load(f"{EXP}/artifacts/modelb/{cell}/oof.npy").astype(np.float64)
    e = o - y
    return np.bincount(wi, weights=e * e, minlength=W), float(np.sqrt(np.mean((o - base_oof) ** 2)))


SSE, RMSD = {}, {}
for c in R.cell:
    SSE[c], RMSD[c] = stats_for(c)
m["rmsd"] = m.cell.map(RMSD)
pruned = m[m.k > 0]

boot_cells = ["cell00_000000_seed43", "cell00_000000_seed44",
              "cell63_111111"] + [sing[g].cell for g in GN]
rng = np.random.default_rng(0)
NB = 4000
bidx = rng.integers(0, W, size=(NB, W))
boot = {}
for c in boot_cells:
    dd = np.empty(NB)
    for b in range(NB):
        s = bidx[b]
        n = cnt[s].sum()
        dd[b] = np.sqrt(SSE[c][s].sum() / n) - np.sqrt(SSE["cell00_000000"][s].sum() / n)
    boot[c] = np.percentile(dd, [2.5, 97.5])

# ------------------------------------------------------------- main effects
idx = {r["mask"]: r["rmse"] for _, r in m.iterrows()}
ME = {}
for i, g in enumerate(GN):
    ds = []
    for bits in itertools.product("01", repeat=5):
        o = list(bits)
        ds.append(idx["".join(o[:i] + ["1"] + o[i:])] - idx["".join(o[:i] + ["0"] + o[i:])])
    ME[g] = np.array(ds)

# ------------------------------------------------------------------ figure
fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), facecolor=SURF)
for ax in axes.ravel():
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)

# --- P1: baseline is a lucky draw -------------------------------------------
ax = axes[0, 0]
ax.grid(axis="x", color=GRID, lw=0.8)
ax.grid(axis="y", visible=False)
srt = m.sort_values("rmse").reset_index(drop=True)
is_s = srt.cell.isin([sing[g].cell for g in GN]).values
is_b = (srt.cell == "cell00_000000").values
oth = ~(is_s | is_b)
ax.axvspan(seed_band[0], seed_band[1], color=INK3, alpha=0.16, lw=0, zorder=0)
ax.scatter(srt.rmse[oth], np.arange(64)[oth], s=44, color=S1, alpha=.72, lw=0,
           zorder=3, label="other pruned cells (57)")
ax.scatter(srt.rmse[is_s], np.arange(64)[is_s], s=95, color=S2, lw=1.6,
           edgecolor=SURF, zorder=5, label="the 6 single-group drops")
ax.scatter(srt.rmse[is_b], np.arange(64)[is_b], s=150, marker="D", color=S3,
           lw=1.8, edgecolor=SURF, zorder=6, label="baseline, 411 cols (seed 42)")
rk = int(is_b.argmax()) + 1
ax.set_yticks([])
ax.set_xlabel("773-well honest CV RMSE (ft)", color=INK2, fontsize=10)
ax.set_title("P1  The baseline is a lucky draw, not a floor", color=INK,
             fontsize=12.5, weight="bold", loc="left", pad=10)
ax.annotate(f"baseline ranks {rk} / 64\n12 pruned cells beat it\n"
            f"P(rank$\\leq${rk} | 'columns don't matter') = {rk/64:.2f}",
            xy=(0.985, 0.30), xycoords="axes fraction", ha="right", va="center",
            fontsize=9.6, color=INK,
            bbox=dict(boxstyle="round,pad=0.45", fc=SURF, ec=INK3, lw=0.8))
ax.annotate(f"6/6 singles positive is expected:\n"
            f"51/63 pruned cells sit above the baseline\n"
            f"$\\Rightarrow$ P = 0.81$^6$ = 0.28  (binomial p = 0.60)",
            xy=(0.985, 0.075), xycoords="axes fraction", ha="right", va="center",
            fontsize=9.6, color=INK,
            bbox=dict(boxstyle="round,pad=0.45", fc="#fdf1e9", ec=S2, lw=1.0))
h, l = ax.get_legend_handles_labels()
h.append(Patch(facecolor=INK3, alpha=0.16, lw=0))
l.append("seed-lottery band (same 411 cols, seed 42/43/44)")
ax.legend(h, l, frameon=False, fontsize=9, loc="upper left", labelcolor=INK2)

# --- P2: no dose-response ----------------------------------------------------
ax = axes[0, 1]
ax.axhspan(seeds.min() - BASE, seeds.max() - BASE, color=INK3, alpha=.16, lw=0, zorder=0)
ax.axhline(0, color=INK2, lw=1.0, zorder=1)
o = pruned[(pruned.k < 6) & (~pruned.cell.isin([sing[g].cell for g in GN]))]
ax.scatter(o.ndrop, o.d, s=44, color=S1, alpha=.72, lw=0, zorder=3,
           label="other pruned cells (56)")
sd = pd.DataFrame([sing[g] for g in GN])
ax.scatter(sd.ndrop, sd.d, s=95, color=S2, lw=1.6, edgecolor=SURF, zorder=5,
           label="the 6 single-group drops")
allc = m[m.k == 6].iloc[0]
ax.scatter([allc.ndrop], [allc.d], s=170, marker="D", color=S3, lw=1.8,
           edgecolor=SURF, zorder=6, label="all 139 dropped $\\to$ 272 cols")
lr = st.linregress(pruned.ndrop, pruned.d)
xs = np.array([pruned.ndrop.min(), pruned.ndrop.max()])
ax.plot(xs, lr.intercept + lr.slope * xs, color=INK, lw=2, zorder=4)
ax.annotate(f"slope {lr.slope:+.1e} ft/col   p = {lr.pvalue:.2f}   r = {lr.rvalue:+.2f}\n"
            f"removing MORE columns does not cost more",
            xy=(0.985, 0.975), xycoords="axes fraction", ha="right", va="top",
            fontsize=9.6, color=INK)
ax.annotate(f"272 cols: $\\Delta$ = {allc.d:+.4f} ft\nbetter than 6/6 singles,\n"
            f"inside the seed band",
            xy=(allc.ndrop, allc.d), xytext=(-14, -58), textcoords="offset points",
            ha="right", fontsize=9.2, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK3, lw=1.0))
ax.set_xlabel("columns dropped", color=INK2, fontsize=10)
ax.set_ylabel("$\\Delta$ CV RMSE vs baseline (ft)", color=INK2, fontsize=10)
ax.set_title("P2  No dose-response in the amount of information removed",
             color=INK, fontsize=12.5, weight="bold", loc="left", pad=10)
ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK2)

# --- P3: perturbation scale --------------------------------------------------
ax = axes[1, 0]
ax.grid(axis="y", visible=False)
lab = [f"{g}\n({sing[g].ndrop} cols)" for g in GN] + ["seed 43\n(0 cols)",
       "seed 44\n(0 cols)", "ALL 139\n(272 cols)"]
val = [RMSD[sing[g].cell] for g in GN] + [RMSD["cell00_000000_seed43"],
       RMSD["cell00_000000_seed44"], RMSD["cell63_111111"]]
col = [S2] * 6 + [S3, S3, S1]
ypos = np.arange(len(val))[::-1]
ax.barh(ypos, val, height=0.62, color=col, lw=0)
for yy, v in zip(ypos, val):
    ax.annotate(f"{v:.3f}", xy=(v, yy), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9.2, color=INK2)
sb = np.mean([RMSD["cell00_000000_seed43"], RMSD["cell00_000000_seed44"]])
ax.axvline(sb, color=INK, lw=1.6, ls=(0, (5, 3)), zorder=5)
ax.annotate("seed-change reference", xy=(sb, len(val) - 0.25), xytext=(-6, 0),
            textcoords="offset points", rotation=90, ha="right", va="top",
            fontsize=8.8, color=INK)
ax.set_yticks(ypos)
ax.set_yticklabels(lab, fontsize=8.6, color=INK2)
ax.set_xlabel("RMS shift of the OOF prediction vs baseline (ft)", color=INK2, fontsize=10)
ax.set_title("P3  Dropping columns perturbs the model like a seed change",
             color=INK, fontsize=12.5, weight="bold", loc="left", pad=10)
ax.annotate("the two gain=0 groups (spread, unused) —\n"
            "the ones with the WORST $\\Delta$ — perturb\n"
            "the model LESS than simply changing\n"
            "the RNG seed.\n\n"
            "r(perturbation, $\\Delta$) over 63 cells\n"
            f"= {st.pearsonr(pruned.rmsd, pruned.d)[0]:+.2f}"
            " … not a dose curve.",
            xy=(0.985, 0.30), xycoords="axes fraction", ha="right", va="center",
            fontsize=9.4, color=INK,
            bbox=dict(boxstyle="round,pad=0.45", fc=SURF, ec=INK3, lw=0.8))
ax.set_xlim(0, max(val) * 1.95)

# --- P4: forest plot ---------------------------------------------------------
ax = axes[1, 1]
ax.grid(axis="y", visible=False)
names, pts, los, his, cols = [], [], [], [], []
for g in GN:
    names.append(f"single: {g}")
    c = sing[g].cell
    pts.append(sing[g].d)
    los.append(boot[c][0]); his.append(boot[c][1]); cols.append(S2)
for c, nm in [("cell00_000000_seed43", "seed 43 (411 cols)"),
              ("cell00_000000_seed44", "seed 44 (411 cols)")]:
    names.append(nm)
    pts.append(R[R.cell == c].rmse.iloc[0] - BASE)
    los.append(boot[c][0]); his.append(boot[c][1]); cols.append(S3)
names.append("ALL 139 dropped (272 cols)")
pts.append(allc.d); los.append(boot["cell63_111111"][0])
his.append(boot["cell63_111111"][1]); cols.append(S1)
yp = np.arange(len(names))[::-1]
ax.axvline(0, color=INK2, lw=1.0, zorder=1)
for yy, p, lo, hi, c in zip(yp, pts, los, his, cols):
    ax.plot([lo, hi], [yy, yy], color=c, lw=2.4, solid_capstyle="round", zorder=3)
    ax.scatter([p], [yy], s=80, color=c, lw=1.6, edgecolor=SURF, zorder=4)
    ax.annotate(f"{p:+.4f}", xy=(hi, yy), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=9.0, color=INK2)
ax.set_yticks(yp)
ax.set_yticklabels(names, fontsize=9.0, color=INK2)
ax.set_xlabel("$\\Delta$ CV RMSE vs baseline (ft), 95% CI — paired well bootstrap (773 wells)",
              color=INK2, fontsize=10)
ax.set_title("P4  Every single-group $\\Delta$ is inside the evaluation noise",
             color=INK, fontsize=12.5, weight="bold", loc="left", pad=10)
ax.annotate("every 95% CI crosses zero\n(unused marginal at $-$0.0002)\n"
            "and all 6 sit below exp282's own\ndeclared colsample floor (+0.0357)",
            xy=(0.985, 0.095), xycoords="axes fraction", ha="right", va="center",
            fontsize=9.4, color=INK,
            bbox=dict(boxstyle="round,pad=0.45", fc=SURF, ec=INK3, lw=0.8))
ax.set_xlim(min(los) - 0.012, max(his) + 0.075)
ax.set_ylim(-2.3, len(names) - 0.4)

fig.suptitle("exp282 adversarial re-check — 'all six singles are positive' is a "
             "property of the reference cell, not of information loss",
             color=INK, fontsize=14.5, weight="bold", x=0.008, ha="left", y=0.987)
fig.tight_layout(rect=[0, 0, 1, 0.955])
out = f"{EXP}/adversarial_singles_all_positive.png"
fig.savefig(out, dpi=150, facecolor=SURF)
print("wrote", out)
