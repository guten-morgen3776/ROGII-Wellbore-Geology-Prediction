"""exp282 adversarial check of the [major] claim:
   "the gain's per-well distribution is a coinflip; top-5 wells = 143% of Delta".

Verdict: the arithmetic is exact (reproduced to 5 decimals), but the statistic has
zero discriminating power -- pairs of models trained on a BIT-IDENTICAL 411-column
set (seed 42/43/44) show the same or stronger signature. It therefore restates
exp282's own conclusion (Delta = lottery) instead of overturning it.

Produces exp282_adversarial_perwell_coinflip_verdict.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
EXP = f"{ROOT}/EXP/exp282"
MB = f"{EXP}/artifacts/modelb"

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"
SURF = "#fcfcfb"

df = pd.read_parquet(f"{ROOT}/EXP/exp242/artifacts/full/Xy.parquet", columns=["well", "target"])
y = df["target"].to_numpy(np.float64)
codes, uniq = pd.factorize(df["well"].to_numpy(), sort=True)
N, W = len(y), len(uniq)
n_per = np.bincount(codes, minlength=W)

SSE = {}
for t in sorted(p.name for p in __import__("pathlib").Path(MB).iterdir() if p.name.startswith("cell")):
    pr = np.load(f"{MB}/{t}/oof.npy").astype(np.float64)
    SSE[t] = np.bincount(codes, weights=(pr - y) ** 2, minlength=W)
tags = sorted(SSE)
BASE = "cell00_000000"


def dw(c, b=BASE):
    rb = np.sqrt(SSE[b].sum() / N)
    rc = np.sqrt(SSE[c].sum() / N)
    return (SSE[c] - SSE[b]) / N / (rb + rc)


PAIRS = [
    ("cell28\ndisputed\n'best'", dw("cell28_011100"), S2, "prune"),
    ("cell63\n411→272\ncols", dw("cell63_111111"), S1, "prune"),
    ("s43 vs 42\nSAME\ncols", dw("cell00_000000_seed43"), INK3, "null"),
    ("s44 vs 42\nSAME\ncols", dw("cell00_000000_seed44"), INK3, "null"),
    ("s44 vs 43\nSAME\ncols", dw("cell00_000000_seed44", "cell00_000000_seed43"), INK3, "null"),
]

fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.3), facecolor=SURF)
for ax in axes:
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.set_axisbelow(True)

# --- P1: the claim's own statistic, with pure-lottery controls ---------------
ax = axes[0]
ax.grid(axis="y", color="#e6e5e0", lw=0.8)
xs = np.arange(len(PAIRS))
sh5, sh10, sh20, nh = [], [], [], []
for _, d, _, _ in PAIRS:
    o = np.argsort(d)
    dd = d.sum()
    sh5.append(abs(d[o[:5]].sum() / dd) * 100)
    sh10.append(abs(d[o[:10]].sum() / dd) * 100)
    sh20.append(abs(d[o[:20]].sum() / dd) * 100)
    nh.append((d < 0).sum())
wdt = 0.26
for k, (v, lab, a) in enumerate([(sh5, "top 5 wells", 0.95), (sh10, "top 10", 0.7), (sh20, "top 20", 0.45)]):
    ax.bar(xs + (k - 1) * wdt, v, wdt * 0.92,
           color=[c for _, _, c, _ in PAIRS], alpha=a, lw=0,
           label=lab if k == 0 else lab)
ax.axhline(100, color=INK, lw=1.4, ls="--", zorder=5)
ax.annotate("100% of the pooled $\\Delta$", xy=(0.98, 100), xycoords=("axes fraction", "data"),
            xytext=(0, 6), textcoords="offset points", ha="right", fontsize=8.5, color=INK)
ax.set_xticks(xs)
ax.set_xticklabels([p[0] for p in PAIRS], fontsize=8.4, color=INK2, linespacing=1.35)
ax.set_ylabel("| top-k wells' share of $\\Delta$ |  (%)", color=INK2, fontsize=9.5)
ax.set_title("1. CLAIM VERIFIED, BUT NULL-EQUIVALENT\ncell28 143/228/337% -- seed-only pairs match or exceed",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")
for x, v in zip(xs, nh):
    ax.annotate(f"{v}/773\nhelped", xy=(x, 0), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.6, color=INK2)
ax.annotate("grey = models trained on a BIT-IDENTICAL feature set\n"
            "(only the LightGBM RNG seed differs -> zero information change)",
            xy=(0.34, 0.93), xycoords="axes fraction", va="top", fontsize=8.3, color=INK2)

# --- P2: where cell28 sits in the population of all 65 pairs ----------------
ax = axes[1]
ax.grid(axis="y", color="#e6e5e0", lw=0.8)
allsh, allnh, isseed = [], [], []
for t in tags:
    if t == BASE:
        continue
    d = dw(t)
    o = np.argsort(d)
    allsh.append(abs(d[o[:5]].sum() / d.sum()) * 100)
    allnh.append((d < 0).sum())
    isseed.append(t.endswith(("seed43", "seed44")))
allsh, allnh, isseed = np.array(allsh), np.array(allnh), np.array(isseed)
ax.scatter(allnh[~isseed], np.clip(allsh[~isseed], 0, 700), s=34, color=S1, alpha=0.55, lw=0,
           label="63 pruning cells")
ax.scatter(allnh[isseed], np.clip(allsh[isseed], 0, 700), s=110, color=INK3, marker="D",
           edgecolor=INK, lw=0.8, zorder=5, label="seed-only reps (pure lottery)")
d28 = dw("cell28_011100")
ax.scatter([390], [143.1], s=150, color=S2, marker="*", edgecolor=INK, lw=0.8, zorder=6,
           label="cell28 (disputed)")
d4443 = dw("cell00_000000_seed44", "cell00_000000_seed43")
ax.scatter([392], [abs(d4443[np.argsort(d4443)][:5].sum() / d4443.sum()) * 100], s=110,
           color=INK3, marker="D", edgecolor=INK, lw=0.8, zorder=5)
ax.axvline(386.5, color=INK2, lw=1.3, ls=":")
ax.axhline(100, color=INK, lw=1.2, ls="--")
ax.annotate("perfect coinflip\n386.5 / 773", xy=(386.5, 0.93), xycoords=("data", "axes fraction"),
            xytext=(5, 0), textcoords="offset points", fontsize=8.4, color=INK2)
ax.set_xlabel("wells improved (of 773)", color=INK2, fontsize=9.5)
ax.set_ylabel("| top-5 share of $\\Delta$ |  (%, clipped at 700)", color=INK2, fontsize=9.5)
ax.set_title("2. NO DISCRIMINATING POWER\n>100% in 42/65 pairs; cell28 sits at the 57th pct",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.legend(frameon=False, fontsize=8.4, labelcolor=INK2, loc="upper left")
ax.annotate("a seed-only pair reaches 392 improved wells\n-- a *better* coinflip than cell28's 390",
            xy=(0.30, 0.06), xycoords="axes fraction", fontsize=8.3, color=INK)

# --- P3: what the conclusion actually rests on ------------------------------
ax = axes[2]
ax.grid(axis="x", color="#e6e5e0", lw=0.8)
boot = json.load(open("/tmp/boot_summary.json"))
names = list(boot)
yp = np.arange(len(names))[::-1]
for k, nm in enumerate(names):
    lo, pt, hi = boot[nm]
    col = S3 if nm == "spread (gain=0 group)" else (S2 if "cell28" in nm else S1)
    ax.plot([lo, hi], [yp[k], yp[k]], color=col, lw=2.6, solid_capstyle="round", alpha=0.85)
    ax.plot([pt], [yp[k]], "o", color=col, ms=7, zorder=5)
ax.axvline(0, color=INK, lw=1.4)
ax.set_yticks(yp)
ax.set_yticklabels(names, fontsize=8.6, color=INK2)
ax.set_ylim(-1.45, len(names) - 0.4)
ax.set_xlabel("$\\Delta$ RMSE vs 411-col baseline (ft), well bootstrap B=4000", color=INK2, fontsize=9.5)
ax.set_title("3. CONCLUSION SURVIVES\nevery CI straddles 0 -- except the group that CANNOT lose info",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.annotate("'spread' = 17 cols with gain=0 / split<=6. Dropping them cannot remove\n"
            "information, yet its well-bootstrap CI excludes 0 (P=0.98). A tight CI\n"
            "here is manufactured by the colsample lottery alone.",
            xy=(0.5, 0.015), xycoords="axes fraction", ha="center", va="bottom",
            fontsize=8.3, color=INK)

fig.suptitle("exp282 adversarial — [major] \"per-well gain is a coinflip / top-5 = 143% of $\\Delta$\"  →  REFUTED as evidence "
             "(true arithmetic, null-equivalent statistic, restates exp282's own verdict)",
             fontsize=12.4, color=INK, x=0.5, y=1.005)
fig.tight_layout()
fig.savefig(f"{EXP}/exp282_adversarial_perwell_coinflip_verdict.png", dpi=155,
            bbox_inches="tight", facecolor=SURF)
print("saved", f"{EXP}/exp282_adversarial_perwell_coinflip_verdict.png")
