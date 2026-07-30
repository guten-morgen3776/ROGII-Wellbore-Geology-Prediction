"""exp282 adversarial re-check #2 — is the reviewer's "step, not beta_ij" claim right,
and does it overturn exp282's conclusions?

Panel 1: partial-data corner (14/15 neg) vs full-64 orthogonal 4*beta (8/15 neg)
Panel 2: no dose-response — the +0.0196 step is flat in popcount
Panel 3: the decisive test — zero-information drops reproduce the whole step

-> adversarial_v2_step_vs_information.png
"""
import itertools, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, scipy.stats as st

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
EXP = f"{ROOT}/EXP/exp282"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, INK3, SURF, GRID = "#0b0b0b", "#52514e", "#8a8880", "#fcfcfb", "#e6e5e0"

df = pd.read_csv(f"{EXP}/results_full.csv", dtype={"mask": str})
df["mask"] = df["mask"].str.zfill(6)
m = df[~df.is_repeat].copy()
order = json.load(open(f"{EXP}/groups.json"))["group_order_for_disjointness"]
gm = json.load(open(f"{EXP}/groups.json"))["groups"]
base = float(m.loc[m.cell == "cell00_000000", "rmse"].iloc[0])
m["d"] = m.rmse - base
by = {r["mask"]: r["rmse"] for _, r in m.iterrows()}
D = {k: v - base for k, v in by.items()}
seed_d = (df[df.is_repeat].rmse - base).to_numpy()

masks = sorted(D)
X = np.array([[1 if c == "1" else -1 for c in k] for k in masks])
Y = np.array([by[k] for k in masks])
a = {S: float((np.prod(X[:, S], axis=1) * Y).mean())
     for k in range(1, 7) for S in itertools.combinations(range(6), k)}

pairs, corner, beta4 = [], [], []
for i, j in itertools.combinations(range(6), 2):
    mk = ["0"] * 6; mk[i] = mk[j] = "1"
    corner.append(D["".join(mk)] - D["0"*i+"1"+"0"*(5-i)] - D["0"*j+"1"+"0"*(5-j)])
    beta4.append(4 * a[(i, j)])
    pairs.append(f"{order[i][:9]}×{order[j][:9]}")
corner, beta4 = np.array(corner), np.array(beta4)

fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.4), facecolor=SURF,
                         gridspec_kw={"width_ratios": [1.35, 1, 1]})
for ax in axes:
    ax.set_facecolor(SURF)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.set_axisbelow(True)

# ---- P1 -------------------------------------------------------------------
ax = axes[0]
o = np.argsort(corner)
yp = np.arange(15)
ax.grid(axis="x", color=GRID, lw=0.8)
for k, (c, b) in enumerate(zip(corner[o], beta4[o])):
    ax.plot([c, b], [k, k], color=INK3, lw=1.1, zorder=2)
ax.scatter(corner[o], yp, s=52, color=S2, lw=1.4, edgecolor=SURF, zorder=4,
           label="partial-data corner (29 cells, n=1 each)")
ax.scatter(beta4[o], yp, s=52, color=S1, lw=1.4, edgecolor=SURF, zorder=5,
           label="full-64 orthogonal contrast 4β")
ax.axvline(0, color=INK2, lw=1.0, zorder=3)
ax.set_yticks(yp); ax.set_yticklabels([pairs[i] for i in o], fontsize=8.2, color=INK2)
ax.set_xlabel("two-factor interaction (ft)", color=INK2, fontsize=9.5)
ax.set_title("1. The 14/15 was an aliasing artifact — CONFIRMED",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.annotate(f"corner: {(corner<0).sum()}/15 negative, mean {corner.mean():+.4f}\n"
            f"4β    : {(beta4<0).sum()}/15 negative, mean |4β| {np.abs(beta4).mean():.4f}\n"
            "corner = 4β − Σ4β_ijk + … : aliased with higher orders",
            xy=(0.985, 0.025), xycoords="axes fraction", ha="right", va="bottom",
            fontsize=8.6, color=INK, zorder=9,
            bbox=dict(boxstyle="round,pad=0.35", fc=SURF, ec="none", alpha=0.94))
ax.legend(frameon=False, fontsize=8.4, labelcolor=INK2, loc="upper left")

# ---- P2 -------------------------------------------------------------------
ax = axes[1]
ax.grid(axis="y", color=GRID, lw=0.8)
ax.axhspan(min(seed_d.min(), 0), seed_d.max(), color=INK3, alpha=0.16, lw=0, zorder=0)
ax.axhline(0, color=INK2, lw=1.0, zorder=1)
ks = np.array([k.count("1") for k in D]); ds = np.array([D[k] for k in D])
ax.scatter(ks + np.random.default_rng(0).normal(0, .07, len(ks)), ds, s=34,
           color=S1, alpha=.55, lw=0, zorder=3)
mu = [ds[ks == k].mean() for k in range(1, 7)]
ax.plot(range(1, 7), mu, color=S2, lw=2.2, marker="o", ms=8,
        mec=SURF, mew=1.6, zorder=5, label="mean Δ per popcount")
step = ds[ks >= 1].mean()
ax.axhline(step, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=4)
r = st.linregress(ks[ks >= 1], ds[ks >= 1])
ax.annotate(f"step = {step:+.4f} ft (flat)\nslope {r.slope:+.4f}/group  t={r.slope/r.stderr:+.2f}  p={r.pvalue:.2f}",
            xy=(0.97, 0.965), xycoords="axes fraction", ha="right", va="top",
            fontsize=8.8, color=INK)
ax.annotate("seed-lottery band\n(411 cols unchanged)", xy=(0.03, 0.05),
            xycoords="axes fraction", fontsize=8.2, color=INK2)
ax.set_xlabel("groups dropped (of 6)", color=INK2, fontsize=9.5)
ax.set_ylabel("Δ RMSE vs 411-col baseline (ft)", color=INK2, fontsize=9.5)
ax.set_title("2. A step, not a dose — also CONFIRMED",
             color=INK, fontsize=11.5, loc="left", pad=10)
ax.legend(frameon=False, fontsize=8.4, labelcolor=INK2, loc="lower right")

# ---- P3 -------------------------------------------------------------------
ax = axes[2]
lab = ["unused\n39 cols\nsplit==0", "spread\n17 cols\ngain=0",
       "spread\n+unused\n56 cols", "seed 43\n0 cols\nchanged",
       "seed 44\n0 cols\nchanged", "ALL 139\ndropped\n411→272"]
val = [D["000001"], D["001000"], D["001001"], seed_d[0], seed_d[1], D["111111"]]
col = [S2, S2, S2, S3, S3, S1]
ax.grid(axis="y", color=GRID, lw=0.8)
ax.bar(np.arange(6), val, color=col, width=.62, zorder=3)
ax.set_ylim(-0.009, 0.058)
ax.axhline(0, color=INK2, lw=1.0, zorder=4)
ax.axhline(step, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=5)
ax.annotate(f"the {step:+.4f} step", xy=(5.42, step), xytext=(0, 5),
            textcoords="offset points", ha="right", fontsize=8.4, color=INK)
for x, v in zip(np.arange(6), val):
    ax.annotate(f"{v:+.4f}", xy=(x, v), xytext=(0, 6 if v > 0 else -14),
                textcoords="offset points", ha="center", fontsize=8.6, color=INK)
ax.set_xticks(np.arange(6)); ax.set_xticklabels(lab, fontsize=7.6, color=INK2, linespacing=1.35)
ax.set_ylabel("Δ RMSE vs baseline (ft)", color=INK2, fontsize=9.5)
ax.set_title("3. The step is lottery, not information", color=INK,
             fontsize=11.5, loc="left", pad=10)
ax.annotate("zero-information drops reproduce the whole step:\n"
            "mean +0.0205 (3 cells) vs +0.0196 (all 63)\n"
            "info-bearing extra cost = −0.0009 (p=0.95)",
            xy=(0.03, 0.985), xycoords="axes fraction", va="top",
            fontsize=8.2, color=INK)

fig.suptitle("exp282 adversarial re-check — the reviewer's arithmetic is right, and it REINFORCES the conclusion: "
             "the Δ is a column-lottery step, not information loss",
             fontsize=12.4, color=INK, x=0.5, y=1.02)
fig.tight_layout()
fig.savefig(f"{EXP}/adversarial_v2_step_vs_information.png", dpi=150,
            bbox_inches="tight", facecolor=SURF)
print("saved adversarial_v2_step_vs_information.png")
