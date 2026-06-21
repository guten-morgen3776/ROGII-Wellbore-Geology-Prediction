import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)
h = P["h"]
err_fin = P["err_fin"]
err_raw = P["err_raw"]
eucl = P["eucl"]
md = P["md_from_ps"]
wid = P["wid"]

# INTERIOR points only: h < 0
intr = h < 0
print(f"total pts={len(h)}, interior(h<0)={intr.sum()} ({100*intr.mean():.1f}%)")

# Bands on h (depth inside hull). More negative = deeper interior.
# bands: (-100,0], (-200,-100], (-500,-200], (-1000,-500], (<-1000]
bands = [
    ("(-100:0]", lambda x: (x > -100) & (x <= 0)),
    ("(-200:-100]", lambda x: (x > -200) & (x <= -100)),
    ("(-500:-200]", lambda x: (x > -500) & (x <= -200)),
    ("(-1000:-500]", lambda x: (x > -1000) & (x <= -500)),
    ("(<-1000]", lambda x: (x <= -1000)),
]

print("\n=== CLAIM REPRODUCTION: MAE_fin and p99 by h-band (interior) ===")
rows = []
for name, fn in bands:
    m = intr & fn(h)
    e = np.abs(err_fin[m])
    mae = e.mean()
    p99 = np.percentile(e, 99)
    p90 = np.percentile(e, 90)
    med = np.median(e)
    rows.append((name, m.sum(), mae, med, p90, p99))
    print(f"{name:14s} n={m.sum():9d}  MAE={mae:6.3f}  med={med:6.3f}  p90={p90:6.3f}  p99={p99:6.2f}")

# ---- CONFOUND HUNT ----
# The h-band stratification mixes in eucl (distance to anchor) and md_from_ps.
# "final" is DAMPED toward anchor by eucl. Deep-interior points might just be
# CLOSE to anchor (low eucl) => low error simply because damping pins them to a
# good persistence anchor, NOT because interpolation is genuinely depth-independent.
# Also md_from_ps: near-PS points are easy regardless.
print("\n=== CONFOUND: eucl & md_from_ps composition per h-band (interior) ===")
for name, fn in bands:
    m = intr & fn(h)
    print(f"{name:14s} eucl med={np.median(eucl[m]):8.1f} p90={np.percentile(eucl[m],90):8.1f} | "
          f"md med={np.median(md[m]):7.1f} p90={np.percentile(md[m],90):7.1f}")

# Control for eucl: stratify interior points into eucl quartiles, then within
# each eucl stratum compare boundary band vs deep band MAE.
print("\n=== CONTROL for eucl: MAE_fin boundary(-100:0] vs deep(<-500] within eucl quartiles ===")
ei = eucl[intr]; hi = h[intr]; efi = np.abs(err_fin[intr])
qs = np.quantile(ei, [0, .25, .5, .75, 1.0])
b_bound = (hi > -100) & (hi <= 0)
b_deep = (hi <= -500)
for i in range(4):
    lo, up = qs[i], qs[i+1]
    sel = (ei >= lo) & (ei <= up if i == 3 else ei < up)
    mb = sel & b_bound
    md_ = sel & b_deep
    maeb = efi[mb].mean() if mb.sum() else np.nan
    maed = efi[md_].mean() if md_.sum() else np.nan
    print(f"eucl[{lo:7.0f},{up:7.0f}] bound n={mb.sum():8d} MAE={maeb:6.3f} | "
          f"deep n={md_.sum():8d} MAE={maed:6.3f} | delta(deep-bound)={maed-maeb:+.3f}")

# Also control for md_from_ps (the real "distance into prediction zone")
print("\n=== CONTROL for md_from_ps: same comparison within md quartiles ===")
mdi = md[intr]
qm = np.quantile(mdi, [0, .25, .5, .75, 1.0])
for i in range(4):
    lo, up = qm[i], qm[i+1]
    sel = (mdi >= lo) & (mdi <= up if i == 3 else mdi < up)
    mb = sel & b_bound
    md_ = sel & b_deep
    maeb = efi[mb].mean() if mb.sum() else np.nan
    maed = efi[md_].mean() if md_.sum() else np.nan
    print(f"md[{lo:6.0f},{up:6.0f}] bound n={mb.sum():8d} MAE={maeb:6.3f} | "
          f"deep n={md_.sum():8d} MAE={maed:6.3f} | delta(deep-bound)={maed-maeb:+.3f}")

# Compare err_fin vs err_raw: does damping (the eucl confound) explain it?
print("\n=== err_RAW (undamped UK) by h-band (interior) — removes damping confound ===")
for name, fn in bands:
    m = intr & fn(h)
    e = np.abs(err_raw[m])
    print(f"{name:14s} n={m.sum():9d}  MAE_raw={e.mean():6.3f}  p99={np.percentile(e,99):6.2f}")

# Spearman-style: correlation of |err_fin| with h among interior pts (monotone trend?)
from scipy.stats import spearmanr
rho_h, _ = spearmanr(hi, efi)
rho_eucl, _ = spearmanr(ei, efi)
rho_md, _ = spearmanr(mdi, efi)
print(f"\nSpearman |err_fin| vs h (interior)    = {rho_h:+.4f}")
print(f"Spearman |err_fin| vs eucl (interior) = {rho_eucl:+.4f}")
print(f"Spearman |err_fin| vs md (interior)   = {rho_md:+.4f}")

# Partial: residualize |err| and h on eucl via rank, recompute (crude partial spearman)
def rankit(x):
    return pd.Series(x).rank().values
re_e = rankit(efi); rh = rankit(hi); rec = rankit(ei)
# regress out rec from re_e and rh
def resid(y, x):
    b = np.cov(x, y)[0,1] / np.var(x)
    return y - b*(x - x.mean())
pe = resid(re_e, rec); ph = resid(rh, rec)
pr = np.corrcoef(pe, ph)[0,1]
print(f"Partial Spearman |err_fin| vs h | controlling eucl = {pr:+.4f}")

# Figure
fig, axes = plt.subplots(1, 2, figsize=(12,4.5))
names = [r[0] for r in rows]
maes = [r[2] for r in rows]
p99s = [r[5] for r in rows]
axes[0].bar(names, maes, color="steelblue")
axes[0].set_title("内挿 MAE_fin (hバンド別)")
axes[0].set_ylabel("MAE (ft)"); axes[0].tick_params(axis="x", rotation=30)
for i,v in enumerate(maes): axes[0].text(i, v+0.05, f"{v:.2f}", ha="center", fontsize=8)

# eucl-controlled comparison
labels=["Q1","Q2","Q3","Q4"]
bd=[]; dd=[]
for i in range(4):
    lo, up = qs[i], qs[i+1]
    sel = (ei >= lo) & (ei <= up if i == 3 else ei < up)
    bd.append(efi[sel & b_bound].mean()); dd.append(efi[sel & b_deep].mean())
x=np.arange(4); w=0.38
axes[1].bar(x-w/2, bd, w, label="境界(-100:0]")
axes[1].bar(x+w/2, dd, w, label="深部(<-500]")
axes[1].set_xticks(x); axes[1].set_xticklabels([f"euclQ{i+1}" for i in range(4)])
axes[1].set_title("eucl層別: 境界 vs 深部 MAE_fin"); axes[1].legend(); axes[1].set_ylabel("MAE (ft)")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_intr_depth.png", dpi=110)
print("\nsaved figure")
