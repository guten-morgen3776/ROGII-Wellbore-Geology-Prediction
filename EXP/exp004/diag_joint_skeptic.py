"""
Skeptic joint-probability diagnostic
=====================================
Question (skeptic, attacking C1/C2): the analyst claims "flat bias ~= -0.03 AND
spatial bias = +2.13 simultaneously" proves a covariate SHIFT, not pure sampling
variance. But spatial per-well error has LARGER variance than flat, so under a
single 52-well draw (NO shift) spatial naturally scatters more and can land high
by chance. Compute the JOINT probability of the observed (flat, spatial) LB pair
under the pure-sampling-variance null (resample 52 of the 773 train wells, NO
reweighting), using the SAME draw for both methods (they are correlated).

Null model: public 52 wells are an i.i.d.-without-replacement sample of the 773
train wells (no covariate shift). For each bootstrap draw of 52 wells compute:
  flat52  = pooled RMSE of flat on those 52
  sp52    = pooled RMSE of spatial on those 52
Observed LB: flat=15.883, spatial=14.419.

We report several framings so the conclusion is not cherry-picked:
  (1) marginal: P(sp52 >= 14.419), P(flat52 <= 15.883)
  (2) joint as analyst frames it: P(flat52 near 15.883 AND sp52 >= 14.419)
  (3) the *gap*: observed flat-spatial gap = 15.883-14.419 = 1.464.
      Pure variance preserves the spatial advantage; a shift would SHRINK it.
      P(gap <= 1.464) under null = how often spatial's edge collapses to <=1.46
      by chance alone. THIS is the statistic that actually discriminates
      "shift (edge collapses)" vs "spatial just unlucky high (edge intact)".
  (4) conditional: P(sp52 >= 14.419 | flat52 in [15.4,16.4]) — does requiring
      flat to be 'normal' make a high spatial draw rare?
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

import exp004_offset_spatial as E

rng = np.random.RandomState(12345)

TRAIN_FILES = sorted(glob.glob(str(E.INPUT / "train" / "*__horizontal_well.csv")))
print(f"[joint] reference 構築 ({len(TRAIN_FILES)} train 坑井) ...", flush=True)
REF, CLOUD = E.build_reference(TRAIN_FILES)

rows = []
for f in TRAIN_FILES:
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
        subset=["TVT", "Z", "X", "Y"])
    out = E.predict_well(df, w, REF, CLOUD)
    if out is None:
        continue
    pred, anchor, kn = out
    ev = ~kn
    if ev.sum() == 0:
        continue
    true = df.TVT.values[ev]
    rows.append({
        "n_eval": int(ev.sum()),
        "sse_sp": float(np.sum((pred[ev] - true) ** 2)),
        "sse_fl": float(np.sum((anchor - true) ** 2)),
    })
T = pd.DataFrame(rows)
N = len(T)
nev = T.n_eval.values
sse_sp = T.sse_sp.values
sse_fl = T.sse_fl.values

pooled_sp = np.sqrt(sse_sp.sum() / nev.sum())
pooled_fl = np.sqrt(sse_fl.sum() / nev.sum())
print(f"[joint] N={N}  full pooled spatial={pooled_sp:.4f}  flat={pooled_fl:.4f}\n")

LB_SP = 14.419
LB_FL = 15.883
GAP_OBS = LB_FL - LB_SP  # 1.464

B = 200000
M = 52
idx = np.arange(N)
sp = np.empty(B)
fl = np.empty(B)
for b in range(B):
    s = rng.choice(idx, size=M, replace=False)
    nn = nev[s].sum()
    sp[b] = np.sqrt(sse_sp[s].sum() / nn)
    fl[b] = np.sqrt(sse_fl[s].sum() / nn)

gap = fl - sp

print(f"=== JOINT bootstrap, B={B}, m=52, NO reweight (pure-variance null) ===")
print(f"spatial: mean={sp.mean():.3f} std={sp.std():.3f}  "
      f"p(>=14.419)={(sp>=LB_SP).mean()*100:.2f}%  (={100-(sp>=LB_SP).mean()*100:.2f}%ile)")
print(f"flat   : mean={fl.mean():.3f} std={fl.std():.3f}  "
      f"p(<=15.883)={(fl<=LB_FL).mean()*100:.2f}%")
print(f"corr(flat52, sp52) = {np.corrcoef(fl, sp)[0,1]:.3f}")
print()

# (2) joint as analyst frames it. "flat near observed" with a tolerance band.
for tol in [0.5, 1.0]:
    j = ((np.abs(fl - LB_FL) <= tol) & (sp >= LB_SP)).mean() * 100
    pf = (np.abs(fl - LB_FL) <= tol).mean() * 100
    pcond = j / (pf/100) if pf > 0 else float('nan')
    print(f"(2) P(|flat-15.883|<={tol} AND sp>=14.419) = {j:.3f}%   "
          f"[P(flat band)={pf:.1f}%, P(sp>=14.4 | flat band)={pcond:.2f}%]")
print()

# (3) THE discriminating statistic: the spatial-over-flat gap.
print(f"(3) observed gap flat-spatial = {GAP_OBS:.3f}")
print(f"    full-train gap = {pooled_fl-pooled_sp:.3f}; boot mean gap = {gap.mean():.3f}, std={gap.std():.3f}")
print(f"    P(gap <= {GAP_OBS:.3f}) under no-shift null = {(gap<=GAP_OBS).mean()*100:.2f}%  "
      f"(={(gap<=GAP_OBS).mean()*100:.2f}%ile of gap)")
print(f"    P(spatial loses to flat, gap<=0)          = {(gap<=0).mean()*100:.2f}%")
print()

# (4) conditional: require flat 'normal' (within +-1 std of its boot mean ~ central)
band = (fl >= 15.4) & (fl <= 16.4)
print(f"(4) P(sp>=14.419 | flat in [15.4,16.4]) = "
      f"{(sp[band]>=LB_SP).mean()*100:.2f}%   (n_in_band={band.sum()})")
print(f"    unconditional P(sp>=14.419)         = {(sp>=LB_SP).mean()*100:.2f}%")
print()

# (5) Critical alternative framing: is the OBSERVED pair on the no-shift cloud at all?
# distance of observed (flat,sp) from the bootstrap cloud in std units (Mahalanobis-ish)
mu = np.array([fl.mean(), sp.mean()])
C = np.cov(np.vstack([fl, sp]))
obs = np.array([LB_FL, LB_SP])
d = obs - mu
maha = float(np.sqrt(d @ np.linalg.inv(C) @ d))
# fraction of bootstrap cloud farther (in Maha) than observed
allpts = np.vstack([fl, sp]).T - mu
Cinv = np.linalg.inv(C)
md = np.sqrt(np.einsum('ij,jk,ik->i', allpts, Cinv, allpts))
print(f"(5) observed pair (flat=15.883, sp=14.419) Mahalanobis dist from null cloud = {maha:.2f} std")
print(f"    fraction of null draws with larger Maha dist = {(md>=maha).mean()*100:.2f}% "
      f"(2D joint tail prob, no-shift)")
