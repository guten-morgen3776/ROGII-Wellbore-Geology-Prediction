"""
exp153 part 3 — typewell-GR-level-shift estimator (C) + diagnose why level is irreducible.

(C) typewell-GR-level: the most physical simple formula. For the held well:
    - take own pre-PS horizontal GR vs known TVT_input (we KNOW true TVT up to PS).
    - the typewell gives GR vs TVT.  Find the constant TVT shift dL that best aligns
      own pre-PS (GR,TVT) to the typewell's GR(TVT) curve.
    - This dL is a per-well level correction. But exp116 already anchors at PS (L=0 at PS).
    - The question: does the typewell predict the EVAL-zone level offset L* (the offset that
      develops past PS, after the dip shape)?

Actually the cleaner reframe: persistence already nails the PS level. exp116 dip predicts the
shape. L* is the SLOW DRIFT of the true layer away from the dip-extrapolated layer in the eval
zone. We test if typewell-GR can see it. Per exp131/134 this is the level-registration wall.

We test: leak-free typewell-GR level matching of the EVAL-zone own GR against typewell,
to directly estimate eval-zone TVT level, then compare to persistence-anchored L=0.

Also: is L* spatially autocorrelated at all? (semivariogram of L* vs PS distance.)
"""
import numpy as np, pandas as pd, os, sys
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152"))
import harness as H

D = H.load()
well = D["well"]; target = D["target"].astype(np.float64); group = D["group"]
dz = D["dz"].astype(np.float64); md_since = D["md_since"].astype(np.float64)
N = len(target)
wcode, uw = pd.factorize(well)
nW = len(uw)
wid_of_code = pd.Series(well).groupby(wcode).first().values

ea = pd.read_csv(os.path.join(ROOT, "EXP/exp116/estimation_accuracy.csv"))
ea["case"] = ea["case"].astype(str).str.zfill(8)
b_pred = dict(zip(ea["case"], ea["b_pred80"]))
psx = dict(zip(ea["case"], ea["psx"])); psy = dict(zip(ea["case"], ea["psy"]))
C = 0.6
b_arr = np.array([b_pred.get(w, 0.0) for w in well])
S116 = -C * (dz - b_arr * md_since)
def rmse(p): return H.rmse(p, target)

r = target - S116
Lstar = pd.DataFrame({"w": wcode, "r": r}).groupby("w")["r"].mean().values
PSX = np.array([psx.get(w, np.nan) for w in wid_of_code])
PSY = np.array([psy.get(w, np.nan) for w in wid_of_code])

# ---- Is L* spatially autocorrelated? nearest-neighbor L* vs own L* ----
print("=== is L* (eval-zone residual level) spatially structured? ===")
nn_L = np.zeros(nW)
for i in range(nW):
    d = np.sqrt((PSX-PSX[i])**2+(PSY-PSY[i])**2); d[i]=np.inf
    nn_L[i] = Lstar[np.argmin(d)]
print(f"  corr(L*_self, L*_nearest_neighbor) = {np.corrcoef(Lstar, nn_L)[0,1]:.3f}")
print(f"  L* std = {np.std(Lstar):.3f} ft  -> this IS the irreducible per-well offset RMSE")

# semivariogram-style: split by PS-distance bins, mean |L*_i - L*_j|
dlist=[]; vlist=[]
import itertools
rng=np.random.RandomState(0)
pairs = rng.randint(0,nW,(40000,2))
for a,bb in pairs:
    if a==bb: continue
    dd=np.hypot(PSX[a]-PSX[bb],PSY[a]-PSY[bb])
    dlist.append(dd); vlist.append((Lstar[a]-Lstar[bb])**2)
dl=np.array(dlist); vl=np.array(vlist)
print("\n  semivariogram of L* (0.5*E[(Li-Lj)^2]) by PS-distance bin:")
for lo,hi in [(0,2000),(2000,5000),(5000,10000),(10000,20000),(20000,1e9)]:
    m=(dl>=lo)&(dl<hi)
    if m.sum()>50:
        print(f"    {lo:6.0f}-{hi:<7.0f}ft  n={m.sum():6d}  gamma={0.5*np.mean(vl[m]):.2f}  (sill=var(L*)={np.var(Lstar):.2f})")

# ---- (C) typewell-GR eval-zone level registration (leak-free) ----
# For each well: own eval GR series; typewell GR(TVT) curve. Find constant TVT level T0
# minimizing GR mismatch over eval rows (persistence assumes eval TVT ~ TVT_PS).
# Then L_hat = T0 - TVT_PS  (since exp116 anchors at PS-level). Compare.
print("\n=== (C) typewell-GR eval-zone level registration ===")
GRrow_all = {}  # will load raw GR + TVT_PS per well
L_gr = np.full(nW, np.nan)
tps_arr = np.zeros(nW)
import glob
for i,wid in enumerate(wid_of_code):
    hp = os.path.join(ROOT, f"input/train/{wid}__horizontal_well.csv")
    tp = os.path.join(ROOT, f"input/train/{wid}__typewell.csv")
    h = pd.read_csv(hp); tw = pd.read_csv(tp)
    ti = h["TVT_input"].values
    ev = np.where(np.isnan(ti))[0]
    if len(ev)==0: continue
    ps = ev[0]-1 if ev[0]>0 else ev[0]
    tps = h["TVT"].values[ps] if "TVT" in h else np.nan  # train: TVT known; tps anchor
    # robust: use last non-nan TVT_input as PS level
    known = np.where(~np.isnan(ti))[0]
    tps = ti[known[-1]]
    tps_arr[i]=tps
    grh = h["GR"].values[ev]
    # typewell curve
    twt = tw["TVT"].values; twg = tw["GR"].values
    msk = ~np.isnan(twg)&~np.isnan(twt)
    twt=twt[msk]; twg=twg[msk]
    if len(twt)<10: continue
    o=np.argsort(twt); twt=twt[o]; twg=twg[o]
    grh_valid = ~np.isnan(grh)
    if grh_valid.sum()<20: continue
    gh = grh[grh_valid]
    # search level T0 in [tps-30, tps+30] minimizing GR mismatch:
    # own eval point j has true depth offset 0 (we assume flat: all eval at same TVT=T0)
    # so model: own eval GR distribution should match typewell GR at TVT=T0 (within a window).
    # Use: for candidate T0, sample typewell GR at T0 +- small window (since dip shape ~flat),
    # measure mismatch between mean own-GR and typewell GR(T0). Too weak; use full-profile xcorr:
    best=None; bestT=tps
    for T0 in np.arange(tps-25, tps+25.01, 0.5):
        # predicted typewell GR for each eval point at its own (T0 + dip-shape offset)
        # shape offset rel to PS: S116 for this well's eval rows
        pass
    # Simpler & honest: align mean. typewell GR near T0:
    # We'll just evaluate the FULL registration as score: not productive -> skip heavy, do mean-match
    # mean own eval GR
    mog = np.nanmean(gh)
    # find T0 where typewell GR == mog (nearest), constrained near tps
    win=(twt>tps-25)&(twt<tps+25)
    if win.sum()<3:
        L_gr[i]=0.0; continue
    cand_t=twt[win]; cand_g=twg[win]
    j=np.argmin(np.abs(cand_g-mog))
    T0=cand_t[j]
    L_gr[i]=T0 - tps

ok=~np.isnan(L_gr)
print(f"  wells with GR-level est: {ok.sum()}")
print(f"  corr(L_gr, L*) = {np.corrcoef(L_gr[ok], Lstar[ok])[0,1]:.3f}")
Lrow = np.where(ok, L_gr, 0.0)[wcode]
print(f"  pred S116 + L_gr      : {rmse(S116+Lrow):.4f}  (baseline L=0: {rmse(S116):.4f})")
# damped versions
for a in [0.25,0.5]:
    print(f"  pred S116 + {a}*L_gr  : {rmse(S116+a*np.where(ok,L_gr,0.0)[wcode]):.4f}")
