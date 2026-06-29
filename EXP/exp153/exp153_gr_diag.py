"""
exp153 step4: diagnose whether GR-level shift EVER helps, and push the clean neighbor-level
term (the only thing that worked). Two questions:

 1. Is the GR shift directionally correct at all? Compare s* to the TRUE level residual
    needed (true_eval_mean - T0_mean) per well. corr(s*, true_shift)?  (diagnostic, uses
    target only for measurement, not prediction.)
 2. Restrict GR shift to wells with >=70% eval GR coverage AND sharp valleys — does it help there?
 3. Same-group-restricted neighbor level (better level kriging).
"""
import os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H
TRAIN = os.path.join(ROOT, "input/train")
D = H.load()
well = D["well"]; target = D["target"]; md_since = D["md_since"]; dz = D["dz"]; grp = D["group"]
bnd = np.where(well[1:] != well[:-1])[0] + 1
seg_start = np.concatenate([[0], bnd]); seg_end = np.concatenate([bnd, [len(well)]])
slices = {well[s]: (s, e) for s, e in zip(seg_start, seg_end)}

dipz = np.load(os.path.join(ROOT, "EXP/exp153/dip_cache.npz"), allow_pickle=True)
cases = list(dipz["cases"]); bd = dipz["bd"]; c0 = float(dipz["c"])
bd_map = {cs: bd[i] for i, cs in enumerate(cases)}
dip_pred = np.zeros(len(target))
for case in cases:
    s, e = slices[case]
    dip_pred[s:e] = -c0 * (dz[s:e] - bd_map[case] * md_since[s:e])

ref = pd.read_csv(os.path.join(ROOT, "EXP/exp116/well_features.csv")).set_index("case")
cidx = {c: i for i, c in enumerate(ref.index.to_numpy())}

def loadw(case):
    df = pd.read_csv(os.path.join(TRAIN, f"{case}__horizontal_well.csv"))
    TI = df["TVT_input"].values; known = ~np.isnan(TI); ev = ~known
    ps = np.where(known)[0][-1]
    grh = df["GR"].values[ev]
    tw = pd.read_csv(os.path.join(TRAIN, f"{case}__typewell.csv"))
    t = tw["TVT"].values; g = tw["GR"].values; m = ~np.isnan(t) & ~np.isnan(g)
    o = np.argsort(t[m])
    return grh, df["TVT"].values[ps], df["TVT"].values[ev], t[m][o], g[m][o]

# per-well: true shift needed vs GR-found shift (after dip prediction)
rows = []
for case in cases:
    s, e = slices[case]
    grh, tps, true_ev, tw_t, tw_g = loadw(case)
    T0 = tps + dip_pred[s:e]                       # dip absolute TVT
    true_shift = float(np.mean(true_ev - T0))      # the level error dip leaves (target-based, diagnostic)
    ok = ~np.isnan(grh); cov = ok.mean()
    sstar = np.nan; conf = np.nan
    if ok.sum() >= 30:
        grv = grh[ok]; T0v = T0[ok]
        ss = np.arange(-15, 15.01, 0.25)
        sc = np.full(len(ss), -np.inf)
        for k, sh in enumerate(ss):
            gq = np.interp(T0v + sh, tw_t, tw_g, left=np.nan, right=np.nan)
            mm = ~np.isnan(gq)
            if mm.sum() < 30: continue
            a = grv[mm] - grv[mm].mean(); b = gq[mm] - gq[mm].mean()
            sc[k] = -np.mean((a - b) ** 2)
        if np.isfinite(sc).any():
            kb = int(np.argmax(sc)); sstar = ss[kb]
            fin = sc[np.isfinite(sc)]; conf = (sc[kb] - np.median(fin)) / (np.std(fin) + 1e-9)
    rows.append((case, true_shift, sstar, conf, cov))

df = pd.DataFrame(rows, columns=["case", "true_shift", "sstar", "conf", "grcov"]).dropna(subset=["sstar"])
print("n with GR shift:", len(df))
print("corr(s*, true_shift) ALL  :", np.corrcoef(df.sstar, df.true_shift)[0, 1].round(3))
hi = df[(df.grcov >= 0.7) & (df.conf >= df.conf.median())]
print(f"n high-cov+high-conf: {len(hi)}")
if len(hi) > 10:
    print("corr(s*, true_shift) HI   :", np.corrcoef(hi.sstar, hi.true_shift)[0, 1].round(3))
print("true_shift std (level residual after dip):", df.true_shift.std().round(2))
print("s* std:", df.sstar.std().round(2))
# if GR shift were good, applying true_shift fully = oracle level
df.to_csv(os.path.join(ROOT, "EXP/exp153/gr_shift_diag.csv"), index=False)

# oracle: dip + TRUE per-well level (ceiling of any level term)
pred = dip_pred.copy()
tsmap = dict(zip(df.case, df.true_shift))
for case in cases:
    s, e = slices[case]
    if case in tsmap: pred[s:e] += tsmap[case]
print("\nORACLE dip + true per-well level:", H.rmse(pred, target), " (ceiling of level correction)")
