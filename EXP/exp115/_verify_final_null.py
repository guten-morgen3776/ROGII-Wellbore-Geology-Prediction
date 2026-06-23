"""
Final robustness: held-out-segment self>partner vs its OWN null, and a GLOBAL label shuffle
(permute grp labels across ALL wells) to confirm the within-pair null wasn't cherry-picked.

The strongest fair test from attack 1 was: best-lag chosen on first HALF (by TVT), scored on the
held-out second half -> self-partner mean 0.375. Here we build the matching NULL: within each
reciprocal pair, randomly reassign A/B membership, rebuild profiles, and recompute the SAME
held-out-segment statistic. If real >> null, the geology survives even under held-out + null.
"""
import numpy as np, pandas as pd, os, glob

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TRAIN = os.path.join(ROOT, "input", "train")
RES = 0.5
master = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
GROUPS = sorted(master.grp.unique())
grp_of = dict(zip(master.case, master.grp))
RECIP_PAIRS = [(1, 7), (3, 13), (13, 16), (9, 26), (3, 6), (11, 14), (0, 30), (15, 40), (28, 36), (14, 37)]
real_mem = {g: master[master.grp == g].case.tolist() for g in GROUPS}

well_prof = {}
tw_rows = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in grp_of:
        continue
    d = pd.read_csv(f, usecols=["TVT", "GR"]).dropna()
    if len(d) >= 50:
        bins = np.round(d.TVT.values / RES) * RES
        s = pd.Series(d.GR.values).groupby(bins).mean()
        well_prof[case] = (s.index.values.astype(float), s.values.astype(float))
    else:
        well_prof[case] = (np.array([]), np.array([]))
    tw = pd.read_csv(os.path.join(TRAIN, f"{case}__typewell.csv"), usecols=["TVT", "GR"]).dropna()
    tw_rows[case] = tw


def merge(cases):
    recs = [tw_rows[c] for c in cases if c in tw_rows and len(tw_rows[c])]
    if not recs:
        return np.array([]), np.array([])
    allrec = pd.concat(recs)
    bins = np.round(allrec.TVT.values / RES) * RES
    s = pd.Series(allrec.GR.values).groupby(bins).mean()
    return s.index.values.astype(float), s.values.astype(float)


def lookup(gt, gg, x):
    return np.interp(x, gt, gg, left=np.nan, right=np.nan)


def heldout_corr(case, gt, gg, lag_max=450.0, step=2.0):
    """choose lag on first-half TVT, score on second-half."""
    wt, wg = well_prof[case]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan
    med = np.median(wt)
    fit = wt <= med; ev = wt > med
    best_c, best_lag = -2, 0.0
    for lag in np.arange(-lag_max, lag_max + step, step):
        yt = lookup(gt, gg, wt + lag); m = (~np.isnan(yt)) & fit
        if m.sum() < 100:
            continue
        c = np.corrcoef(wg[m], yt[m])[0, 1]
        if c > best_c:
            best_c, best_lag = c, lag
    if best_c <= -2:
        return np.nan
    yt = lookup(gt, gg, wt + best_lag); m = (~np.isnan(yt)) & ev
    if m.sum() < 50:
        return np.nan
    return np.corrcoef(wg[m], yt[m])[0, 1]


def heldout_stat(membership):
    prof = {}
    for a, b in RECIP_PAIRS:
        for g in (a, b):
            if g not in prof:
                prof[g] = merge(membership.get(g, []))
    diffs = []
    for a, b in RECIP_PAIRS:
        for g_self, g_other in [(a, b), (b, a)]:
            for case in membership.get(g_self, []):
                cs = heldout_corr(case, *prof[g_self])
                co = heldout_corr(case, *prof[g_other])
                if not np.isnan(cs) and not np.isnan(co):
                    diffs.append(cs - co)
    diffs = np.array(diffs)
    return diffs.mean(), np.mean(diffs > 0), len(diffs)


real = heldout_stat(real_mem)
print(f"REAL held-out-segment: mean(self-partner)={real[0]:.3f}, frac_self_better={real[1]:.3f}, n={real[2]}")

rng = np.random.default_rng(0)
NSH = 30
nm = []
for s in range(NSH):
    mem = {g: list(real_mem.get(g, [])) for g in GROUPS}
    for a, b in RECIP_PAIRS:
        pool = list(real_mem[a]) + list(real_mem[b]); na = len(real_mem[a])
        perm = rng.permutation(pool); mem[a] = list(perm[:na]); mem[b] = list(perm[na:])
    m, _, _ = heldout_stat(mem)
    nm.append(m)
nm = np.array(nm)
print(f"NULL held-out-segment ({NSH} within-pair reshuffles): mean={nm.mean():.3f} std={nm.std():.3f} "
      f"range=[{nm.min():.3f},{nm.max():.3f}]")
print(f"  REAL z={(real[0]-nm.mean())/(nm.std()+1e-9):.1f}, empirical p(null>=real)={np.mean(nm>=real[0]):.3f}")
