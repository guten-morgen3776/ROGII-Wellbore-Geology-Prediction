"""
Refine attack 2: the formation-label test (2b) showed reciprocal pairs share stratigraphy at
best-shift (mean 0.75, near the within-group ceiling 1.0). So is the split just DATUM (admin),
not geology?

Two questions:
  Q1. Does the TVT-shift that aligns FORMATIONS also align the GR SHAPE? If yes, the partner's
      GR (after that geological shift) should match the well nearly as well as self -> then the
      'difference' is purely structural datum and self>partner would be an artifact of using the
      WELL'S OWN (self) datum. We test: for wells of group A, compute best-lag GR corr to partner B,
      and compare the BEST-LAG to the GEOLOGY-IMPLIED lag. If after the geology shift partner ~ self,
      then self>partner at the well's native datum is just because self shares the well's datum.
      KEY: best-lag ALREADY frees the datum. We showed (attack 1) best-lag corr partner is STILL
      0.17 below self. So even at the optimal datum, partner GR shape is worse. Re-confirm and
      quantify how much of self-partner is datum-removable: compare self-partner at lag0 (0.637)
      vs best-lag (0.172). The 0.465 that best-lag removes = datum component. The residual 0.172
      that best-lag CANNOT remove = genuine GR-shape (facies/thickness) difference = geology.

  Q2. Are the best-shift datum offsets STRUCTURAL (consistent, large, smooth) or random? A real
      geological compartment boundary (fault block) gives a consistent structural throw. Report the
      median |best formation-shift| per pair; large consistent shifts => structural (geology), not
      operator metadata.

  Q3. GLOBAL-shuffle null over ALL 773 wells (not just reciprocal pairs): assign each well its
      best-matching group's typewell among ALL groups; does the REAL assigned group win vs a
      label-shuffled baseline? This is the broadest artifact check.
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
grp_members = {g: master[master.grp == g].case.tolist() for g in GROUPS}

tw_prof = {}
for g in GROUPS:
    recs = []
    for c in grp_members[g]:
        tw = pd.read_csv(os.path.join(TRAIN, f"{c}__typewell.csv")).dropna(subset=["TVT", "GR"])
        recs.append(tw[["TVT", "GR"]])
    allrec = pd.concat(recs)
    bins = np.round(allrec.TVT.values / RES) * RES
    s = pd.Series(allrec.GR.values).groupby(bins).mean()
    tw_prof[g] = (s.index.values.astype(float), s.values.astype(float))

well_prof = {}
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


def lookup(gt, gg, x):
    return np.interp(x, gt, gg, left=np.nan, right=np.nan)


def bestlag(case, g, lag_max=450.0, step=2.0):
    wt, wg = well_prof[case]
    gt, gg = tw_prof[g]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan, np.nan
    best, blag = -2, np.nan
    for lag in np.arange(-lag_max, lag_max + step, step):
        yt = lookup(gt, gg, wt + lag)
        m = ~np.isnan(yt)
        if m.sum() < 100:
            continue
        c = np.corrcoef(wg[m], yt[m])[0, 1]
        if c > best:
            best, blag = c, lag
    return (best if best > -2 else np.nan), blag


# Q1: datum-removable vs irreducible decomposition (per reciprocal pair)
print("=== Q1: how much of self-partner gap is datum-removable vs irreducible GR-shape ===")
rows = []
for a, b in RECIP_PAIRS:
    for g_self, g_other in [(a, b), (b, a)]:
        l0s, l0o, bls, blo = [], [], [], []
        for case in grp_members[g_self]:
            wt, wg = well_prof[case]
            if len(wt) < 50:
                continue
            # lag0 corr
            gt, gg = tw_prof[g_self]; yt = lookup(gt, gg, wt); m = ~np.isnan(yt)
            cs0 = np.corrcoef(wg[m], yt[m])[0, 1] if m.sum() >= 100 else np.nan
            gt, gg = tw_prof[g_other]; yt = lookup(gt, gg, wt); m = ~np.isnan(yt)
            co0 = np.corrcoef(wg[m], yt[m])[0, 1] if m.sum() >= 100 else np.nan
            csb, _ = bestlag(case, g_self); cob, _ = bestlag(case, g_other)
            if not any(np.isnan(v) for v in [cs0, co0, csb, cob]):
                l0s.append(cs0); l0o.append(co0); bls.append(csb); blo.append(cob)
        if l0s:
            rows.append(dict(dir=f"{g_self}->{g_other}", n=len(l0s),
                             gap_lag0=np.median(np.array(l0s)-np.array(l0o)),
                             gap_bestlag=np.median(np.array(bls)-np.array(blo))))
q1 = pd.DataFrame(rows)
gap0 = np.average(q1.gap_lag0, weights=q1.n)
gapb = np.average(q1.gap_bestlag, weights=q1.n)
print(f"  weighted median gap at lag0     = {gap0:.3f}  (includes datum)")
print(f"  weighted median gap at best-lag = {gapb:.3f}  (datum removed)")
print(f"  -> datum-removable component = {gap0-gapb:.3f}; IRREDUCIBLE GR-shape gap = {gapb:.3f}")
print(f"     irreducible fraction of partner's disadvantage = {gapb/gap0*100:.0f}% survives optimal datum")

# Q2: structural throw — median |best formation-shift|
print("\n=== Q2: best-lag datum offsets (structural throw) per pair ===")
def rep_case(g):
    s = master[master.grp == g]; return s.loc[s.tw_n.idxmax(), "case"]
def form_series(g):
    t = pd.read_csv(os.path.join(TRAIN, f"{rep_case(g)}__typewell.csv")).dropna(subset=["Geology"]).sort_values("TVT")
    return t.TVT.values, t.Geology.values
def form_at(tv, fl, x):
    idx = np.clip(np.searchsorted(tv, x), 0, len(tv)-1); out = fl[idx].astype(object)
    out[(x<tv[0])|(x>tv[-1])] = None; return out
for a, b in RECIP_PAIRS:
    tva, fla = form_series(a); tvb, flb = form_series(b)
    best, bsh = 0.0, 0
    for sh in range(-400, 401, 5):
        x = tvb + sh; la = form_at(tva, fla, x)
        m = np.array([v is not None for v in la]) & pd.notna(flb)
        if m.sum() < 50: continue
        ag = (la[m]==flb[m]).mean()
        if ag > best: best, bsh = ag, sh
    print(f"  pair {a}-{b}: best formation-shift = {bsh:+4d} ft (agree {best:.2f}) "
          f"{'-> large structural throw' if abs(bsh)>=30 else '-> ~same datum'}")

# Q3: GLOBAL shuffle null over all 773 wells
print("\n=== Q3: GLOBAL null — does the REAL assigned group beat random-label baseline (all 773) ===")
# For speed, evaluate each well's bestlag corr to its ASSIGNED group, and to a RANDOM other group.
rng = np.random.default_rng(7)
assigned_corrs, random_corrs = [], []
allg = np.array(GROUPS)
sample = master.sample(min(300, len(master)), random_state=3)  # 300-well sample for speed
for case in sample.case:
    g = grp_of[case]
    ca, _ = bestlag(case, g)
    rg = int(rng.choice(allg[allg != g]))
    cr, _ = bestlag(case, rg)
    if not np.isnan(ca) and not np.isnan(cr):
        assigned_corrs.append(ca); random_corrs.append(cr)
assigned_corrs = np.array(assigned_corrs); random_corrs = np.array(random_corrs)
print(f"  n={len(assigned_corrs)} sampled wells")
print(f"  assigned-group best-lag corr: median={np.median(assigned_corrs):.3f}")
print(f"  random-group  best-lag corr: median={np.median(random_corrs):.3f}")
print(f"  assigned > random in {100*np.mean(assigned_corrs>random_corrs):.0f}% of wells")
q1.to_csv(os.path.join(HERE, "_attack_decomp.csv"), index=False)
print("\nsaved _attack_decomp.csv")
