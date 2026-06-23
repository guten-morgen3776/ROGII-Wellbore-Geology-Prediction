"""
ADVERSARIAL ATTACK on "assignment is geological (compartment)".

Prior claim numbers (exp115): reciprocal-pair wells: self-group typewell GR-TVT corr
median 0.833 vs partner 0.673; 19/20 pair-directions self>partner.

Attacks here:
  A1. BEST-LAG OVERFITTING. In the prior reciprocal test BOTH self and partner used best-lag
      over +/-450ft / 2ft steps (=451 candidate lags). But the SELF profile is built from the
      group's OWN member typewells (same datum). Redo self>partner with:
        (a) lag0 for BOTH (no lag freedom at all)   -> if gap survives, not a best-lag artifact
        (b) best-lag for BOTH (reproduce prior)
        (c) SAME small lag window for both
  A2. SELF-MEMBERSHIP / LOO. grp_prof[g] is merged from member typewells. The well's OWN
      typewell is in there. Rebuild self-group profile EXCLUDING the well's own typewell
      (leave-one-out). If self>partner collapses, it was self-membership leakage, not geology.
      Also: the partner profile never contains the well, so self has an unfair "includes me" edge.
  A3. HELD-OUT SEGMENT. Fit/choose lag on the FIRST HALF of the well's TVT range, then evaluate
      corr on the SECOND HALF only (out-of-segment). Overfit lags won't generalize.

We rebuild profiles from scratch with per-CASE typewell tracking so LOO is possible.
"""
import numpy as np, pandas as pd, os, glob
from scipy.spatial.distance import cdist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TRAIN = os.path.join(ROOT, "input", "train")
RES = 0.5
master = pd.read_csv(os.path.join(HERE, "..", "exp112", "master.csv"))
GROUPS = sorted(master.grp.unique())
grp_of = dict(zip(master.case, master.grp))
RECIP_PAIRS = [(1, 7), (3, 13), (13, 16), (9, 26), (3, 6), (11, 14), (0, 30), (15, 40), (28, 36), (14, 37)]

# ---- per-well horizontal GR(TVT) profile (binned 0.5ft) ----
well_prof = {}
# ---- per-CASE typewell GR(TVT) profile (binned) so we can do LOO ----
tw_prof = {}
grp_members = {g: [] for g in GROUPS}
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
    twf = os.path.join(TRAIN, f"{case}__typewell.csv")
    tw = pd.read_csv(twf, usecols=["TVT", "GR"]).dropna()
    tw_prof[case] = tw  # raw rows; we merge per-group on the fly
    grp_members[grp_of[case]].append(case)


def merge_group(g, exclude=None):
    recs = []
    for case in grp_members[g]:
        if exclude is not None and case == exclude:
            continue
        recs.append(tw_prof[case])
    if not recs:
        return np.array([]), np.array([])
    allrec = pd.concat(recs)
    bins = np.round(allrec.TVT.values / RES) * RES
    s = pd.Series(allrec.GR.values).groupby(bins).mean()
    return s.index.values.astype(float), s.values.astype(float)


# precompute full-group profiles (with all members)
grp_prof_full = {g: merge_group(g) for g in GROUPS}


def lookup(gt, gg, x):
    return np.interp(x, gt, gg, left=np.nan, right=np.nan)


def corr_at_lag(wt, wg, gt, gg, lag, tvt_mask=None):
    yt = lookup(gt, gg, wt + lag)
    m = ~np.isnan(yt)
    if tvt_mask is not None:
        m = m & tvt_mask
    if m.sum() < 100:
        return np.nan, int(m.sum())
    return np.corrcoef(wg[m], yt[m])[0, 1], int(m.sum())


def match(case, gt, gg, mode="bestlag", lag_max=450.0, step=2.0,
          fit_mask=None, eval_mask=None):
    """mode in {lag0, bestlag}. fit_mask chooses lag on subset, eval_mask scores on subset."""
    wt, wg = well_prof[case]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan
    if mode == "lag0":
        c, _ = corr_at_lag(wt, wg, gt, gg, 0.0, eval_mask)
        return c
    # bestlag: pick lag maximizing corr on fit_mask, then evaluate on eval_mask
    lags = np.arange(-lag_max, lag_max + step, step)
    best_c, best_lag = -2, 0.0
    fm = fit_mask if fit_mask is not None else None
    for lag in lags:
        c, _ = corr_at_lag(wt, wg, gt, gg, lag, fm)
        if c > best_c:
            best_c, best_lag = c, lag
    if best_c <= -2:
        return np.nan
    c_eval, _ = corr_at_lag(wt, wg, gt, gg, best_lag, eval_mask)
    return c_eval


def run_pairwise(mode, loo=False, heldout=False, lag_max=450.0, step=2.0, both_lag=True):
    """For each reciprocal pair direction, compute per-well (self - partner) corr."""
    rows = []
    for a, b in RECIP_PAIRS:
        for g_self, g_other in [(a, b), (b, a)]:
            cases = master[master.grp == g_self].case.tolist()
            diffs = []
            self_corrs, other_corrs = [], []
            for case in cases:
                wt, wg = well_prof[case]
                if len(wt) < 50:
                    continue
                # half-split masks for held-out
                fit_mask = eval_mask = None
                if heldout:
                    med = np.median(wt)
                    fit_mask = wt <= med   # choose lag on first half (by TVT)
                    eval_mask = wt > med   # score on second half
                # SELF profile (LOO option)
                if loo:
                    gt_s, gg_s = merge_group(g_self, exclude=case)
                else:
                    gt_s, gg_s = grp_prof_full[g_self]
                gt_o, gg_o = grp_prof_full[g_other]  # partner never contains case
                if both_lag or mode == "lag0":
                    cs = match(case, gt_s, gg_s, mode, lag_max, step, fit_mask, eval_mask)
                    co = match(case, gt_o, gg_o, mode, lag_max, step, fit_mask, eval_mask)
                else:
                    # self lag0, partner bestlag (the ORIGINAL asymmetric setup)
                    cs = match(case, gt_s, gg_s, "lag0", lag_max, step, None, eval_mask)
                    co = match(case, gt_o, gg_o, "bestlag", lag_max, step, fit_mask, eval_mask)
                if not np.isnan(cs) and not np.isnan(co):
                    diffs.append(cs - co); self_corrs.append(cs); other_corrs.append(co)
            if diffs:
                d = np.array(diffs)
                rows.append(dict(pair=f"{a}-{b}", self=g_self, other=g_other, n=len(d),
                                 self_med=np.median(self_corrs), other_med=np.median(other_corrs),
                                 mean_diff=d.mean(), median_diff=np.median(d),
                                 frac_self_better=np.mean(d > 0)))
    return pd.DataFrame(rows)


def summarize(df, tag):
    n_dir = len(df)
    n_self = (df.frac_self_better > 0.5).sum()
    # pooled per-well: weight by n
    pooled_self = np.average(df.self_med, weights=df.n)
    pooled_other = np.average(df.other_med, weights=df.n)
    print(f"\n=== {tag} ===")
    print(f"  pair-directions self>partner (frac>0.5): {n_self}/{n_dir}")
    print(f"  weighted median self corr  = {pooled_self:.3f}")
    print(f"  weighted median partner corr = {pooled_other:.3f}")
    print(f"  weighted mean (self-partner) diff = {np.average(df.mean_diff, weights=df.n):.3f}")
    print(f"  median of per-direction median_diff = {df.median_diff.median():.3f}")
    return df


print("Profiles built:", len(well_prof), "wells")

# A1b: reproduce prior (both best-lag, full profile, full segment)
df_repro = run_pairwise("bestlag", loo=False, heldout=False)
summarize(df_repro, "A1b BOTH best-lag, full profile (REPRODUCE PRIOR)")

# A1a: both lag0 (no lag freedom)
df_lag0 = run_pairwise("lag0", loo=False, heldout=False)
summarize(df_lag0, "A1a BOTH lag0 (NO lag freedom)")

# A2: LOO self profile, both best-lag
df_loo = run_pairwise("bestlag", loo=True, heldout=False)
summarize(df_loo, "A2 BOTH best-lag, SELF profile LEAVE-ONE-OUT")

# A2b: LOO self profile, both lag0
df_loo0 = run_pairwise("lag0", loo=True, heldout=False)
summarize(df_loo0, "A2b BOTH lag0, SELF profile LEAVE-ONE-OUT")

# A3: held-out segment (choose lag on first half, score second half), full profile
df_ho = run_pairwise("bestlag", loo=False, heldout=True)
summarize(df_ho, "A3 BOTH best-lag chosen on first-half, scored on HELD-OUT second-half")

# A3+LOO combined: the strongest fair test
df_holoo = run_pairwise("bestlag", loo=True, heldout=True)
summarize(df_holoo, "A3+A2 best-lag held-out segment + SELF LOO (strongest fair test)")

# save
for nm, df in [("repro", df_repro), ("lag0", df_lag0), ("loo", df_loo),
               ("loo0", df_loo0), ("heldout", df_ho), ("holoo", df_holoo)]:
    df.to_csv(os.path.join(HERE, f"_attack_{nm}.csv"), index=False)
print("\nsaved _attack_*.csv")
