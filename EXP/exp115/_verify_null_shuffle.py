"""
ADVERSARIAL ATTACK 3: the NULL MODEL.

If "self matches its own group's typewell better than the partner's" is REAL geology, then
shuffling the group labels (so wells are randomly relabeled) should DESTROY the self>partner
gap. If the gap PERSISTS under shuffling, then it's an artifact of how groups were formed
(spatial clustering: nearby wells naturally have similar typewell profiles, so "self" is just
"the average of my spatial neighbors" -> tautology), NOT geology.

Two null variants:
  NULL-A (global shuffle): permute group labels across ALL wells. Tests whether the gap needs
          the actual label assignment at all.
  NULL-B (LOCAL shuffle within reciprocal pair): for each reciprocal pair (A,B), pool the wells
          of A and B, RANDOMLY reassign each to A or B (preserving counts), rebuild both group
          typewell profiles from the shuffled membership, recompute self - partner.
          THIS IS THE KEY TEST. The administrative hypothesis says A and B are the same geology
          split by operator/lease; under that hypothesis a random A/B split should give self~=partner.
          The geology hypothesis says the real split is a true geological boundary, so the real
          labels give self>>partner but a random split gives self~=partner.

We measure, per shuffle, the same statistics: weighted mean(self-partner), #directions self>partner.
Compare REAL vs the null distribution. A real geological signal => REAL is far in the tail.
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

# build well horizontal profiles + per-case raw typewell rows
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


def bestlag_corr(case, gt, gg, lag_max=450.0, step=2.0):
    wt, wg = well_prof[case]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan
    best = -2
    for lag in np.arange(-lag_max, lag_max + step, step):
        yt = lookup(gt, gg, wt + lag)
        m = ~np.isnan(yt)
        if m.sum() < 100:
            continue
        c = np.corrcoef(wg[m], yt[m])[0, 1]
        if c > best:
            best = c
    return best if best > -2 else np.nan


def pair_stat(membership):
    """membership: dict group->list of cases. Compute the reciprocal-pair self-partner stats."""
    # build profile per group from membership (LOO done by excluding case at match time would be slow;
    # here groups are large so non-LOO is fine -- and A2 showed LOO==non-LOO)
    prof = {}
    needed = set()
    for a, b in RECIP_PAIRS:
        needed.add(a); needed.add(b)
    for g in needed:
        prof[g] = merge(membership.get(g, []))
    diffs_all = []
    n_self_dir = 0; n_dir = 0
    for a, b in RECIP_PAIRS:
        for g_self, g_other in [(a, b), (b, a)]:
            cases = membership.get(g_self, [])
            d = []
            for case in cases:
                cs = bestlag_corr(case, *prof[g_self])
                co = bestlag_corr(case, *prof[g_other])
                if not np.isnan(cs) and not np.isnan(co):
                    d.append(cs - co)
            if d:
                n_dir += 1
                if np.mean(np.array(d) > 0) > 0.5:
                    n_self_dir += 1
                diffs_all.extend(d)
    diffs_all = np.array(diffs_all)
    return dict(mean_diff=diffs_all.mean(), frac_self=np.mean(diffs_all > 0),
                n_self_dir=n_self_dir, n_dir=n_dir, n=len(diffs_all))


# REAL membership
real_mem = {g: master[master.grp == g].case.tolist() for g in GROUPS}
real = pair_stat(real_mem)
print("REAL membership:", real)

# NULL-B: local shuffle within each reciprocal pair (preserve counts), rebuild profiles
rng = np.random.default_rng(0)
NSH = 40
null_means = []; null_fracs = []; null_ndir = []
for s in range(NSH):
    mem = {g: list(real_mem.get(g, [])) for g in GROUPS}
    for a, b in RECIP_PAIRS:
        pool = list(real_mem[a]) + list(real_mem[b])
        na = len(real_mem[a])
        perm = rng.permutation(pool)
        mem[a] = list(perm[:na]); mem[b] = list(perm[na:])
    st = pair_stat(mem)
    null_means.append(st["mean_diff"]); null_fracs.append(st["frac_self"]); null_ndir.append(st["n_self_dir"])
null_means = np.array(null_means); null_fracs = np.array(null_fracs); null_ndir = np.array(null_ndir)
print(f"\nNULL-B (local A/B reshuffle within each reciprocal pair, {NSH} shuffles):")
print(f"  null mean_diff: mean={null_means.mean():.3f} std={null_means.std():.3f} "
      f"range=[{null_means.min():.3f},{null_means.max():.3f}]")
print(f"  null frac_self: mean={null_fracs.mean():.3f}  null n_self_dir: mean={null_ndir.mean():.1f}/20")
z = (real['mean_diff'] - null_means.mean()) / (null_means.std() + 1e-9)
p = np.mean(null_means >= real['mean_diff'])
print(f"  REAL mean_diff={real['mean_diff']:.3f}  -> z={z:.1f}, empirical p(null>=real)={p:.3f}")
print(f"  REAL n_self_dir={real['n_self_dir']}/20  vs null mean {null_ndir.mean():.1f}/20")
