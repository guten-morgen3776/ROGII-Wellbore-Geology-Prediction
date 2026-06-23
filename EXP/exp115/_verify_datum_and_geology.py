"""
ADVERSARIAL ATTACK 2: "the supposedly-distinct compartments actually share the same geology
once you account for DATUM (and GR calibration)". If true, the 'compartment' label is wrong and
the split is just datum/operator (administrative).

Test 2a: give the PARTNER every possible advantage:
   - best TVT-lag (datum) AND best AFFINE GR calibration (slope+offset) chosen to maximize fit.
   Compare the BEST ACHIEVABLE residual std (in API) of self vs partner after this full
   datum+calibration alignment. If partner can match self's residual once aligned -> administrative.
   If partner residual stays clearly worse even after datum+affine alignment -> the GR SHAPE
   (stratigraphy) genuinely differs -> geology.

Test 2b: direct FORMATION-label evidence from typewell Geology column.
   For each reciprocal pair, take the two group typewells (representative = most-rows member),
   and over their overlapping TVT range, ask: at the SAME TVT, do they carry the SAME formation
   label? Do it (i) at raw datum, and (ii) at the best TVT-shift that maximizes formation agreement.
   - If even best-shift agreement is high -> same stratigraphy, different datum (could be admin).
   - If best-shift agreement stays low -> different formations stacked at the same depth -> geology.
   ALSO control: compare to WITHIN-group formation agreement (two members of the SAME group) as the
   ceiling, and to RANDOM non-paired groups as the floor.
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

# group merged typewell profile
tw_rows = {}
for g in GROUPS:
    recs = []
    for c in grp_members[g]:
        tw = pd.read_csv(os.path.join(TRAIN, f"{c}__typewell.csv")).dropna(subset=["TVT", "GR"])
        recs.append(tw[["TVT", "GR"]])
    allrec = pd.concat(recs)
    bins = np.round(allrec.TVT.values / RES) * RES
    s = pd.Series(allrec.GR.values).groupby(bins).mean()
    tw_rows[g] = (s.index.values.astype(float), s.values.astype(float))

# per-well horizontal profile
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


def best_aligned_resid(case, g, lag_max=450.0, step=2.0):
    """Best residual std (API) of well GR vs group GR after best TVT-lag AND affine GR calib.
    Lower = better match. Returns (resid_std, corr) at the lag that maximizes corr (then affine)."""
    wt, wg = well_prof[case]
    gt, gg = tw_rows[g]
    if len(wt) < 50 or len(gt) < 50:
        return np.nan, np.nan
    best_corr, best = -2, (np.nan, np.nan)
    for lag in np.arange(-lag_max, lag_max + step, step):
        yt = lookup(gt, gg, wt + lag)
        m = ~np.isnan(yt)
        if m.sum() < 100:
            continue
        a, b = wg[m], yt[m]
        c = np.corrcoef(a, b)[0, 1]
        if c > best_corr:
            # affine calib a ~ p*b+q ; residual std
            p = np.polyfit(b, a, 1)
            rstd = np.std(a - np.polyval(p, b))
            best_corr, best = c, (rstd, c)
    return best


# ---- Test 2a: residual std after full datum+affine alignment, self vs partner ----
print("=== Test 2a: BEST residual std (API) after best datum-lag + affine GR calib ===")
print("    (partner gets every advantage; if partner ~ self -> admin; if partner worse -> geology)")
rows = []
for a, b in RECIP_PAIRS:
    for g_self, g_other in [(a, b), (b, a)]:
        rs_self, rs_oth = [], []
        for case in grp_members[g_self]:
            rsS, _ = best_aligned_resid(case, g_self)
            rsO, _ = best_aligned_resid(case, g_other)
            if not np.isnan(rsS) and not np.isnan(rsO):
                rs_self.append(rsS); rs_oth.append(rsO)
        if rs_self:
            rows.append(dict(dir=f"{g_self}->{g_other}", n=len(rs_self),
                             self_resid=np.median(rs_self), partner_resid=np.median(rs_oth),
                             partner_minus_self=np.median(rs_oth) - np.median(rs_self)))
r2a = pd.DataFrame(rows)
print(r2a.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print(f"\n  weighted median self residual    = {np.average(r2a.self_resid, weights=r2a.n):.2f} API")
print(f"  weighted median partner residual = {np.average(r2a.partner_resid, weights=r2a.n):.2f} API")
print(f"  -> partner residual stays {np.average(r2a.partner_minus_self, weights=r2a.n):.2f} API WORSE "
      f"even after full datum+affine alignment")


# ---- Test 2b: formation-label agreement at best-shift, with controls ----
def rep_case(g):
    s = master[master.grp == g]
    return s.loc[s.tw_n.idxmax(), "case"]


def form_series(g):
    t = pd.read_csv(os.path.join(TRAIN, f"{rep_case(g)}__typewell.csv")).dropna(subset=["Geology"]).sort_values("TVT")
    return t.TVT.values, t.Geology.values


def form_at(tv, fl, x):
    idx = np.clip(np.searchsorted(tv, x), 0, len(tv) - 1)
    out = fl[idx].astype(object)
    out[(x < tv[0]) | (x > tv[-1])] = None
    return out


def best_form_agree(ga, gb, sh_max=400, step=5):
    tva, fla = form_series(ga); tvb, flb = form_series(gb)
    raw = None
    best = 0.0
    for sh in range(-sh_max, sh_max + 1, step):
        x = tvb + sh
        la = form_at(tva, fla, x)
        m = np.array([v is not None for v in la]) & pd.notna(flb)
        if m.sum() < 50:
            continue
        agree = (la[m] == flb[m]).mean()
        if sh == 0:
            raw = agree
        best = max(best, agree)
    return raw, best


print("\n=== Test 2b: formation-label agreement (typewell Geology) at best TVT-shift ===")
print("    controls: WITHIN-group (same group, 2 members) = ceiling; RANDOM unrelated groups = floor")
# within-group control: pick two largest-tw members per group involved, agreement
def within_group_agree(g):
    s = master[master.grp == g].sort_values("tw_n", ascending=False)
    cs = s.case.tolist()
    if len(cs) < 2:
        return np.nan
    def fs(case):
        t = pd.read_csv(os.path.join(TRAIN, f"{case}__typewell.csv")).dropna(subset=["Geology"]).sort_values("TVT")
        return t.TVT.values, t.Geology.values
    tva, fla = fs(cs[0]); tvb, flb = fs(cs[1])
    lo, hi = max(tva.min(), tvb.min()), min(tva.max(), tvb.max())
    grid = np.arange(lo, hi, 1.0)
    if len(grid) < 50:
        return np.nan
    la = form_at(tva, fla, grid); lb = form_at(tvb, flb, grid)
    m = np.array([v is not None for v in la]) & np.array([v is not None for v in lb])
    return (la[m] == lb[m]).mean() if m.sum() else np.nan

rows = []
for a, b in RECIP_PAIRS:
    raw, best = best_form_agree(a, b)
    rows.append(dict(pair=f"{a}-{b}", raw_agree=raw, bestshift_agree=best,
                     within_a=within_group_agree(a), within_b=within_group_agree(b)))
r2b = pd.DataFrame(rows)
print(r2b.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

# floor: random unrelated group pairs (not reciprocal, spatially distinct)
rng = np.random.default_rng(1)
floor = []
recip_set = set()
for a, b in RECIP_PAIRS:
    recip_set.add((a, b)); recip_set.add((b, a))
big_groups = master.grp.value_counts()
cand = [g for g in GROUPS if big_groups.get(g, 0) >= 4]
for _ in range(30):
    a, b = rng.choice(cand, 2, replace=False)
    if (int(a), int(b)) in recip_set:
        continue
    try:
        _, best = best_form_agree(int(a), int(b))
        if not np.isnan(best):
            floor.append(best)
    except Exception:
        pass
print(f"\n  reciprocal-pair best-shift formation agreement: mean={r2b.bestshift_agree.mean():.2f}")
print(f"  WITHIN-group (same group, ceiling): mean={np.nanmean(r2b[['within_a','within_b']].values):.2f}")
print(f"  RANDOM unrelated-group pairs (floor): mean={np.mean(floor):.2f}  (n={len(floor)})")
r2a.to_csv(os.path.join(HERE, "_attack_datum_resid.csv"), index=False)
r2b.to_csv(os.path.join(HERE, "_attack_formation.csv"), index=False)
print("\nsaved _attack_datum_resid.csv, _attack_formation.csv")
