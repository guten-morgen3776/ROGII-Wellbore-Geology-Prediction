"""
Independent re-derivation of "a well's horizontal GR-TVT profile matches its OWN
assigned typewell-group better than a neighboring (reciprocal) group's", with the
key circularity fix: rebuild each group's typewell profile EXCLUDING the test
well's own typewell file (leave-own-out, LOO).

well_prof[case] = (tvt, gr)  : horizontal GR binned 0.5ft by TRUE TVT  (data source A)
grp_prof[g]     = (tvt, gr)  : merged typewell GR(TVT) over group members (data source B)
These are different measurements; we correlate A(X) vs B(g) over shared TVT, best lag.
"""
import pandas as pd, numpy as np, pickle
from scipy.stats import pearsonr, spearmanr

m = pd.read_csv('EXP/exp112/master.csv')
with open('EXP/exp114/profiles.pkl', 'rb') as f:
    well_prof, grp_prof = pickle.load(f)

grp_of = dict(zip(m['case'], m['grp']))
members = {g: m[m['grp'] == g]['case'].tolist() for g in m['grp'].unique()}

RECIP = [(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(14,37)]
# directions: each unordered pair gives 2 directed "self->partner" tests
PAIRS = []
for a,b in RECIP:
    PAIRS.append((a,b)); PAIRS.append((b,a))

def snap(x): return np.round(np.asarray(x)*2)/2

# Cache raw typewell (snapped TVT, GR) per case
TW = {}
for c in m['case']:
    df = pd.read_csv(f'input/train/{c}__typewell.csv')[['TVT','GR']].dropna()
    df['b'] = snap(df['TVT'].values)
    TW[c] = df

def build_group_profile(g, exclude_case=None):
    """Merge typewell GR(TVT) over members of group g, optional leave-own-out."""
    parts = [TW[c] for c in members[g] if c != exclude_case]
    if not parts:
        return None, None
    allr = pd.concat(parts)
    gr = allr.groupby('b')['GR'].mean()
    return gr.index.values, gr.values

def best_lag_corr(wt, wg, gt, gg, max_lag_ft=30.0, min_overlap=100,
                  method='pearson'):
    """Correlate horizontal profile (wt,wg) vs group typewell (gt,gg) over shared
    TVT, sweeping integer 0.5ft lags applied to the well's TVT. Return best corr,
    its lag, and overlap at best lag."""
    gmap = dict(zip(np.round(gt,2), gg))
    step = 0.5
    nlag = int(round(max_lag_ft/step))
    best = (-2.0, None, 0)
    wt_r = np.round(wt,2)
    for L in range(-nlag, nlag+1):
        shift = L*step
        xt = np.round(wt_r + shift, 2)
        xs, ys = [], []
        for t, v in zip(xt, wg):
            gv = gmap.get(t)
            if gv is not None and np.isfinite(v) and np.isfinite(gv):
                xs.append(v); ys.append(gv)
        if len(xs) >= min_overlap:
            xs = np.array(xs); ys = np.array(ys)
            if xs.std() > 1e-9 and ys.std() > 1e-9:
                if method == 'pearson':
                    r = np.corrcoef(xs, ys)[0,1]
                else:
                    r = spearmanr(xs, ys).correlation
                if r > best[0]:
                    best = (r, shift, len(xs))
    return best

def coverage(wt, gt):
    """Fraction of well TVT bins that fall inside group TVT range."""
    if gt is None or len(gt)==0: return 0.0
    lo, hi = gt.min(), gt.max()
    return float(np.mean((wt>=lo) & (wt<=hi)))

records = []
for self_g, partner_g in PAIRS:
    for c in members[self_g]:
        if c not in well_prof:
            continue
        wt, wg = well_prof[c]
        # SELF group, leave-own-out
        st, sg = build_group_profile(self_g, exclude_case=c)
        # also self WITHOUT loo (to measure inflation)
        st_all, sg_all = build_group_profile(self_g, exclude_case=None)
        # PARTNER group (c is not a member, so no loo needed; but exclude anyway = no-op)
        pt, pg = build_group_profile(partner_g, exclude_case=c)
        cov_self = coverage(wt, st)
        cov_part = coverage(wt, pt)
        r_self_loo = best_lag_corr(wt, wg, st, sg)
        r_self_all = best_lag_corr(wt, wg, st_all, sg_all)
        r_part     = best_lag_corr(wt, wg, pt, pg)
        records.append(dict(
            case=c, self_g=self_g, partner_g=partner_g,
            cov_self=cov_self, cov_part=cov_part,
            r_self_loo=r_self_loo[0], lag_self_loo=r_self_loo[1], n_self_loo=r_self_loo[2],
            r_self_all=r_self_all[0], n_self_all=r_self_all[2],
            r_part=r_part[0], lag_part=r_part[1], n_part=r_part[2],
        ))

R = pd.DataFrame(records)
R.to_csv('EXP/exp115/_loo_corr.csv', index=False)

def summ(df, label):
    valid = df[(df['n_self_loo']>=100) & (df['n_part']>=100)].copy()
    valid['self_minus_part'] = valid['r_self_loo'] - valid['r_part']
    print(f"\n=== {label}  (n={len(valid)} with >=100 overlap both) ===")
    print(f"  median r_self_loo = {valid['r_self_loo'].median():.4f}")
    print(f"  median r_part     = {valid['r_part'].median():.4f}")
    print(f"  median (self_loo - part) = {valid['self_minus_part'].median():.4f}")
    print(f"  frac self_loo>part = {np.mean(valid['r_self_loo']>valid['r_part']):.4f}  ({(valid['r_self_loo']>valid['r_part']).sum()}/{len(valid)})")
    # inflation from including own typewell
    print(f"  median r_self_all (no-loo) = {valid['r_self_all'].median():.4f}  -> inflation = {(valid['r_self_all']-valid['r_self_loo']).median():.5f}")
    return valid

print("="*70)
print("ALL reciprocal-pair self wells")
v_all = summ(R, "ALL")

# require partner coverage >= 0.9 (the prior 99% claim)
hp = R[R['cov_part']>=0.9]
v_hp = summ(hp, "partner-coverage>=0.9")

# equal coverage control: self and partner coverage both >=0.9
eq = R[(R['cov_self']>=0.9) & (R['cov_part']>=0.9)]
v_eq = summ(eq, "BOTH coverage>=0.9 (equal-coverage control)")

# per pair-direction: fraction of directions where self median > partner median
print("\n=== per pair-direction (self median r vs partner median r) ===")
ndir=0; nwin=0
for sg, pg in PAIRS:
    sub = R[(R['self_g']==sg)&(R['partner_g']==pg)]
    sub = sub[(sub['n_self_loo']>=100)&(sub['n_part']>=100)]
    if len(sub)==0: continue
    ndir+=1
    win = sub['r_self_loo'].median() > sub['r_part'].median()
    nwin += int(win)
    print(f"  {sg}->{pg}: n={len(sub):2d} self_med={sub['r_self_loo'].median():.3f} part_med={sub['r_part'].median():.3f} {'SELF' if win else 'PART'}")
print(f"  directions self>partner: {nwin}/{ndir}")
