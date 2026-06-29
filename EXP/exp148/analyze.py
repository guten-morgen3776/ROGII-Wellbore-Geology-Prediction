import numpy as np, json

d = np.load('EXP/exp124/arms.npz')
w = np.load('EXP/exp124/exp124_winner_oof.npz')

well = d['well']
t = d['target']
assert np.array_equal(well, w['well'])
assert np.allclose(t, w['target'])

blend = w['winner']           # deployed ~8.06
resid = blend - t             # signed residual, ΔTVT space
N = len(t)

out = {}
out['N'] = int(N)
out['sanity'] = {
    'flat_persistence_pooled': float(np.sqrt(np.mean(t**2))),
    'blend_winner_pooled': float(np.sqrt(np.mean(resid**2))),
    'blend_clean_pooled': float(np.sqrt(np.mean((w['clean']-t)**2))),
}
print('SANITY', out['sanity'])

# ---- well indexing ----
uw, inv = np.unique(well, return_inverse=True)
nw = len(uw)
out['n_wells'] = int(nw)

# per-well mean residual (DC offset)
sum_r = np.bincount(inv, weights=resid)
cnt = np.bincount(inv)
well_mean = sum_r / cnt
between = well_mean[inv]          # broadcast per-well mean
within = resid - between

sse_total = np.sum(resid**2)
sse_between = np.sum(between**2)
sse_within = np.sum(within**2)
out['between_within'] = {
    'sse_total': float(sse_total),
    'sse_between': float(sse_between),
    'sse_within': float(sse_within),
    'frac_between': float(sse_between/sse_total),
    'frac_within': float(sse_within/sse_total),
    'pooled_between': float(np.sqrt(sse_between/N)),   # RMSE if only DC offset error existed
    'pooled_within': float(np.sqrt(sse_within/N)),
    'note': 'between = irreducible per-well DC offset; within = remaining structure',
}
print('BETWEEN/WITHIN', out['between_within'])

# ---- spread exploitability ----
ss = d['seed_std']
ar = np.abs(resid)
# correlations
c_p = np.corrcoef(ss, ar)[0,1]
from scipy.stats import spearmanr
c_s = spearmanr(ss, ar).statistic
out['spread'] = {'pearson_ss_absresid': float(c_p), 'spearman_ss_absresid': float(c_s)}
# deciles
qs = np.quantile(ss, np.linspace(0,1,11))
dec = np.clip(np.searchsorted(qs[1:-1], ss), 0, 9)
med_abs = [float(np.median(ar[dec==i])) for i in range(10)]
rmse_dec = [float(np.sqrt(np.mean(resid[dec==i]**2))) for i in range(10)]
ss_dec = [float(np.median(ss[dec==i])) for i in range(10)]
out['spread']['decile_median_seed_std'] = ss_dec
out['spread']['decile_median_absresid'] = med_abs
out['spread']['decile_rmse'] = rmse_dec
out['spread']['monotone_median'] = bool(all(med_abs[i]<=med_abs[i+1] for i in range(9)))
out['spread']['ratio_top_bot_median'] = float(med_abs[-1]/med_abs[0])
out['spread']['ratio_top_bot_rmse'] = float(rmse_dec[-1]/rmse_dec[0])
print('SPREAD pearson', c_p, 'spearman', c_s)
print('decile median |resid|', med_abs)
print('decile rmse', rmse_dec)

# ---- within bimodality / jumps ----
# operate per-well on the within-residual ordered by md_since (proxy for sequence order)
md = d['md_since']
order = np.lexsort((md, inv))   # sort by well then md_since
inv_s = inv[order]; within_s = within[order]
# delta of within along the sequence within each well
dwithin = np.empty_like(within_s); dwithin[0]=0.0
dwithin[1:] = within_s[1:]-within_s[:-1]
same_well = inv_s[1:]==inv_s[:-1]
# mark step as valid (within-well consecutive)
valid = np.concatenate([[False], same_well])
# sign flip of the within residual itself between consecutive points
signflip = np.zeros(N, dtype=bool)
sgn = np.sign(within_s)
sf = (sgn[1:]*sgn[:-1] < 0) & same_well
signflip[1:] = sf
# threshold for jump in delta-residual
thr_list = [2.0, 3.0, 5.0]
within_sse_total = np.sum(within_s**2)
jump_info = {}
for thr in thr_list:
    bigjump = valid & (np.abs(dwithin) > thr)
    # assign the SSE of the two endpoints of a jump to 'jump region'
    region = np.zeros(N, dtype=bool)
    region[bigjump] = True
    region[:-1] |= bigjump[1:]  # also the preceding point
    region &= np.concatenate([[True], same_well]) | True  # keep all
    sse_region = np.sum(within_s[region]**2)
    jump_info[f'thr{thr}'] = {
        'n_jump_steps': int(bigjump.sum()),
        'frac_points_in_jump_region': float(region.mean()),
        'frac_within_sse_in_jump_region': float(sse_region/within_sse_total),
    }
# sign-flip region SSE
sf_region = signflip.copy()
sf_region[:-1] |= signflip[1:]
out['within_bimodality'] = {
    'within_sse_total': float(within_sse_total),
    'jump_thresholds': jump_info,
    'signflip': {
        'n_signflip_steps': int(signflip.sum()),
        'frac_points_signflip_region': float(sf_region.mean()),
        'frac_within_sse_in_signflip_region': float(np.sum(within_s[sf_region]**2)/within_sse_total),
    },
}
print('WITHIN bimodality', json.dumps(out['within_bimodality'], indent=1))

# ---- ahead-of-data decay ----
# bin by md_since, report RMSE of full residual and within residual
md_bins = [1,50,100,200,400,800,1600,3200,11000]
labels=[]; rmse_full=[]; rmse_within=[]; rmse_btw=[]; cnts=[]
for i in range(len(md_bins)-1):
    m = (md>=md_bins[i])&(md<md_bins[i+1])
    if m.sum()==0: continue
    labels.append(f'{md_bins[i]}-{md_bins[i+1]}')
    rmse_full.append(float(np.sqrt(np.mean(resid[m]**2))))
    rmse_within.append(float(np.sqrt(np.mean(within[m]**2))))
    rmse_btw.append(float(np.sqrt(np.mean(between[m]**2))))
    cnts.append(int(m.sum()))
# slope log-log of rmse_full vs md
mids = [np.sqrt(md_bins[i]*md_bins[i+1]) for i in range(len(md_bins)-1)][:len(rmse_full)]
slope = float(np.polyfit(np.log(mids), np.log(rmse_full),1)[0])
# also flat-persistence decay for reference
pers_rmse=[]
for i in range(len(md_bins)-1):
    m=(md>=md_bins[i])&(md<md_bins[i+1])
    if m.sum()==0: continue
    pers_rmse.append(float(np.sqrt(np.mean(t[m]**2))))
out['decay'] = {
    'bins': labels, 'counts': cnts,
    'rmse_full_blend': rmse_full,
    'rmse_within': rmse_within,
    'rmse_between': rmse_btw,
    'rmse_flat_persistence': pers_rmse,
    'loglog_slope_full': slope,
}
print('DECAY', json.dumps(out['decay'], indent=1))

with open('EXP/exp148/analyze.json','w') as f:
    json.dump(out, f, indent=2)
print('WROTE EXP/exp148/analyze.json')
