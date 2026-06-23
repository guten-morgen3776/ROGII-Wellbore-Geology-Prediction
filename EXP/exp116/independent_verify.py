"""
Fully independent verification of exp116 (a,b) drift method.
Written from scratch — does NOT import predict_ab.py logic; I re-derive conventions
from analyze_dz_dtvt.py (b_full = intercept of polyfit(dZ, dTVT), per-foot-of-MD drift,
since dMD=1 everywhere) and the prediction model in the task:

  TVT_pred(MD) = TVT(PS) + a*(Z(MD)-Z(PS)) + b*(MD - MD_PS)

So dN := (MD - MD_PS) in feet. b is per-foot-of-MD drift.

Methods:
(1) persistence a=0,b=0  -> expect 15.9099
(2) oracle free (a,b): per-well no-intercept LS of dTVT ~ a*dZ + b*dN on eval truth
(3) a=-1, b=0
(4) a=-1, b=local D*azimuth from 12 nearest (ps_x,ps_y) wells' b_full = D.u_j ; b_self = D.u_self
(5) a=0, b=self b_full
Pooled RMSE over all eval points of all 773 wells.
"""
import os, glob
import numpy as np
import pandas as pd

TRAIN_DIR = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input/train'
FEAT = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp116/well_features.csv'

feats = pd.read_csv(FEAT).set_index('case')

files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
cases_all = [os.path.basename(f).split('__')[0] for f in files]

wells = {}
skipped = []
for c in cases_all:
    if c not in feats.index:
        skipped.append((c, 'not in feats'))
        continue
    df = pd.read_csv(os.path.join(TRAIN_DIR, f'{c}__horizontal_well.csv'))
    md = df['MD'].values.astype(float)
    z = df['Z'].values.astype(float)
    x = df['X'].values.astype(float)
    y = df['Y'].values.astype(float)
    tvt = df['TVT'].values.astype(float)
    tin = df['TVT_input'].values.astype(float)
    known = ~np.isnan(tin)
    ev = np.isnan(tin)
    # mirror predict_ab.py guards: need eval pts and >=20 known
    if ev.sum() == 0 or known.sum() < 20:
        skipped.append((c, f'eval={ev.sum()} known={known.sum()}'))
        continue
    ps = np.where(known)[0][-1]
    wells[c] = dict(md=md, z=z, x=x, y=y, tvt=tvt, ps=ps, ev=ev)

cases = list(wells.keys())
print(f'n wells scored = {len(cases)}  (skipped {len(skipped)})')
for s in skipped:
    print('  skip', s)

# --- verify PS = last known index and known is exact prefix ---
bad = 0
for c in cases:
    w = wells[c]
    ps = w['ps']
    # eval should be exactly the complement of known; known must be prefix [0..ps]
    if w['ev'][:ps+1].any():
        bad += 1
print(f'wells with eval inside known-prefix region (expect 0): {bad}')
# also confirm: is the known region always a contiguous prefix [0..ps]?
prefix_ok = 0
for c in cases:
    w = wells[c]
    ps = w['ps']
    known = ~w['ev']
    if known[:ps+1].all():
        prefix_ok += 1
print(f'wells where rows[0..ps] all known (prefix structure): {prefix_ok}/{len(cases)}')

def azu(az_deg):
    a = np.deg2rad(az_deg)
    return np.array([np.sin(a), np.cos(a)])

def pooled_rmse(preds):
    sse = 0.0; n = 0
    for c in cases:
        w = wells[c]
        truth = w['tvt'][w['ev']]
        sse += np.sum((preds[c] - truth)**2)
        n += len(truth)
    return np.sqrt(sse / n), n

# precompute per-well dZ, dN(=MD-MD_PS), dtvt, tps
for c in cases:
    w = wells[c]
    ps = w['ps']; ev = w['ev']
    w['dZ'] = w['z'][ev] - w['z'][ps]
    w['dN'] = w['md'][ev] - w['md'][ps]      # MD feet from PS
    w['tps'] = w['tvt'][ps]
    w['truth'] = w['tvt'][ev]
    w['dtvt'] = w['truth'] - w['tps']

# (1) persistence
preds1 = {c: np.full(wells[c]['ev'].sum(), wells[c]['tps']) for c in cases}
r1, ntot = pooled_rmse(preds1)
print(f'\n(1) persistence (a=0,b=0)      = {r1:.4f}   n={ntot}')

# (2) oracle free (a,b) no-intercept LS dtvt ~ a*dZ + b*dN
preds2 = {}
for c in cases:
    w = wells[c]
    A = np.column_stack([w['dZ'], w['dN']])
    coef, *_ = np.linalg.lstsq(A, w['dtvt'], rcond=None)
    a, b = coef
    preds2[c] = w['tps'] + a*w['dZ'] + b*w['dN']
r2, _ = pooled_rmse(preds2)
print(f'(2) oracle free (a,b)          = {r2:.4f}')

# (3) a=-1, b=0
preds3 = {c: wells[c]['tps'] + (-1.0)*wells[c]['dZ'] for c in cases}
r3, _ = pooled_rmse(preds3)
print(f'(3) a=-1, b=0                  = {r3:.4f}')

# (4) a=-1, b = local D . azimuth (12 nearest by ps_x,ps_y, fit b_full_j = D.u_j)
# Build neighbor pool from the SAME scored cases (cases list); use ps_x/ps_y from feats.
psx = feats.loc[cases, 'ps_x'].values
psy = feats.loc[cases, 'ps_y'].values
bfull = feats.loc[cases, 'b_full'].values
uall = np.array([azu(feats.loc[c, 'azimuth']) for c in cases])
idx = {c: i for i, c in enumerate(cases)}
preds4 = {}
for c in cases:
    i = idx[c]
    d2 = (psx - psx[i])**2 + (psy - psy[i])**2
    order = np.argsort(d2)
    nb = [j for j in order if j != i][:12]
    U = uall[nb]; bj = bfull[nb]
    D, *_ = np.linalg.lstsq(U, bj, rcond=None)
    b_self = float(uall[i] @ D)
    w = wells[c]
    preds4[c] = w['tps'] + (-1.0)*w['dZ'] + b_self*w['dN']
r4, _ = pooled_rmse(preds4)
print(f'(4) a=-1, b=localD*az          = {r4:.4f}')

# (5) a=0, b = self b_full
preds5 = {}
for c in cases:
    w = wells[c]
    b = feats.loc[c, 'b_full']
    preds5[c] = w['tps'] + 0.0*w['dZ'] + b*w['dN']
r5, _ = pooled_rmse(preds5)
print(f'(5) a=0, b=self b_full         = {r5:.4f}')

# --- diagnostic: corr(b_struct, eval drift rate b_a0) ---
b_a0 = []; b_struct = []
for c in cases:
    w = wells[c]
    dN = w['dN']
    if np.sum(dN*dN) > 0:
        b_a0.append(float(np.sum(dN*w['dtvt'])/np.sum(dN*dN)))
        b_struct.append(feats.loc[c, 'b_full'])
b_a0 = np.array(b_a0); b_struct = np.array(b_struct)
print(f'\n[diag] corr(b_struct, eval drift rate b_a0) = {np.corrcoef(b_struct, b_a0)[0,1]:.4f}')
print(f'[diag] b_struct median={np.median(b_struct):.4f}  eval drift median={np.median(b_a0):.4f}')

print('\nSUMMARY')
print(f'persistence={r1:.4f}  oracle={r2:.4f}  am1_b0={r3:.4f}  am1_localD={r4:.4f}  a0_bfull={r5:.4f}')
