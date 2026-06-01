"""
exp012 — 独立評価: いくつかのゲート形を解析式 blend_sse(c)=c^2 Saa+2c Sae+See で採点。
全て 5-fold by-well CV(しきい値/係数は train fold で決め、held-out で適用→プール)。
ワークフローの推奨と照合するための ground truth。
"""
import numpy as np, pandas as pd

df = pd.read_csv('EXP/exp012/diagnostics.csv')
Saa = df['Saa'].values; Sae = df['Sae'].values; See = df['See'].values
n = df['n'].values.astype(float)

def pooled_from_c(c, mask=None):
    sse = c**2*Saa + 2*c*Sae + See
    if mask is None:
        return float(np.sqrt(sse.sum()/n.sum()))
    return float(np.sqrt(sse[mask].sum()/n[mask].sum()))

print(f'all-PF (c=1)      : {pooled_from_c(np.ones(len(df))):.4f}')
print(f'all-pers (c=0)    : {pooled_from_c(np.zeros(len(df))):.4f}')
c_opt = np.clip(np.where(Saa>0,-Sae/Saa,0),0,1)
print(f'ORACLE soft c*    : {pooled_from_c(c_opt):.4f}')
print(f'ORACLE hard switch: {pooled_from_c((Saa+2*Sae<=0).astype(float)):.4f}')

# ---- global optimal constant c (no signal): c = -sumSae/sumSaa ----
c_glob = np.clip(-Sae.sum()/Saa.sum(), 0, 1)
print(f'\n[G] global constant c={c_glob:.3f} (no signal): pooled={pooled_from_c(np.full(len(df),c_glob)):.4f}')

# 5-fold by-well CV helper: fit a c-vector from train rows -> apply to held-out
rng = np.random.default_rng(0)
order = rng.permutation(len(df))
folds = np.array_split(order, 5)

def cv_pooled(fit_fn):
    """fit_fn(train_idx)-> function g(row_idx_array)->c_array. Pool held-out sse."""
    sse_all = np.empty(len(df));
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j!=k])
        g = fit_fn(tr)
        c_te = g(te)
        sse_all[te] = c_te**2*Saa[te] + 2*c_te*Sae[te] + See[te]
    return float(np.sqrt(sse_all.sum()/n.sum()))

# [G-cv] global constant, fit per fold
def fit_global(tr):
    c = np.clip(-Sae[tr].sum()/Saa[tr].sum(), 0, 1)
    return lambda idx: np.full(len(idx), c)
print(f'[G-cv] global constant 5fold-CV: {cv_pooled(fit_global):.4f}')

# ---- soft logistic on a single signal s: c = sig0 + (1-sig0)/(1+exp(k*(z))) form ----
# simpler: c = clip(1 - relu(a*(s - s0)), c_floor, 1). high s -> low c. grid a,s0.
def make_soft(col, c_floor=0.0):
    s = df[col].values
    def fit(tr):
        best=None
        for s0 in np.percentile(s[tr], np.arange(40,96,5)):
            for a in [0.02,0.05,0.1,0.2,0.4,0.8,1.5,3.0]:
                c = np.clip(1 - a*np.maximum(s - s0,0), c_floor, 1)
                p = pooled_from_c(c, tr)
                if best is None or p<best[0]: best=(p,s0,a)
        _,s0,a = best
        return lambda idx: np.clip(1 - a*np.maximum(s[idx]-s0,0), c_floor, 1)
    return fit

for col in ['seed_std_mean','post_std_max','post_std_mean','seed_std_max']:
    fit = make_soft(col)
    # in-sample best (apply fit on full set)
    g = fit(np.arange(len(df))); ins = pooled_from_c(g(np.arange(len(df))))
    cv  = cv_pooled(fit)
    print(f'[soft {col:14s}] in-sample={ins:.4f}  5fold-CV={cv:.4f}')

# ---- composite: big deviation AND unstable. c = clip(1 - a*(dev_norm * instab),floor,1) ----
def make_composite(dev_col, inst_col, c_floor=0.0):
    dev = df[dev_col].values; inst = df[inst_col].values
    def fit(tr):
        # normalize by train stats
        dmu,dsd = dev[tr].mean(), dev[tr].std()+1e-9
        imu,isd = inst[tr].mean(), inst[tr].std()+1e-9
        prod = np.maximum((dev-dmu)/dsd,0)*np.maximum((inst-imu)/isd,0)
        best=None
        for a in [0.05,0.1,0.2,0.4,0.8,1.5,3.0,6.0]:
            for thr in [0,0.25,0.5,1.0]:
                c = np.clip(1 - a*np.maximum(prod-thr,0), c_floor,1)
                p = pooled_from_c(c,tr)
                if best is None or p<best[0]: best=(p,a,thr)
        _,a,thr=best
        return lambda idx: np.clip(1 - a*np.maximum(prod[idx]-thr,0), c_floor,1)
    return fit

for dev_col in ['dev_max','dev_mean']:
    for inst_col in ['seed_std_mean','post_std_max']:
        fit = make_composite(dev_col, inst_col)
        g = fit(np.arange(len(df))); ins=pooled_from_c(g(np.arange(len(df))))
        cv = cv_pooled(fit)
        print(f'[comp {dev_col}*{inst_col:14s}] in-sample={ins:.4f}  5fold-CV={cv:.4f}')

# ---- soft on seed_std combined with global shrink (2-stage): c = c_glob * soft(seed_std) ----
def fit_glob_times_soft(tr):
    cg = np.clip(-Sae[tr].sum()/Saa[tr].sum(),0,1)
    s = df['seed_std_mean'].values
    best=None
    for s0 in np.percentile(s[tr], np.arange(50,96,5)):
        for a in [0.05,0.1,0.2,0.4,0.8,1.5]:
            c = cg*np.clip(1 - a*np.maximum(s-s0,0),0,1)
            p=pooled_from_c(c,tr)
            if best is None or p<best[0]: best=(p,s0,a)
    _,s0,a=best
    return lambda idx: cg*np.clip(1 - a*np.maximum(s[idx]-s0,0),0,1)
print(f'[glob*soft seed_std] 5fold-CV={cv_pooled(fit_glob_times_soft):.4f}')
