"""
exp012 — 最終ゲート選定。global定数縮小と分散変調を nest した soft-shrinkage を含め、
全候補を「反復5-fold by-well CV pooled」+「勝ち井ダメージ」で横並び比較する。

ゲート: c_w in [0,1]; 予測 = c_w*PF + (1-c_w)*persistence。
採点: blend_sse(c)=c^2 Saa + 2c Sae + See (真値由来; 採点専用)。
信頼度に使えるのは観測列のみ(分散信号など)。c0/k等はtrainで較正(=ハイパラ, leak無)。
"""
import sys
import numpy as np, pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else 'EXP/exp012/diagnostics_s32.csv'
df = pd.read_csv(CSV)
Saa, Sae, See = df['Saa'].values, df['Sae'].values, df['See'].values
n = df['n'].values.astype(float)
N = len(df)
pf_better = (Saa + 2*Sae) <= 0           # PF beats persistence (winner) per well
c_opt = np.clip(np.where(Saa > 0, -Sae/Saa, 0), 0, 1)

def sse_of(c):
    return c**2*Saa + 2*c*Sae + See

def pooled(c, mask=None):
    s = sse_of(c); mask = np.ones(N, bool) if mask is None else mask
    return float(np.sqrt(s[mask].sum()/n[mask].sum()))

def winner_damage(c):
    """max per-well RMSE increase among PF-winner wells; total SSE given back on winners."""
    rmse_pf = np.sqrt(sse_of(np.ones(N))/n)
    rmse_c  = np.sqrt(sse_of(c)/n)
    dmg = rmse_c - rmse_pf
    w = pf_better & (dmg > 0)
    worst = float(dmg[w].max()) if w.any() else 0.0
    sse_back = float((sse_of(c)[pf_better] - sse_of(np.ones(N))[pf_better]).clip(min=0).sum())
    return worst, sse_back

print(f'CSV={CSV}  wells={N}  pts={int(n.sum())}')
print(f'anchors: all-PF={pooled(np.ones(N)):.4f}  all-pers={pooled(np.zeros(N)):.4f}'
      f'  oracle-hard={pooled((Saa+2*Sae<=0).astype(float)):.4f}  oracle-soft={pooled(c_opt):.4f}')

# ---------- gate families: each returns fit(train_idx)->(apply(idx)->c) ----------
def fam_global():
    def fit(tr):
        c = np.clip(-Sae[tr].sum()/Saa[tr].sum(), 0, 1)
        return lambda idx: np.full(len(idx), c), dict(c0=round(c,3))
    return fit

def fam_shrink(col, c_lo_grid=(0.0, 0.2, 0.3), c_hi_grid=(0.8, 0.9, 1.0)):
    """c = clip(c_hi - k*relu(z), c_lo, c_hi), z=(disp-mu)/sd (train stats)."""
    raw = df[col].values
    def fit(tr):
        mu, sd = raw[tr].mean(), raw[tr].std()+1e-9
        z = (raw - mu)/sd
        best = None
        for c_hi in c_hi_grid:
            for c_lo in c_lo_grid:
                if c_lo >= c_hi: continue
                for k in [0, .05, .1, .15, .2, .3, .4, .6]:
                    c = np.clip(c_hi - k*np.maximum(z, 0), c_lo, c_hi)
                    p = pooled(c, tr)
                    if best is None or p < best[0]: best = (p, c_hi, c_lo, k)
        _, c_hi, c_lo, k = best
        return (lambda idx: np.clip(c_hi - k*np.maximum(z[idx], 0), c_lo, c_hi),
                dict(c_hi=c_hi, c_lo=c_lo, k=k, mu=round(mu,3), sd=round(sd,3)))
    return fit

def fam_ratio_logistic():
    """C2 reproduce: r=seed_std_mean/dev_mean, c=1/(1+exp((r-mu)/s))."""
    r = df['seed_std_mean'].values / np.maximum(df['dev_mean'].values, 1e-9)
    def fit(tr):
        best=None
        for mu in np.percentile(r[tr], np.arange(30,86,5)):
            for s in [.1,.15,.2,.25,.3]:
                c = 1/(1+np.exp((r-mu)/s))
                p=pooled(c,tr)
                if best is None or p<best[0]: best=(p,mu,s)
        _,mu,s=best
        return lambda idx: 1/(1+np.exp((r[idx]-mu)/s)), dict(mu=round(mu,3),s=s)
    return fit

def fam_ratio_floored(floor=0.4):
    """ratio logistic but bounded below by `floor` (limit winner damage)."""
    r = df['seed_std_mean'].values / np.maximum(df['dev_mean'].values, 1e-9)
    def fit(tr):
        best=None
        for mu in np.percentile(r[tr], np.arange(30,86,5)):
            for s in [.1,.15,.2,.25,.3]:
                c = floor + (1-floor)/(1+np.exp((r-mu)/s))
                p=pooled(c,tr)
                if best is None or p<best[0]: best=(p,mu,s)
        _,mu,s=best
        return lambda idx: floor+(1-floor)/(1+np.exp((r[idx]-mu)/s)), dict(mu=round(mu,3),s=s,floor=floor)
    return fit

def fam_hard(col, thr):
    def fit(tr):
        return lambda idx: np.where(df[col].values[idx] > thr, 0.0, 1.0), dict(thr=thr)
    return fit

# ---------- repeated 5-fold by-well CV ----------
def cv_repeated(fit_fn, n_rep=20):
    pools=[]
    for rep in range(n_rep):
        rng=np.random.default_rng(rep)
        order=rng.permutation(N); folds=np.array_split(order,5)
        sse_oof=np.empty(N)
        for k in range(5):
            te=folds[k]; tr=np.concatenate([folds[j] for j in range(5) if j!=k])
            apply,_=fit_fn(tr)
            c_te=apply(te)
            sse_oof[te]=sse_of(c_te)[te] if False else (c_te**2*Saa[te]+2*c_te*Sae[te]+See[te])
        pools.append(np.sqrt(sse_oof.sum()/n.sum()))
    return float(np.mean(pools)), float(np.std(pools))

cands = [
    ('global const',              fam_global()),
    ('shrink post_std_max',       fam_shrink('post_std_max')),
    ('shrink seed_std_mean',      fam_shrink('seed_std_mean')),
    ('ratio-logistic (C2)',       fam_ratio_logistic()),
    ('ratio-floored0.4',          fam_ratio_floored(0.4)),
    ('ratio-floored0.5',          fam_ratio_floored(0.5)),
    ('hard post_std_max>20 (C1)', fam_hard('post_std_max', 20.0)),
]
print(f'\n{"gate":28s} {"insample":>9} {"CV(mean±std)":>16} {"worstWdmg":>10} {"Wsse_back":>11}  params')
print('-'*100)
for name, fit in cands:
    apply, params = fit(np.arange(N))
    c_ins = apply(np.arange(N)); ins = pooled(c_ins)
    cvm, cvs = cv_repeated(fit)
    wd, wb = winner_damage(c_ins)
    print(f'{name:28s} {ins:9.4f} {cvm:8.4f}±{cvs:5.3f}    {wd:8.2f} {wb:11.2e}  {params}')
