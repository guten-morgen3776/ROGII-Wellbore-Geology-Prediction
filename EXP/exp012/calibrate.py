"""
exp012 — 推奨ゲート(seed_std_mean ramp, c_hi=1.0)を与えた diagnostics で較正・検証。
GATE_MU/GATE_SD/GATE_K を出力(predict_min_gated.py に貼る)。反復5-fold CV と勝ち井ダメージも。
usage: calibrate.py <diagnostics.csv>
"""
import sys
import numpy as np, pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'EXP/exp012/diagnostics_s128.csv')
Saa, Sae, See, n = df['Saa'].values, df['Sae'].values, df['See'].values, df['n'].values.astype(float)
N = len(df)
pf_better = (Saa + 2*Sae) <= 0
def sse(c): return c**2*Saa + 2*c*Sae + See
def pooled(c, m=None):
    s = sse(c); m = np.ones(N, bool) if m is None else m
    return float(np.sqrt(s[m].sum()/n[m].sum()))
rmse_pf = np.sqrt(sse(np.ones(N))/n)
def wdmg(c):
    d = np.sqrt(sse(c)/n) - rmse_pf; w = pf_better & (d > 0)
    return (float(d[w].max()) if w.any() else 0.0,
            float((sse(c)[pf_better]-sse(np.ones(N))[pf_better]).clip(min=0).sum()), int(w.sum()))

raw = df['seed_std_mean'].values
MU, SD = float(raw.mean()), float(raw.std())
z = (raw - MU)/SD
print(f'CSV={sys.argv[1] if len(sys.argv)>1 else "diagnostics_s128.csv"}  wells={N}')
print(f'all-PF={pooled(np.ones(N)):.4f}  all-pers={pooled(np.zeros(N)):.4f}'
      f'  oracle-soft={pooled(np.clip(np.where(Saa>0,-Sae/Saa,0),0,1)):.4f}')
print(f'GATE_MU={MU:.4f}  GATE_SD={SD:.4f}  (seed_std_mean stats)')

def cv(k, c_hi=1.0, c_lo=0.0, n_rep=30):
    pools=[]
    for rep in range(n_rep):
        rng=np.random.default_rng(rep); order=rng.permutation(N); folds=np.array_split(order,5)
        oof=np.empty(N)
        for kk in range(5):
            te=folds[kk]; tr=np.concatenate([folds[j] for j in range(5) if j!=kk])
            mu,sd=raw[tr].mean(),raw[tr].std()+1e-9; zz=(raw-mu)/sd
            c=np.clip(c_hi-k*np.maximum(zz,0),c_lo,c_hi)
            oof[te]=c[te]**2*Saa[te]+2*c[te]*Sae[te]+See[te]
        pools.append(np.sqrt(oof.sum()/n.sum()))
    return float(np.mean(pools)), float(np.std(pools))

print('\nrecommended family c_hi=1.0 (protect confident winners), c_lo=0.0:')
print(f'{"k":>5} {"insample":>9} {"CV(mean±std)":>15} {"worstWdmg":>10} {"Wsse_back":>11} {"#hurt":>6}')
for k in [0.10,0.15,0.20,0.25,0.30,0.40]:
    c=np.clip(1.0-k*np.maximum(z,0),0.0,1.0)
    cvm,cvs=cv(k); wd,wb,nh=wdmg(c)
    print(f'{k:5.2f} {pooled(c):9.4f} {cvm:7.4f}±{cvs:5.3f}  {wd:9.2f} {wb:11.2e} {nh:6d}')
