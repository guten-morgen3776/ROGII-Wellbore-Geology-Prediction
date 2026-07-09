"""a6_mechanism — projection CV for the routerA2 lam=3000 config + mechanism of its tiny gain.
   Q: does per-well de-shrink s_i drop for high-disagreement wells (=collapse shrink)? and is the
   pooled gain broad or carried by a few divergence wells?"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a6_softroute as A
import lib194 as L

G, n, fold, Wn = A.G, A.n, A.fold, A.Wn
SSE_W = A.SSE_GAFF_OOF
wall = A.pooled(SSE_W)

LAM = 3000.0
Wout = np.zeros((Wn, 4)); s_i = np.zeros(Wn)
for te in A.FOLDS:
    tr_idx = np.where(fold != te)[0]; te_idx = np.where(fold == te)[0]
    mdl = A.fit_router(tr_idx, LAM, per_well=True, seed=0)
    Xz = torch.tensor((A.X[te_idx] - mdl['mu']) / mdl['sd'])
    w = A.router_predict(mdl['b'], mdl['Wc'], mdl['s'], Xz, mdl['pwd'])
    Wout[te_idx] = w
    s_i[te_idx] = w[:, :3].sum(axis=1)   # de-shrink = sum of real weights

sse = A.sse_rows(Wout)
raw = A.pooled(sse)
print(f'routerA2 lam={LAM:.0f}  raw OOF={raw:.4f}  Δwall={raw-wall:+.4f}')

D = L.load()
proj, _ = L.project_cv(D, Wout)
proj_wall, _ = L.project_cv(D, A.W_GAFF_OOF)
print(f'  +projection CV = {proj:.4f}   (wall+proj = {proj_wall:.4f}, target 7.9938)  '
      f'Δ={proj-proj_wall:+.4f}')
print(f'  mean per-well weights [pf,hgb,cnn,pers] = {Wout.mean(0).round(4).tolist()}')

# mechanism: correlate de-shrink s_i with leak-free disagreement + with well difficulty
spread = A.X[:, A.LEAKFREE.index('spread3')]
print(f'\n  de-shrink s_i: mean={s_i.mean():.3f} sd={s_i.std():.3f} '
      f'range=[{s_i.min():.3f},{s_i.max():.3f}]')
print(f'  corr(s_i, spread3)            = {np.corrcoef(s_i, spread)[0,1]:+.3f}')
print(f'  corr(s_i, wall per-well rmse) = {np.corrcoef(s_i, A.diff_w)[0,1]:+.3f}  '
      f'(truth axis; - => shrinks hard wells)')

# does the gain concentrate on divergence wells (diff_w large)?
d = SSE_W - sse
for lab, m in [('easy<6', A.diff_w < 6), ('6-14', (A.diff_w>=6)&(A.diff_w<14)),
               ('14-22', (A.diff_w>=14)&(A.diff_w<22)), ('div>22', A.diff_w>=22)]:
    print(f'  band {lab:7s} nwells={m.sum():3d}  SSE gain={d[m].sum():9.0f}  '
          f'({d[m].sum()/max(d.sum(),1)*100:+5.0f}% of net)')

print(json.dumps(dict(raw=float(raw), proj=float(proj), proj_wall=float(proj_wall),
                      mean_w=[float(x) for x in Wout.mean(0)],
                      corr_s_spread=float(np.corrcoef(s_i, spread)[0,1]),
                      corr_s_diff=float(np.corrcoef(s_i, A.diff_w)[0,1]))))
