"""a6_verify — is the routerA2 lam~1e3 dip below the wall REAL signal or a thin-tail draw?
   Tests: (1) fine lam frontier + multi-seed stability, (2) 52-well bootstrap vs wall,
   (3) group-block jackknife (drop each typewell group, re-score), (4) does the gain come from
   de-shrink modulation or arm routing? ablate features."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a6_softroute as A

G, n, fold, Wn = A.G, A.n, A.fold, A.Wn
SSE_W = A.SSE_GAFF_OOF
wall = A.pooled(SSE_W)
grp = A.grp


def boot(sse_new, sse_ref, ndraw=52, iters=30000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, Wn, ndraw)
        d[i] = (np.sqrt(sse_new[idx].sum() / n[idx].sum())
                - np.sqrt(sse_ref[idx].sum() / n[idx].sum()))
    return dict(mean=float(d.mean()), p_improve=float((d < 0).mean()),
                p5=float(np.quantile(d, .05)), p95=float(np.quantile(d, .95)))


def full_boot(sse_new, sse_ref, iters=20000, seed=0):
    """773-well pooled bootstrap (resample wells with replacement) -> is Δ<0 stable?"""
    rng = np.random.default_rng(seed)
    d = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, Wn, Wn)
        d[i] = (np.sqrt(sse_new[idx].sum() / n[idx].sum())
                - np.sqrt(sse_ref[idx].sum() / n[idx].sum()))
    return dict(mean=float(d.mean()), p_improve=float((d < 0).mean()),
                p5=float(np.quantile(d, .05)), p95=float(np.quantile(d, .95)))


print('=' * 90)
print(f'wall raw OOF = {wall:.4f}')
print('=' * 90)

print('\n[1] routerA2 (per-well de-shrink) fine lam frontier x 5 seeds  (mean +/- sd of OOF)')
lams = [3e3, 2e3, 1e3, 7e2, 5e2, 3e2, 2e2, 1e2]
best = None
for lam in lams:
    vals = []
    sse_seed0 = None
    for seed in range(5):
        Wout = np.zeros((Wn, 4))
        for te in A.FOLDS:
            tr_idx = np.where(fold != te)[0]
            te_idx = np.where(fold == te)[0]
            mdl = A.fit_router(tr_idx, lam, per_well=True, seed=seed)
            import torch
            Xz = torch.tensor((A.X[te_idx] - mdl['mu']) / mdl['sd'])
            Wout[te_idx] = A.router_predict(mdl['b'], mdl['Wc'], mdl['s'], Xz, mdl['pwd'])
        sse = A.sse_rows(Wout)
        vals.append(A.pooled(sse))
        if seed == 0:
            sse_seed0 = sse; W0 = Wout
    vals = np.array(vals)
    mark = '  <-- min' if vals.mean() < wall else ''
    print(f'  lam={lam:6.0f}  OOF mean={vals.mean():.4f}  sd={vals.std():.4f}  '
          f'min={vals.min():.4f} max={vals.max():.4f}  Δwall(mean)={vals.mean()-wall:+.4f}{mark}')
    if best is None or vals.mean() < best[1]:
        best = (lam, vals.mean(), sse_seed0, W0, vals.std())

lam_b, oof_b, sse_b, W_b, sd_b = best
print(f'\n  BEST frontier point: lam={lam_b:.0f}  OOF(seed-mean)={oof_b:.4f}  '
      f'seed-sd={sd_b:.4f}  Δwall={oof_b-wall:+.4f}')

print('\n[2] bootstrap vs wall  (Δ<0 => beats wall)')
b52 = boot(sse_b, SSE_W)
bfull = full_boot(sse_b, SSE_W)
print(f'  52-well draw : mean={b52["mean"]:+.4f}  P(improve)={b52["p_improve"]*100:.0f}%  '
      f'[p5={b52["p5"]:+.3f}, p95={b52["p95"]:+.3f}]')
print(f'  773 resample : mean={bfull["mean"]:+.4f}  P(improve)={bfull["p_improve"]*100:.0f}%  '
      f'[p5={bfull["p5"]:+.4f}, p95={bfull["p95"]:+.4f}]')

print('\n[3] group-block jackknife: recompute pooled Δwall dropping each typewell group')
groups = sorted(set(grp.tolist()))
deltas = []
for gg in groups:
    keep = grp != gg
    dv = A.pooled(sse_b[keep] if False else sse_b, None)  # placeholder
    # recompute pooled over kept wells
    dnew = np.sqrt(sse_b[keep].sum() / n[keep].sum())
    dwall = np.sqrt(SSE_W[keep].sum() / n[keep].sum())
    deltas.append(dnew - dwall)
deltas = np.array(deltas)
print(f'  n_groups={len(groups)}  Δwall(drop-one-group): mean={deltas.mean():+.4f}  '
      f'min={deltas.min():+.4f} max={deltas.max():+.4f}  frac<0={(deltas<0).mean()*100:.0f}%')

print('\n[4] where does the (tiny) gain live? per-well Δsse = wall - router, sorted')
d = SSE_W - sse_b
o = np.argsort(d)[::-1]
tot = d.sum()
print(f'  net SSE gain = {tot:.0f}  (of pooled denom {n.sum():.0f})  -> pooled Δ={oof_b-wall:+.5f}')
print(f'  nimp={int((d>1e-6).sum())} nhurt={int((d<-1e-6).sum())}')
print(f'  top-1 well contributes {d[o[0]]/tot*100:6.0f}% of net gain')
print(f'  top-10 wells contribute {d[o[:10]].sum()/tot*100:6.0f}% of net gain')
print(f'  top-1 gain SSE={d[o[0]]:.0f}  wid={A.wid[o[0]]}  '
      f'diff_w(wall per-well rmse)={A.diff_w[o[0]]:.1f}')
# if we REMOVE the single luckiest well, does it still beat the wall?
for kdrop in [1, 5, 10]:
    drop = set(o[:kdrop].tolist())
    keep = np.array([i not in drop for i in range(Wn)])
    dnew = np.sqrt(sse_b[keep].sum() / n[keep].sum())
    dwall = np.sqrt(SSE_W[keep].sum() / n[keep].sum())
    print(f'  drop top-{kdrop} lucky wells -> Δwall = {dnew-dwall:+.5f}  '
          f'({"still beats" if dnew<dwall else "NO LONGER beats"})')

summary = dict(best_lam=float(lam_b), best_oof=float(oof_b), seed_sd=float(sd_b),
               wall=float(wall), delta=float(oof_b - wall),
               p_improve_full=bfull['p_improve'],
               jackknife_frac_beat=float((deltas < 0).mean()),
               top10_pct=float(d[o[:10]].sum() / tot * 100) if tot > 0 else None)
print('\nVERIFY_JSON ' + json.dumps(summary))
