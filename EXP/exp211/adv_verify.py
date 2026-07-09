"""
Adversarial independent recompute for exp211 winner vs Blend C.
Reconstructs per-well Gram from CSV, writes its OWN per-fold OOF rescue loop,
its OWN fold builders, and its OWN bootstrap. Does NOT call L.rescue_oof.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff', 'selector_decorr']
IDX = {a: i for i, a in enumerate(ARMS)}
NA = 8
K = 5
DECORR_R = 0.35

df = pd.read_csv(os.path.join(HERE, 'per_well8.csv'))
W = len(df)
n = df['n'].to_numpy(np.int64)
Ntot = int(n.sum())

# ---- reconstruct per-well Gram independently ----
G = np.zeros((W, NA, NA))
for i in range(NA):
    for j in range(i, NA):
        v = df[f'g_{i}_{j}'].to_numpy(float)
        G[:, i, j] = v
        G[:, j, i] = v

# sanity: Gram must be symmetric PSD-ish; diagonal = per-arm SSE
assert np.allclose(G, G.transpose(0, 2, 1))


def vec(**kw):
    v = np.zeros(NA)
    for a, x in kw.items():
        v[IDX[a]] = x
    return v


def well_sse(wv):
    """per-well SSE for affine weight wv (NA,) or (W,NA)."""
    if wv.ndim == 1:
        return np.einsum('a,wab,b->w', wv, G, wv)
    return np.einsum('wa,wab,wb->w', wv, G, wv)


def pooled_from_sse(sse):
    return float(np.sqrt(max(sse.sum(), 0.0) / Ntot))


def arm_pooled(a):
    return float(np.sqrt(G[:, a, a].sum() / Ntot))


def dis_dir(dvec):
    """per-well RMS of an affine difference direction dvec (sum(dvec)=0 for leak-free)."""
    Dab = np.einsum('a,wab,b->w', dvec, G, dvec)
    return np.sqrt(np.maximum(Dab, 0) / np.maximum(n, 1))


# ---- independent fold builders ----
grp = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv'))[['wid', 'typewell_group']]
grp['wid'] = grp['wid'].astype(str)
gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
group = np.array([gmap.get(str(w_), -1) for w_ in df['wid'].astype(str)])

bank_map = {}
KDE_BANK = os.path.join(ROOT, 'EXP', 'exp149', 'dist_banks.npz')
if os.path.exists(KDE_BANK):
    B = np.load(KDE_BANK, allow_pickle=True)
    bank_map = {str(w): int(f) for w, f in zip(B['wells'], B['folds'])}


def make_folds(kind, seed=0):
    if kind == 'well':
        rng = np.random.default_rng(seed)
        perm = rng.permutation(W)
        f = np.zeros(W, np.int64)
        for i in range(W):
            f[perm[i]] = i % K
        return f
    if kind == 'tw':
        groups = sorted(set(int(x) for x in group))
        gfold = {gg: i % K for i, gg in enumerate(groups)}
        return np.array([gfold[int(x)] for x in group], np.int64)
    if kind == 'bank':
        return np.array([bank_map.get(str(w_), -1) for w_ in df['wid'].astype(str)], np.int64)
    raise ValueError(kind)


# ---- MY OWN per-fold OOF rescue loop (no L.rescue_oof) ----
def oof_rescue(sig, anchor_w, rescue_w, alpha, folds, tau=1.0):
    """For each test fold: standardize sig using TRAIN wells only, gate g=clip(alpha*(z-tau),0,1),
    blend weight = (1-g)*anchor + g*rescue, compute per-well SSE. Returns (pooled, sse(W,), g(W,))."""
    sse = np.zeros(W)
    gall = np.zeros(W)
    fold_ids = sorted(set(folds.tolist()))
    for te in fold_ids:
        tr = folds != te
        teM = folds == te
        mu = sig[tr].mean()
        sd = sig[tr].std() + 1e-9
        z = (sig[teM] - mu) / sd
        g = np.clip(alpha * (z - tau), 0.0, 1.0)
        aw = anchor_w[None, :] if anchor_w.ndim == 1 else anchor_w[teM]
        rw = rescue_w[None, :] if rescue_w.ndim == 1 else rescue_w[teM]
        Wm = (1 - g)[:, None] * aw + g[:, None] * rw
        sse[teM] = np.einsum('wa,wab,wb->w', Wm, G[teM], Wm)
        gall[teM] = g
    return pooled_from_sse(sse), sse, gall


# ---- MY OWN bootstrap ----
def boot(sse_new, sse_ref, group=None, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    if group is None:
        pool = [np.array([i]) for i in range(W)]
    else:
        gv = np.asarray(group)
        pool = [np.where(gv == g)[0] for g in sorted(set(gv.tolist()))]
    U = len(pool)
    d = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, U, U)
        sel = np.concatenate([pool[p] for p in pick])
        nn = n[sel].sum()
        d[b] = np.sqrt(sse_new[sel].sum() / nn) - np.sqrt(sse_ref[sel].sum() / nn)
    return dict(mean=float(d.mean()), p_improve=float((d < 0).mean()),
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p95=float(np.percentile(d, 95)))


# ================= build arm vectors and gate signals =================
w_sel = vec(selector=1.0)
w_uk = vec(uk=1.0)
decorr = vec(base=1.0 - DECORR_R, stiff=DECORR_R)     # 0.65 base + 0.35 stiff
comb = vec(combined=1.0)


def selector_decorr_vec(r):
    t = r / DECORR_R
    return (1 - t) * vec(selector=1.0) + t * vec(selector_decorr=1.0)


sig_bc = dis_dir(vec(base=1.0) - comb)            # dis_base_combined
sig_dc = dis_dir(decorr - comb)                    # dis_decorr_combined

print('=== single-arm parity ===')
exp_parity = dict(base=10.7248, combined=10.5195, beam=15.6972, selector=10.1683,
                  pers=15.9099, uk=10.6217, stiff=11.0844)
for a in ARMS:
    p = arm_pooled(IDX[a])
    tag = f'(expect {exp_parity[a]})' if a in exp_parity else ''
    print(f'  {a:16s} = {p:.4f} {tag}')
print(f'  decorr(0.65/0.35) = {pooled_from_sse(well_sse(decorr)):.4f} (exp201 expect 10.5480)')
print(f'  selector_decorr arm7 == selector_decorr_vec(0.35)? '
      f'{np.allclose(vec(selector_decorr=1.0), selector_decorr_vec(0.35))}')

print('\n=== leak-free check: sum of gate direction (must be ~0) ===')
print(f'  sum(base-combined)   = {(vec(base=1.0)-comb).sum():+.1e}')
print(f'  sum(decorr-combined) = {(decorr-comb).sum():+.1e}')

# ================= headline recompute across fold schemes =================
print('\n=== Blend C vs Winner across fold schemes (alpha=1,tau=1) ===')
w_sd035 = vec(selector_decorr=1.0)   # winner anchor = arm7
results = {}
for kind in ['tw', 'well', 'bank']:
    folds = make_folds(kind, seed=0)
    bc, bc_sse, _ = oof_rescue(sig_bc, w_sel, w_uk, 1.0, folds)
    win, win_sse, _ = oof_rescue(sig_dc, w_sd035, w_uk, 1.0, folds)
    results[kind] = (bc, bc_sse, win, win_sse)
    print(f'  fold={kind:5s}: BlendC={bc:.4f}  Winner={win:.4f}  delta={win-bc:+.4f}')

print('\n=== well-fold seed robustness (BlendC / Winner) ===')
for seed in [0, 1, 7, 42, 123]:
    folds = make_folds('well', seed=seed)
    bc, _, _ = oof_rescue(sig_bc, w_sel, w_uk, 1.0, folds)
    win, _, _ = oof_rescue(sig_dc, w_sd035, w_uk, 1.0, folds)
    print(f'  well seed{seed:3d}: BlendC={bc:.4f}  Winner={win:.4f}  delta={win-bc:+.4f}')

# ================= bootstrap winner vs BlendC (use tw sse) =================
print('\n=== bootstrap winner vs BlendC ===')
for kind in ['tw', 'well']:
    bc, bc_sse, win, win_sse = results[kind]
    print(f' [fold={kind}]')
    for scheme, gg in [('well-iid', None), ('group', group)]:
        for seed in [0, 7, 42]:
            bt = boot(win_sse, bc_sse, gg, seed=seed)
            print(f'   {scheme:8s} seed{seed:2d}: P(improve)={bt["p_improve"]:.3f} '
                  f'mean={bt["mean"]:+.4f} CI[{bt["ci"][0]:+.4f},{bt["ci"][1]:+.4f}]')

# ================= r x alpha sweep (tw folds) =================
print('\n=== r x alpha plateau sweep (gate=dis_decorr_combined, tw folds) ===')
folds_tw = make_folds('tw', 0)
rs = [0.20, 0.30, 0.35, 0.40]
alphas = [0.8, 1.0, 1.2]
best = (1e9, None)
print('        ' + '  '.join(f'a={a}' for a in alphas))
for r in rs:
    aw = selector_decorr_vec(r)
    row = []
    for a in alphas:
        p, _, _ = oof_rescue(sig_dc, aw, w_uk, a, folds_tw)
        row.append(p)
        if p < best[0]:
            best = (p, (r, a))
    print(f'  r={r:.2f}: ' + '  '.join(f'{p:.4f}' for p in row))
print(f'  best (r,alpha)={best[1]} -> {best[0]:.4f}')

# also sweep on well-fold (avg over seeds) to check plateau stability
print('\n=== r x alpha sweep averaged over well-fold seeds {0,7,42} ===')
seeds = [0, 7, 42]
for r in rs:
    aw = selector_decorr_vec(r)
    row = []
    for a in alphas:
        ps = []
        for s in seeds:
            f = make_folds('well', s)
            p, _, _ = oof_rescue(sig_dc, aw, w_uk, a, f)
            ps.append(p)
        row.append(np.mean(ps))
    print(f'  r={r:.2f}: ' + '  '.join(f'{p:.4f}' for p in row))
