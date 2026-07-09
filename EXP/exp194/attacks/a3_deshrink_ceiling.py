"""
a3_deshrink — PART 1: geometry + oracle ceiling of the de-shrink lever.

Strategy: keep the GLOBAL blend DIRECTION fixed; vary only a per-well de-shrink scalar s.
  w_i(s) = c + s*dir,  where
     c   = affine wall (per fold, from train)  [center; s=0 == the wall]
     dir = de-shrink direction = scale the WHOLE blend prediction up/down.
           real block = wall real weights, pers = -(sum real).  (tangent: sum(dir)=0)
  Then per-well SSE_i(s) = const_i + b_i*s + a_i*s^2  (a quadratic in s), with
     a_i = dir^T G_i dir  (curvature = magnitude of blend prediction for well i)
     b_i = 2 dir^T G_i c  (linear = cov(blend_pred, wall residual))
     const_i = c^T G_i c  (= wall per-well SSE at s=0)
  Per-well oracle s*_i = -b_i/(2 a_i).  Global-s optimum = -sum b / (2 sum a) ~ 0 (wall).

This part reports the ORACLE ceiling (in-sample per-well s, truth-informed) so we know the
maximum room this lever can possibly buy, before any honest predictor.
"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
C = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
G, n, wid, fold, grp = C['G'], C['n'], C['wid'], C['fold'], C['grp']
W_GAFF, W_GAFF_OOF = C['W_GAFF'], C['W_GAFF_OOF']
W = len(n)
FOLDS = sorted(set(fold.tolist()))
NT = n.sum()


def rmse(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum() / NT))
    return float(np.sqrt(sse[mask].sum() / n[mask].sum()))


def deshrink_dir(c):
    """de-shrink direction: scale whole blend prediction. real=wall real, pers=-(sum real)."""
    d = np.array([c[0], c[1], c[2], -(c[0] + c[1] + c[2])])
    return d


def coeffs(c, dir):
    a = np.einsum('a,wab,b->w', dir, G, dir)
    b = 2 * np.einsum('a,wab,b->w', dir, G, c)
    const = np.einsum('a,wab,b->w', c, G, c)
    return a, b, const


print('=' * 90)
print('a3_deshrink CEILING — how much room does the de-shrink lever have?')
print('=' * 90)

# ---- sanity: wall reproduction ----
wall_oof_sse = np.einsum('wa,wab,wb->w', W_GAFF_OOF, G, W_GAFF_OOF)
print(f'\nWALL (global affine 5-fold OOF)  raw = {rmse(wall_oof_sse):.4f}   (target to beat 8.1551)')
wall_ins_sse = np.einsum('a,wab,b->w', W_GAFF, G, W_GAFF)
print(f'  global affine in-sample          raw = {rmse(wall_ins_sse):.4f}')

# ============================================================ OOF-consistent oracle
# For each fold: center = TRAIN wall (W_GAFF_OOF holds the train wall used for the holdout).
# Compute per-well quadratic coeffs with that center, then evaluate:
#   (i) s=0            -> reproduces OOF wall
#   (ii) global s      -> train-optimal scalar (should ~ wall)
#   (iii) oracle s*_i  -> per-well truth-optimal (CEILING)
#   (iv) group-oracle  -> per typewell-group mean oracle s (leak-free aggregate, but oracle target)
s0_sse = np.zeros(W)
sg_sse = np.zeros(W)
sorc_sse = np.zeros(W)
sgrp_sse = np.zeros(W)
s_orc_all = np.zeros(W)
a_all = np.zeros(W); b_all = np.zeros(W)
sg_val = {}

for te in FOLDS:
    tr = fold != te
    hold = fold == te
    # train wall == the W_GAFF_OOF assigned to holdout wells (constant across the fold)
    c = W_GAFF_OOF[np.where(hold)[0][0]]
    dir = deshrink_dir(c)
    a, b, const = coeffs(c, dir)
    a_all[hold] = a[hold]; b_all[hold] = b[hold]
    # s=0
    s0_sse[hold] = const[hold]
    # global s (train-optimal)
    sg = -b[tr].sum() / (2 * a[tr].sum())
    sg_val[te] = sg
    sg_sse[hold] = (const + b * sg + a * sg ** 2)[hold]
    # oracle per-well s (truth) — CEILING
    s_orc = -b / (2 * a)
    s_orc_all[hold] = s_orc[hold]
    sorc_sse[hold] = (const + b * s_orc + a * s_orc ** 2)[hold]
    # group-oracle: mean oracle s per typewell group, fit on TRAIN wells only, applied to holdout
    smap = {}
    for gid in set(grp[tr].tolist()):
        m = tr & (grp == gid)
        # curvature-weighted mean oracle s (pooled-SSE optimal within group under fixed s)
        smap[gid] = -b[m].sum() / (2 * a[m].sum()) if a[m].sum() > 0 else 0.0
    s_grp = np.array([smap.get(g, sg) for g in grp])
    sgrp_sse[hold] = (const + b * s_grp + a * s_grp ** 2)[hold]

print('\n--- de-shrink lever, OOF-consistent (center = train wall each fold) ---')
print(f'  s=0 (== OOF wall)            raw = {rmse(s0_sse):.4f}')
print(f'  global s (train-optimal)     raw = {rmse(sg_sse):.4f}   s per fold = '
      + ', '.join(f'{sg_val[t]:+.4f}' for t in FOLDS))
print(f'  ORACLE per-well s (CEILING)  raw = {rmse(sorc_sse):.4f}   Delta vs wall = {rmse(sorc_sse)-rmse(s0_sse):+.4f}')
print(f'  group-oracle s (leak-free)   raw = {rmse(sgrp_sse):.4f}   Delta vs wall = {rmse(sgrp_sse)-rmse(s0_sse):+.4f}')

# distribution of oracle s and curvature
print(f'\n  oracle s*: mean={s_orc_all.mean():+.4f} std={s_orc_all.std():.4f} '
      f'p10={np.quantile(s_orc_all,.1):+.3f} p90={np.quantile(s_orc_all,.9):+.3f}')
print(f'  curvature a_i: mean={a_all.mean():.4f} (relative importance weight of s error)')

# How concentrated is the oracle gain? thin-tail check on the ceiling.
d_orc = s0_sse - sorc_sse
tot = d_orc.sum()
if tot > 0:
    o = np.argsort(d_orc)[::-1]
    print(f'\n  ORACLE gain concentration: top10 wells = {d_orc[o[:10]].sum()/tot*100:.0f}% of gain, '
          f'top50 = {d_orc[o[:50]].sum()/tot*100:.0f}%  (nimp={int((d_orc>0).sum())})')

np.savez(os.path.join(HERE, 'a3_geom.npz'),
         a_all=a_all, b_all=b_all, s_orc_all=s_orc_all, s0_sse=s0_sse,
         sorc_sse=sorc_sse, sg_sse=sg_sse)
print('\nsaved a3_geom.npz')
