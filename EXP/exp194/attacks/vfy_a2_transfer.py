"""VERIFIER: transfer test of a2's STRONGEST honest winner (natural all8 grid, 8.1142).

Grid-selection honesty is arguable; the decisive question is whether the ~0.04 gain is real
signal or divergence-well thin-tail variance. Apply to the natural-grid nested winner:
  (1) trimmed: drop top-T gain wells -> does the remainder still beat?
  (2) LB-scale group (typewell) bootstrap -> P(improve) at realistic scale.
  (3) band decomposition (easy bulk harmed?).
  (4) split-half stability of per-well weight deviation (is the deviation a stable target?).
Also cross-check: is the deviation aligned with a leak-free mechanism, or is it truth-nugget?
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2_knn_robust as R

LEAKFREE = R.LEAKFREE; WALL = R.WALL; FOLDS = R.FOLDS
fold = R.fold; n = R.n; G = R.G; W = R.W; wid = R.wid
SSE_W = R.SSE_GAFF_OOF; diff_w = R.diff_w; grp = R.grp

# rebuild the natural-grid honest nested winner
krange = [50, 100, 150, 200, 300, 400]; srange = [0.6, 0.8, 1.0]
grid = [(LEAKFREE, k, s) for k in krange for s in srange]
oof, Wm, picks = R.nested_oof(grid)
print(f'WALL={WALL:.4f}   natural-grid honest nested = {R.pooled(oof):.4f}  Δ={R.pooled(oof)-WALL:+.4f}')
print(f'  picks={[(c[1],c[2]) for c in picks.values()]}')

# (1) trimmed
print('\n[1] trimmed thin-tail (drop top-T gain wells; does remainder still beat?)')
dsse = SSE_W - oof
order = np.argsort(dsse)[::-1]
for T in [0, 3, 5, 10, 20, 50]:
    keep = np.array([i for i in range(W) if i not in set(order[:T].tolist())])
    rn = np.sqrt(oof[keep].sum()/n[keep].sum()); rw = np.sqrt(SSE_W[keep].sum()/n[keep].sum())
    print(f'   drop top-{T:2d}: new={rn:.4f} wall={rw:.4f} Δ={rn-rw:+.4f}  [{"BEAT" if rn<rw else "lose"}]')
print(f'   top-1 well = {dsse[order[0]]/dsse.sum()*100:.0f}% of net gain (wid={wid[order[0]]}, wallRMSE={diff_w[order[0]]:.1f}ft)')
print(f'   top-10 = {dsse[order[:10]].sum()/dsse.sum()*100:.0f}%   nimp={int((dsse>1e-6).sum())} nhurt={int((dsse<-1e-6).sum())}')

# (2) LB-scale group bootstrap
print('\n[2] LB-scale typewell-group bootstrap (P(improve))')
for frac in [0.5, 0.3, 0.2]:
    gb = R.group_boot(oof, iters=20000, frac_groups=frac)
    print(f'   {int(frac*100)}% groups: mean={gb["mean"]:+.4f} P(improve)={gb["p_improve"]*100:.0f}% [p5 {gb["p5"]:+.3f}, p95 {gb["p95"]:+.3f}]')

# (3) band decomposition
print('\n[3] band decomposition (is the easy bulk harmed, gain in divergence tail?)')
bands = [('easy<6', diff_w<6), ('6-9', (diff_w>=6)&(diff_w<9)), ('9-14', (diff_w>=9)&(diff_w<14)),
         ('14-22', (diff_w>=14)&(diff_w<22)), ('div>22', diff_w>=22)]
for nm, m in bands:
    net = SSE_W[m].sum() - oof[m].sum()
    print(f'   {nm:8s} nwells={m.sum():3d}  Δrmse={np.sqrt(oof[m].sum()/n[m].sum())-np.sqrt(SSE_W[m].sum()/n[m].sum()):+.4f}  netSSE={net:+.0f} ({net/max(dsse.sum(),1)*100:+.0f}% of net)')

# (4) split-half stability of per-well weight deviation:
#     fit local weights on fold-parity-A wells vs fold-parity-B, correlate deviation on common feature bins.
#     Proxy: is the per-well deviation (Wm - wall) reproducible, or noise? Correlate |dev| halves by
#     re-deriving local weights from two disjoint TRAIN halves for the SAME holdout wells.
print('\n[4] is the per-well local deviation a STABLE target? (two disjoint train halves -> same wells)')
X0 = R.fmat(LEAKFREE)
rng = np.random.default_rng(0)
# use fold==4 as common holdout; split the other 4 folds into two disjoint halves by well
hold = np.where(fold == 4)[0]
pool = np.where(fold != 4)[0]
perm = rng.permutation(pool)
halfA, halfB = perm[:len(perm)//2], perm[len(perm)//2:]
def local_dev(train_idx):
    Xz = R.standardize(X0, np.isin(np.arange(W), train_idx))
    wg = R.affine_closed(G[train_idx].sum(0))
    Wl = R.local_weights(Xz, train_idx, hold, G[train_idx], 200, 1.0, wg)
    return Wl[:, :3] - R.W_GAFF_OOF[hold][:, :3]
devA = local_dev(halfA); devB = local_dev(halfB)
for a in range(3):
    c = np.corrcoef(devA[:, a], devB[:, a])[0, 1]
    print(f'   arm{a} weight-deviation split-half corr = {c:+.3f}')
print('   (deviation must be a stable/reproducible per-well quantity to be real signal)')
