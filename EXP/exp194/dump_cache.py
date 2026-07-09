"""exp194 — 攻撃エージェント用の共有キャッシュを dump(全員が同一 Gram/fold/特徴/壁で比較)。"""
import os, numpy as np
import lib194 as L

D = L.load()
G, n, wid, fold, grp, W = D['G'], D['n'], D['wid'], D['fold'], D['grp'], D['W']
FOLDS = sorted(set(fold.tolist()))

# global affine wall(in-sample + 5-fold OOF 重み行列)
Gsum = G.sum(axis=0)
W_GAFF = L.affine_qp(Gsum)
W_GAFF_OOF = np.zeros((W, L.K)); SSE_GAFF_OOF = np.zeros(W)
for te in FOLDS:
    tr = fold != te
    wg = L.affine_qp(G[tr].sum(axis=0))
    W_GAFF_OOF[fold == te] = wg
    SSE_GAFF_OOF[fold == te] = np.einsum('a,wab,b->w', wg, G[fold == te], wg)

# per-well 凸 oracle(reliable simplex, target 用)
W_ORACLE = np.zeros((W, L.K))
for i in range(W):
    W_ORACLE[i, :3] = L.simplex_qp(G[i][:3, :3])

feat_keys = list(D['feats'].keys())
feat_arr = {f'feat_{k}': D['feats'][k] for k in feat_keys}

np.savez(os.path.join(L.HERE, 'cache194.npz'),
         G=G, n=n, wid=wid, fold=fold, grp=grp,
         W_GAFF=W_GAFF, W_GAFF_OOF=W_GAFF_OOF, SSE_GAFF_OOF=SSE_GAFF_OOF,
         W_ORACLE=W_ORACLE, W_BALANCED=L.W_BALANCED, feat_keys=np.array(feat_keys),
         **feat_arr)
wall_raw = float(np.sqrt(SSE_GAFF_OOF.sum() / n.sum()))
print(f'saved cache194.npz  W={W}  wall(global affine 5fold OOF) raw={wall_raw:.4f}')
print(f'  W_GAFF={W_GAFF.round(3)}  feats={feat_keys}')
