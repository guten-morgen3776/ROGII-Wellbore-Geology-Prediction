"""
STRATEGY a2_knn — non-parametric LOCAL blend.

For each holdout well, find its k nearest TRAIN wells in standardized leak-free
feature space, sum their train Gram, solve the affine QP -> per-well weight.
Sweep k (20..all=global wall sanity), metrics/feature subsets, hard vs soft (kernel) kNN.

HONEST HARNESS (typewell 5-fold OOF):
  for te in folds: fit (standardize + neighbor routing) on train (fold!=te), apply to holdout (fold==te).
  per-well SSE of weight matrix w (773,4): sse = einsum('wa,wab,wb->w', w, G, w) on holdout rows.
  pooled RMSE = sqrt(sse.sum()/n.sum()).

WALL to beat: raw OOF 8.1551 (global affine 5-fold OOF). +proj wall 7.9938.
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, EXP)

CACHE = os.path.join(EXP, 'cache194.npz')
d = np.load(CACHE, allow_pickle=True)
G   = d['G']            # (W,4,4) per-well residual Gram
n   = d['n'].astype(np.float64)   # (W,)
wid = d['wid']
fold = d['fold'].astype(int)
grp = d['grp']
W_GAFF = d['W_GAFF']
W_GAFF_OOF = d['W_GAFF_OOF']
SSE_GAFF_OOF = d['SSE_GAFF_OOF']
W = G.shape[0]
K = G.shape[1]
FOLDS = sorted(set(fold.tolist()))
NTOT = n.sum()

feat_keys = list(d['feat_keys'])
FEATS = {k: d[f'feat_{k}'] for k in feat_keys}

# leak-free feature keys only (exclude rms_* which are leaky)
LEAKFREE = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
            'n_eval', 'md_span', 'absdz_mean', 'dz_std']

ONES = np.ones(K)


def wall_raw():
    return float(np.sqrt(SSE_GAFF_OOF.sum() / NTOT))


# --------------------------------------------------------------- affine solvers
def affine_closed(Gw, ridge=1e-9):
    """Unbounded affine: min wᵀGw w s.t. Σw=1 -> w = G⁻¹1/(1ᵀG⁻¹1)."""
    Gr = Gw + ridge * np.eye(K)
    try:
        x = np.linalg.solve(Gr, ONES)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(Gr, ONES, rcond=None)[0]
    s = x.sum()
    if abs(s) < 1e-12:
        return np.full(K, 1.0 / K)
    return x / s


def affine_closed_batch(Glist, ridge=1e-9):
    """Vectorized closed-form affine for a stack of Grams (M,4,4) -> (M,4)."""
    M = Glist.shape[0]
    Gr = Glist + ridge * np.eye(K)[None]
    b = np.broadcast_to(ONES, (M, K))
    try:
        x = np.linalg.solve(Gr, b)          # (M,4)
    except np.linalg.LinAlgError:
        x = np.stack([np.linalg.lstsq(Gr[i], ONES, rcond=None)[0] for i in range(M)])
    s = x.sum(1, keepdims=True)
    s = np.where(np.abs(s) < 1e-12, 1.0, s)
    return x / s


# box affine (lib194.affine_qp) lazy import for confirmation only
_LIB = None
def affine_box(Gw):
    global _LIB
    if _LIB is None:
        import lib194 as L
        _LIB = L
    return _LIB.affine_qp(Gw)


# --------------------------------------------------------------- scoring
def sse_rows(w_rows, rows):
    return np.einsum('wa,wab,wb->w', w_rows, G[rows], w_rows)


def pooled_from_sse(sse):
    return float(np.sqrt(sse.sum() / NTOT))


# --------------------------------------------------------------- feature matrix
def feat_matrix(keys):
    return np.column_stack([FEATS[k] for k in keys]).astype(np.float64)


# --------------------------------------------------------------- kNN OOF
def knn_oof(keys, k, soft=False, bw=None, ridge=1e-9, box=False,
            feat_w=None, log_dis=False):
    """
    keys: feature subset. k: neighbors (int; if >=W or None -> all train).
    soft: kernel-weighted Gram sum (Gaussian). bw: bandwidth in std units (soft only).
    feat_w: optional per-feature weight vector applied after standardization.
    Returns oof_sse (W,), Wout (W,4).
    """
    X = feat_matrix(keys)
    if log_dis:
        # log1p on strictly-positive disagreement/geom features to tame skew
        X = np.log1p(np.maximum(X, 0.0))
    oof = np.zeros(W)
    Wout = np.zeros((W, K))
    for te in FOLDS:
        tr = fold != te
        te_mask = fold == te
        tr_idx = np.where(tr)[0]
        te_idx = np.where(te_mask)[0]
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-9
        Xz = (X - mu) / sd
        if feat_w is not None:
            Xz = Xz * feat_w[None, :]
        Xtr = Xz[tr]                     # (Ntr, p)
        Gtr = G[tr]                      # (Ntr,4,4)
        kk = min(k, len(tr_idx)) if k is not None else len(tr_idx)
        for i in te_idx:
            diff = Xtr - Xz[i][None, :]
            dist2 = np.einsum('ij,ij->i', diff, diff)
            if soft:
                # soft kNN: Gaussian kernel over all train wells (bw in std units)
                w_k = np.exp(-dist2 / (2.0 * bw * bw))
                Gloc = np.einsum('m,mab->ab', w_k, Gtr)
            else:
                if kk >= len(tr_idx):
                    Gloc = Gtr.sum(0)
                else:
                    nn = np.argpartition(dist2, kk - 1)[:kk]
                    Gloc = Gtr[nn].sum(0)
            w = affine_box(Gloc) if box else affine_closed(Gloc, ridge)
            Wout[i] = w
        oof[te_idx] = sse_rows(Wout[te_idx], te_idx)
    return oof, Wout


def main():
    t0 = time.time()
    print('=' * 96)
    print('STRATEGY a2_knn — non-parametric LOCAL affine blend (kNN routing in leak-free feat space)')
    print('=' * 96)
    print(f'W={W}  NTOT={NTOT:.0f}  folds={FOLDS}')
    print(f'WALL raw (global affine 5fold OOF) = {wall_raw():.4f}   W_GAFF={W_GAFF.round(3)}')

    # ---- sanity: k=all closed-form should reproduce the wall ----
    print('\n[sanity] k=all (closed-form affine per fold) should ~= wall 8.1551')
    oof, Wo = knn_oof(LEAKFREE, k=None, soft=False)
    print(f'   k=all closed  raw OOF = {pooled_from_sse(oof):.4f}')
    oof_box, _ = knn_oof(LEAKFREE, k=None, soft=False, box=True)
    print(f'   k=all box-QP  raw OOF = {pooled_from_sse(oof_box):.4f}  (matches W_GAFF box wall)')

    wall = wall_raw()
    results = []

    # ---- HARD kNN sweep: k x feature subset ----
    subsets = {
        'all8':      LEAKFREE,
        'dis4':      ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3'],
        'geom4':     ['n_eval', 'md_span', 'absdz_mean', 'dz_std'],
        'spread1':   ['spread3'],
        'dis_hc1':   ['dis_hgb_cnn'],
        'dis_ph1':   ['dis_pf_hgb'],
        'dis3':      ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn'],
    }
    ks = [20, 30, 50, 75, 100, 150, 200, 300, 400, 600]
    print('\n[HARD kNN]  raw OOF by (subset, k)   (< 8.1551 wins)')
    print(f'{"subset":10s} ' + ' '.join(f'k={k:<4d}' for k in ks))
    for sname, keys in subsets.items():
        row = []
        for k in ks:
            oof, Wo = knn_oof(keys, k=k, soft=False)
            r = pooled_from_sse(oof)
            row.append(r)
            results.append((f'hard {sname} k={k}', r, oof, Wo))
        print(f'{sname:10s} ' + ' '.join(f'{r:6.4f}' for r in row))

    # ---- SOFT kNN (Gaussian kernel) bandwidth sweep ----
    print('\n[SOFT kNN]  raw OOF by (subset, bandwidth)   (< 8.1551 wins)')
    bws = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    print(f'{"subset":10s} ' + ' '.join(f'bw={b:<4.2f}' for b in bws))
    for sname in ['all8', 'dis4', 'spread1', 'dis_hc1']:
        keys = subsets[sname]
        row = []
        for b in bws:
            oof, Wo = knn_oof(keys, k=None, soft=True, bw=b)
            r = pooled_from_sse(oof)
            row.append(r)
            results.append((f'soft {sname} bw={b}', r, oof, Wo))
        print(f'{sname:10s} ' + ' '.join(f'{r:6.4f}' for r in row))

    # ---- log-scaled features variant (best subsets) ----
    print('\n[HARD kNN + log1p feats]  raw OOF')
    for sname in ['all8', 'dis4', 'dis3']:
        keys = subsets[sname]
        row = []
        for k in [50, 100, 200, 400]:
            oof, Wo = knn_oof(keys, k=k, soft=False, log_dis=True)
            r = pooled_from_sse(oof)
            row.append((k, r))
            results.append((f'hardlog {sname} k={k}', r, oof, Wo))
        print(f'{sname:10s} ' + ' '.join(f'k={k}:{r:6.4f}' for k, r in row))

    # ---- summary: best ----
    results.sort(key=lambda x: x[1])
    print('\n' + '=' * 96)
    print('TOP 12 configs by raw OOF (wall = 8.1551):')
    for tag, r, oof, Wo in results[:12]:
        print(f'   {tag:28s} raw OOF = {r:.4f}   Δwall = {r - wall:+.4f}')
    best_tag, best_r, best_oof, best_Wo = results[0]
    print(f'\nBEST: {best_tag}  raw OOF = {best_r:.4f}  (wall {wall:.4f}, Δ {best_r-wall:+.4f})')

    np.savez(os.path.join(HERE, 'a2_knn_results.npz'),
             best_tag=best_tag, best_r=best_r, best_oof=best_oof, best_Wo=best_Wo,
             wall=wall,
             all_tags=np.array([t for t, *_ in results]),
             all_r=np.array([r for _, r, *_ in results]))
    print(f'\nsaved a2_knn_results.npz   ({time.time()-t0:.1f}s)')
    return results, best_Wo, best_r


if __name__ == '__main__':
    main()
