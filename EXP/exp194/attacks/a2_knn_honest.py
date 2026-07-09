"""
a2_knn part 2 — HONEST evaluation of the kNN local-blend signal.

Part1 found hard-kNN configs at ~8.12 raw OOF (< wall 8.1551), but k was picked by
looking at the reported OOF (= holdout tuning). Here we:
  (A) NESTED-CV k/subset selection  -> one honest number, no holdout tuning.
  (B) SHRINKAGE toward the global train wall (bias-variance knob): w = (1-s)w_global + s w_local.
  (C) LOCAL RIDGE on the neighbor Gram (shrink extreme local weights).
  (D) Bootstrap significance vs wall (52-well and 773-well).
  (E) Thin-tail decomposition (top-10 / top-50 share of the gain).
  (F) easy-well (<6ft) harm.
  (G) +exp094 projection of the honest winner (vs proj wall 7.9938).
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, EXP)

d = np.load(os.path.join(EXP, 'cache194.npz'), allow_pickle=True)
G = d['G']; n = d['n'].astype(np.float64); wid = d['wid']
fold = d['fold'].astype(int); grp = d['grp']
W_GAFF = d['W_GAFF']; W_GAFF_OOF = d['W_GAFF_OOF']; SSE_GAFF_OOF = d['SSE_GAFF_OOF']
W = G.shape[0]; K = G.shape[1]; FOLDS = sorted(set(fold.tolist())); NTOT = n.sum()
feat_keys = list(d['feat_keys']); FEATS = {k: d[f'feat_{k}'] for k in feat_keys}
LEAKFREE = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
            'n_eval', 'md_span', 'absdz_mean', 'dz_std']
ONES = np.ones(K)
WALL = float(np.sqrt(SSE_GAFF_OOF.sum() / NTOT))

# per-well difficulty (wall per-well RMSE) for stratification (eval only)
diff_w = np.sqrt(SSE_GAFF_OOF / np.maximum(n, 1))


def affine_closed(Gw, ridge=1e-9):
    Gr = Gw + ridge * np.eye(K)
    try:
        x = np.linalg.solve(Gr, ONES)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(Gr, ONES, rcond=None)[0]
    s = x.sum()
    return np.full(K, 1.0 / K) if abs(s) < 1e-12 else x / s


def sse_rows(w_rows, rows):
    return np.einsum('wa,wab,wb->w', w_rows, G[rows], w_rows)


def pooled(sse):
    return float(np.sqrt(sse.sum() / NTOT))


def feat_matrix(keys):
    return np.column_stack([FEATS[k] for k in keys]).astype(np.float64)


def local_weights(X, tr_idx, te_idx, Gtr, k, shrink=1.0, gridge=1e-9, w_global=None):
    """Return per-well local weights for te_idx using kNN over tr_idx pool.
    shrink: 0->global, 1->pure local. gridge: extra ridge on neighbor Gram."""
    Xtr = X[tr_idx]
    Wout = np.zeros((len(te_idx), K))
    kk = min(k, len(tr_idx))
    for j, i in enumerate(te_idx):
        diff = Xtr - X[i][None, :]
        dist2 = np.einsum('ab,ab->a', diff, diff)
        if kk >= len(tr_idx):
            Gloc = Gtr.sum(0)
        else:
            nn = np.argpartition(dist2, kk - 1)[:kk]
            Gloc = Gtr[nn].sum(0)
        wl = affine_closed(Gloc, ridge=gridge + 1e-9)
        if shrink < 1.0 and w_global is not None:
            wl = (1 - shrink) * w_global + shrink * wl
        Wout[j] = wl
    return Wout


def standardize(X, tr):
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
    return (X - mu) / sd


# --------------------------------------------------------------- single-config OOF
def config_oof(keys, k, shrink=1.0, gridge=1e-9):
    X0 = feat_matrix(keys)
    oof = np.zeros(W); Wout = np.zeros((W, K))
    for te in FOLDS:
        tr = fold != te; te_mask = fold == te
        tr_idx = np.where(tr)[0]; te_idx = np.where(te_mask)[0]
        X = standardize(X0, tr)
        wg = affine_closed(G[tr].sum(0))
        Wte = local_weights(X, tr_idx, te_idx, G[tr], k, shrink, gridge, wg)
        Wout[te_idx] = Wte
        oof[te_idx] = sse_rows(Wte, te_idx)
    return oof, Wout


# --------------------------------------------------------------- NESTED CV selection
def nested_oof(candidates):
    """For each outer fold, pick the (keys,k,shrink,gridge) with best INNER OOF on the
    4 train folds (leave-one-inner-fold-out), then apply to outer holdout. Fully honest."""
    oof = np.zeros(W); Wout = np.zeros((W, K)); picks = {}
    for te in FOLDS:
        tr_folds = [f for f in FOLDS if f != te]
        tr = fold != te
        # inner selection
        best_cfg = None; best_inner = np.inf
        for cfg in candidates:
            keys, k, shrink, gridge = cfg
            X0 = feat_matrix(keys)
            inner_sse = np.zeros(W); inner_mask = np.zeros(W, bool)
            for itf in tr_folds:
                inner_tr = tr & (fold != itf)
                inner_te = (fold == itf)
                itr_idx = np.where(inner_tr)[0]; ite_idx = np.where(inner_te)[0]
                X = standardize(X0, inner_tr)
                wg = affine_closed(G[inner_tr].sum(0))
                Wit = local_weights(X, itr_idx, ite_idx, G[inner_tr], k, shrink, gridge, wg)
                inner_sse[ite_idx] = sse_rows(Wit, ite_idx)
                inner_mask[ite_idx] = True
            r = np.sqrt(inner_sse[inner_mask].sum() / n[inner_mask].sum())
            if r < best_inner:
                best_inner = r; best_cfg = cfg
        # apply best_cfg to outer holdout
        keys, k, shrink, gridge = best_cfg
        X0 = feat_matrix(keys)
        te_idx = np.where(fold == te)[0]; tr_idx = np.where(tr)[0]
        X = standardize(X0, tr)
        wg = affine_closed(G[tr].sum(0))
        Wte = local_weights(X, tr_idx, te_idx, G[tr], k, shrink, gridge, wg)
        Wout[te_idx] = Wte
        oof[te_idx] = sse_rows(Wte, te_idx)
        picks[te] = best_cfg
    return oof, Wout, picks


# --------------------------------------------------------------- diagnostics
def boot_vs_wall(sse_new, ndraw, iters=20000, seed=0):
    rng = np.random.default_rng(seed)
    dif = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, W, ndraw)
        dif[i] = (np.sqrt(sse_new[idx].sum() / n[idx].sum())
                  - np.sqrt(SSE_GAFF_OOF[idx].sum() / n[idx].sum()))
    return dict(mean=float(dif.mean()), p_improve=float((dif < 0).mean()),
                p5=float(np.quantile(dif, .05)), p95=float(np.quantile(dif, .95)))


def thintail(sse_new):
    dsse = SSE_GAFF_OOF - sse_new           # positive = gain
    tot = dsse.sum()
    o = np.argsort(dsse)[::-1]
    out = {'gain_sse': float(tot),
           'nimp': int((dsse > 1e-6).sum()), 'nhurt': int((dsse < -1e-6).sum())}
    if tot > 0:
        for kk in (10, 25, 50):
            out[f'top{kk}pct'] = float(dsse[o[:kk]].sum() / tot * 100)
    return out


def strata(sse):
    bands = [('easy<6', diff_w < 6), ('6-9', (diff_w >= 6) & (diff_w < 9)),
             ('9-14', (diff_w >= 9) & (diff_w < 14)),
             ('14-22', (diff_w >= 14) & (diff_w < 22)), ('div>22', diff_w >= 22)]
    return {nm: float(np.sqrt(sse[m].sum() / n[m].sum())) for nm, m in bands}


def main():
    t0 = time.time()
    print('=' * 96)
    print('a2_knn HONEST evaluation   WALL raw =', f'{WALL:.4f}   (proj wall 7.9938)')
    print('=' * 96)
    wall_str = strata(SSE_GAFF_OOF)
    print('wall strata:', {k: round(v, 3) for k, v in wall_str.items()})
    easy_wall = wall_str['easy<6']

    # -------- (B) shrinkage sweep on the strong subset (all8, dis3) --------
    print('\n[B] SHRINKAGE toward global (w=(1-s)wg+s wl)  raw OOF   (wall 8.1551)')
    for keys, kn in [(LEAKFREE, 'all8'), (['dis_pf_hgb','dis_pf_cnn','dis_hgb_cnn'], 'dis3')]:
        for k in [100, 200]:
            row = []
            for s in [1.0, 0.8, 0.6, 0.4, 0.2]:
                oof, _ = config_oof(keys, k, shrink=s)
                row.append((s, pooled(oof)))
            print(f'  {kn:5s} k={k:3d}: ' + '  '.join(f's={s}:{r:.4f}' for s, r in row))

    # -------- (C) local ridge on neighbor Gram --------
    print('\n[C] LOCAL RIDGE on neighbor Gram (gridge)  raw OOF')
    for gr in [1e-9, 1e2, 1e3, 1e4, 1e5]:
        oof, _ = config_oof(LEAKFREE, 200, shrink=1.0, gridge=gr)
        print(f'  all8 k=200 gridge={gr:.0e}: {pooled(oof):.4f}')

    # -------- (A) NESTED CV honest selection --------
    print('\n[A] NESTED-CV honest selection (inner-CV picks k/subset/shrink; NO holdout tuning)')
    cand_small = [
        (LEAKFREE, 100, 1.0, 1e-9), (LEAKFREE, 150, 1.0, 1e-9),
        (LEAKFREE, 200, 1.0, 1e-9), (LEAKFREE, 300, 1.0, 1e-9),
        (['dis_pf_hgb','dis_pf_cnn','dis_hgb_cnn'], 200, 1.0, 1e-9),
        (['dis_pf_hgb','dis_pf_cnn','dis_hgb_cnn'], 300, 1.0, 1e-9),
        (['dis_pf_hgb','dis_pf_cnn','dis_hgb_cnn','spread3'], 200, 1.0, 1e-9),
        (LEAKFREE, 200, 0.6, 1e-9), (LEAKFREE, 200, 0.4, 1e-9),
    ]
    oof_n, W_n, picks = nested_oof(cand_small)
    r_nested = pooled(oof_n)
    print(f'   NESTED honest raw OOF = {r_nested:.4f}   Δwall = {r_nested-WALL:+.4f}')
    print('   per-fold picks:', {f: (c[1], c[2]) for f, c in picks.items()})

    # -------- pick a representative fixed winner for deep diagnostics --------
    winners = {
        'all8 k=200 (best fixed)': config_oof(LEAKFREE, 200, 1.0)[0],
        'all8 k=200 shrink0.6':    config_oof(LEAKFREE, 200, 0.6)[0],
        'dis3 k=200':              config_oof(['dis_pf_hgb','dis_pf_cnn','dis_hgb_cnn'], 200, 1.0)[0],
        'NESTED honest':           oof_n,
    }
    print('\n' + '=' * 96)
    print('DEEP DIAGNOSTICS of winners (vs wall):')
    print('=' * 96)
    for tag, oof in winners.items():
        r = pooled(oof)
        tt = thintail(oof)
        b52 = boot_vs_wall(oof, 52)
        b773 = boot_vs_wall(oof, 773)
        st = strata(oof)
        easy_harm = st['easy<6'] - easy_wall
        print(f'\n  {tag}:  raw OOF = {r:.4f}   Δwall = {r-WALL:+.4f}')
        st_str = ', '.join(f'{k}:{v:.3f}' for k, v in st.items())
        print(f'    strata: {st_str}')
        print(f'    easyHarm(<6ft) = {easy_harm:+.4f}   (wall easy = {easy_wall:.3f})')
        print(f'    thin-tail: gain_sse={tt["gain_sse"]:.0f}  nimp={tt["nimp"]} nhurt={tt["nhurt"]}  '
              f'top10%={tt.get("top10pct",float("nan")):.0f} top50%={tt.get("top50pct",float("nan")):.0f}')
        print(f'    boot52:  mean={b52["mean"]:+.4f}  P(improve)={b52["p_improve"]*100:.0f}%  [p5 {b52["p5"]:+.3f}, p95 {b52["p95"]:+.3f}]')
        print(f'    boot773: mean={b773["mean"]:+.4f}  P(improve)={b773["p_improve"]*100:.1f}%  [p5 {b773["p5"]:+.4f}, p95 {b773["p95"]:+.4f}]')

    # -------- (G) projection of the honest nested winner + best fixed --------
    print('\n' + '=' * 96)
    print('[G] +exp094 projection (proj wall = 7.9938)')
    print('=' * 96)
    import lib194 as L
    D = L.load()
    cv_wall_proj, _ = L.project_cv(D, W_GAFF_OOF)
    print(f'   proj wall (recomputed) = {cv_wall_proj:.4f}')
    for tag, Wm in [('all8 k=200 fixed', config_oof(LEAKFREE, 200, 1.0)[1]),
                    ('NESTED honest', W_n)]:
        cv, _ = L.project_cv(D, Wm)
        print(f'   {tag:22s} proj CV = {cv:.4f}   Δproj_wall = {cv-cv_wall_proj:+.4f}')

    print(f'\n({time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
