"""
a2_knn part 3 — ROBUSTNESS & mechanism of the local-blend win.

(1) WIDE nested-CV grid (includes deliberately-bad k=20/30/600 + subsets) so inner-CV
    must actually reject bad configs; if it still beats -> selection is honest & robust.
(2) A-priori FIXED config (all8,k=200,shrink=0.8) — no per-fold selection at all.
(3) TRIMMED thin-tail test: remove the top-T gain wells, does the REST still beat the wall?
(4) group-CV bootstrap (draw whole typewell groups, not iid wells) — LB-realistic.
(5) mechanism: correlation of local-weight deviation with leak-free features + per-band gain.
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
FEATS = {k: d[f'feat_{k}'] for k in list(d['feat_keys'])}
LEAKFREE = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
            'n_eval', 'md_span', 'absdz_mean', 'dz_std']
DIS3 = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn']
ONES = np.ones(K)
WALL = float(np.sqrt(SSE_GAFF_OOF.sum() / NTOT))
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


def pooled(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum() / NTOT))
    return float(np.sqrt(sse[mask].sum() / n[mask].sum()))


def fmat(keys):
    return np.column_stack([FEATS[k] for k in keys]).astype(np.float64)


def standardize(X, tr):
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
    return (X - mu) / sd


def local_weights(X, tr_idx, te_idx, Gtr, k, shrink, w_global):
    Xtr = X[tr_idx]; Wout = np.zeros((len(te_idx), K)); kk = min(k, len(tr_idx))
    for j, i in enumerate(te_idx):
        diff = Xtr - X[i][None, :]
        dist2 = np.einsum('ab,ab->a', diff, diff)
        Gloc = Gtr.sum(0) if kk >= len(tr_idx) else Gtr[np.argpartition(dist2, kk-1)[:kk]].sum(0)
        wl = affine_closed(Gloc)
        Wout[j] = (1-shrink)*w_global + shrink*wl if shrink < 1.0 else wl
    return Wout


def config_oof(keys, k, shrink=1.0):
    X0 = fmat(keys); oof = np.zeros(W); Wout = np.zeros((W, K))
    for te in FOLDS:
        tr = fold != te; tr_idx = np.where(tr)[0]; te_idx = np.where(fold == te)[0]
        X = standardize(X0, tr); wg = affine_closed(G[tr].sum(0))
        Wte = local_weights(X, tr_idx, te_idx, G[tr], k, shrink, wg)
        Wout[te_idx] = Wte; oof[te_idx] = sse_rows(Wte, te_idx)
    return oof, Wout


def nested_oof(candidates):
    oof = np.zeros(W); Wout = np.zeros((W, K)); picks = {}
    for te in FOLDS:
        tr_folds = [f for f in FOLDS if f != te]; tr = fold != te
        best_cfg, best_inner = None, np.inf
        for cfg in candidates:
            keys, k, shrink = cfg
            X0 = fmat(keys); inner_sse = np.zeros(W); im = np.zeros(W, bool)
            for itf in tr_folds:
                inner_tr = tr & (fold != itf); inner_te = fold == itf
                itr = np.where(inner_tr)[0]; ite = np.where(inner_te)[0]
                X = standardize(X0, inner_tr); wg = affine_closed(G[inner_tr].sum(0))
                Wit = local_weights(X, itr, ite, G[inner_tr], k, shrink, wg)
                inner_sse[ite] = sse_rows(Wit, ite); im[ite] = True
            r = np.sqrt(inner_sse[im].sum() / n[im].sum())
            if r < best_inner:
                best_inner, best_cfg = r, cfg
        keys, k, shrink = best_cfg
        X0 = fmat(keys); te_idx = np.where(fold == te)[0]; tr_idx = np.where(tr)[0]
        X = standardize(X0, tr); wg = affine_closed(G[tr].sum(0))
        Wte = local_weights(X, tr_idx, te_idx, G[tr], k, shrink, wg)
        Wout[te_idx] = Wte; oof[te_idx] = sse_rows(Wte, te_idx); picks[te] = best_cfg
    return oof, Wout, picks


def group_boot(sse_new, iters=20000, frac_groups=0.5, seed=0):
    """Draw a random subset of typewell GROUPS (LB-realistic block bootstrap)."""
    rng = np.random.default_rng(seed)
    groups = np.array(sorted(set(grp.tolist())))
    gidx = {g: np.where(grp == g)[0] for g in groups}
    ng = max(1, int(len(groups) * frac_groups))
    dif = np.empty(iters)
    for i in range(iters):
        gs = rng.choice(len(groups), ng, replace=False)
        idx = np.concatenate([gidx[groups[j]] for j in gs])
        dif[i] = (np.sqrt(sse_new[idx].sum()/n[idx].sum())
                  - np.sqrt(SSE_GAFF_OOF[idx].sum()/n[idx].sum()))
    return dict(mean=float(dif.mean()), p_improve=float((dif < 0).mean()),
                p5=float(np.quantile(dif,.05)), p95=float(np.quantile(dif,.95)))


def trimmed(sse_new):
    """Remove the top-T gain wells; does the remainder still beat the wall?"""
    dsse = SSE_GAFF_OOF - sse_new
    order = np.argsort(dsse)[::-1]   # biggest gain first
    out = {}
    for T in [0, 5, 10, 20, 50]:
        drop = set(order[:T].tolist())
        keep = np.array([i for i in range(W) if i not in drop])
        r_new = np.sqrt(sse_new[keep].sum()/n[keep].sum())
        r_wall = np.sqrt(SSE_GAFF_OOF[keep].sum()/n[keep].sum())
        out[T] = (r_new, r_wall, r_new - r_wall)
    return out


def main():
    t0 = time.time()
    print('=' * 96)
    print(f'a2_knn ROBUSTNESS   WALL raw = {WALL:.4f}')
    print('=' * 96)

    # (2) a-priori fixed
    for keys, kn, k, s in [(LEAKFREE,'all8',200,0.8), (LEAKFREE,'all8',200,1.0)]:
        oof, _ = config_oof(keys, k, s)
        print(f'  a-priori FIXED {kn} k={k} shrink={s}: raw OOF = {pooled(oof):.4f}  Δwall={pooled(oof)-WALL:+.4f}')

    # (1) WIDE nested grid (must reject bad k)
    wide = []
    for keys in [LEAKFREE, DIS3, ['spread3'], ['n_eval','md_span','absdz_mean','dz_std']]:
        for k in [20, 30, 50, 100, 150, 200, 300, 400, 600]:
            for s in [1.0, 0.6]:
                wide.append((keys, k, s))
    print(f'\n[1] WIDE nested grid ({len(wide)} candidates incl. bad k=20/30/600, geom-only, spread-only)')
    oof_w, W_w, picks = nested_oof(wide)
    print(f'   WIDE-nested honest raw OOF = {pooled(oof_w):.4f}   Δwall={pooled(oof_w)-WALL:+.4f}')
    print('   picks (k,shrink):', {f: (c[1], c[2]) for f, c in picks.items()})
    print('   pick subsets:', {f: ('all8' if c[0]==LEAKFREE else 'dis3' if c[0]==DIS3 else c[0][0]) for f, c in picks.items()})

    # pick winners for deep tests
    winners = {
        'FIXED all8 k=200 s0.8': config_oof(LEAKFREE, 200, 0.8)[0],
        'WIDE-nested honest':    oof_w,
    }
    for tag, oof in winners.items():
        print('\n' + '-' * 88)
        print(f'{tag}:  raw OOF = {pooled(oof):.4f}  Δwall={pooled(oof)-WALL:+.4f}')
        # (3) trimmed thin-tail
        tr = trimmed(oof)
        print('   TRIMMED (remove top-T gain wells): does remainder still beat wall?')
        for T, (rn, rw, dd) in tr.items():
            flag = 'BEAT' if dd < 0 else 'lose'
            print(f'      drop top-{T:2d}: new={rn:.4f} wall={rw:.4f} Δ={dd:+.4f}  [{flag}]')
        # (4) group bootstrap
        gb = group_boot(oof, frac_groups=0.5)
        gb3 = group_boot(oof, frac_groups=0.3)
        print(f'   GROUP-boot(50% groups): mean={gb["mean"]:+.4f} P(improve)={gb["p_improve"]*100:.0f}% [p5 {gb["p5"]:+.3f}, p95 {gb["p95"]:+.3f}]')
        print(f'   GROUP-boot(30% groups): mean={gb3["mean"]:+.4f} P(improve)={gb3["p_improve"]*100:.0f}% [p5 {gb3["p5"]:+.3f}, p95 {gb3["p95"]:+.3f}]')

    # (5) mechanism: does local weight deviation correlate with leak-free features?
    print('\n' + '=' * 96)
    print('[5] MECHANISM — local-weight deviation vs leak-free features (fixed all8 k=200 s1.0)')
    _, Wm = config_oof(LEAKFREE, 200, 1.0)
    dev = Wm - W_GAFF_OOF                 # per-well weight deviation from wall
    dev_mag = np.linalg.norm(dev[:, :3], axis=1)
    for fk in LEAKFREE:
        c = np.corrcoef(FEATS[fk], dev_mag)[0, 1]
        print(f'   corr(|Δw|, {fk:12s}) = {c:+.3f}')
    # per-band net gain (where does the win come from?)
    print('\n   per-difficulty-band net gain (wall_sse - local_sse):')
    oof_f, _ = config_oof(LEAKFREE, 200, 0.8)
    bands = [('easy<6', diff_w < 6), ('6-9', (diff_w>=6)&(diff_w<9)),
             ('9-14', (diff_w>=9)&(diff_w<14)), ('14-22', (diff_w>=14)&(diff_w<22)),
             ('div>22', diff_w>=22)]
    for nm, m in bands:
        g_wall = np.sqrt(SSE_GAFF_OOF[m].sum()/n[m].sum())
        g_loc = np.sqrt(oof_f[m].sum()/n[m].sum())
        net = SSE_GAFF_OOF[m].sum() - oof_f[m].sum()
        print(f'      {nm:8s} nwells={m.sum():3d}  wall={g_wall:6.3f} local={g_loc:6.3f} Δ={g_loc-g_wall:+.4f}  netSSE={net:+.0f}')

    print(f'\n({time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
