"""
exp169 Blend A — 「CV 最小」ブレンド(exp041 の後継: パーツを最良に差し替え)。

exp041 = per-well 学習 affine combiner: pred = last + a·d_sel + b·d_uk
       = affine{pers, sel, uk}(w_pers=1-a-b)。global lin2 8.5676 / 学習 tw-OOF 8.396 / LB 8.907。
ここでは同じアーキを **upgraded parts**(exp160 base/combined、exp166 selector、exp117≈exp029 UK、beam)で
再構築し、honest 773 の OOF pooled を測る。CV を最小化する方向(UK に寄りやすい=CV<LB のトレードは README で議論)。

アーキ(exp041 準拠):
  anchor = pers(=last)。free arms = subset\{pers}。
  per-well oracle affine 重み(Σw=1, box)→ GBDT(leak-free 特徴 → free 重み)→ global へ λ 縮小 → OOF。
全て per_well6.csv の残差 Gram + leak-free moment 特徴だけで完結(PF 再実行ゼロ)。

  EXP/exp008/.venv/bin/python EXP/exp169/blendA_mincv.py
"""
import os
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import blend_lib6 as L

HERE = os.path.dirname(os.path.abspath(__file__))
GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)
LAMBDAS = [0.0, 0.2, 0.3, 0.5, 0.7, 1.0]
BOX = (-0.5, 1.5)


def leakfree_feature_matrix(D):
    """leak-free 特徴行列 (W,F) と名前。dis/sdis(全ペア) + dm/dam/ds(全 arm)。"""
    F = L.leakfree_features(D)
    df = D['df']
    cols = {}
    for k, v in F.items():
        cols[k] = v
    for a in L.ARMS:
        cols[f'dm_{a}'] = df[f'dm_{a}'].values
        cols[f'dam_{a}'] = df[f'dam_{a}'].values
        cols[f'ds_{a}'] = df[f'ds_{a}'].values
    cols['z_span'] = D['z_span']
    names = list(cols.keys())
    X = np.stack([cols[k] for k in names], axis=1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


def global_affine_free(D, idx_all, anchor, lo=BOX[0], hi=BOX[1]):
    """subset の global affine 重み(box)を返す。"""
    w = L.global_affine(D['G'], subset=idx_all, lo=lo, hi=hi)
    return w


def oracle_free_weights(D, idx_all, anchor):
    """per-well oracle affine 重み(W,NA)。"""
    Wt, _ = L.oracle_affine(D, idx_all, lo=BOX[0], hi=BOX[1])
    return Wt


def eval_learned(D, subset, X, fold, lam):
    """exp041 型 OOF: fold ごとに global 再fit + GBDT(free 重み) 学習 → 縮小 → per-well SSE。"""
    G, n = D['G'], D['n']
    idx_all = [L.IDX[a] for a in subset]
    anchor = L.IDX['pers']
    free = [i for i in idx_all if i != anchor]
    Worc = oracle_free_weights(D, idx_all, anchor)           # (W,NA) truth-based target
    Wpred = np.zeros((D['W'], L.NA))
    for te in sorted(set(fold.tolist())):
        tr = fold != te; teM = fold == te
        wg = global_affine_free(sub_D(D, tr), idx_all, anchor)  # global on train fold
        for i in free:
            m = HistGradientBoostingRegressor(**GBDT_KW).fit(X[tr], Worc[tr, i], sample_weight=n[tr])
            pred = m.predict(X[teM])
            Wpred[teM, i] = wg[i] + lam * (pred - wg[i])
        Wpred[teM, anchor] = 1.0 - Wpred[teM][:, free].sum(axis=1)
    sse = L.well_sse(G, Wpred)
    return float(np.sqrt(sse.sum() / n.sum())), sse, Wpred


def sub_D(D, mask):
    """train-fold 部分集合の軽い view(global_affine 用に G,n だけ)。"""
    return dict(G=D['G'][mask], n=D['n'][mask], W=int(mask.sum()))


def eval_global_oof(D, subset, fold):
    """fold ごとに global affine を再fit した OOF(学習なし基準)。"""
    G, n = D['G'], D['n']
    idx_all = [L.IDX[a] for a in subset]
    sse = np.zeros(D['W'])
    for te in sorted(set(fold.tolist())):
        tr = fold != te; teM = fold == te
        wg = L.global_affine(G[tr], subset=idx_all, lo=BOX[0], hi=BOX[1])
        sse[teM] = L.well_sse(G[teM], wg)
    return float(np.sqrt(sse.sum() / n.sum())), sse


def boot_pgain(sse_a, sse_b, n, groups, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups.tolist())))
    gidx = {g: np.where(groups == g)[0] for g in uniq}
    wins = 0; diffs = []
    for _ in range(n_boot):
        gs = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([gidx[g] for g in gs])
        ra = np.sqrt(sse_a[idx].sum() / n[idx].sum()); rb = np.sqrt(sse_b[idx].sum() / n[idx].sum())
        diffs.append(ra - rb); wins += (ra < rb)
    return wins / n_boot, np.percentile(diffs, [2.5, 97.5])


SUBSETS = {
    'pers+selector+uk (exp041-analog)':        ['pers', 'selector', 'uk'],
    'pers+base+uk':                            ['pers', 'base', 'uk'],
    'pers+combined+uk':                        ['pers', 'combined', 'uk'],
    'pers+base+combined+beam+uk':              ['pers', 'base', 'combined', 'beam', 'uk'],
    'pers+selector+beam+uk':                   ['pers', 'selector', 'beam', 'uk'],
    'ALL6':                                    list(L.ARMS),
}


def main():
    D = L.load()
    G, n = D['G'], D['n']
    X, names = leakfree_feature_matrix(D)
    print(f'wells={D["W"]}  pts={D["Ntot"]}  n_leakfree_feats={len(names)}')
    print(f'\nsingle arms:  ' + '  '.join(f'{a}={L.arm_pooled(G, n, L.IDX[a]):.3f}' for a in L.ARMS))
    print(f'PF-blend(exp168 2-blend) = {L.pfblend_pooled(D):.4f}')

    folds = {k: L.make_folds(D, k) for k in ('well', 'tw', 'bank')}
    groups = D['group']

    print('\n== global affine (fixed weights, box[-0.5,1.5]) — in-sample & OOF ==')
    for name, sub in SUBSETS.items():
        w = L.global_affine(G, subset=sub, lo=BOX[0], hi=BOX[1])
        insample = L.pooled(G, n, w)
        oof_tw, _ = eval_global_oof(D, sub, folds['tw'])
        ws = ' '.join(f'{a}:{w[L.IDX[a]]:+.2f}' for a in sub)
        print(f'  {name:34s} in={insample:.4f} twOOF={oof_tw:.4f}   [{ws}]')

    print('\n== learned per-well combiner (exp041 arch, upgraded parts) — tw-fold OOF, λ sweep ==')
    for name, sub in [('pers+base+combined+beam+uk', ['pers', 'base', 'combined', 'beam', 'uk']),
                      ('pers+selector+uk (exp041-analog)', ['pers', 'selector', 'uk']),
                      ('ALL6', list(L.ARMS))]:
        _, oco = L.oracle_affine(D, sub, lo=BOX[0], hi=BOX[1])
        print(f'\n  [{name}]  per-well oracle affine 天井 = {oco:.4f}')
        gl_tw, gl_sse = eval_global_oof(D, sub, folds['tw'])
        best = (9e9, None, None)
        for lam in LAMBDAS:
            r, sse, _ = eval_learned(D, sub, X, folds['tw'], lam)
            pg, ci = boot_pgain(sse, gl_sse, n, groups)
            tag = ''
            if r < best[0]:
                best = (r, lam, sse); tag = ' <-'
            print(f'    λ={lam:.1f}  twOOF={r:.4f}  Δvs global({gl_tw:.4f})={r - gl_tw:+.4f}  '
                  f'P(gain vs global)={pg:.2f}  CI[{ci[0]:+.3f},{ci[1]:+.3f}]{tag}')
        # vs PF-blend
        pf_sse = L.well_sse(G, L.pfblend_weights(D))
        pg, ci = boot_pgain(best[2], pf_sse, n, groups)
        print(f'    best λ={best[1]} twOOF={best[0]:.4f}  vs PF-blend({L.pfblend_pooled(D):.4f}): '
              f'Δ={best[0] - L.pfblend_pooled(D):+.4f} P(gain)={pg:.2f}')
        # easy-harm (base<8 井) : min-CV ブレンドが易井を UK 側へ引いて悪化させるか
        br = L.arm_well_rmse(G, n, L.IDX['base'])
        em = br < 8.0
        eh_vs_base = (np.sqrt(best[2][em].sum() / n[em].sum())
                      - np.sqrt(G[em, L.IDX['base'], L.IDX['base']].sum() / n[em].sum()))
        eh_vs_pf = (np.sqrt(best[2][em].sum() / n[em].sum())
                    - np.sqrt(pf_sse[em].sum() / n[em].sum()))
        print(f'    easy(<8, {int(em.sum())}井) harm vs base={eh_vs_base:+.3f} vs PF-blend={eh_vs_pf:+.3f}  '
              f'(min-CV は易井を犠牲にしうる=転移リスク)')


if __name__ == '__main__':
    main()
