"""exp221 — blend_lib11 非依存の独立再現。
per_well11.csv から Gram を組み直し、exp219 winner(UK 救済)と exp221(exp195 救済)の
honest tw-OOF を独立コードで計算 → 9.3519 / 9.2378 を再現するか検証。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff',
        'selector_decorr', 'cseg', 'selector_cseg', 'k16']
IDX = {a: i for i, a in enumerate(ARMS)}
NA = len(ARMS)


def main():
    df = pd.read_csv(os.path.join(HERE, 'per_well11.csv'))
    W = len(df); n = df['n'].values.astype(np.float64)
    G = np.zeros((W, NA, NA))
    for i in range(NA):
        for j in range(i, NA):
            v = df[f'g_{i}_{j}'].values.astype(np.float64)
            G[:, i, j] = v; G[:, j, i] = v
    N = n.sum()

    # tw-group fold(独立に構築)
    grp = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv'))[['wid', 'typewell_group']]
    gmap = dict(zip(grp.wid.astype(str), grp.typewell_group.fillna(-1).astype(int)))
    gv = np.array([gmap.get(str(w), -1) for w in df.wid])
    groups = sorted(set(int(x) for x in gv))
    gfold = {gg: i % 5 for i, gg in enumerate(groups)}
    folds = np.array([gfold[int(x)] for x in gv])

    # arm vectors(独立に定義)
    def onehot(a):
        w = np.zeros(NA); w[IDX[a]] = 1.0; return w
    decorr = np.zeros(NA); decorr[IDX['base']] = 0.65; decorr[IDX['stiff']] = 0.35
    anchor = 0.65 * onehot('selector_decorr') + 0.35 * onehot('cseg')
    # gate 信号 dis(decorr,combined) = sqrt(dᵀGd/n), d=decorr-combined
    d = decorr - onehot('combined')
    Dab = np.einsum('a,wab,b->w', d, G, d)
    sig = np.sqrt(np.maximum(Dab, 0) / np.maximum(n, 1))

    def rescue_oof(rescue_w, tau=1.0, alpha=1.0):
        sse = np.zeros(W); gall = np.zeros(W)
        for te in sorted(set(folds.tolist())):
            tr = folds != te; teM = folds == te
            mu = sig[tr].mean(); sd = sig[tr].std() + 1e-9
            z = (sig[teM] - mu) / sd; g = np.clip(alpha * (z - tau), 0, 1)
            Wt = (1 - g)[:, None] * anchor[None, :] + g[:, None] * rescue_w[None, :]
            sse[teM] = np.einsum('wa,wab,wb->w', Wt, G[teM], Wt); gall[teM] = g
        return float(np.sqrt(sse.sum() / N)), sse, gall

    # 集計健全性
    pers_pooled = float(np.sqrt(G[:, IDX['pers'], IDX['pers']].sum() / N))
    k16_pooled = float(np.sqrt(G[:, IDX['k16'], IDX['k16']].sum() / N))
    print(f'flat persistence pooled = {pers_pooled:.4f}  (expect 15.9099)')
    print(f'k16 standalone pooled   = {k16_pooled:.4f}  (expect 9.7766)')

    uk_cv, sse_uk, g_uk = rescue_oof(onehot('uk'))
    k16_cv, sse_k, g_k = rescue_oof(onehot('k16'))
    print(f'\nexp219 winner (UK rescue)  = {uk_cv:.4f}  (expect 9.3519, #fire={(g_uk>0).sum()})')
    print(f'exp221 (exp195 rescue)     = {k16_cv:.4f}  (expect 9.2378)  Δ={k16_cv-uk_cv:+.4f}')

    # 独立 bootstrap(well)
    rng = np.random.default_rng(0); B = 2000; deltas = np.empty(B)
    for b in range(B):
        sel = rng.integers(0, W, W); nn = n[sel].sum()
        deltas[b] = np.sqrt(sse_k[sel].sum() / nn) - np.sqrt(sse_uk[sel].sum() / nn)
    print(f'bootstrap(well) Δmean={deltas.mean():+.4f} P(改善)={(deltas<0).mean():.3f} '
          f'p95={np.percentile(deltas,95):+.4f}')

    ok = (abs(pers_pooled - 15.9099) < 1e-3 and abs(k16_pooled - 9.7766) < 3e-3 and
          abs(uk_cv - 9.3519) < 2e-3 and abs(k16_cv - 9.2378) < 2e-3)
    print('\n' + ('✅ 独立再現 PASS' if ok else '❌ MISMATCH'))
    assert ok


if __name__ == '__main__':
    main()
