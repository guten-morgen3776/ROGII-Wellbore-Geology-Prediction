"""
exp194 Phase 1 — headroom(天井)分析。

per-well ブレンドが global 固定ブレンド(exp178 balanced)をどれだけ改善しうるかの上限を測る。
これが小さければ「per-well の価値は raw CV でなく downside 保護」(exp168 の結論)、
大きければ学習 gate に旨味がある。全て raw Gram(wᵀGw, projection 前)。

- 天井は per-well oracle(各井 truth で最適重み)= in-sample 過学習の絶対上限。
- 実際に学習 gate が届く現実的上限はこれより遥かに低い(oracle は 4 自由度/井 を fit)。
- gain 集中(thin-tail): oracle 改善 dSSE の上位 N 井シェア。集中していれば LB 非転移リスク大。
"""
import os, sys
import numpy as np
import pandas as pd
import lib194 as L

D = L.load()
G, n, wid, fold = D['G'], D['n'], D['wid'], D['fold']
W, N = D['W'], D['Ntot']
FOLDS = sorted(set(fold.tolist()))


def rmse(sse):
    return float(np.sqrt(sse.sum() / N))


def report(tag, w):
    _, sse = L.pooled_rmse(G, n, w)
    print(f'  {tag:40s} rawCV={rmse(sse):.4f}')
    return sse


def main():
    print('=' * 78)
    print('exp194 Phase1 — per-well ブレンド headroom(raw Gram, projection 前)')
    print('=' * 78)

    # --- single arms ---
    print('\n[single arms]')
    for i, a in enumerate(L.ARM):
        e = np.zeros(L.K); e[i] = 1.0
        report(a, e)

    # --- global 固定ブレンド ---
    print('\n[global fixed blends]')
    sse_bal = report('exp178 balanced (0.374/0.418/0.308/-0.10)', L.W_BALANCED)
    Gsum = G.sum(axis=0)
    w_cvx = np.zeros(L.K); w_cvx[:3] = L.simplex_qp(Gsum[:3, :3])   # 凸(実3アーム, ≥0)
    report('global optimal convex (3-arm, >=0)', w_cvx)
    w_aff = L.affine_qp(Gsum)                                        # affine(4アーム, Σ=1, box)
    sse_gaff = report(f'global optimal affine  w={w_aff.round(3)}', w_aff)

    # --- global affine の 5-fold OOF(leak-free deployable baseline)---
    oof_g = np.zeros(W)
    for te in FOLDS:
        tr = fold != te
        w = L.affine_qp(G[tr].sum(axis=0))
        oof_g[fold == te] = np.einsum('a,wab,b->w', w, G[fold == te], w)
    print(f'  {"global affine 5-fold OOF (honest)":40s} rawCV={rmse(oof_g):.4f}')

    # --- per-well oracle 天井 ---
    print('\n[per-well oracle ceilings (in-sample, 過学習上限)]')
    # convex per-well(実3アーム)
    Wcvx = np.zeros((W, L.K))
    for i in range(W):
        Wcvx[i, :3] = L.simplex_qp(G[i][:3, :3])
    sse_ocvx = np.einsum('wa,wab,wb->w', Wcvx, G, Wcvx)
    print(f'  {"oracle per-well convex":40s} rawCV={rmse(sse_ocvx):.4f}')
    # affine per-well(box)
    Waff = np.zeros((W, L.K))
    for i in range(W):
        Waff[i] = L.affine_qp(G[i])
    sse_oaff = np.einsum('wa,wab,wb->w', Waff, G, Waff)
    print(f'  {"oracle per-well affine (box)":40s} rawCV={rmse(sse_oaff):.4f}')
    # best-single-arm routing(実3アーム)
    diag = np.stack([G[:, a, a] for a in L.REAL], axis=1)
    best = diag.argmin(axis=1)
    sse_route = diag[np.arange(W), best]
    print(f'  {"oracle best-single-arm routing (3)":40s} rawCV={rmse(sse_route):.4f}')

    # --- headroom & thin-tail(oracle affine vs global affine)---
    print('\n[headroom: oracle affine が global affine を上回る分と、その集中度]')
    dsse = sse_gaff - sse_oaff                     # per-well gain(>=0)
    tot = dsse.sum()
    print(f'  global affine rawCV={rmse(sse_gaff):.4f} -> oracle affine rawCV={rmse(sse_oaff):.4f}'
          f'  (Δ={rmse(sse_oaff)-rmse(sse_gaff):+.4f})')
    order = np.argsort(dsse)[::-1]
    for k in [10, 25, 50, 100]:
        print(f'    改善 dSSE 上位{k:4d}井 = 全 gain の {dsse[order[:k]].sum()/tot*100:5.1f}%')
    print(f'    gain>0 井={int((dsse>1e-6).sum())} / {W}  (残りは global で既に最適)')

    # --- projection 込みの実測(操作点)---
    print('\n[+projection deg4/raw_w0.30 実測 CV(非線形, 1回適用)]')
    for tag, w in [('exp178 balanced', L.W_BALANCED),
                   ('global optimal affine', w_aff),
                   ('oracle per-well affine (in-sample天井)', Waff)]:
        cv, _ = L.project_cv(D, w)
        print(f'  {tag:40s} projCV={cv:.4f}')

    np.savez(os.path.join(L.HERE, 'ceilings.npz'),
             w_balanced=L.W_BALANCED, w_gaff=w_aff, W_ocvx=Wcvx, W_oaff=Waff,
             sse_bal=sse_bal, sse_gaff=sse_gaff, sse_oaff=sse_oaff, sse_route=sse_route,
             oof_gaff=oof_g, best_route=best, wid=wid, fold=fold)
    print('\nsaved ceilings.npz')


if __name__ == '__main__':
    main()
