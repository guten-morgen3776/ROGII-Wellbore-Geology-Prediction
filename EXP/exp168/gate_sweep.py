"""
exp168 Phase 2b — easy-harm ↔ ALL-improvement フロンティアを描き、
ユーザ原則(易井 no-harm + 崩壊軽減)に最適な leak-free gate を選ぶ。

探索する gate 族(全て fold で train/holdout 分離=leak-free):
  (F1) base-default + combined-only rescue 連続ゲート
        w_comb = clip(alpha*(z_dis_bc - tau), 0, wmax), w_base = 1-w_comb
        → kde を一切使わない最も安全な rescue。alpha,tau,wmax を train で fit。
  (F2) base-default + combined&kde rescue(kde は extreme のみ): 2 連続ゲート
  (F3) 多項ロジット gate(一般形・学習可能): w=softmax(Θ·x), x=leak-free 特徴,
        Θ を train で fit(全 routing を 1 つに一般化)。
  (F4) easy-lock フロンティア: F1/F3 を「易井 base 固定」threshold で掃引し
        (easy_harm, ALL) の曲線を描く。
比較基準: base / 各単一 arm / global 固定ブレンド(OOF)。
"""
import os
import numpy as np
import blend_lib as B
from scipy.optimize import minimize

D = B.load()
G, n, fold = D['G'], D['n'], D['fold']
W, N = D['W'], int(D['n'].sum())
FOLDS = sorted(set(fold.tolist()))
base_w = B.arm_well_rmse(G, n, 0)
feats = B.leakfree_features(D)


def _z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


# leak-free 特徴行列(deploy 時に予測から計算可能なものだけ)
X = np.stack([np.ones(W),
              _z(feats['dis_base_combined']),
              _z(feats['spread4']),
              _z(feats['dis_base_kde']),
              _z(feats['dis_base_t8'])], axis=1)   # (W,5)
FEATN = ['1', 'dis_bc', 'spread4', 'dis_bk', 'dis_bt']


def strata(sse):
    b = lambda m: float(np.sqrt(sse[m].sum() / n[m].sum()))
    return dict(easy=b(base_w < 8),
                m812=b((base_w >= 8) & (base_w < 12)),
                m1218=b((base_w >= 12) & (base_w < 18)),
                m1830=b((base_w >= 18) & (base_w < 30)),
                div=b(base_w >= 30), ALL=float(np.sqrt(sse.sum() / N)))


BASE = strata(G[:, 0, 0])
GLOB_W, _ = B.global_blend(G, n)


def report(tag, sse):
    s = strata(sse)
    harm = s['easy'] - BASE['easy']
    print(f'  {tag:42s} ALL={s["ALL"]:.4f}  easy={s["easy"]:.3f}(harm{harm:+.3f})  '
          f'8-12={s["m812"]:.2f} 12-18={s["m1218"]:.2f} 18-30={s["m1830"]:.2f} div={s["div"]:.2f}')
    return s['ALL'], harm


# ---------------------------------------------------------------- (F1) combined-only rescue
def f1_oof(params_grid):
    """w_comb=clip(a*(z-tau),0,wmax). a,tau,wmax を train で fit, holdout 評価。"""
    z_all = _z(feats['dis_base_combined'])
    oof = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        ztr = z_all[tr]; Gtr = G[tr]
        best = (np.inf, None)
        for a in params_grid['alpha']:
            for tau in params_grid['tau']:
                for wmax in params_grid['wmax']:
                    wc = np.clip(a * (ztr - tau), 0, wmax)
                    w = np.zeros((tr.sum(), B.NPF)); w[:, 0] = 1 - wc; w[:, 2] = wc
                    sse = B.well_sse(Gtr, w).sum()
                    if sse < best[0]:
                        best = (sse, (a, tau, wmax))
        a, tau, wmax = best[1]
        zte = z_all[tem]; wc = np.clip(a * (zte - tau), 0, wmax)
        w = np.zeros((tem.sum(), B.NPF)); w[:, 0] = 1 - wc; w[:, 2] = wc
        oof[tem] = B.well_sse(G[tem], w)
    return oof


# ---------------------------------------------------------------- (F2) combined + kde rescue
def f2_oof(grid):
    """w_comb=clip(ac*(zbc-tc),0,wc), w_kde=clip(ak*(zsp-tk),0,wk), w_base=残り(>=0)。"""
    zbc = _z(feats['dis_base_combined']); zsp = _z(feats['spread4'])
    oof = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        Gtr = G[tr]
        best = (np.inf, None)
        for ac in grid['ac']:
            for tc in grid['tc']:
                for wc in grid['wc']:
                    wcomb = np.clip(ac * (zbc[tr] - tc), 0, wc)
                    for ak in grid['ak']:
                        for tk in grid['tk']:
                            for wk in grid['wk']:
                                wkde = np.clip(ak * (zsp[tr] - tk), 0, wk)
                                wb = 1 - wcomb - wkde
                                bad = wb < 0
                                wb2 = np.where(bad, 0, wb)
                                s = wcomb + wkde
                                wcomb2 = np.where(bad, wcomb / s, wcomb)
                                wkde2 = np.where(bad, wkde / s, wkde)
                                w = np.zeros((tr.sum(), B.NPF))
                                w[:, 0] = wb2; w[:, 2] = wcomb2; w[:, 3] = wkde2
                                sse = B.well_sse(Gtr, w).sum()
                                if sse < best[0]:
                                    best = (sse, (ac, tc, wc, ak, tk, wk))
        ac, tc, wc, ak, tk, wk = best[1]
        wcomb = np.clip(ac * (zbc[tem] - tc), 0, wc)
        wkde = np.clip(ak * (zsp[tem] - tk), 0, wk)
        wb = 1 - wcomb - wkde; bad = wb < 0; s = wcomb + wkde
        w = np.zeros((tem.sum(), B.NPF))
        w[:, 0] = np.where(bad, 0, wb)
        w[:, 2] = np.where(bad, wcomb / s, wcomb)
        w[:, 3] = np.where(bad, wkde / s, wkde)
        oof[tem] = B.well_sse(G[tem], w)
    return oof, best[1]


# ---------------------------------------------------------------- (F3) 多項ロジット gate
def softmax_rows(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    e = np.exp(Z); return e / e.sum(axis=1, keepdims=True)


def f3_oof(l2=1.0):
    """w=softmax(X Θ), Θ:(5,4)。train で pooled SSE + l2 を最小化, holdout 評価。"""
    oof = np.zeros(W)
    Thetas = []
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        Xtr, Gtr = X[tr], G[tr]

        def obj(p):
            Th = p.reshape(5, B.NPF)
            w = softmax_rows(Xtr @ Th)
            return B.well_sse(Gtr, w).sum() / 1e6 + l2 * (Th[1:] ** 2).sum() / 1e3
        p0 = np.zeros(5 * B.NPF)
        r = minimize(obj, p0, method='L-BFGS-B', options={'maxiter': 2000})
        Th = r.x.reshape(5, B.NPF); Thetas.append(Th)
        w = softmax_rows(X[tem] @ Th)
        oof[tem] = B.well_sse(G[tem], w)
    return oof, Thetas


def main():
    print('=' * 96)
    print('exp168 Phase2b — easy-harm ↔ ALL フロンティア (leak-free 5-fold OOF)')
    print('=' * 96)
    print(f'\n基準:')
    report('base (易井最適=harm定義0)', G[:, 0, 0])
    for a, nm in [(1, 't8'), (2, 'combined'), (3, 'kde')]:
        w = np.zeros(B.NPF); w[a] = 1; report(f'single {nm}', B.well_sse(G, w))
    report('global固定blend (in-sample, 原則違反)', B.well_sse(G, GLOB_W))

    print('\n[F1] base-default + combined-only rescue (kde不使用=最安全)')
    g = dict(alpha=[0.1, 0.2, 0.3, 0.5, 0.8, 1.2], tau=[0.0, 0.5, 1.0, 1.5, 2.0],
             wmax=[0.3, 0.5, 0.7, 1.0])
    report('F1 combined-rescue', f1_oof(g))

    print('\n[F2] base-default + combined&kde rescue (kde は spread4 extreme のみ)')
    g2 = dict(ac=[0.2, 0.4, 0.7], tc=[0.5, 1.0, 1.5], wc=[0.5, 0.8],
              ak=[0.2, 0.5], tk=[1.5, 2.5], wk=[0.3, 0.5])
    sse2, p2 = f2_oof(g2)
    report('F2 comb+kde rescue', sse2)
    print(f'      最終fold params (ac,tc,wc,ak,tk,wk)={tuple(round(float(x),2) for x in p2)}')

    print('\n[F3] 多項ロジット gate (一般学習形, leak-free 特徴)')
    for l2 in [0.3, 1.0, 3.0, 10.0]:
        sse3, Th = f3_oof(l2)
        report(f'F3 logit l2={l2}', sse3)

    print('\n[F4] easy-lock フロンティア: F1 を「easy(base自己一致が高い)を base 固定」せず'
          '\n      alpha を上げて rescue を強める掃引で (easy_harm, ALL) を描く')
    for a in [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]:
        g1 = dict(alpha=[a], tau=[1.0], wmax=[1.0])
        ALL, harm = report(f'F1 alpha={a} tau=1.0', f1_oof(g1))


if __name__ == '__main__':
    main()
