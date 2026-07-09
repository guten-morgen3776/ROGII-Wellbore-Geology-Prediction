"""
exp213 — 5アーム多様性ブレンド harness。

exp209(★LB 7.773, team 最良)の 3アーム `pf(exp169C) ⊕ hgb(exp202) ⊕ cnn(exp176)` を拡張:
  - pf アーム: exp169C → **exp211 winner**(selector_decorr anchor + 崩壊井 UK 救済, honest CV 9.571)。
  - **warp アーム新設**: exp207_raw(純GR WARP U2Net 100ep, honest CV 11.31, LB 9.422)。異手法脱相関。

exp178 の per-well 残差 Gram + exp094 projection + anchored-corr LB モデルを 5アームに流用
(BL.ARM_NAMES を monkeypatch)。private marginal = 各アームの honest 773 CV(=private 期待, 鉄則)。

  EXP/exp008/.venv/bin/python EXP/exp213/blend213.py --pf exp211   # 本番(要 oof_pf_arms.npz)
  EXP/exp008/.venv/bin/python EXP/exp213/blend213.py --pf exp169c  # harness 検証(exp209 再現)
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp178'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp094'))
import blend178 as BL          # build_gram / cv_of / eval_point / load_geom（ARM_NAMES 依存）
import calib178 as CAL         # corr_and_cv / model_rmse
import lb_estimate as LBE      # exp175 reconstruction（KL/boot/mcmc LB）
import postproc                # noqa: F401  (BL.eval_point 内で使用)

ARM_NAMES = ['pf', 'hgb', 'cnn', 'warp', 'pers']
BL.ARM_NAMES = ARM_NAMES       # ★monkeypatch: build_gram/eval_point を 5アームに

ARMS178 = os.path.join(ROOT, 'EXP', 'exp178', 'arms178.npz')
HGB202 = os.path.join(ROOT, 'EXP', 'exp202', 'oof_aug_top50.npz')
WARP207 = os.path.join(ROOT, 'EXP', 'exp207', 'oof_raw.npz')
PF211 = os.path.join(HERE, 'oof_pf_arms.npz')

# projection(exp094): exp209 と同一 deg4 / raw_w0.30
PROJ = dict(project=True, deg=4, raw_w=0.30)

# ---- LB anchor ----------------------------------------------------------------
# public marginal（観測 LB）。pf(exp211 winner)= ★実測 8.271(standalone 提出済, PF系最良, LB−CV=−1.30 favorable)。
LB_PUB = dict(pf=8.271, hgb=8.139, cnn=9.107, warp=9.422, pers=15.883)
LB_PUB_PF_UNMEASURED = False   # exp211 winner は提出済(LB 8.271)。
# private marginal = 各アームの honest 773 CV(assemble 後に Gram diag から自動設定; 下は既定表示用)
LB_PRIV_HINT = dict(pf=9.571, hgb=8.354, cnn=9.259, warp=11.309, pers=15.910)


def assemble(pf_source='exp211'):
    """5アーム(pf/hgb/cnn/warp/pers)を exp034 canonical 順 per-point delta で整列。"""
    z178 = np.load(ARMS178, allow_pickle=True)
    well = z178['well'].astype(str)
    target = z178['target'].astype(np.float64)
    N = len(well)

    # pf arm
    if pf_source == 'exp211':
        if not os.path.exists(PF211):
            raise FileNotFoundError(f'{PF211} 未生成。build_pf_oof.py --workers 8 → --assemble を先に。')
        zpf = np.load(PF211, allow_pickle=True)
        assert np.array_equal(zpf['well'].astype(str), well), 'pf211 well 順が exp034 と不一致'
        pf = zpf['winner211'].astype(np.float64)
    elif pf_source == 'exp169c':
        pf = z178['pf'].astype(np.float64)   # 検証用(exp209 の pf)
    else:
        raise ValueError(pf_source)

    # hgb arm = exp202(exp195 特徴 aug_top50)
    hgb = np.load(HGB202)['d_sub1'].astype(np.float64)
    assert len(hgb) == N

    # cnn arm = exp176 r31(arms178 に整列済)
    cnn = z178['cnn'].astype(np.float64)

    # warp arm = exp207_raw(純GR WARP)。delta = (pred - true) + target = pred - last。
    zw = np.load(WARP207, allow_pickle=True)
    w207 = np.repeat(zw['wid'].astype(str), zw['n'])
    assert np.array_equal(w207, well), 'exp207 well 順が exp034 と不一致'
    warp = (zw['pred'].astype(np.float64) - zw['true'].astype(np.float64)) + target

    pers = np.zeros(N, np.float64)
    arms = dict(pf=pf, hgb=hgb, cnn=cnn, warp=warp, pers=pers)
    return dict(well=well, target=target, arms=arms)


def context(pf_source='exp211'):
    """Gram / corr / geom / LB anchor / LBE recon をまとめて返す(スクリプト間で共有)。"""
    A = assemble(pf_source)
    G, n, wid = BL.build_gram(A)
    cv, rho, C = CAL.corr_and_cv(G, n)
    geom = BL.load_geom(A['well'])
    R, boot = LBE.load_recon()
    # private marginal = honest CV(鉄則: honest 773 CV = private 期待)
    mpriv = cv.copy()
    mpub = np.array([LB_PUB[a] for a in ARM_NAMES])
    return dict(A=A, G=G, n=n, wid=wid, cv=cv, rho=rho, C=C, geom=geom,
                R=R, boot=boot, mpub=mpub, mpriv=mpriv)


def rmse(x, tgt):
    return float(np.sqrt(np.mean((x - tgt) ** 2)))


def eval_w(ctx, w, project=True):
    """重み w(5,)の per-point ブレンド → projection → CV + est LB。"""
    A = ctx['A']
    res = BL.eval_point(A, w, geom=ctx['geom'], project=project, deg=PROJ['deg'],
                        raw_w=PROJ['raw_w'], R=ctx['R'], boot=ctx['boot'])
    cr = BL.cv_of(ctx['G'], ctx['n'], w)[0]
    dproj = res['cv'] - cr
    lpub = CAL.model_rmse(w, ctx['mpub'], ctx['rho'])
    lpriv = CAL.model_rmse(w, ctx['mpriv'], ctx['rho'])
    return dict(w=list(np.asarray(w, float)), cv_raw=cr, cv_proj=res['cv'], dproj=dproj,
                pub_raw=lpub, pub_proj=lpub + dproj, priv_raw=lpriv, priv_proj=lpriv + dproj,
                est=res['est'])


def eval_perwell(ctx, W_by_well, project=True):
    """per-well 重み行列 W_by_well(W,NA)を per-point に展開 → ブレンド → projection → CV。
    ctx['wid'] は build_gram の factorize 順(= exp034 の well 初出順)= geom['well'] の well 順と一致。"""
    A = ctx['A']
    well = A['well']
    # map wid(per-well order) → per-point weight
    widx = {w: i for i, w in enumerate(ctx['wid'])}
    codes = np.array([widx[w] for w in well])          # (N,) per-point well index
    Wp = W_by_well[codes]                               # (N, NA)
    arms = np.column_stack([A['arms'][a] for a in ARM_NAMES])  # (N, NA)
    blend = np.einsum('na,na->n', Wp, arms)
    if project:
        blend = postproc.projection(blend, ctx['geom']['well'], ctx['geom']['md_since'],
                                    ctx['geom']['dz'], deg=PROJ['deg'], raw_w=PROJ['raw_w'])
    resid = blend - A['target']
    return float(np.sqrt(np.mean(resid ** 2)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--pf', choices=['exp211', 'exp169c'], default='exp211')
    args = ap.parse_args()

    ctx = context(args.pf)
    A, G, n = ctx['A'], ctx['G'], ctx['n']
    tgt = A['target']

    print(f'=== exp213 arms (pf_source={args.pf}) ===')
    print('  集計検算: flat persistence pooled =',
          round(rmse(A['arms']['pers'], tgt), 4), '(want 15.9099)')
    print('\n  arm  |  honest 773 CV  |  pub LB anchor')
    for i, a in enumerate(ARM_NAMES):
        e = np.zeros(5); e[i] = 1.0
        cvw = BL.cv_of(G, n, e)[0]
        print(f'  {a:5s}     {cvw:8.4f}         {LB_PUB[a]:6.3f}'
              + ('  (★未提出=推定)' if a == 'pf' and LB_PUB_PF_UNMEASURED else ''))

    print('\n=== 残差相関 ρ (full-773) ===')
    print(pd.DataFrame(ctx['rho'], index=ARM_NAMES, columns=ARM_NAMES).round(3).to_string())
    CAL.validate_exp152()

    # === simple convex grid (pf/hgb/cnn/warp convex + pers shrink) ===
    def grid(step=0.05):
        ks = int(round(1 / step))
        for pe in [0.0, -0.05, -0.10, -0.15]:
            for i in range(ks + 1):
                for j in range(ks + 1 - i):
                    for k in range(ks + 1 - i - j):
                        m = ks - i - j - k
                        s = (1 - pe)
                        yield (i / ks * s, j / ks * s, k / ks * s, m / ks * s, pe)

    rows = []
    warr = list(grid(0.05))
    Warr = np.array([w[:5] for w in warr])
    # raw CV via Gram (fast, vectorized)
    sse = np.einsum('pa,wab,pb->pw', Warr, G, Warr)   # (P, W)
    cvw = np.sqrt(np.maximum(sse.sum(axis=1), 0) / n.sum())
    for idx, w in enumerate(warr):
        rows.append(dict(pf=w[0], hgb=w[1], cnn=w[2], warp=w[3], pers=w[4],
                         cv=float(cvw[idx]),
                         pub=CAL.model_rmse(w, ctx['mpub'], ctx['rho']),
                         priv=CAL.model_rmse(w, ctx['mpriv'], ctx['rho'])))
    df = pd.DataFrame(rows)
    df['bal'] = 0.5 * df['pub'] + 0.5 * df['priv']
    df.to_csv(os.path.join(HERE, f'grid_{args.pf}.csv'), index=False)

    print('\n=== raw(projection 前)最適点(anchored-corr LB モデル)===')
    for lab, key in [('min 773 CV', 'cv'), ('min public LB', 'pub'),
                     ('min private LB', 'priv'), ('balanced(pub+priv)/2', 'bal')]:
        r = df.loc[df[key].idxmin()]
        print(f'  {lab:22s}: w=(pf{r.pf:.2f}/hgb{r.hgb:.2f}/cnn{r.cnn:.2f}/warp{r.warp:.2f}/pers{r.pers:+.2f}) '
              f'CV={r.cv:.4f} pubLB={r.pub:.3f} privLB={r.priv:.3f}')

    # === projection を乗せて主要操作点を実測 ===
    print('\n=== projection 込み(deg4/raw_w0.30)主要操作点 ===')
    ops = {}
    ops['exp209_dropin(pf/hgb/cnn/warp0/pers)'] = (0.374, 0.418, 0.308, 0.0, -0.10)
    for lab, key in [('min_CV', 'cv'), ('min_pub', 'pub'), ('min_priv', 'priv'), ('balanced', 'bal')]:
        r = df.loc[df[key].idxmin()]
        ops[lab] = (r.pf, r.hgb, r.cnn, r.warp, r.pers)
    out = []
    for nm, w in ops.items():
        e = eval_w(ctx, w, project=True)
        print(f'  {nm:34s} w=({w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}/{w[3]:.2f}/{w[4]:+.2f}) '
              f'CV {e["cv_raw"]:.4f}->+proj {e["cv_proj"]:.4f} | pubLB+proj {e["pub_proj"]:.3f} | privLB+proj {e["priv_proj"]:.3f}')
        out.append(dict(name=nm, **{k: e[k] for k in ('cv_raw', 'cv_proj', 'pub_proj', 'priv_proj')}, w=list(w)))
    pd.DataFrame(out).to_csv(os.path.join(HERE, f'ops_{args.pf}.csv'), index=False)
    print(f'\nsaved grid_{args.pf}.csv / ops_{args.pf}.csv')


if __name__ == '__main__':
    main()
