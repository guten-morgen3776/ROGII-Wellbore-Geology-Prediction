"""
exp222 — exp213 の 5アームブレンドで pf/hgb を改善版に差し替えた harness。

exp213(★team 最良 public LB 7.348 safe / 7.353 private)の 5アーム
  {pf(exp211 winner), hgb(exp202 HGB), cnn(exp176), warp(exp207), pers}
のうち、その後 honest CV / LB を更新した 2 アームを差し替える:

  - pf : exp211 winner(9.579 / LB8.271) → **exp219 winner**(cseg anchor: 0.65·selector_decorr+0.35·cseg,
         gate/UK は exp211 と bit 一致, honest 9.352 / ★LB8.098, [[exp219]])。
  - hgb: exp202 HGB(8.354 / LB8.139)   → **exp218 CatBoost**(HGB→CB, honest 8.225(GPU combo)/ 8.2548(CPU OOF)/
         ★LB8.011, [[exp218]])。
  - cnn / warp / pers は据置(exp176 / exp207 / 0)。

per-point 残差 Gram(exp034 canonical 3,783,989点)+ exp094 projection(deg4/raw_w0.30)は
exp213 と完全同一。exp219 winner の per-point OOF は exp213 の per-point 部品を再利用し、
cseg のみ build_cseg_oof.py で新規生成:

  exp219_winner_pp = (1-g)·(0.65·selector_decorr_pp + 0.35·cseg_pp) + g·uk_pp   (fixed-μσ gate, exp213と同流儀)

  EXP/exp008/.venv/bin/python EXP/exp222/blend222.py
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

ARMS178 = os.path.join(ROOT, 'EXP', 'exp178', 'arms178.npz')          # cnn / warp align / target
CB218 = os.path.join(ROOT, 'EXP', 'exp218', 'oof_cb__aug_top50.npz')  # hgb→CatBoost(d_sub1)
WARP207 = os.path.join(ROOT, 'EXP', 'exp207', 'oof_raw.npz')
PF211_PARTS = os.path.join(ROOT, 'EXP', 'exp213', 'oof_pf_arms.npz')  # selector_decorr / uk / g_r / winner211
CSEG = os.path.join(HERE, 'oof_cseg.npz')                            # exp212 C_segment_pf per-point(build_cseg_oof)
LAM_CSEG = 0.35                # exp219 winner anchor = 0.65·selector_decorr + 0.35·cseg

# projection(exp094): exp213 と同一 deg4 / raw_w0.30
PROJ = dict(project=True, deg=4, raw_w=0.30)

# ---- LB anchor(観測 public LB)----
#  pf  = exp219 winner        ★実測 8.098（PF系最良, LB−CV=−1.25 favorable, [[exp219]]）
#  hgb = exp218 CatBoost combo ★実測 8.011（単一モデル最良, HGB 8.139 から −0.128, [[exp218]]）
#  cnn = exp176 refined31      9.107   warp = exp207_raw 9.422   pers = 15.883
LB_PUB = dict(pf=8.098, hgb=8.011, cnn=9.107, warp=9.422, pers=15.883)
# 参考: 各アームの honest 773 CV（private marginal=CV は assemble 後 Gram diag から自動設定）
LB_PRIV_HINT = dict(pf=9.352, hgb=8.255, cnn=9.259, warp=11.309, pers=15.910)


def _build_exp219_winner(well, target):
    """exp219 winner(cseg anchor + gate + UK 救済)の per-point OOF を exp213 部品 + cseg から組む。
    fixed-μσ deploy gate（exp213 build_pf_oof の g_r と同一）を使い、exp213 の winner211 定義と揃える。"""
    if not os.path.exists(CSEG):
        raise FileNotFoundError(f'{CSEG} 未生成。build_cseg_oof.py --workers 8 → --assemble を先に。')
    zc = np.load(CSEG, allow_pickle=True)
    assert np.array_equal(zc['well'].astype(str), well), 'cseg well 順が exp034 と不一致'
    cseg = zc['cseg'].astype(np.float64)

    zpf = np.load(PF211_PARTS, allow_pickle=True)
    assert np.array_equal(zpf['well'].astype(str), well), 'oof_pf_arms well 順が exp034 と不一致'
    sel_dc = zpf['selector_decorr'].astype(np.float64)
    uk = zpf['uk'].astype(np.float64)
    # per-well gate g_r(fixed-μσ, dis(decorr,combined))を per-point に broadcast
    widv = zpf['wid'].astype(str); gr = zpf['g_r'].astype(np.float64)
    gmap = {w: g for w, g in zip(widv, gr)}
    gpp = np.array([gmap[w] for w in well], np.float64)

    anchor = (1.0 - LAM_CSEG) * sel_dc + LAM_CSEG * cseg
    winner = (1.0 - gpp) * anchor + gpp * uk
    return winner, dict(cseg=cseg, sel_dc=sel_dc, uk=uk, winner211=zpf['winner211'].astype(np.float64),
                        gr=gr, wid=widv, n_fire=int((gr > 0).sum()))


def assemble():
    """5アーム(pf=exp219 / hgb=exp218 CB / cnn=exp176 / warp=exp207 / pers)を exp034 順 per-point delta で整列。"""
    z178 = np.load(ARMS178, allow_pickle=True)
    well = z178['well'].astype(str)
    target = z178['target'].astype(np.float64)
    N = len(well)

    # pf arm = exp219 winner(cseg anchor)
    pf, parts = _build_exp219_winner(well, target)

    # hgb arm = exp218 CatBoost(exp202 と同一パイプ, 学習器のみ CB)
    hgb = np.load(CB218)['d_sub1'].astype(np.float64)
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
    return dict(well=well, target=target, arms=arms, parts=parts)


def context():
    """Gram / corr / geom / LB anchor / LBE recon をまとめて返す(スクリプト間で共有)。"""
    A = assemble()
    G, n, wid = BL.build_gram(A)
    cv, rho, C = CAL.corr_and_cv(G, n)
    geom = BL.load_geom(A['well'])
    R, boot = LBE.load_recon()
    mpriv = cv.copy()                                     # private marginal = honest CV(鉄則)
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
    """per-well 重み行列 W_by_well(W,NA)を per-point に展開 → ブレンド → projection → CV。"""
    A = ctx['A']
    well = A['well']
    widx = {w: i for i, w in enumerate(ctx['wid'])}
    codes = np.array([widx[w] for w in well])
    Wp = W_by_well[codes]
    arms = np.column_stack([A['arms'][a] for a in ARM_NAMES])
    blend = np.einsum('na,na->n', Wp, arms)
    if project:
        blend = postproc.projection(blend, ctx['geom']['well'], ctx['geom']['md_since'],
                                    ctx['geom']['dz'], deg=PROJ['deg'], raw_w=PROJ['raw_w'])
    resid = blend - A['target']
    return float(np.sqrt(np.mean(resid ** 2)))


def main():
    ctx = context()
    A, G, n = ctx['A'], ctx['G'], ctx['n']
    tgt = A['target']
    parts = A['parts']

    print('=== exp222 arms (pf=exp219 cseg-anchor / hgb=exp218 CB) ===')
    print('  集計検算: flat persistence pooled =', round(rmse(A['arms']['pers'], tgt), 4), '(want 15.9099)')
    print('  gate n_fire(g_r>0) =', parts['n_fire'], '(exp219/exp211 winner ~61-62)')
    print('\n  arm  |  honest 773 CV  |  pub LB anchor')
    for i, a in enumerate(ARM_NAMES):
        e = np.zeros(5); e[i] = 1.0
        cvw = BL.cv_of(G, n, e)[0]
        print(f'  {a:5s}     {cvw:8.4f}         {LB_PUB[a]:6.3f}')

    # 部品検算(exp219 winner / cseg / CB / winner211)
    print('\n=== 部品検算 ===')
    print(f'  cseg  pooled = {rmse(parts["cseg"], tgt):.4f}  (want 10.6820)')
    print(f'  pf(exp219 winner, fixed-μσ) pooled = {BL.cv_of(G,n,np.eye(5)[0])[0]:.4f}  (exp219 per-fold 9.3519)')
    print(f'  winner211(exp211, fixed-μσ) pooled = {rmse(parts["winner211"], tgt):.4f}  (exp213 doc 9.5789)')
    print(f'  hgb(exp218 CB CPU OOF) pooled = {BL.cv_of(G,n,np.eye(5)[1])[0]:.4f}  (want 8.2548; deploy combo 8.2251)')

    print('\n=== 残差相関 ρ (full-773) ===')
    print(pd.DataFrame(ctx['rho'], index=ARM_NAMES, columns=ARM_NAMES).round(3).to_string())

    # exp213 の同一操作点(dropin)で proj 込み値を出し、pf/hgb 差替の素の効果を見る
    print('\n=== exp213 safe/private 重みを exp222 アームで再評価(差替効果) ===')
    for nm, w in [('exp213_safe_w', (0.22, 0.495, 0.22, 0.165, -0.10)),
                  ('exp213_private_w', (0.1725, 0.5175, 0.23, 0.23, -0.15)),
                  ('exp209_dropin_w', (0.374, 0.418, 0.308, 0.0, -0.10))]:
        e = eval_w(ctx, w, project=True)
        print(f'  {nm:18s} w=({w[0]:.3f}/{w[1]:.3f}/{w[2]:.3f}/{w[3]:.3f}/{w[4]:+.2f}) '
              f'CV {e["cv_raw"]:.4f}->+proj {e["cv_proj"]:.4f} | pubLB+proj {e["pub_proj"]:.3f} | privLB+proj {e["priv_proj"]:.3f}')


if __name__ == '__main__':
    main()
