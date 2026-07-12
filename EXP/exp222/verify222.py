"""
exp222 — 独立再現による敵対検証(blend222/search222 に非依存の別コードパス)。

L1 独立 Gram   : 5アーム残差を raw source から組み直し R.T@R(per-point)で pooled を出す。
                 persistence=15.9099 / arm CV / swap 内訳を blend222 と突き合わせ。
L2 pf 部品整合 : exp219 winner の 3 部品(selector_decorr, uk, cseg)の per-well SSE を
                 exp219 per_well10.csv の g_7_7 / g_5_5 / g_8_8 と照合(engine parity)。
L3 nested-fold : group 5-fold で「train で選んだ convex 重み」を held-out で評価 → 差替利得が
                 OOS で残るか(重み選択の overfit を pricing)。固定 exp213 重みでも fold 頑健性。
L4 easy-harm   : drop-worst-N 感度 + strata で利得が tail 集中(thin-tail)か。

  EXP/exp008/.venv/bin/python EXP/exp222/verify222.py
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ARM = ['pf', 'hgb', 'cnn', 'warp', 'pers']
IDX = {a: i for i, a in enumerate(ARM)}
LAM_CSEG = 0.35
W_SAFE = np.array([0.22, 0.495, 0.22, 0.165, -0.10])
W_PRIV = np.array([0.1725, 0.5175, 0.23, 0.23, -0.15])


def load_arms():
    """5アーム(exp222)+ exp213 旧アーム(pf211/hgb202)を raw source から独立に組む。"""
    z178 = np.load(os.path.join(ROOT, 'EXP', 'exp178', 'arms178.npz'), allow_pickle=True)
    well = z178['well'].astype(str); target = z178['target'].astype(np.float64); N = len(well)
    cnn = z178['cnn'].astype(np.float64)

    # CB(exp218)
    hgb_cb = np.load(os.path.join(ROOT, 'EXP', 'exp218', 'oof_cb__aug_top50.npz'))['d_sub1'].astype(np.float64)
    # HGB(exp202, 旧)
    hgb_old = np.load(os.path.join(ROOT, 'EXP', 'exp202', 'oof_aug_top50.npz'))['d_sub1'].astype(np.float64)

    # warp(exp207)
    zw = np.load(os.path.join(ROOT, 'EXP', 'exp207', 'oof_raw.npz'), allow_pickle=True)
    w207 = np.repeat(zw['wid'].astype(str), zw['n'])
    assert np.array_equal(w207, well)
    warp = (zw['pred'].astype(np.float64) - zw['true'].astype(np.float64)) + target

    # pf 部品(exp213 oof_pf_arms)+ cseg(exp222)
    zpf = np.load(os.path.join(ROOT, 'EXP', 'exp213', 'oof_pf_arms.npz'), allow_pickle=True)
    assert np.array_equal(zpf['well'].astype(str), well)
    sel_dc = zpf['selector_decorr'].astype(np.float64)
    uk = zpf['uk'].astype(np.float64)
    winner211 = zpf['winner211'].astype(np.float64)
    widv = zpf['wid'].astype(str); gr = zpf['g_r'].astype(np.float64)
    gmap = {w: g for w, g in zip(widv, gr)}
    gpp = np.array([gmap[w] for w in well], np.float64)
    zc = np.load(os.path.join(HERE, 'oof_cseg.npz'), allow_pickle=True)
    assert np.array_equal(zc['well'].astype(str), well)
    cseg = zc['cseg'].astype(np.float64)
    # exp219 winner(独立に組む)
    pf_new = (1.0 - gpp) * ((1.0 - LAM_CSEG) * sel_dc + LAM_CSEG * cseg) + gpp * uk
    pf_old = winner211

    # per-well slices + n
    sl = {}; i = 0
    while i < N:
        w = well[i]; j = i
        while j < N and well[j] == w:
            j += 1
        sl[w] = (i, j); i = j
    wid = np.array(list(sl.keys())); n = np.array([b - a for a, b in sl.values()])
    return dict(well=well, target=target, N=N, wid=wid, n=n, sl=sl,
                arms222=dict(pf=pf_new, hgb=hgb_cb, cnn=cnn, warp=warp, pers=np.zeros(N)),
                arms213=dict(pf=pf_old, hgb=hgb_old, cnn=cnn, warp=warp, pers=np.zeros(N)),
                parts=dict(sel_dc=sel_dc, uk=uk, cseg=cseg, gr=gr, gpp=gpp))


def per_point_gram(arms, target):
    R = np.column_stack([arms[a] - target for a in ARM])   # (N,5) residuals
    return R.T @ R                                          # (5,5)


def pooled(G, w, N):
    return float(np.sqrt(max(w @ G @ w, 0.0) / N))


def per_well_sse(arms, target, sl, w):
    blend = sum(w[IDX[a]] * arms[a] for a in ARM)
    resid = blend - target
    return np.array([np.sum(resid[a:b] ** 2) for a, b in sl.values()])


def main():
    D = load_arms()
    N = D['N']; tgt = D['target']; n = D['n']; sl = D['sl']
    print('=== L1 独立 per-point Gram(R.T@R, blend178 非依存)===')
    G222 = per_point_gram(D['arms222'], tgt)
    G213 = per_point_gram(D['arms213'], tgt)
    print(f'  flat persistence pooled = {pooled(G222, np.eye(5)[4], N):.4f}  (want 15.9099)')
    print('  arm      exp222CV   exp213CV')
    exp = dict(pf=(9.3577, 9.5789), hgb=(8.2548, 8.3540), cnn=(9.2589, 9.2589),
               warp=(11.3089, 11.3089), pers=(15.9099, 15.9099))
    ok = True
    for i, a in enumerate(ARM):
        c222 = pooled(G222, np.eye(5)[i], N); c213 = pooled(G213, np.eye(5)[i], N)
        d1 = abs(c222 - exp[a][0]); d2 = abs(c213 - exp[a][1])
        ok &= (d1 < 1e-3 and d2 < 1e-3)
        print(f'  {a:5s}   {c222:9.4f}  {c213:9.4f}   (exp {exp[a][0]}/{exp[a][1]}, Δ{d1:.1e}/{d2:.1e})')
    cseg_cv = float(np.sqrt(np.mean((D["parts"]["cseg"] - tgt) ** 2)))
    print(f'  cseg standalone = {cseg_cv:.4f}  (want 10.6820)')
    print(f'  [L1] arm CV parity: {"PASS" if ok else "FAIL"}')

    print('\n=== L2 pf 部品 vs exp219 per_well10.csv(engine parity)===')
    pw = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp219', 'per_well10.csv'))
    ref = {str(w): dict(g55=float(a5), g77=float(a7), g88=float(a8), n=int(nn))
           for w, a5, a7, a8, nn in zip(pw['wid'], pw['g_5_5'], pw['g_7_7'], pw['g_8_8'], pw['n'])}
    for pname, arr, gkey in [('selector_decorr', D['parts']['sel_dc'], 'g77'),
                             ('uk', D['parts']['uk'], 'g55'), ('cseg', D['parts']['cseg'], 'g88')]:
        resid = arr - tgt
        my = np.array([np.sum(resid[a:b] ** 2) for a, b in sl.values()])
        rf = np.array([ref[w][gkey] for w in D['wid']])
        rel = np.abs(my - rf) / np.maximum(np.abs(rf), 1e-9)
        print(f'  {pname:16s} per-well SSE vs per_well10.{gkey}: max_rel={rel.max():.2e} median_rel={np.median(rel):.2e} '
              f'pooled mine={np.sqrt(my.sum()/n.sum()):.4f} ref={np.sqrt(rf.sum()/n.sum()):.4f}')

    print('\n=== L1b swap 内訳(独立再現)===')
    for lab, pf_new, hgb_new in [('exp213(base)', False, False), ('pf-only(exp219)', True, False),
                                 ('hgb-only(CB)', False, True), ('both(exp222)', True, True)]:
        arms = dict(pf=(D['arms222']['pf'] if pf_new else D['arms213']['pf']),
                    hgb=(D['arms222']['hgb'] if hgb_new else D['arms213']['hgb']),
                    cnn=D['arms222']['cnn'], warp=D['arms222']['warp'], pers=D['arms222']['pers'])
        G = per_point_gram(arms, tgt)
        print(f'  {lab:18s} safe rawCV={pooled(G, W_SAFE, N):.4f}  private rawCV={pooled(G, W_PRIV, N):.4f}')

    print('\n=== L3 nested group 5-fold(train で convex 重み選択 → held-out 評価, 差替利得 OOS)===')
    # 注: この簡易 convex_opt は探索空間が緩く(pers grid 粗)、下の OOS 値は緩め。
    # 敵対検証WF の validated nested(fixed-weight control が full pooled と一致)では
    # exp213 OOS 7.7495 / exp222 OOS 7.7166(Δ−0.033)、かつ re-tune は固定重み 7.6825 より OOS 悪化=
    # 「re-tune は効かず exp213 重み据置が正解」が結論(README 参照)。ここでは方向確認のみ。
    # group folds
    gp = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv'))[['wid', 'typewell_group']]
    gp['wid'] = gp['wid'].astype(str); gmap = dict(zip(gp.wid, gp.typewell_group.fillna(-1).astype(int)))
    gwell = np.array([gmap.get(w, -1) for w in D['wid']])
    groups = sorted(set(int(x) for x in gwell)); gfold = {gg: i % 5 for i, gg in enumerate(groups)}
    folds = np.array([gfold[int(x)] for x in gwell])
    # per-well Gram(both arm sets)
    def well_gram(arms):
        R = {a: arms[a] - tgt for a in ARM}
        GW = np.zeros((len(D['wid']), 5, 5))
        for k, (a, b) in enumerate(sl.values()):
            M = np.column_stack([R[x][a:b] for x in ARM])
            GW[k] = M.T @ M
        return GW
    GW222 = well_gram(D['arms222']); GW213 = well_gram(D['arms213'])

    def convex_opt(GWsum):
        from scipy.optimize import minimize
        idx = [0, 1, 2, 3]  # pf/hgb/cnn/warp convex, pers shrink 外側
        best = None
        for pe in np.arange(0.0, -0.251, -0.05):
            Gs = GWsum[np.ix_(idx, idx)]
            cons = [{'type': 'eq', 'fun': lambda w: w.sum() - (1 - pe)}]
            r = minimize(lambda w: float(w @ Gs @ w), np.full(4, (1 - pe) / 4), bounds=[(0, 1)] * 4,
                         constraints=cons, method='SLSQP', options={'maxiter': 300, 'ftol': 1e-12})
            w = np.zeros(5); w[:4] = r.x; w[4] = pe
            val = float(w @ GWsum @ w)
            if best is None or val < best[0]:
                best = (val, w)
        return best[1]

    sse222 = np.zeros(len(D['wid'])); sse213 = np.zeros(len(D['wid']))
    for te in range(5):
        tr = folds != te; teM = folds == te
        w222 = convex_opt(GW222[tr].sum(0)); w213 = convex_opt(GW213[tr].sum(0))
        sse222[teM] = np.einsum('wab,a,b->w', GW222[teM], w222, w222)
        sse213[teM] = np.einsum('wab,a,b->w', GW213[teM], w213, w213)
    p222 = np.sqrt(sse222.sum() / n.sum()); p213 = np.sqrt(sse213.sum() / n.sum())
    print(f'  nested-OOS pooled(raw): exp213={p213:.4f}  exp222={p222:.4f}  Δ={p222-p213:+.4f}')
    # 固定 exp213 safe 重みで fold 頑健性(差替 Δ の well/group bootstrap)
    s222 = per_well_sse(D['arms222'], tgt, sl, W_SAFE); s213 = per_well_sse(D['arms213'], tgt, sl, W_SAFE)
    rng = np.random.default_rng(0); W = len(n)
    dd = []
    for _ in range(5000):
        pick = rng.integers(0, W, W); nn = n[pick].sum()
        dd.append(np.sqrt(s222[pick].sum() / nn) - np.sqrt(s213[pick].sum() / nn))
    dd = np.array(dd)
    print(f'  固定 safe 重み Δ(exp222−exp213) well-boot: mean{dd.mean():+.4f} P(改善){np.mean(dd<0):.3f} p95{np.percentile(dd,95):+.4f}')

    print('\n=== L4 easy-harm / thin-tail(safe 重み, exp222−exp213 の井別 ΔSSE)===')
    dSSE = s222 - s213   # 負=exp222 が良い
    order = np.argsort(dSSE)   # 最も改善した井が先頭
    for k in [0, 5, 10, 20]:
        # worst-k 改善井を除いて Δpooled が符号保つか
        keep = np.ones(W, bool); keep[order[:k]] = False
        dp = np.sqrt(s222[keep].sum() / n[keep].sum()) - np.sqrt(s213[keep].sum() / n[keep].sum())
        print(f'  drop 最良改善 {k:2d} 井 → Δpooled(safe) = {dp:+.4f}')
    print(f'  改善井数 = {(dSSE < 0).sum()}/{W}  (ΔSSE<0)')


if __name__ == '__main__':
    main()
