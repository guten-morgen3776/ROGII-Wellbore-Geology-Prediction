"""
exp222 — 差替の正味利得の有意性検証 + warp 露出フロンティア + 最終推奨。

核心の問い: 「pf→exp219 / hgb→exp218 CB のアーム差替は honest CV を genuine に下げるか、
そしてその利得は頑健(thin-tail でない)か」。

方法: exp213(旧アーム)と exp222(新アーム)の per-well 残差 Gram を **同一 well 順(exp034)**で
両方組み、**同一重み**で per-well SSE を出して **paired well/group bootstrap**(Δ=exp222−exp213)。
per-well ペアリングゆえ nugget 相殺で検出力が高い。判断軸 = honest 773 CV(鉄則)。

  EXP/exp008/.venv/bin/python EXP/exp222/refine222.py
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp213'))
import blend222 as B222
import blend213 as B213
import strategies213 as S
BL = B222.BL
ARM = B222.ARM_NAMES
IDX = {a: i for i, a in enumerate(ARM)}
NA = len(ARM)

# 検証重み(exp213 確定 safe / private)
W_SAFE = np.array([0.22, 0.495, 0.22, 0.165, -0.10])
W_PRIV = np.array([0.1725, 0.5175, 0.23, 0.23, -0.15])


def paired_boot(sse_a, sse_b, n, group=None, B=5000, seed=0):
    """Δpooled = sqrt(Σsse_a/Σn) − sqrt(Σsse_b/Σn)。負=a が良い。well/group リサンプル。"""
    rng = np.random.default_rng(seed)
    W = len(n)
    if group is None:
        pool = [np.array([i]) for i in range(W)]
    else:
        gv = np.asarray(group)
        pool = [np.where(gv == g)[0] for g in sorted(set(gv.tolist()))]
    U = len(pool)
    d = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, U, U)
        s = np.concatenate([pool[p] for p in pick]); nn = n[s].sum()
        d[b] = np.sqrt(sse_a[s].sum() / nn) - np.sqrt(sse_b[s].sum() / nn)
    return dict(mean=float(d.mean()), p_improve=float((d < 0).mean()),
                p95=float(np.percentile(d, 95)), p05=float(np.percentile(d, 5)),
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])


def main():
    print('=== exp222 refine: 差替の正味利得(exp222 vs exp213, 同一重み paired bootstrap)===\n')
    c222 = B222.context()
    G222, n, wid222 = c222['G'], c222['n'], c222['wid']

    # exp213 arms(pf=exp211, hgb=exp202)を同一 Gram 枠で
    A213 = B213.assemble(pf_source='exp211')
    B213.BL.ARM_NAMES = ARM
    G213, n213, wid213 = B213.BL.build_gram(A213)
    assert np.array_equal(wid213, wid222), 'well 順が exp213↔exp222 で不一致'
    assert np.array_equal(n213, n)

    group = S.make_folds(wid222, kind='group')

    # projection 込み CV(実測)は eval_w で
    def cvproj(ctx, w):
        return B222.eval_w(ctx, w, project=True)['cv_proj']
    # exp213 側 proj は blend213.eval_w
    def cvproj213(w):
        e = B213.eval_w(B213.context('exp211'), w, project=True)  # 重いので下で1回だけ使う
        return e['cv_proj']

    print('重み          arm   exp213 rawCV  exp222 rawCV  Δraw   |  exp213 projCV  exp222 projCV  Δproj')
    ctx213 = B213.context('exp211')
    for label, w in [('safe', W_SAFE), ('private', W_PRIV)]:
        r213 = BL.cv_of(G213, n, w)[0]; r222 = BL.cv_of(G222, n, w)[0]
        p213 = B213.eval_w(ctx213, w, project=True)['cv_proj']
        p222 = B222.eval_w(c222, w, project=True)['cv_proj']
        print(f'  {label:8s}          {r213:10.4f}  {r222:10.4f}  {r222-r213:+.3f}  |  {p213:11.4f}  {p222:11.4f}  {p222-p213:+.3f}')

    print('\n=== paired bootstrap Δ(exp222−exp213), 同一重み, raw-CV per-well ===')
    for label, w in [('safe', W_SAFE), ('private', W_PRIV)]:
        sse222 = S.well_sse(G222, w); sse213 = S.well_sse(G213, w)
        bw = paired_boot(sse222, sse213, n, group=None)
        bg = paired_boot(sse222, sse213, n, group=group)
        print(f'  {label:8s} well : Δ{bw["mean"]:+.4f} P(改善){bw["p_improve"]:.3f} CI[{bw["ci"][0]:+.3f},{bw["ci"][1]:+.3f}] p95{bw["p95"]:+.3f}')
        print(f'  {label:8s} group: Δ{bg["mean"]:+.4f} P(改善){bg["p_improve"]:.3f} CI[{bg["ci"][0]:+.3f},{bg["ci"][1]:+.3f}] p95{bg["p95"]:+.3f}')

    # ---- 差替の内訳(pf のみ / hgb のみ / 両方)----
    print('\n=== 差替の内訳(safe 重みで, どちらのアームがどれだけ効くか)===')
    # pf-only swap: exp222 の pf を使い hgb は exp213(exp202)。Gram を組み直す。
    def mixed_gram(pf_new, hgb_new):
        A = dict(well=c222['A']['well'], target=c222['A']['target'],
                 arms=dict(pf=(c222['A']['arms']['pf'] if pf_new else A213['arms']['pf']),
                           hgb=(c222['A']['arms']['hgb'] if hgb_new else A213['arms']['hgb']),
                           cnn=c222['A']['arms']['cnn'], warp=c222['A']['arms']['warp'],
                           pers=c222['A']['arms']['pers']))
        G, nn, _ = BL.build_gram(A)
        return G
    for lab, pfn, hgbn in [('exp213(base)', False, False), ('pf-only(exp219)', True, False),
                           ('hgb-only(CB)', False, True), ('both(exp222)', True, True)]:
        G = mixed_gram(pfn, hgbn)
        print(f'  {lab:20s} safe raw-CV = {BL.cv_of(G, n, W_SAFE)[0]:.4f}   private raw-CV = {BL.cv_of(G, n, W_PRIV)[0]:.4f}')

    # ---- warp 露出フロンティア(safe 骨格: pf:cnn=1:1, hgb 固定, pers-0.10)----
    print('\n=== warp 露出 sweep(hgb=0.50 固定, 残りを pf/cnn/warp, pers−0.10, raw-CV & 易harm)===')
    br0 = np.sqrt(G222[:, IDX['pf'], IDX['pf']] / np.maximum(n, 1)); easy = br0 < 8.0
    hgb_w = 0.50
    for warp_w in [0.0, 0.10, 0.165, 0.23, 0.30, 0.35]:
        rest = 1.10 - hgb_w - warp_w   # pf+cnn(pers=-0.10 → sum=1.10)
        w = np.zeros(NA); w[IDX['hgb']] = hgb_w; w[IDX['warp']] = warp_w
        w[IDX['pf']] = rest * 0.5; w[IDX['cnn']] = rest * 0.5; w[IDX['pers']] = -0.10
        raw = BL.cv_of(G222, n, w)[0]
        sse = S.well_sse(G222, w)
        easy_rmse = np.sqrt(sse[easy].sum() / n[easy].sum())
        print(f'  warp={warp_w:.3f}  (pf{w[IDX["pf"]]:.3f}/hgb{hgb_w:.2f}/cnn{w[IDX["cnn"]]:.3f}/warp{warp_w:.3f}/pers-0.10) '
              f'raw-CV={raw:.4f}  易井(<8)RMSE={easy_rmse:.4f}')

    print('\n判断軸 = honest 773 CV(=private 期待)。warp は最脱相関だが単一高分散(LB−CV−1.89)ゆえ safe は露出制限。')


if __name__ == '__main__':
    main()
