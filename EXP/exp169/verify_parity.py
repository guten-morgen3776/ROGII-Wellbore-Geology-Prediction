"""
exp169 検証 — (1) affine ブレンド枠組が exp041 の配備値を独立再現すること、
(2) Gram の leak-free 恒等式(不一致が真値非依存)を確認。

(1) は exp034_components.npz(sel_delta,uk_delta,target)から 3-arm 残差 Gram を組み、
    exp041 lin2(a=0.627,b=0.707 固定)= 8.5676、global affine 最適 ≈ 8.567 を再現する。
    → 「affine 残差 Gram + wᵀGw」が exp041 の実装(pred=last+a·d_sel+b·d_uk)と数式一致の証明。

  EXP/exp008/.venv/bin/python EXP/exp169/verify_parity.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
E34 = os.path.join(ROOT, 'EXP', 'exp034', 'exp034_components.npz')


def exp041_affine_parity():
    d = np.load(E34, allow_pickle=True)
    sel = d['sel_delta'].astype(np.float64); uk = d['uk_delta'].astype(np.float64)
    tgt = d['target'].astype(np.float64); well = d['well'].astype(str)
    N = len(tgt)
    # residuals of arms {pers, sel, uk}: r_pers=-tgt, r_sel=sel-tgt, r_uk=uk-tgt
    R = np.stack([-tgt, sel - tgt, uk - tgt], axis=0)   # (3,N)
    # per-well Gram
    order = pd.factorize(well)[0]
    W = order.max() + 1
    n = np.bincount(order)
    G = np.zeros((W, 3, 3))
    for i in range(3):
        for j in range(3):
            G[:, i, j] = np.bincount(order, weights=R[i] * R[j], minlength=W)

    def pooled(w):
        sse = np.einsum('a,wab,b->w', w, G, w)
        return float(np.sqrt(sse.sum() / n.sum()))

    # exp041 fixed lin2: a=0.627,b=0.707 -> w=(1-a-b, a, b)
    a, b = 0.627, 0.707
    w_fixed = np.array([1 - a - b, a, b])
    # global affine optimum (closed form, Σw=1)
    Gsum = G.sum(axis=0)
    Gr = Gsum + 1e-9 * np.trace(Gsum) / 3 * np.eye(3)
    one = np.ones(3); gi1 = np.linalg.solve(Gr, one); w_opt = gi1 / (one @ gi1)
    a_opt, b_opt = w_opt[1], w_opt[2]

    print('== (1) exp041 affine parity (from exp034 arrays) ==')
    print(f'  N={N} wells={W}')
    print(f'  flat (pers only, w=[1,0,0])     = {pooled(np.array([1.0, 0, 0])):.4f}   (exp001 15.9099)')
    print(f'  exp041 lin2 fixed a=.627 b=.707 = {pooled(w_fixed):.4f}   (exp041 cache 8.5676)')
    print(f'  global affine optimum           = {pooled(w_opt):.4f}   a*={a_opt:.3f} b*={b_opt:.3f}  '
          f'(exp041 global full ~8.57)')
    ok = abs(pooled(w_fixed) - 8.5676) < 0.01
    print(f'  => affine 枠組が exp041 を再現: {"OK" if ok else "MISMATCH"}')
    return ok


def gram_leakfree_identity():
    """per_well6.csv があれば: dis 恒等式 g_aa+g_bb-2g_ab>=0(=Σ(p_a-p_b)²) を確認。"""
    p = os.path.join(HERE, 'per_well6.csv')
    if not os.path.exists(p):
        print('\n(per_well6.csv 未完 → Gram leak-free チェックはスキップ)')
        return
    import blend_lib6 as L
    D = L.load(p)
    G = D['G']
    mn = 1e18
    for a in range(L.NA):
        for b in range(a + 1, L.NA):
            Dab = G[:, a, a] + G[:, b, b] - 2 * G[:, a, b]
            mn = min(mn, float(Dab.min()))
    print(f'\n== (2) Gram leak-free 恒等式 ==')
    print(f'  min_over_pairs,wells [g_aa+g_bb-2g_ab] = {mn:.3e}  (>=0 必須: =Σ(p_a-p_b)² は真値非依存)')
    print(f'  => dis 特徴は truth-free: {"OK" if mn > -1e-6 else "LEAK?"}')


if __name__ == '__main__':
    exp041_affine_parity()
    gram_leakfree_identity()
