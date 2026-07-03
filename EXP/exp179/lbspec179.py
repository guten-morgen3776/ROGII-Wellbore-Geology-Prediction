"""
exp179 — 純 public-LB 特化ブレンド(private は一切考慮しない、ユーザ指示)。

exp162 の公開NB lb7295(honest 9.136 / public LB 7.244-7.295)を基準に、我々の優越部品
(exp169C 8.593 / selector 8.670 / base 8.929 / combined 9.153 / hgb 8.853 / cnn 9.107)+ lb7295 を
アーム化し、[[exp178]] の anchored-correlation モデルで **推定 public LB を最小化**する。

  LB_blend² = Σ w_a w_b · ρ_ab · LB_a · LB_b   (ρ=full-773 残差相関, LB_a=観測 public LB)

lb7295 は最強の LB アンカー(7.244)。我々の部品は lb7295 の sub_2(10.445)/fleongg(9.302)より CV 優越
(selector 10.168 / hgb 8.428)なので、favorable-draw 構造に我々部品を足すと LB がさらに下がるはず(ユーザ仮説)。

  EXP/exp008/.venv/bin/python EXP/exp179/lbspec179.py
"""
import os, sys, glob
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp094'))
import postproc

E178 = os.path.join(ROOT, 'EXP', 'exp178')
ARM_CACHE = os.path.join(E178, 'arm_cache')

# arm -> observed public LB (favorable-draw arms; lb7295=no-override deployable 7.244)
LB = dict(lb7295=7.244, exp169C=8.593, selector=8.670, hgb=8.853,
          base=8.929, cnn=9.107, combined=9.153, pers=15.883)


def load_arms():
    """全アームを exp034 順の per-point delta(pred-last)で辞書化。"""
    z178 = np.load(os.path.join(E178, 'arms178.npz'), allow_pickle=True)
    well = z178['well'].astype(str); target = z178['target'].astype(np.float64)
    N = len(well)
    A = dict(exp169C=z178['pf'].astype(np.float64), hgb=z178['hgb'].astype(np.float64),
             cnn=z178['cnn'].astype(np.float64), pers=z178['pers'].astype(np.float64))
    # selector/base/combined from arm_cache (concat in exp034 well order)
    sl = {}; i = 0
    while i < N:
        w = well[i]; j = i
        while j < N and well[j] == w:
            j += 1
        sl[w] = (i, j); i = j
    sel = np.empty(N); bas = np.empty(N); com = np.empty(N)
    for w, (a, b) in sl.items():
        d = np.load(os.path.join(ARM_CACHE, f'{w}.npz'))
        sel[a:b] = d['selector_d']; bas[a:b] = d['base_d']; com[a:b] = d['combined_d']
    A['selector'] = sel; A['base'] = bas; A['combined'] = com
    # lb7295
    zl = np.load(os.path.join(HERE, 'lb7295_arms.npz'), allow_pickle=True)
    assert np.array_equal(zl['well'].astype(str), well)
    A['lb7295'] = zl['lb7295'].astype(np.float64)
    return well, target, A


def per_well_gram(names, A, target, well):
    """残差 Gram(全773 pool の cross-mean) C_ab, CV_a, ρ_ab を返す。"""
    R = np.column_stack([A[a] - target for a in names])   # (N,K)
    C = (R.T @ R) / len(target)
    cv = np.sqrt(np.diag(C))
    rho = C / np.outer(cv, cv)
    return C, cv, rho


def model_lb(w, marg, rho):
    w = np.asarray(w, float); m = np.asarray(marg, float)
    return float(np.sqrt(max(w @ (np.outer(m, m) * rho) @ w, 0.0)))


def min_lb_weights(marg, rho, lo=-0.3, hi=1.3, nonneg=False):
    """Σw=1, box[lo,hi] で anchored-corr LB を最小化(min-variance-portfolio QP)。"""
    k = len(marg)
    M = np.outer(marg, marg) * rho
    lob = 0.0 if nonneg else lo
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]
    bnds = [(lob, hi)] * k
    # closed-form unconstrained seed
    try:
        gi = np.linalg.solve(M + 1e-8 * np.eye(k), np.ones(k)); seed = gi / gi.sum()
    except Exception:
        seed = np.full(k, 1.0 / k)
    starts = [np.clip(seed, lob, hi), np.full(k, 1.0 / k)]
    starts = [s / s.sum() for s in starts]
    best = None
    for w0 in starts:
        r = minimize(lambda w: float(w @ M @ w), w0, bounds=bnds, constraints=cons,
                     method='SLSQP', options=dict(maxiter=1000, ftol=1e-14))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def cv_of(w, names, A, target):
    blend = sum(w[i] * A[names[i]] for i in range(len(names)))
    return float(np.sqrt(np.mean((blend - target) ** 2))), blend


def project(blend, well, target, deg=4, raw_w=0.30):
    bc = np.load(os.path.join(ROOT, 'EXP', 'exp119', 'baseline_cache.npz'), allow_pickle=True)
    assert np.array_equal(bc['well'].astype(str), well)
    pr = postproc.projection(blend, well, bc['md_since'].astype(np.float64), bc['dz'].astype(np.float64),
                             deg=deg, raw_w=raw_w)
    return float(np.sqrt(np.mean((pr - target) ** 2))), pr


if __name__ == '__main__':
    well, target, A = load_arms()
    print('=== standalone parity (pooled RMSE) ===')
    for a in LB:
        print(f'  {a:9s} CV={np.sqrt(np.mean((A[a]-target)**2)):.4f}  LB={LB[a]}')

    # ---- arm library variants ----
    LIBS = {
        'all8':        ['lb7295', 'exp169C', 'selector', 'hgb', 'base', 'cnn', 'combined', 'pers'],
        'no_lb7295':   ['exp169C', 'selector', 'hgb', 'base', 'cnn', 'combined', 'pers'],
        'lb7295+diverse': ['lb7295', 'hgb', 'cnn', 'pers'],       # lb7295 + 直交 arm
        'lb7295+pf':   ['lb7295', 'exp169C', 'selector', 'pers'],  # lb7295 + PF favorable
    }
    for libname, names in LIBS.items():
        C, cv, rho = per_well_gram(names, A, target, well)
        marg = np.array([LB[a] for a in names])
        print(f'\n=== lib `{libname}` ({names}) ===')
        # correlation of lb7295 with others (if present)
        if 'lb7295' in names:
            li = names.index('lb7295')
            print('  ρ(lb7295, ·):', {names[j]: round(float(rho[li, j]), 3) for j in range(len(names)) if j != li})
        for nn, tag in [(False, 'affine[-0.3,1.3]'), (True, 'convex[0,1.3]')]:
            w = min_lb_weights(marg, rho, nonneg=nn)
            cvw, blend = cv_of(w, names, A, target)
            lb = model_lb(w, marg, rho)
            wd = {names[i]: round(float(w[i]), 3) for i in range(len(names)) if abs(w[i]) > 0.005}
            print(f'  [{tag:16s}] est_pubLB={lb:.3f}  CV={cvw:.3f}  w={wd}')

    # ---- (I) pure lb7295 de-shrink sweep α (needs ONLY lb7295 pipeline) ----
    # blend = α·lb7295 + (1-α)·pers  (pers delta=0 → blend_delta = α·lb7295_d);  Σw=1
    print('\n=== (I) pure lb7295 de-shrink: blend = last + α·(lb7295-last) ===')
    rho2 = np.array([[1.0, 0.649], [0.649, 1.0]])   # ρ(lb7295, pers) from all8
    m2 = np.array([LB['lb7295'], LB['pers']])
    for al in [1.0, 1.05, 1.10, 1.15, 1.20, 1.25]:
        bl = al * A['lb7295']
        cvx = float(np.sqrt(np.mean((bl - target) ** 2)))
        est = model_lb([al, 1 - al], m2, rho2)
        print(f'  α={al:.2f}: CV={cvx:.3f}  est_pubLB={est:.3f}')

    # ---- (II) moderate affine (tighter box = less extrapolation) frontier ----
    names = LIBS['all8']
    C, cv, rho = per_well_gram(names, A, target, well)
    marg = np.array([LB[a] for a in names])
    print('\n=== (II) all8 affine: box tightness frontier (extrapolation risk vs est LB) ===')
    for hi, lo in [(1.0, 0.0), (1.1, -0.1), (1.15, -0.15), (1.2, -0.2), (1.3, -0.3), (1.5, -0.5)]:
        w = min_lb_weights(marg, rho, lo=lo, hi=hi, nonneg=False)
        cvw, blend = cv_of(w, names, A, target)
        lb = model_lb(w, marg, rho)
        wd = {names[i]: round(float(w[i]), 2) for i in range(len(names)) if abs(w[i]) > 0.02}
        print(f'  box[{lo:+.1f},{hi:.1f}]: est_pubLB={lb:.3f} CV={cvw:.3f}  w={wd}')

    # ---- (III) chosen operating point + projection + ρ-robustness ----
    w = min_lb_weights(marg, rho, lo=-0.2, hi=1.2, nonneg=False)   # moderate box
    cvw, blend = cv_of(w, names, A, target)
    lb = model_lb(w, marg, rho)
    print(f'\n=== (III) chosen moderate LB-spec (box[-0.2,1.2]) ===')
    print('  w=', {names[i]: round(float(w[i]), 3) for i in range(len(names)) if abs(w[i]) > 0.02})
    print(f'  raw: est_pubLB={lb:.3f} CV={cvw:.3f}')
    for rw in [0.20, 0.30, 0.40]:
        cvp, _ = project(blend, well, target, raw_w=rw)
        print(f'  +proj raw_w={rw}: CV={cvp:.3f}  est_pubLB≈{lb + (cvp - cvw):.3f}')
    print('  ρ-inflation (public 相関上昇=最悪ケース):')
    for infl in [0.0, 0.05, 0.10]:
        rho_i = np.clip(rho + infl * (1 - np.eye(len(names))), -0.99, 0.999)
        print(f'    ρ+{infl:.2f}: est_pubLB={model_lb(w, marg, rho_i):.3f}')
