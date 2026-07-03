"""
exp178 — 3アーム(exp169C ⊕ exp170 ⊕ exp176_r31)+ persistence の LB最適ブレンド探索。

- 3アームを exp034 canonical 点集合(3,783,989点/773井, target=true−last)に整列。
- 残差 Gram(per-well, K×K)で任意 affine ブレンドの honest CV = wᵀGw を瞬時に評価。
- lb_estimate(exp175)で per-well SSE → 推定 public LB(+bootstrap band)。
- projection(exp094 postproc, deg4/raw_w0.45)を **最終ブレンドに1回だけ**適用して CV/LB を再評価。

ARM: 0 pf(exp169 Blend C = (1−g_r)·selector + g_r·uk) / 1 hgb(exp170 aug_top50) /
     2 cnn(exp176 treat_r31) / 3 pers(persistence=0 delta)

  EXP/exp008/.venv/bin/python EXP/exp178/blend178.py            # assemble + search + Pareto
"""
import os, sys, glob, itertools
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp094'))   # postproc
import lb_estimate as LBE
import postproc

E34 = os.path.join(ROOT, 'EXP', 'exp034', 'exp034_components.npz')
E169 = os.path.join(ROOT, 'EXP', 'exp169')
CACHE = os.path.join(HERE, 'arm_cache')
ARMS_NPZ = os.path.join(HERE, 'arms178.npz')
ARM_NAMES = ['pf', 'hgb', 'cnn', 'pers']

# Blend C gate constants (exp169 deploy = full-data moments of dis_base_combined)
GATE_MU, GATE_SIG, GATE_ALPHA, GATE_TAU = 1.4844, 3.3104, 1.0, 1.0


def _gate_gr():
    """per-well g_r(Blend C UK-rescue gate)を per_well6.csv から算出。wid keyed Series。"""
    p = pd.read_csv(os.path.join(E169, 'per_well6.csv')); p['wid'] = p['wid'].astype(str)
    dis = np.sqrt(np.maximum(p['g_0_0'] + p['g_1_1'] - 2 * p['g_0_1'], 0.0) / p['n'])
    z = (dis - GATE_MU) / GATE_SIG
    gr = np.clip(GATE_ALPHA * (z - GATE_TAU), 0.0, 1.0)
    return pd.Series(gr.values, index=p['wid'].values)


def assemble_arms(force=False):
    """3アーム + pers を exp034 順の per-point delta で整列して返す。arms178.npz にキャッシュ。"""
    if os.path.exists(ARMS_NPZ) and not force:
        z = np.load(ARMS_NPZ, allow_pickle=True)
        return dict(well=z['well'].astype(str), target=z['target'].astype(np.float64),
                    arms={a: z[a].astype(np.float64) for a in ARM_NAMES})

    z34 = np.load(E34, allow_pickle=True)
    well = z34['well'].astype(str); target = z34['target'].astype(np.float64)
    N = len(well)
    # per-well contiguous slices in exp034 order
    sl = {}; i = 0
    while i < N:
        w = well[i]; j = i
        while j < N and well[j] == w:
            j += 1
        sl[w] = (i, j); i = j

    # ---- ARM pf: exp169 Blend C reconstruction ----
    gr = _gate_gr()
    pf = np.full(N, np.nan)
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(CACHE, '*.npz'))}
    missing = [w for w in sl if w not in files]
    if missing:
        raise RuntimeError(f'arm_cache missing {len(missing)} wells (build not done?): {missing[:5]}')
    for w, (a, b) in sl.items():
        d = np.load(files[w])
        g = float(gr[w])
        pf[a:b] = (1.0 - g) * d['selector_d'].astype(np.float64) + g * d['uk_d'].astype(np.float64)
    assert np.isfinite(pf).all()

    # ---- ARM hgb: exp170 aug_top50 (already exp034 order) ----
    hgb = np.load(os.path.join(ROOT, 'EXP', 'exp170', 'oof_aug_top50.npz'))['d_sub1'].astype(np.float64)
    assert len(hgb) == N

    # ---- ARM cnn: exp176 treat_r31 (verified exp034 row-aligned) ----
    df = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp176', 'retrain', 'r31_pf160', 'oof.csv'))
    assert len(df) == N
    assert np.array_equal(df['wid'].astype(str).values, well), 'exp176 oof.csv not in exp034 order'
    cnn = (df['pred_tvt'].values - df['last_tvt'].values).astype(np.float64)

    pers = np.zeros(N, np.float64)
    arms = dict(pf=pf, hgb=hgb, cnn=cnn, pers=pers)
    np.savez(ARMS_NPZ, well=well, target=target, **arms)
    return dict(well=well, target=target, arms=arms)


def build_gram(A):
    """per-well 残差 Gram G(W,K,K) と n(W,), wid(W,) を返す(K=4)。"""
    well, target, arms = A['well'], A['target'], A['arms']
    R = np.column_stack([arms[a] - target for a in ARM_NAMES])   # (N,K) residuals
    df = pd.DataFrame({'wid': well})
    # per-well index groups (exp034 order → stable)
    codes, uniq = pd.factorize(df['wid'], sort=False)
    W = len(uniq); K = len(ARM_NAMES)
    G = np.zeros((W, K, K)); n = np.zeros(W)
    np.add.at(n, codes, 1.0)
    for a in range(K):
        for b in range(a, K):
            prod = R[:, a] * R[:, b]
            acc = np.zeros(W); np.add.at(acc, codes, prod)
            G[:, a, b] = acc; G[:, b, a] = acc
    return G, n, np.asarray(uniq, dtype=str)


def cv_of(G, n, w):
    w = np.asarray(w, float)
    sse = np.einsum('a,wab,b->w', w, G, w)
    return float(np.sqrt(max(sse.sum(), 0.0) / n.sum())), sse


def load_geom(well):
    """projection 用 md_since/dz を exp034 順に整列(exp119 baseline_cache)。"""
    bc = np.load(os.path.join(ROOT, 'EXP', 'exp119', 'baseline_cache.npz'), allow_pickle=True)
    bw = bc['well'].astype(str)
    if np.array_equal(bw, well):
        return dict(well=well, md_since=bc['md_since'].astype(np.float64), dz=bc['dz'].astype(np.float64))
    # reorder by (wid, within-well position); both are wells-sorted + within-well MD order
    order = pd.DataFrame({'wid': bw, 'pos': bc.get('pos', np.arange(len(bw)))}) if False else None
    # fallback: build per-well position index and merge
    def pos_index(wids):
        s = pd.Series(wids); return s.groupby(s, sort=False).cumcount().values
    src = pd.DataFrame({'wid': bw, 'k': pos_index(bw),
                        'md_since': bc['md_since'].astype(np.float64), 'dz': bc['dz'].astype(np.float64)})
    tgt = pd.DataFrame({'wid': well, 'k': pos_index(well)})
    m = tgt.merge(src, on=['wid', 'k'], how='left')
    assert m['md_since'].notna().all(), 'geom alignment failed (md_since NaN)'
    return dict(well=well, md_since=m['md_since'].values, dz=m['dz'].values)


def eval_point(A, w, geom=None, project=False, deg=4, raw_w=0.45, R=None, boot=None):
    """具体的な重み w で per-point ブレンド → (optional projection) → CV + per-well SSE + 推定LB。"""
    well, target, arms = A['well'], A['target'], A['arms']
    w = np.asarray(w, float)
    blend = sum(w[i] * arms[a] for i, a in enumerate(ARM_NAMES))
    if project:
        blend = postproc.projection(blend, geom['well'], geom['md_since'], geom['dz'], deg=deg, raw_w=raw_w)
    resid = blend - target
    d = pd.DataFrame({'wid': well, 's': resid ** 2})
    sse = d.groupby('wid', sort=False)['s'].sum()
    cv = float(np.sqrt((resid ** 2).sum() / len(resid)))
    est = LBE.estimate(sse, R=R, boot=boot)
    return dict(cv=cv, est=est, blend=blend, sse=sse)


if __name__ == '__main__':
    A = assemble_arms()
    G, n, wid = build_gram(A)
    R, boot = LBE.load_recon()

    print('=== standalone arm parity (want C~9.77 / hgb 8.4275 / cnn 9.2589 / pers 15.9099) ===')
    for i, a in enumerate(ARM_NAMES):
        e = np.zeros(4); e[i] = 1.0
        cv, _ = cv_of(G, n, e)
        print(f'  {a:6s} CV={cv:.4f}')

    # est LB of each standalone arm (calibration: should recover exp169C 8.593 / exp170 8.853 / exp176 9.158)
    print('\n=== standalone arm est public LB (calibration vs observed) ===')
    obs = {'pf': 8.593, 'hgb': 8.853, 'cnn': 9.158, 'pers': 15.883}
    for i, a in enumerate(ARM_NAMES):
        e = np.zeros(4); e[i] = 1.0
        _, sse = cv_of(G, n, e)
        s = pd.Series(sse, index=wid)
        est = LBE.estimate(s, R, boot)
        print(f'  {a:6s} CV={est["cv"]:.3f} | lb_klt={est["lb_klt"]:.3f} boot={est["lb_boot"]:.3f} '
              f'mcmc={est["lb_mcmc"]:.3f} mean={est["lb_mean"]:.3f} | obs={obs[a]}')
    print('\n(assemble ok; run search_blend.py for the full grid/Pareto)')
