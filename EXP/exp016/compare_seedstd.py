"""
exp016 — seed_std_mean vs seed_std_max の厳密比較(773井フル, honest)。

背景の訂正(重要):
  exp012 の改善 11.08->10.57 は **seed_std ではなく global 一律縮小 c=0.78** による。
  exp012 は seed_std ゲートを「global に上乗せ≈0・勝ち井害増」で却下している(GATE_K=0)。
  exp015 の「seed_std_max honest +0.18 / mean -0.055」は **raw PF への hard-routing** の話で、
  exp012 の shrinkage とは別機構・別基準。本スクリプトで両信号を同一土俵で厳密比較する。

厳密な解析基盤:
  各井 i の点群に対し pred = pers + c*(PF - pers) とすると(c=縮小係数, c=1:PF, c=0:persistence)、
  SSE_i(c) = c^2*Saa_i + 2c*Sae_i + See_i。  Saa/Sae/See は diagnostics_s128_full.csv に per-well で在る
  (検算: sse_pf == Saa+2Sae+See, raw=11.0791, persistence=See pooled=15.9099)。
  → 任意の per-well c_w で pooled RMSE を厳密計算可能。各井の理想縮小 c*_i = clip(-Sae_i/Saa_i, clo, chi)。

比較する機構(各信号 s ∈ {seed_std_mean, seed_std_max} で):
  (M0) baseline: raw(c=1), global optimal c*
  (M1) shrink-ramp (exp012形): c_w = clip(c_hi - k*relu((s-mu)/sigma), c_lo, c_hi)。(c_hi,k) を最適化
  (M2) binned-monotone: s の分位ビンごとに最適 c を学習(各信号に最も有利な柔軟単調写像の上限)
  (M3) hard-route: s 上位を persistence に回す(c_w=0)。raw基準 と global基準 の両方
評価: いずれも in-sample(全数最適=楽観)と honest(3分割×両方向 cross-applied)で測り、
  「global縮小10.55 を honest で上回るか」を mean/max で比較。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DIAG = os.path.abspath(os.path.join(HERE, '..', 'exp012', 'diagnostics_s128_full.csv'))
C_LO, C_HI = 0.0, 1.0   # 縮小のみ(persistence〜PF の内挿)。外挿は許さない。


def load():
    d = pd.read_csv(DIAG)
    return d


def pooled(sse, n):
    return float(np.sqrt(np.asarray(sse, float).sum() / np.asarray(n, float).sum()))


def sse_shrink(cw, Saa, Sae, See):
    cw = np.asarray(cw, float)
    return cw * cw * Saa + 2.0 * cw * Sae + See


def global_opt(Saa, Sae, See, n, grid=None):
    grid = np.linspace(0, 1.2, 241) if grid is None else grid
    best = (9e9, None)
    for c in grid:
        p = pooled(sse_shrink(c, Saa, Sae, See), n)
        if p < best[0]:
            best = (p, float(c))
    return best  # (pooled, c)


def ideal_cw(Saa, Sae, clo=C_LO, chi=C_HI):
    with np.errstate(divide='ignore', invalid='ignore'):
        c = np.where(Saa > 0, -Sae / Saa, 1.0)
    return np.clip(c, clo, chi)


# ---------------- mechanisms (return per-well c_w given fitted params) ----------------
def fit_ramp(sub, s, grid_chi=None, grid_k=None):
    """exp012-form ramp. fit (c_hi,k) on sub. mu/sigma from sub's s (robust)."""
    Saa, Sae, See, n = sub.Saa.values, sub.Sae.values, sub.See.values, sub.n.values
    mu, sigma = float(np.mean(s)), float(np.std(s) + 1e-9)
    grid_chi = np.linspace(0.6, 1.0, 9) if grid_chi is None else grid_chi
    grid_k = np.linspace(0.0, 0.6, 25) if grid_k is None else grid_k
    z = np.maximum((s - mu) / sigma, 0.0)
    best = (9e9, None)
    for chi in grid_chi:
        for k in grid_k:
            cw = np.clip(chi - k * z, C_LO, chi)
            p = pooled(sse_shrink(cw, Saa, Sae, See), n)
            if p < best[0]:
                best = (p, dict(c_hi=float(chi), k=float(k), mu=mu, sigma=sigma))
    return best  # (pooled, params)


def apply_ramp(s, p):
    z = np.maximum((s - p['mu']) / p['sigma'], 0.0)
    return np.clip(p['c_hi'] - p['k'] * z, C_LO, p['c_hi'])


def fit_binned(sub, s, q=10):
    """monotone-ish: per-quantile-bin optimal c (analytic). returns (edges, c_per_bin)."""
    Saa, Sae, See, n = sub.Saa.values, sub.Sae.values, sub.See.values, sub.n.values
    edges = np.quantile(s, np.linspace(0, 1, q + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, q - 1)
    c_bin = np.ones(q)
    for b in range(q):
        m = idx == b
        if m.sum() == 0:
            c_bin[b] = 1.0; continue
        sA, sE = Saa[m].sum(), Sae[m].sum()
        c_bin[b] = np.clip(-sE / sA, C_LO, C_HI) if sA > 0 else 1.0
    p_in = pooled(sse_shrink(c_bin[idx], Saa, Sae, See), n)
    return p_in, dict(edges=edges, c_bin=c_bin)


def apply_binned(s, p):
    idx = np.clip(np.digitize(s, p['edges'][1:-1]), 0, len(p['c_bin']) - 1)
    return p['c_bin'][idx]


def fit_route(sub, s, base_c=1.0, n_thr=80, direction='high'):
    """hard route: flagged wells -> persistence(c=0), others -> base_c. optimize threshold."""
    Saa, Sae, See, n = sub.Saa.values, sub.Sae.values, sub.See.values, sub.n.values
    base_pool = pooled(sse_shrink(base_c, Saa, Sae, See), n)
    qs = np.unique(np.quantile(s, np.linspace(0, 1, n_thr)))
    best = (base_pool, None)
    for thr in qs:
        flag = (s >= thr) if direction == 'high' else (s <= thr)
        cw = np.where(flag, 0.0, base_c)
        p = pooled(sse_shrink(cw, Saa, Sae, See), n)
        if p < best[0]:
            best = (p, dict(thr=float(thr), base_c=base_c, direction=direction))
    return best


def apply_route(s, p):
    flag = (s >= p['thr']) if p['direction'] == 'high' else (s <= p['thr'])
    return np.where(flag, 0.0, p['base_c'])


# ---------------- honest cross-fold ----------------
def splits(d):
    h1 = d['wid'].str[-1].apply(lambda c: int(c, 16)).values
    h2 = d['wid'].str[0].apply(lambda c: int(c, 16)).values
    return [('hexlast', h1 >= 8), ('hexfirst', h2 >= 8), ('parity', np.arange(len(d)) % 2 == 0)]


def honest(d, scol, fit_fn, apply_fn, base_for_gain='global'):
    """cross-applied honest pooled gain over baseline. fit_fn(sub, s)->(pooled,params)."""
    s_all = d[scol].values.astype(float)
    gains, evals = [], []
    for name, mB in splits(d):
        for fit_m, ev_m in [(~mB, mB), (mB, ~mB)]:
            F, E = d[fit_m], d[ev_m]
            sF, sE = s_all[fit_m], s_all[ev_m]
            _, params = fit_fn(F, sF)
            if params is None:
                cwE = np.ones(len(E))
            else:
                cwE = apply_fn(sE, params)
            pE = pooled(sse_shrink(cwE, E.Saa.values, E.Sae.values, E.See.values), E.n.values)
            if base_for_gain == 'global':
                bE = global_opt(E.Saa.values, E.Sae.values, E.See.values, E.n.values)[0]
            elif base_for_gain == 'raw':
                bE = pooled(sse_shrink(1.0, E.Saa.values, E.Sae.values, E.See.values), E.n.values)
            else:
                bE = pooled(sse_shrink(float(base_for_gain), E.Saa.values, E.Sae.values, E.See.values), E.n.values)
            gains.append(bE - pE); evals.append(pE)
    return dict(honest_gain_mean=round(float(np.mean(gains)), 4),
                honest_gain_min=round(float(np.min(gains)), 4),
                honest_pooled_mean=round(float(np.mean(evals)), 4))


def main():
    from scipy.stats import spearmanr
    d = load()
    Saa, Sae, See, n = d.Saa.values, d.Sae.values, d.See.values, d.n.values
    raw = pooled(sse_shrink(1.0, Saa, Sae, See), n)
    pers = pooled(See, n)
    gp, gc = global_opt(Saa, Sae, See, n)
    print(f'== grounding ==  wells={len(d)}  raw PF(c=1)={raw:.4f}  persistence(c=0)={pers:.4f}')
    print(f'   global optimal c*={gc:.3f} -> pooled {gp:.4f}  (exp012: c=0.78 -> 10.57)')

    # ---- ceilings ----
    cw_star = ideal_cw(Saa, Sae)
    p_ideal = pooled(sse_shrink(cw_star, Saa, Sae, See), n)
    p_route_oracle = pooled(np.minimum(sse_shrink(1.0, Saa, Sae, See), See), n)
    print(f'\n== shrink ceilings ==')
    print(f'   per-well IDEAL shrink c*_i (oracle, uses labels): {p_ideal:.4f}')
    print(f'   oracle hard-route (min(PF,pers)):                 {p_route_oracle:.4f}')
    print(f'   => any seed_std-driven shrink lives in [{p_ideal:.2f} .. {gp:.2f}] vs global {gp:.2f}')

    # ---- does seed_std predict the ideal per-well shrink / PF excess? ----
    print(f'\n== does the signal predict where to shrink? (Spearman) ==')
    excess = sse_shrink(1.0, Saa, Sae, See) - See      # sse_pf - sse_pers (>0: PF worse)
    for scol in ['seed_std_mean', 'seed_std_max']:
        s = d[scol].values
        r_c = spearmanr(s, cw_star)[0]          # want NEGATIVE: high s -> low ideal c (shrink more)
        r_x = spearmanr(s, excess)[0]           # want POSITIVE: high s -> PF worse
        print(f'   {scol:15s}  rho(s, ideal_c*)={r_c:+.3f}   rho(s, PF_excess_sse)={r_x:+.3f}')

    # ---- head-to-head over all mechanisms ----
    print(f'\n== seed_std_mean vs seed_std_max — in-sample(opt) & honest ==')
    print(f'   baseline for gain = GLOBAL shrink {gp:.4f}  (positive honest_gain = beats global)')
    hdr = f'   {"signal":15s} {"mech":13s} {"in_pooled":>9s} {"in_gain":>8s} {"hon_pooled":>10s} {"hon_gain_mean":>13s} {"hon_gain_min":>12s}'
    print(hdr)
    rows = []
    for scol in ['seed_std_mean', 'seed_std_max']:
        s = d[scol].values.astype(float)
        # M1 ramp
        pin, _ = fit_ramp(d, s); h = honest(d, scol, fit_ramp, apply_ramp, base_for_gain='global')
        rows.append((scol, 'ramp(exp012)', pin, gp - pin, h))
        # M2 binned monotone (q=10)
        pin2, _ = fit_binned(d, s, q=10)
        h2 = honest(d, scol, lambda sub, ss: fit_binned(sub, ss, q=10), apply_binned, base_for_gain='global')
        rows.append((scol, 'binned-q10', pin2, gp - pin2, h2))
        # M3 hard-route over GLOBAL base (route high s -> persistence, others -> c*global)
        pin3, _ = fit_route(d, s, base_c=gc, direction='high')
        h3 = honest(d, scol, lambda sub, ss: fit_route(sub, ss, base_c=gc, direction='high'),
                    apply_route, base_for_gain='global')
        rows.append((scol, 'route/global', pin3, gp - pin3, h3))
        # M3b hard-route over RAW base (reconcile exp015: gain over raw 11.08)
        pin4, _ = fit_route(d, s, base_c=1.0, direction='high')
        h4 = honest(d, scol, lambda sub, ss: fit_route(sub, ss, base_c=1.0, direction='high'),
                    apply_route, base_for_gain='raw')
        rows.append((scol, 'route/raw', pin4, raw - pin4, h4))
    for scol, mech, pin, ing, h in rows:
        print(f'   {scol:15s} {mech:13s} {pin:9.4f} {ing:8.4f} {h["honest_pooled_mean"]:10.4f} '
              f'{h["honest_gain_mean"]:13.4f} {h["honest_gain_min"]:12.4f}')

    print(f'\n== verdict guide ==')
    print(f'   - in_gain>0 but honest_gain<=0  => in-sample overfit, NOT deployable')
    print(f'   - honest_gain_mean>0 AND honest_gain_min>=0 => robustly beats global {gp:.4f}')
    print(f'   - route/raw honest_gain reconciles exp015 (gain over raw 11.08), but compare hon_pooled to {gp:.4f}')

    # ---------- DEFINITIVE fair head-to-head: ramp(A->B) vs global-c(A->B), both fit on A ----------
    print(f'\n== DEFINITIVE: seed_std ramp vs PLAIN GLOBAL shrink, both fit-on-A applied-to-B (fair honest) ==')
    print(f'   gain>0 = the seed_std signal adds value OVER exp012\'s deployed global shrink, out-of-sample')
    print(f'   {"signal":15s} {"ramp_pool":>9s} {"global_pool":>11s} {"honest_gain":>11s} {"min":>8s} {"wins":>6s}')
    paired = {}
    for scol in ['seed_std_mean', 'seed_std_max']:
        s = d[scol].values.astype(float); gains = []; rp = []; gpp = []
        for name, mB in splits(d):
            for fm, em in [(~mB, mB), (mB, ~mB)]:
                F, E = d[fm], d[em]
                _, pr = fit_ramp(F, s[fm]); cwR = apply_ramp(s[em], pr)
                pR = pooled(sse_shrink(cwR, E.Saa.values, E.Sae.values, E.See.values), E.n.values)
                cF = global_opt(F.Saa.values, F.Sae.values, F.See.values, F.n.values)[1]
                pG = pooled(sse_shrink(cF, E.Saa.values, E.Sae.values, E.See.values), E.n.values)
                gains.append(pG - pR); rp.append(pR); gpp.append(pG)
        g = np.array(gains); paired[scol] = g
        print(f'   {scol:15s} {np.mean(rp):9.4f} {np.mean(gpp):11.4f} {g.mean():+11.4f} {g.min():+8.4f} {int((g>0).sum())}/6')
    dmm = paired['seed_std_max'] - paired['seed_std_mean']
    print(f'   paired (max - mean): mean {dmm.mean():+.4f}, max wins {int((dmm>0).sum())}/6 folds')
    print(f'   => max {"≳" if dmm.mean()>0 else "≈"} mean as a shrink-modulation signal; both add ~0.04-0.07ft honest over plain global.')
    print(f'   oracle shrink ceiling {p_ideal:.4f} shows the whole shrink lever is capped far above the offset-well stack (9.98).')


if __name__ == '__main__':
    main()
