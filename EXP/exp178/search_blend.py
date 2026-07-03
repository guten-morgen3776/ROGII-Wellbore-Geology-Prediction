"""
exp178 — ブレンド重み探索 + Pareto frontier(推定 public LB vs 773 CV=private proxy)+ projection。

grid: 凸 3-simplex {pf,hgb,cnn}(pers=0)を細かく、+ pers shrink を最良点周りで探索。
各重み: CV(Gram wᵀGw)+ 推定 public LB(exp175: lb_klt/boot/mcmc の平均)を高速算出。
選抜操作点(min-CV / min-est-LB / Pareto knee)に projection(deg4/raw_w0.45)を1回適用して再評価。

  EXP/exp008/.venv/bin/python EXP/exp178/search_blend.py
"""
import os, sys, itertools
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend178 as BL
import lb_estimate as LBE

ARM = BL.ARM_NAMES   # ['pf','hgb','cnn','pers']


def aligned_recon(R, wid):
    """R(per_well6 順)の復元重みと n を wid(Gram順)へ整列した配列を返す。"""
    R = R.set_index('wid')
    R = R.loc[list(wid)]
    return dict(n=R['n'].values.astype(float),
                w_klt=R['w_klt'].values, prop_boot=R['prop_boot'].values,
                inc_prob=R['inc_prob'].values)


def fast_est(sse, AR):
    """点推定のみ(bootstrap なし)。sse は wid(Gram)順。"""
    def pw(w):
        return float(np.sqrt((sse * w).sum() / (AR['n'] * w).sum()))
    cv = pw(np.ones_like(sse))
    klt, boot, mcmc = pw(AR['w_klt']), pw(AR['prop_boot']), pw(AR['inc_prob'])
    return cv, klt, boot, mcmc, (klt + boot + mcmc) / 3.0


def simplex_grid(step):
    ks = int(round(1.0 / step))
    for i in range(ks + 1):
        for j in range(ks + 1 - i):
            k = ks - i - j
            yield (i / ks, j / ks, k / ks)


def pareto_front(pts):
    """pts: list of dict with 'lb','cv'. 返り Pareto-min(両方最小化)。"""
    P = sorted(pts, key=lambda r: (r['lb'], r['cv']))
    out = []; best_cv = np.inf
    for r in P:
        if r['cv'] < best_cv - 1e-9:
            out.append(r); best_cv = r['cv']
    return out


def main():
    A = BL.assemble_arms()
    G, n, wid = BL.build_gram(A)
    R, boot = LBE.load_recon()
    AR = aligned_recon(R, wid)
    assert np.allclose(AR['n'], n), 'per_well6 n != Gram n (well mismatch)'

    def sse_of(w):
        return np.einsum('a,wab,b->w', np.asarray(w, float), G, np.asarray(w, float))

    # ---- convex 3-simplex grid (pers=0) ----
    rows = []
    for (a, b, c) in simplex_grid(0.025):
        w = (a, b, c, 0.0)
        sse = sse_of(w)
        cv, klt, bo, mc, mean = fast_est(sse, AR)
        rows.append(dict(pf=a, hgb=b, cnn=c, pers=0.0, cv=cv, lb_klt=klt,
                         lb_boot=bo, lb_mcmc=mc, lb=mean))
    df = pd.DataFrame(rows)

    # ---- pers shrink refinement around best-LB and best-CV convex points ----
    seeds = pd.concat([df.nsmallest(3, 'lb'), df.nsmallest(3, 'cv')]).drop_duplicates()
    ref = []
    for _, s in seeds.iterrows():
        base = np.array([s.pf, s.hgb, s.cnn])
        for pe in [-0.30, -0.20, -0.10, -0.05, 0.05, 0.10]:
            w3 = base * (1.0 - pe)             # keep Σ=1 with pers=pe
            w = (w3[0], w3[1], w3[2], pe)
            sse = sse_of(w)
            cv, klt, bo, mc, mean = fast_est(sse, AR)
            ref.append(dict(pf=w[0], hgb=w[1], cnn=w[2], pers=pe, cv=cv,
                            lb_klt=klt, lb_boot=bo, lb_mcmc=mc, lb=mean))
    df = pd.concat([df, pd.DataFrame(ref)], ignore_index=True)
    df.to_csv(os.path.join(HERE, 'blend_grid.csv'), index=False)

    print('=== extremes ===')
    for label, key in [('min est public LB', 'lb'), ('min honest CV (private proxy)', 'cv')]:
        r = df.loc[df[key].idxmin()]
        print(f'  {label:32s}: w(pf/hgb/cnn/pers)=({r.pf:.3f}/{r.hgb:.3f}/{r.cnn:.3f}/{r.pers:.3f}) '
              f'CV={r.cv:.3f} estLB={r.lb:.3f} [klt {r.lb_klt:.3f}/boot {r.lb_boot:.3f}/mcmc {r.lb_mcmc:.3f}]')

    # ---- Pareto frontier ----
    pf_pts = pareto_front(df.to_dict('records'))
    print(f'\n=== Pareto frontier (est public LB vs CV), {len(pf_pts)} points ===')
    print(f'{"pf":>6}{"hgb":>6}{"cnn":>6}{"pers":>6}{"CV":>8}{"estLB":>8}')
    for r in pf_pts:
        print(f'{r["pf"]:6.3f}{r["hgb"]:6.3f}{r["cnn"]:6.3f}{r["pers"]:6.3f}{r["cv"]:8.3f}{r["lb"]:8.3f}')
    pd.DataFrame(pf_pts).to_csv(os.path.join(HERE, 'blend_pareto.csv'), index=False)

    # ---- projection on selected operating points ----
    geom = BL.load_geom(A['well'])
    ops = {
        'min_estLB': df.loc[df['lb'].idxmin()],
        'min_CV':    df.loc[df['cv'].idxmin()],
    }
    # Pareto knee = max distance to the line joining endpoints
    if len(pf_pts) >= 3:
        P = pd.DataFrame(pf_pts)
        x = (P['lb'] - P['lb'].min()) / (P['lb'].max() - P['lb'].min() + 1e-9)
        y = (P['cv'] - P['cv'].min()) / (P['cv'].max() - P['cv'].min() + 1e-9)
        knee = P.iloc[(x + y).idxmin()]
        ops['pareto_knee'] = knee

    print('\n=== projection (exp094 deg4/raw_w0.45) on selected operating points ===')
    print(f'{"op":14s} {"w(pf/hgb/cnn/pers)":24s} {"CV":>7}{"CV_proj":>9}{"estLB":>8}{"estLB_proj":>11}')
    proj_rows = []
    for name, r in ops.items():
        w = (float(r.pf), float(r.hgb), float(r.cnn), float(r.pers))
        raw = BL.eval_point(A, w, geom=geom, project=False, R=R, boot=boot)
        prj = BL.eval_point(A, w, geom=geom, project=True, deg=4, raw_w=0.45, R=R, boot=boot)
        wl = f'({w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}/{w[3]:.2f})'
        print(f'{name:14s} {wl:24s} {raw["cv"]:7.3f}{prj["cv"]:9.3f}'
              f'{raw["est"]["lb_mean"]:8.3f}{prj["est"]["lb_mean"]:11.3f}')
        proj_rows.append(dict(op=name, w=wl, cv=raw['cv'], cv_proj=prj['cv'],
                              estLB=raw['est']['lb_mean'], estLB_proj=prj['est']['lb_mean'],
                              estLB_proj_band=prj['est']['band_lb']))
        proj_rows[-1]['band_lb_raw'] = raw['est']['band_lb']
    pd.DataFrame(proj_rows).to_csv(os.path.join(HERE, 'blend_projection.csv'), index=False)
    print('\nsaved blend_grid.csv / blend_pareto.csv / blend_projection.csv')


if __name__ == '__main__':
    main()
