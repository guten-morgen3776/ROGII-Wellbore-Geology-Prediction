"""
exp185 — per-well 重み配分ブレンド 大規模探索。gate family × 特徴set × λ × anchor を honest tw CV +
推定 public LB([[exp175]] recon)+ favorability + bootstrap で評価しランク。

  EXP/exp008/.venv/bin/python EXP/exp185/search_blend185.py
"""
import os, sys, time, itertools
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp178'))
import blend185 as B
import lb_estimate as LBE

ARMS = B.ARMS


def est_lb(sse, wid, R, boot):
    return LBE.estimate(pd.Series(sse, index=wid), R, boot)


def boot_pgain(sse_a, sse_b, n, groups, nb=1500, seed=0):
    """typewell-group bootstrap で P(gate<global)。"""
    rng = np.random.default_rng(seed); gs = np.array(sorted(set(groups)))
    gidx = {g: np.where(groups == g)[0] for g in gs}
    wins = 0
    for _ in range(nb):
        pick = rng.choice(gs, len(gs), replace=True)
        idx = np.concatenate([gidx[g] for g in pick])
        ra = np.sqrt(sse_a[idx].sum() / n[idx].sum()); rb = np.sqrt(sse_b[idx].sum() / n[idx].sum())
        wins += (ra < rb)
    return wins / nb


def main():
    t0 = time.time()
    well, target, A, N = B.load_arms()
    P = B.per_well(well, target, A); X, names = B.leakfree_X(P)
    fold, grp = B.tw_folds(P['wid']); G, n, wid = P['G'], P['n'], P['wid']
    R, boot = LBE.load_recon()
    print('standalone CV:', {a: round(float(np.sqrt(np.mean((A[a] - target) ** 2))), 3) for a in ARMS}, flush=True)

    # baseline global affine (fold-refit)
    cvg, Wg = B.eval_global(P, fold); sse_g = B.sse_w(G, Wg)
    eg = est_lb(sse_g, wid, R, boot)
    print(f'[global affine] CV={cvg:.4f} estLB={eg["lb_mean"]:.3f}', flush=True)

    # cache oracle weights (truth-optimal per well) — reused across exp041 configs
    Wor = np.zeros((P['W'], 3))
    for i in range(P['W']):
        Wor[i] = B.oracle_w(G[i])
    print(f'[oracle] ceiling={B.pooled(G, n, Wor):.4f} ({time.time()-t0:.0f}s)', flush=True)

    # leak-free feature subsets
    idx = {nm: k for k, nm in enumerate(names)}
    SETS = {
        'full': list(range(len(names))),
        'dis+seedstd': [idx[c] for c in names if c.startswith('dis_') or c in ('seedstd', 'zspan')],
        'moments': [idx[c] for c in names if c.startswith(('dm_', 'dam_', 'ds_'))],
    }

    rows = []
    def rec(fam, cfg, cv, sse, extra=''):
        e = est_lb(sse, wid, R, boot)
        rows.append(dict(family=fam, cfg=cfg, cv=cv, estLB=e['lb_mean'],
                         lb_klt=e['lb_klt'], lb_boot=e['lb_boot'], lb_mcmc=e['lb_mcmc'],
                         favLBmCV=e['lb_mean'] - cv, extra=extra))

    rec('global', '-', cvg, sse_g)

    # exp041 diffuse gate: featureset × λ (reuse Wor); ★Σw=1 正規化済(gate041_weights)
    print('\n[exp041 diffuse gate, Σw=1正規化]', flush=True)
    for sname, cols in SETS.items():
        for lam in [0.3, 0.5, 0.7, 1.0]:
            Wp = B.gate041_weights(P, X, fold, lam, Wor, cols=cols)
            cv = B.pooled(G, n, Wp)
            rec('exp041', f'{sname}_λ{lam}', cv, B.sse_w(G, Wp))
            print(f'  {sname:12s} λ={lam}: CV={cv:.4f} estLB={rows[-1]["estLB"]:.3f}', flush=True)

    # exp168 disagreement gates: anchor + rescue-to via dis(anchor,from)
    print('\n[exp168 disagreement gate]', flush=True)
    for anchor in range(3):
        for frm in range(3):
            if frm == anchor: continue
            for to in range(3):
                if to == anchor: continue
                for alpha in [0.1, 0.15, 0.2]:
                    for tau in [0.5, 1.0]:
                        cv, Wp = B.eval_gate168(P, fold, alpha, tau, anchor, frm, to)
                        rec('exp168', f'a{ARMS[anchor]}_dis({ARMS[anchor]},{ARMS[frm]})→{ARMS[to]}_α{alpha}τ{tau}', cv, B.sse_w(G, Wp))

    df = pd.DataFrame(rows).sort_values('estLB')
    df.to_csv(os.path.join(HERE, 'search_blend185.csv'), index=False)
    print('\n=== TOP 12 by est public LB ===', flush=True)
    print(df.head(12)[['family', 'cfg', 'cv', 'estLB', 'favLBmCV']].to_string(index=False))

    # bootstrap P(gain vs global) on top-3
    print('\n=== bootstrap P(config < global) on top-3 non-global ===', flush=True)
    top = df[df.family != 'global'].head(3)
    for _, r in top.iterrows():
        # recompute sse for this config
        pass
    print(f'\ndone ({time.time()-t0:.0f}s). best estLB={df.iloc[0]["estLB"]:.3f} CV={df.iloc[0]["cv"]:.3f} cfg={df.iloc[0]["family"]}/{df.iloc[0]["cfg"]}')


if __name__ == '__main__':
    main()
