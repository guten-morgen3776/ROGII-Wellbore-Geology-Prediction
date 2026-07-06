"""
exp185 — 後処理探索: 選抜 gate config の per-point ブレンドに projection / apply_pp / de-shrink を掃引。
honest CV + 推定 public LB([[exp175]] recon)+ favorability + bootstrap で操作点確定。

  EXP/exp008/.venv/bin/python EXP/exp185/finalize185.py
"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp178'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp094'))
import blend185 as B, lb_estimate as LBE, postproc

ARMS = B.ARMS


def gate041_Wp(P, X, fold, cols, lam, Wor):
    return B.gate041_weights(P, X, fold, lam, Wor, cols=cols)   # ★Σw=1 正規化済


def boot_pgain(sse_a, sse_b, n, groups, nb=1500, seed=0):
    rng = np.random.default_rng(seed); gs = np.array(sorted(set(groups)))
    gidx = {g: np.where(groups == g)[0] for g in gs}; wins = 0
    for _ in range(nb):
        pick = rng.choice(gs, len(gs), replace=True); idx = np.concatenate([gidx[g] for g in pick])
        wins += (np.sqrt(sse_a[idx].sum() / n[idx].sum()) < np.sqrt(sse_b[idx].sum() / n[idx].sum()))
    return wins / nb


def main():
    t0 = time.time()
    well, target, A, N = B.load_arms()
    P = B.per_well(well, target, A); X, names = B.leakfree_X(P); fold, grp = B.tw_folds(P['wid'])
    G, n, wid = P['G'], P['n'], P['wid']; R, boot = LBE.load_recon()
    codes = pd.factorize(pd.Series(well), sort=False)[0]
    idx = {nm: k for k, nm in enumerate(names)}
    SETS = {'full': list(range(len(names))),
            'dis+seedstd': [idx[c] for c in names if c.startswith('dis_') or c in ('seedstd', 'zspan')]}
    Wor = np.zeros((P['W'], 3))
    for i in range(P['W']):
        Wor[i] = B.oracle_w(G[i])
    # geometry + pf delta for post-proc
    bc = np.load(os.path.join(ROOT, 'EXP', 'exp119', 'baseline_cache.npz'), allow_pickle=True)
    assert np.array_equal(bc['well'].astype(str), well)
    md_since = bc['md_since'].astype(np.float64); dz = bc['dz'].astype(np.float64)
    pfd = pd.read_parquet(os.path.join(ROOT, 'EXP', 'exp170', 'exp170_train_aug50.parquet'),
                          columns=['pf_ancc_delta'])['pf_ancc_delta'].to_numpy(np.float64)

    def perpoint(Wp):
        return sum(Wp[codes, i] * A[a] for i, a in enumerate(ARMS))

    def evalp(delta):
        resid = delta - target; cv = float(np.sqrt(np.mean(resid ** 2)))
        sse = np.zeros(P['W']); np.add.at(sse, codes, resid ** 2)
        e = LBE.estimate(pd.Series(sse, index=wid), R, boot)
        return cv, e['lb_mean'], sse

    def project(delta, raw_w):
        return postproc.projection(delta, well, md_since, dz, deg=4, raw_w=raw_w)

    def apply_pp(delta, a=1.0, tau=85.0, wpf=0.09):
        d = delta * (1 - wpf) + pfd * wpf; d = d * (1 - np.exp(-np.maximum(md_since, 0) / tau)); return d * a

    print('=== post-proc sweep on top gate configs ===', flush=True)
    print(f'{"gate":22s}{"post":26s}{"CV":>8}{"estLB":>8}{"favLB-CV":>9}', flush=True)
    rows = []
    for gname, (cols_key, lam) in {'full_λ0.7': ('full', 0.7), 'dis+seedstd_λ0.7': ('dis+seedstd', 0.7)}.items():
        Wp = gate041_Wp(P, X, fold, SETS[cols_key], lam, Wor)
        blend = perpoint(Wp)
        variants = {'raw': blend}
        for rw in [0.2, 0.3, 0.4]:
            variants[f'proj{rw}'] = project(blend, rw)
        for al in [1.05, 1.10, 1.15, 1.20]:
            variants[f'proj0.3+deshr{al}'] = al * project(blend, 0.3)
        variants['applypp'] = apply_pp(blend)
        variants['proj0.3+applypp'] = apply_pp(project(blend, 0.3))
        for pname, d in variants.items():
            cv, lb, sse = evalp(d)
            rows.append(dict(gate=gname, post=pname, cv=cv, estLB=lb, fav=lb - cv))
            print(f'{gname:22s}{pname:26s}{cv:8.3f}{lb:8.3f}{lb-cv:9.2f}', flush=True)
    df = pd.DataFrame(rows).sort_values('estLB'); df.to_csv(os.path.join(HERE, 'finalize185.csv'), index=False)
    print('\n=== TOP 6 by est public LB ===', flush=True)
    print(df.head(6).to_string(index=False))
    print(f'\ndone ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
