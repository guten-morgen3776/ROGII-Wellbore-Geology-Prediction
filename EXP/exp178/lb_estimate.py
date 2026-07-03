"""
exp178 — public LB 推定器([[exp175]] の逆推定を移植)。

任意アーム/ブレンドの **per-well SSE(wid keyed)** を渡すと、public LB(≈52井)を推定する。
- 使う復元重み(exp175 が 5-arm アンカー base/combined/selector/pers/uk の LB に fit・OOS 検証済):
    w_klt   = min-KL 指数傾斜 (s2_per_well.csv)
    prop_boot = LB 一致 random-draw の井別出現頻度 (s2_per_well.csv)
    inc_prob  = 52井 subset MCMC 事後包含確率 (s3_per_well.csv)
  → いずれも pooled_w(sse, n, w) = sqrt((sse·w).sum()/(n·w).sum()) で「推定 public LB」。
- 不確実性: s1_boot.npz の 300k random 52-draw で pooled RMSE 分布(random band)+
  観測 LB ベクトルに近い draw を Gaussian(h=0.4)で重み付けした LB-consistent band。
- private proxy = 773 honest CV(= uniform weight; [[exp175]] §実務含意: 中立ブレンドは CV が最信頼)。
- fit_klt(): 任意アンカーで再 fit。exp178 の 3 アーム自身(exp169C/exp170/exp176)で再 fit する cross-check 用。

⚠ exp175 の限界: 復元は実質 ~1.8-3 独立軸で **劣決定**(least-assertive, 一意でない)。
   点推定は幅を持って読む。3 アームの観測 LB を当てられるかで信頼度を較正する(self_validate)。
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
E175 = os.path.join(ROOT, 'EXP', 'exp175')
E169 = os.path.join(ROOT, 'EXP', 'exp169')

ARMS5 = ['base', 'combined', 'selector', 'pers', 'uk']   # exp175 の 5 アンカー
LB5 = {'base': 8.929, 'combined': 9.153, 'selector': 8.670, 'pers': 15.883, 'uk': 11.523}


def pooled_w(sse, n, w):
    w = np.asarray(w, float)
    return float(np.sqrt((sse * w).sum() / (n * w).sum()))


def _load_per_well6():
    """per_well6.csv の per-well n と 5-arm SSE(g_i_i)を wid keyed で返す(復元重みと同じ井順の土台)。"""
    idx = {'base': 0, 'combined': 1, 'beam': 2, 'selector': 3, 'pers': 4, 'uk': 5}
    p = pd.read_csv(os.path.join(E169, 'per_well6.csv'))
    p['wid'] = p['wid'].astype(str)
    out = p[['wid', 'n']].copy()
    for a in ARMS5:
        out[f'sse_{a}'] = p[f'g_{idx[a]}_{idx[a]}'].values
    return out


def load_recon():
    """復元重み(wid keyed)+ per-well SSE アンカー + s1 bootstrap draws を返す。"""
    base = _load_per_well6()
    klt = pd.read_csv(os.path.join(E175, 's2_per_well.csv'))[['wid', 'w_klt', 'prop_boot']]
    mc = pd.read_csv(os.path.join(E175, 's3_per_well.csv'))[['wid', 'inc_prob']]
    for d in (klt, mc):
        d['wid'] = d['wid'].astype(str)
    R = base.merge(klt, on='wid', how='left').merge(mc, on='wid', how='left')
    assert R[['w_klt', 'prop_boot', 'inc_prob']].notna().all().all(), 'recon weight merge left NaNs'
    boot = np.load(os.path.join(E175, 's1_boot.npz'), allow_pickle=True)
    return R, boot


def _draw_weights(boot):
    """s1_boot の各 draw を観測 LB ベクトルに近いほど重くする Gaussian propensity(exp175 s2, h=0.4)。"""
    rmse_d = boot['rmse_d']                 # [NBOOT, 6] ARM 順
    arms = [str(a) for a in boot['arms']]
    tgt = [str(a) for a in boot['target_arms']]
    lbv = boot['lbv']; std_j = boot['std_j']
    tidx = [arms.index(a) for a in tgt]
    z = (rmse_d[:, tidx] - lbv) / std_j
    dw = np.exp(-0.5 * (z ** 2).sum(axis=1) / 0.4 ** 2)
    dw /= dw.sum()
    return dw


def _wq(vals, wts, qs):
    """重み付き分位点。"""
    o = np.argsort(vals); v = vals[o]; w = wts[o]
    c = np.cumsum(w); c /= c[-1]
    return np.interp(qs, c, v)


def estimate(sse_by_wid, R=None, boot=None, n_by_wid=None):
    """sse_by_wid: {wid: SSE} or pd.Series。返り dict(cv, lb_klt, lb_boot, lb_mcmc, lb_mean,
    band_rand_[p05/p50/p95], band_lb_[p05/p50/p95])。n は per_well6 の n を使う(整合)。"""
    if R is None or boot is None:
        R, boot = load_recon()
    R = R.copy()
    s = pd.Series(sse_by_wid) if not isinstance(sse_by_wid, pd.Series) else sse_by_wid
    s.index = s.index.astype(str)
    R['sse'] = R['wid'].map(s)
    if R['sse'].isna().any():
        miss = int(R['sse'].isna().sum())
        raise ValueError(f'{miss} wells missing SSE (blend not aligned to per_well6 wids)')
    sse = R['sse'].values
    n = R['n'].values.astype(float) if n_by_wid is None else R['wid'].map(pd.Series(n_by_wid)).values.astype(float)

    cv = pooled_w(sse, n, np.ones_like(sse))
    lb_klt = pooled_w(sse, n, R['w_klt'].values)
    lb_boot = pooled_w(sse, n, R['prop_boot'].values)
    lb_mcmc = pooled_w(sse, n, R['inc_prob'].values)

    # bootstrap bands over the 300k 52-well draws (order of R matches per_well6 == draws index)
    draws = boot['draws']                       # [NBOOT, 52] indices into per_well6 row order
    sse_d = sse[draws]; n_d = n[draws]
    rm = np.sqrt(sse_d.sum(axis=1) / n_d.sum(axis=1))
    dw = _draw_weights(boot)
    p_rand = np.percentile(rm, [5, 50, 95])
    p_lb = _wq(rm, dw, [0.05, 0.50, 0.95])
    return dict(cv=cv, lb_klt=lb_klt, lb_boot=lb_boot, lb_mcmc=lb_mcmc,
                lb_mean=float(np.mean([lb_klt, lb_boot, lb_mcmc])),
                band_rand=tuple(p_rand), band_lb=tuple(p_lb))


def sse_by_wid_from_points(pred_delta, well, target):
    """per-point delta 予測(exp034順)→ per-well SSE dict(wid keyed)。target=true-last(exp034)。"""
    resid = pred_delta.astype(np.float64) - target.astype(np.float64)
    d = pd.DataFrame({'wid': np.asarray(well).astype(str), 's': resid ** 2})
    g = d.groupby('wid', sort=False)['s'].sum()
    return g


def fit_klt(fit_mse_cols, fit_lb, q):
    """任意アンカーで min-KL 再 fit(exp175 s7)。fit_mse_cols:(nwell,k) per-well MSE, fit_lb:(k,) LB。
    返り per-well 重み w(nwell,)。"""
    from scipy.optimize import minimize
    m = np.asarray(fit_mse_cols, float)
    t = np.asarray(fit_lb, float) ** 2
    mu, sd = m.mean(0), m.std(0)
    ms, ts = (m - mu) / sd, (t - mu) / sd
    q = np.asarray(q, float)

    def negobj(th):
        z = ms @ th; z -= z.max(); ew = q * np.exp(z); Z = ew.sum(); p = ew / Z
        return np.log(Z) + (ms @ th).max() - th @ ts, (p[:, None] * ms).sum(0) - ts

    r = minimize(negobj, np.zeros(m.shape[1]), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=5000, ftol=1e-15, gtol=1e-13))
    z = ms @ r.x; z -= z.max()
    return np.exp(z), r


if __name__ == '__main__':
    # self-validation: does the estimator recover the 5 anchor arms' known public LBs?
    R, boot = load_recon()
    print('=== exp175 recon self-validation (5 anchor arms) ===')
    print(f'{"arm":10s} {"CV":>8s} {"lb_klt":>8s} {"lb_boot":>8s} {"lb_mcmc":>8s} {"obs LB":>8s}')
    for a in ARMS5:
        s = pd.Series(R[f'sse_{a}'].values, index=R['wid'].values)
        e = estimate(s, R, boot)
        print(f'{a:10s} {e["cv"]:8.3f} {e["lb_klt"]:8.3f} {e["lb_boot"]:8.3f} '
              f'{e["lb_mcmc"]:8.3f} {LB5[a]:8.3f}')
    print('\n(fit arms are min-KL constrained to their LB, so lb_klt≈obs by construction;'
          '\n prop_boot/inc_prob are the honest predictors. cross-check band on next run.)')
