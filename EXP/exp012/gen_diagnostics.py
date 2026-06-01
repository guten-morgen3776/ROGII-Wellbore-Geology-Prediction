"""
exp012 step1 — PF を計装し、per-well の「観測可能(leak-free)な診断量」を出す。

目的: 真値を使わずに「PFがpersistenceに負ける井」を識別できる信号を探す材料を作る。
出力 diagnostics.csv の各列:
  - 観測可能(=本物テストでも計算可能, 信頼度の候補特徴):
      dev_max/dev_mean/dev_final : |PFpred - last_tvt| の最大/平均/末尾 (PFの主張の強さ)
      post_std_mean/post_std_max : PF事後std(粒子重み付き, seed平均) の平均/最大 (自信)
      neff_mean                  : 有効粒子数の平均 (低いと縮退)
      avg_loglik                 : 1点あたり平均対数尤度 (低いとGRが合わない=盲目飛行)
      eff_seeds                  : softmaxアンサンブルの有効seed数 1/Σw² (低いと1seed支配)
      seed_std_mean/seed_std_max : seed間予測ばらつき (lik重み)の平均/最大 (不安定さ)
      ir_abs                     : |初期dip ir| (大きいとrunawayリスク)
      gs                         : GR残差std(clip 10-60)
      gr_nan_frac                : 評価帯GRのNaN率(補間前)
      tw_clip_frac               : tvt_pがtypewell範囲外clipに当たった割合 (GR勾配消失)
      tw_gr_range                : typewell GRのダイナミックレンジ (typewellの情報量)
      n, last_tvt
  - 採点専用(真値, ゲート設計のラベル評価のみに使う; ゲート自体は観測量だけで作る):
      rmse_pf, rmse_pers, sse_pf, sse_pers
      Saa, Sae, See              : 任意ブレンド係数 c の誤差を解析評価する材料
                                   blend_sse(c) = c^2*Saa + 2c*Sae + See
"""
import os, sys, glob, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN_DIR = os.path.join(ROOT, 'input', 'train')


def load_well(wid):
    hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__typewell.csv'))
    return hw, tw


def run_particle_filter_diag(hw, tw, n_particles=500, seed=42):
    """NB の PF と数値同一 + 診断量(事後std/neff/clip率)を返す。"""
    tw_s   = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0, {}

    last     = kn.iloc[-1]
    last_tvt = float(last['TVT_input'])
    last_Z   = float(last['Z'])
    last_MD  = float(last['MD'])

    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values)
    dz = np.diff(tail['Z'].values)
    dm = np.diff(tail['MD'].values)
    m  = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N   = n_particles
    rng = np.random.default_rng(seed)
    ls   = last_tvt + last_Z
    pos  = ls + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w    = np.ones(N) / N

    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float)
    z_v  = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev))
    prev_MD = last_MD
    log_lik = 0.0

    # diagnostics accumulators
    post_std = np.empty(len(ev)); neff_arr = np.empty(len(ev)); clip_hits = 0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos  = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_raw = pos - z_v[i]
        tvt_p = np.clip(tvt_raw, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        # count clip hits at the typewell-range edge (GR gradient vanishes there)
        if (tvt_raw.mean() <= tw_tvt[0] - 100 + 1e-9) or (tvt_raw.mean() >= tw_tvt[-1] + 100 - 1e-9):
            clip_hits += 1
        pos   = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d  = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        n_eff = 1.0 / (w**2).sum()
        # posterior mean & weighted std of TVT at this step (before resample)
        tvt_cur = pos - z_v[i]
        mean_t = float(np.dot(w, tvt_cur))
        var_t  = float(np.dot(w, (tvt_cur - mean_t)**2))
        post_std[i] = np.sqrt(max(var_t, 0.0))
        neff_arr[i] = n_eff

        if n_eff < RESAMP * N:
            cum = np.cumsum(w)
            u0  = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos  = pos[idx]  + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w    = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]

    out_vals[list(ev.index)] = res
    diag = dict(post_std_mean=float(post_std.mean()), post_std_max=float(post_std.max()),
                neff_mean=float(neff_arr.mean()), neff_min=float(neff_arr.min()),
                clip_frac=float(clip_hits / len(ev)),
                avg_loglik=float(log_lik / len(ev)),
                ir_abs=float(abs(ir)), gs=gs)
    return out_vals, log_lik, diag


def run_ensemble_diag(hw, tw, n_particles=500, n_seeds=32, scale=5.0):
    preds, liks, diags = [], [], []
    for s in range(n_seeds):
        p, ll, dg = run_particle_filter_diag(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p); liks.append(ll); diags.append(dg)
    liks   = np.array(liks)
    liks_n = liks - liks.max()
    weights = np.exp(liks_n / scale)
    weights /= weights.sum()
    blend = (weights[:, None] * np.stack(preds, 0)).sum(0)
    eff_seeds = float(1.0 / (weights**2).sum())
    return blend, weights, np.stack(preds, 0), diags, eff_seeds


def score_well(wid):
    try:
        hw, tw = load_well(wid)
        ev_mask = hw['TVT_input'].isna().values
        n = int(ev_mask.sum())
        if n == 0:
            return None
        true = hw['TVT'].values.astype(float)[ev_mask]     # ラベル(採点専用)
        kn = hw[hw['TVT_input'].notna()]
        last_val = float(kn.iloc[-1]['TVT_input'])

        blend, weights, preds_all, diags, eff_seeds = run_ensemble_diag(
            hw, tw, n_particles=_CFG['n_particles'], n_seeds=_CFG['n_seeds'], scale=5.0)
        pf = blend[ev_mask]

        # ---- observable diagnostics ----
        a = pf - last_val                 # deviation from persistence
        dev_max  = float(np.max(np.abs(a)))
        dev_mean = float(np.mean(np.abs(a)))
        dev_final = float(np.abs(a[-1]))
        # seed disagreement (lik-weighted std across seeds), eval zone
        preds_ev = preds_all[:, ev_mask]                       # (S, n)
        wmean = (weights[:, None] * preds_ev).sum(0)           # (n,)
        wvar  = (weights[:, None] * (preds_ev - wmean) ** 2).sum(0)
        seed_std = np.sqrt(np.maximum(wvar, 0.0))
        seed_std_mean = float(seed_std.mean()); seed_std_max = float(seed_std.max())
        # average seed-level diag (post_std etc.) — lik-weighted across seeds
        def wavg(key):
            return float(np.dot(weights, np.array([d[key] for d in diags])))
        post_std_mean = wavg('post_std_mean'); post_std_max = wavg('post_std_max')
        neff_mean = wavg('neff_mean'); avg_loglik = wavg('avg_loglik')
        ir_abs = diags[0]['ir_abs']; gs = diags[0]['gs']
        # GR NaN frac in eval zone (pre-interp)
        gr_eval = hw['GR'].values[ev_mask]
        gr_nan_frac = float(np.isnan(gr_eval).mean())
        # typewell GR dynamic range
        tw_gr = tw['GR'].dropna().values
        tw_gr_range = float(np.percentile(tw_gr, 95) - np.percentile(tw_gr, 5)) if len(tw_gr) > 5 else 0.0

        # ---- scoring labels ----
        e = last_val - true               # persistence error
        Saa = float(np.dot(a, a)); Sae = float(np.dot(a, e)); See = float(np.dot(e, e))
        sse_pf = float(np.dot(pf - true, pf - true)); sse_pers = See
        return dict(wid=wid, n=n, last_tvt=last_val,
                    dev_max=dev_max, dev_mean=dev_mean, dev_final=dev_final,
                    post_std_mean=post_std_mean, post_std_max=post_std_max,
                    neff_mean=neff_mean, avg_loglik=avg_loglik, eff_seeds=eff_seeds,
                    seed_std_mean=seed_std_mean, seed_std_max=seed_std_max,
                    ir_abs=ir_abs, gs=gs, gr_nan_frac=gr_nan_frac,
                    clip_frac=wavg('clip_frac'), tw_gr_range=tw_gr_range,
                    rmse_pf=float(np.sqrt(sse_pf / n)), rmse_pers=float(np.sqrt(sse_pers / n)),
                    sse_pf=sse_pf, sse_pers=sse_pers, Saa=Saa, Sae=Sae, See=See)
    except Exception as ex:
        return dict(wid=wid, error=str(ex))


_CFG = {'n_seeds': 32, 'n_particles': 500}
def _init(n_seeds, n_particles):
    _CFG['n_seeds'] = n_seeds; _CFG['n_particles'] = n_particles


def main():
    n_wells     = int(sys.argv[1]) if len(sys.argv) > 1 else 160
    n_seeds     = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    n_particles = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    n_proc      = int(sys.argv[4]) if len(sys.argv) > 4 else 8

    all_wids = sorted(os.path.basename(f).split('__')[0]
                      for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    rng = np.random.default_rng(0)   # same sampling as exp009 for comparability
    if n_wells >= len(all_wids):
        wids = all_wids
    else:
        wids = sorted(rng.choice(all_wids, size=n_wells, replace=False).tolist())

    print(f'[cfg] wells={len(wids)} seeds={n_seeds} particles={n_particles} proc={n_proc}', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=n_proc, initializer=_init,
                             initargs=(n_seeds, n_particles)) as ex:
        for i, r in enumerate(ex.map(score_well, wids), 1):
            if r is not None:
                results.append(r)
            if i % 20 == 0:
                print(f'  ...{i}/{len(wids)} done', flush=True)
    ok = [r for r in results if 'error' not in r]
    errs = [r for r in results if 'error' in r]
    df = pd.DataFrame(ok)
    df.to_csv(os.path.join(HERE, 'diagnostics.csv'), index=False)
    tot_n = df['n'].sum()
    print(f'\nscored {len(ok)} wells ({len(errs)} err). pooled PF={np.sqrt(df["sse_pf"].sum()/tot_n):.4f}'
          f'  pers={np.sqrt(df["sse_pers"].sum()/tot_n):.4f}')
    if errs:
        for r in errs[:5]:
            print('  err', r['wid'], r['error'])
    print(f'saved -> {os.path.join(HERE, "diagnostics.csv")}')


if __name__ == '__main__':
    main()
