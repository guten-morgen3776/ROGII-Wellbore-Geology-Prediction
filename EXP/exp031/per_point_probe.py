"""
exp031 step2 — メカニズムの点単位実証。

per-well 診断(step1)が示した「PFの難しさ=GR尤度の非識別性(seed_std)」を、
代表井で PF を実走させて点単位で裏づける:
  (A) 評価帯の各点で「seed間の予測ばらつき(spread)」と「絶対誤差」を測り、
      PS からの距離に沿って両者がどう育つかを見る。
  (B) spread(=非識別性, 観測可能・真値不要)と error(真値)が連動するか。

PF は exp011/predict_min.py と数値同一(seed 0..127, lik-weighted, scale=5)。
ここでは ensemble 内の各 seed の eval-zone 予測を保持して点単位 spread を算出する。
"""
import os, sys, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN = os.path.join(ROOT, 'input', 'train')


def load(wid):
    hw = pd.read_csv(os.path.join(TRAIN, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN, f'{wid}__typewell.csv'))
    return hw, tw


def pf_one(hw, tw, seed, n_particles=500):
    """exp011 と同一の single-seed PF。eval 行の予測 + total loglik を返す。"""
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last['TVT_input']), float(last['Z']), float(last['MD'])
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    N = n_particles
    rng = np.random.default_rng(seed)
    ls = last_tvt + last_Z
    pos = ls + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5
    md_v = ev['MD'].values.astype(float); z_v = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    res = np.empty(len(ev)); prev_MD = last_MD; log_lik = 0.0
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.)), 1e-300)
        log_lik += np.log(max(float((w * lk).sum()), 1e-300))
        w = w * lk; ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w**2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]
    return res, log_lik


def probe(wid, n_seeds=128, scale=5.0):
    hw, tw = load(wid)
    ev_mask = hw['TVT_input'].isna().values
    true = hw['TVT'].values.astype(float)[ev_mask]
    kn = hw[hw['TVT_input'].notna()]
    last_val = float(kn.iloc[-1]['TVT_input'])
    last_MD = float(kn.iloc[-1]['MD'])
    md_ev = hw['MD'].values.astype(float)[ev_mask]
    dist = md_ev - last_MD                              # MD distance from PS
    preds = np.empty((n_seeds, ev_mask.sum())); liks = np.empty(n_seeds)
    for s in range(n_seeds):
        p, ll = pf_one(hw, tw, s)
        preds[s] = p; liks[s] = ll
    wsd = np.exp((liks - liks.max()) / scale); wsd /= wsd.sum()
    mean = (wsd[:, None] * preds).sum(0)               # ensemble (lik-weighted)
    spread = np.sqrt((wsd[:, None] * (preds - mean) ** 2).sum(0))  # per-point seed spread
    err = np.abs(mean - true)                          # per-point abs error (truth)
    perr = np.abs(last_val - true)                     # persistence abs error
    return dict(wid=wid, dist=dist, spread=spread, err=err, perr=perr,
                n=int(ev_mask.sum()), rmse_pf=float(np.sqrt((err**2).mean())),
                rmse_pers=float(np.sqrt((perr**2).mean())))


def summarize(r):
    d, sp, er = r['dist'], r['spread'], r['err']
    print(f"\n--- {r['wid']}  n={r['n']}  rmse_pf={r['rmse_pf']:.2f}  rmse_pers={r['rmse_pers']:.2f} ---")
    print(f"  point-level corr(spread, error) = {np.corrcoef(sp, er)[0,1]:+.3f}"
          f"   (spreadは真値不要の観測量)")
    # error & spread by distance-from-PS quartile
    q = np.clip((d / (d.max() + 1e-9) * 4).astype(int), 0, 3)
    print(f"  {'PS距離帯':>10s} {'pts':>6s} {'meanErr':>8s} {'meanSpread':>11s} {'meanPersErr':>12s}")
    for k in range(4):
        m = q == k
        if m.sum():
            lo, hi = d[m].min(), d[m].max()
            print(f"  {f'{lo:5.0f}-{hi:5.0f}':>10s} {m.sum():>6d} {er[m].mean():>8.2f} {sp[m].mean():>11.2f} {r['perr'][m].mean():>12.2f}")


def main():
    # 2x2 各象限の代表井(step1 well_hardness.csv から)
    wells = sys.argv[1:] or [
        'efe96181',  # wanderHI_unstable: GRレンジ良好&欠損少なのにPF発散(非識別性の決定打)
        '1fdbba44',  # wanderLO_unstable: 静かな井でPFが動きを捏造(false motion)
        'a959858c',  # wanderHI_stable  : 大wanderをPFが完璧追従(PFの真骨頂)
        'ed6436d6',  # wanderLO_stable  : easy(PF≒persistence)
    ]
    rows = []
    for w in wells:
        try:
            r = probe(w)
            summarize(r)
            # dump per-point
            pd.DataFrame({'wid': r['wid'], 'dist': r['dist'], 'spread': r['spread'],
                          'err': r['err'], 'perr': r['perr']}).to_csv(
                os.path.join(HERE, f'pp_{w}.csv'), index=False)
            rows.append(r)
        except Exception as e:
            print(f'  {w} FAILED: {e}')
    # global statement: spread (observable) vs error, pooled across probed wells
    if rows:
        allsp = np.concatenate([r['spread'] for r in rows])
        aller = np.concatenate([r['err'] for r in rows])
        print(f"\n=== probed {len(rows)} wells, {len(allsp)} pts: "
              f"corr(seed-spread, |error|)={np.corrcoef(allsp, aller)[0,1]:+.3f} ===")
        print("  => 真値を使わない seed-spread が点単位の誤差を追える "
              "= PFの難しさは内部の非識別性として観測可能。")


if __name__ == '__main__':
    main()
