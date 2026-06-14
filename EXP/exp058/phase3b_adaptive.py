"""
exp058 Phase 3b — ADAPTIVE in-process gate: the strongest form of the user's
idea ("ポイントごとにどの程度KNNに寄せるか", decided inside the process).

Pull the cloud/estimate toward UK with a per-step strength gated by whether GR
is informative AT THAT POINT:
  GA1: gate = n_eff of this step's GR likelihood (high => GR flat/aliased => pull UK)
  GA2: gate = 1/(1+|dGR_tw/dTVT|/scale) at the cloud position (flat typewell GR => pull UK)

Hope: fire only on aliased points (rescue tail), spare the body (keep GR-tracking
=> keep orthogonality => keep stack value). exp031/039 predict this fails because
the confident-but-wrong tail is undetectable (low dispersion) and body GR is also
noisy => gate cannot separate rescue from harm. We test it empirically.

Measures standalone + refit-lin2 stack on full 773 leak-free.
"""
import os, sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '../exp041')
import predict_gated as pg

N_SEEDS = 16
NP_ = 500
SPREAD = pg.PF_SPREAD

CONFIGS = [
    ('control', 'none', 0.0),
    ('GA1_0.2', 'GA1', 0.2),
    ('GA1_0.5', 'GA1', 0.5),
    ('GA1_1.0', 'GA1', 1.0),
    ('GA2_0.3', 'GA2', 0.3),
    ('GA2_0.8', 'GA2', 0.8),
]
BASE = None
def _init(base):
    global BASE
    BASE = base


def run_pf_ga(hw, tw, uk_tvt_ev, mode, lam_max, seed, n_particles=NP_, spread=SPREAD):
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy()
    last = kn.iloc[-1]
    last_tvt = float(last['TVT_input']); last_Z = float(last['Z']); last_MD = float(last['MD'])
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    N = n_particles; rng = np.random.default_rng(seed)
    pos = (last_tvt + last_Z) + spread * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    md_v = ev['MD'].values.astype(float); z_v = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    # precompute typewell GR gradient magnitude for GA2
    tw_grad = np.gradient(tw_gr, tw_tvt)
    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev)); prev_MD = last_MD
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]; tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.)); lk = np.maximum(lk, 1e-300)
        # ---- per-step GR informativeness gate ----
        if mode == 'GA1':
            ln = lk / lk.sum(); neff_step = (1.0 / np.sum(ln**2)) / N   # in (0,1], high=flat
            gate = neff_step
        elif mode == 'GA2':
            tvt_mean = float(np.dot(w, tvt_p))
            g = abs(np.interp(tvt_mean, tw_tvt, tw_grad))
            gate = 1.0 / (1.0 + g / 0.5)                                # high when |dGR/dTVT| small
        else:
            gate = 0.0
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        tvt_est = float(np.dot(w, pos - z_v[i]))
        if mode in ('GA1', 'GA2') and lam_max > 0:
            lam_i = lam_max * gate
            shift = lam_i * (uk_tvt_ev[i] - tvt_est)
            tvt_est = tvt_est + shift
            pos = pos + shift                # propagate so anchor carries forward
        res[i] = tvt_est; prev_MD = md_v[i]
    out_vals[list(ev.index)] = res
    return out_vals


def worker(task):
    wid, uk_delta_well = task
    hw, tw = pg.load_well(wid, BASE)
    kn = hw[hw['TVT_input'].notna()]; last_tvt = float(kn.iloc[-1]['TVT_input'])
    ev_mask = hw['TVT_input'].isna().values
    uk_tvt_ev = last_tvt + uk_delta_well
    out = {}
    for name, mode, lam in CONFIGS:
        preds = [run_pf_ga(hw, tw, uk_tvt_ev, mode, lam, seed=s)[ev_mask] for s in range(N_SEEDS)]
        out[name] = (np.mean(preds, 0) - last_tvt).astype(np.float32)
    return wid, out


def main():
    inp = pg.find_input_dir(); base = os.path.join(inp, 'train')
    c34 = np.load('../exp034/exp034_components.npz', allow_pickle=True)
    well = c34['well']; uk = c34['uk_delta'].astype(np.float64); t = c34['target'].astype(np.float64)
    sel = c34['sel_delta'].astype(np.float64)
    uw, inv = np.unique(well, return_inverse=True)
    tasks = [(uw[i], uk[inv == i].astype(np.float64)) for i in range(len(uw))]
    results = {}
    nproc = max(1, (os.cpu_count() or 4) - 1)
    print(f"running {len(tasks)} wells x {len(CONFIGS)} cfg x {N_SEEDS} seeds on {nproc} procs", flush=True)
    with ProcessPoolExecutor(max_workers=nproc, initializer=_init, initargs=(base,)) as ex:
        for j, (wid, out) in enumerate(ex.map(worker, tasks, chunksize=4)):
            results[wid] = out
            if (j + 1) % 150 == 0:
                print(f"  {j+1}/{len(tasks)}", flush=True)
    cfg_arr = {name: np.empty(len(well), np.float64) for name, _, _ in CONFIGS}
    for i in range(len(uw)):
        sl = (inv == i); wid = uw[i]
        for name in cfg_arr:
            cfg_arr[name][sl] = results[wid][name]
    def rmse(e): return float(np.sqrt(np.mean(e**2)))
    grp = pd.read_csv('../exp019/cache_well_stats.csv')[['wid', 'typewell_group']]
    gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
    groups = sorted(set(gmap.get(w, -1) for w in uw)); gfold = {g: i % 5 for i, g in enumerate(groups)}
    pt_fold = np.array([gfold[gmap.get(w, -1)] for w in well])
    n = np.bincount(inv)
    def well_rmse(d): return np.sqrt(np.bincount(inv, (d - t)**2) / n)
    wr_ctrl = well_rmse(cfg_arr['control']); tail_w = wr_ctrl >= np.quantile(wr_ctrl, 0.90)
    tail_pt = tail_w[inv]
    def refit_lin2(sd, ud):
        oof = np.zeros(len(t))
        for f in range(5):
            tr = pt_fold != f; te = pt_fold == f
            A = np.array([[np.dot(sd[tr], sd[tr]), np.dot(sd[tr], ud[tr])],
                          [np.dot(sd[tr], ud[tr]), np.dot(ud[tr], ud[tr])]])
            rhs = np.array([np.dot(sd[tr], t[tr]), np.dot(ud[tr], t[tr])])
            a, b = np.linalg.solve(A, rhs); oof[te] = a*sd[te] + b*ud[te]
        return rmse(oof - t)
    print("\n=== Phase 3b adaptive-gate results (full 773, leak-free) ===")
    print(f"{'config':>10} | {'standalone':>10} | {'stack':>8} | {'tail':>8} {'dTail':>8} | {'body':>8} {'dBody':>8} | {'corrUK':>6}")
    ct = cfg_arr['control']
    for name, mode, lam in CONFIGS:
        sd = cfg_arr[name]; sa = rmse(sd - t); st = refit_lin2(sd, uk)
        sat = rmse((sd - t)[tail_pt]); sab = rmse((sd - t)[~tail_pt])
        ctt = rmse((ct - t)[tail_pt]); ctb = rmse((ct - t)[~tail_pt])
        cuk = float(np.corrcoef(sd, uk)[0, 1])
        print(f"{name:>10} | {sa:>10.4f} | {st:>8.4f} | {sat:>8.3f} {sat-ctt:>+8.3f} | {sab:>8.3f} {sab-ctb:>+8.3f} | {cuk:>6.3f}")
    print(f"\n[ref] cached selector standalone={rmse(sel-t):.4f}  lin2(sel,uk) fixed={rmse(0.627*sel+0.707*uk-t):.4f}")
    np.savez('phase3b_cfg.npz', **{k: v.astype(np.float32) for k, v in cfg_arr.items()})
    print("saved phase3b_cfg.npz")


if __name__ == '__main__':
    main()
