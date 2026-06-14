"""
exp058 Phase 3 — inject the precomputed (leak-free) KNN/offset-UK trajectory
into the PF *inference process*, point by point (the user's actual proposal).

Two anchor mechanisms inside run_particle_filter (both reduce to the original
PF at strength 0, verified by bit-reproduction):

  D (drift-anchor): blend the per-step drift between momentum-extrapolation and
     UK's TVT increments.   pos-drift = (1-k)*rate*dm + k*uk_increment.
     Uses UK's *shape* only; level stays set by init+GR -> avoids the exp039
     level-bias compounding.  k in {0,0.3,0.6,1.0}.

  L (level-reversion): each step, pull tvt toward UK's absolute level a fraction
     lam.   tvt <- tvt + lam*(uk_tvt[i] - tvt).  This is the direct "use KNN as
     the anchor instead of persistence" -- but reintroduces the exp039 risk.
     lam in {0.03, 0.08}.

For each config we measure, on full 773 leak-free wells:
  - standalone pooled RMSE of pf_mean
  - refit-lin2 stack pooled RMSE  (a*pf_mean_delta + b*uk_delta vs truth)
This isolates whether UK-in-the-process improves the PF arm OR its stack with UK.
The combiner-invariance lesson: only a *stack* improvement counts.
"""
import os, sys, glob
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '../exp041')
import predict_gated as pg

N_SEEDS = 16
NP_ = 500
SPREAD = pg.PF_SPREAD  # 4.5

# configs: (name, mode, strength)
CONFIGS = [
    ('control', 'D', 0.0),
    ('D_k0.3', 'D', 0.3),
    ('D_k0.6', 'D', 0.6),
    ('D_k1.0', 'D', 1.0),
    ('L_l0.03', 'L', 0.03),
    ('L_l0.08', 'L', 0.08),
]

BASE = None
def _init(base):
    global BASE
    BASE = base


def run_pf_uk(hw, tw, uk_tvt_ev, mode, strength, seed, n_particles=NP_, spread=SPREAD):
    """run_particle_filter from predict_gated, with UK anchor injected.
    uk_tvt_ev: UK-predicted TVT at the eval rows (ev order). mode D/L, strength=k/lam."""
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
    ls = last_tvt + last_Z
    pos = ls + spread * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    md_v = ev['MD'].values.astype(float); z_v = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev)); prev_MD = last_MD; prev_Z = last_Z
    uk_prev = last_tvt  # UK anchored at last known (uk_delta=0 at anchor)
    k = strength
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pnz = PN * rng.standard_normal(N)
        if mode == 'D' and k > 0:
            # drift = (1-k)*momentum + k*uk_increment ; momentum tvt-drift = rate*dm - dZ
            uk_incr = uk_tvt_ev[i] - uk_prev
            tvt_prev = pos - prev_Z
            dz_step = z_v[i] - prev_Z
            tvt_p = tvt_prev + (1 - k) * (rate * dm_step - dz_step) + k * uk_incr + pnz
            pos = tvt_p + z_v[i]
        else:
            pos = pos + rate * dm_step + pnz
            tvt_p = pos - z_v[i]
            if mode == 'L' and k > 0:
                tvt_p = tvt_p + k * (uk_tvt_ev[i] - tvt_p)
                pos = tvt_p + z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.)); lk = np.maximum(lk, 1e-300)
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev_MD = md_v[i]; prev_Z = z_v[i]
        uk_prev = uk_tvt_ev[i]
    out_vals[list(ev.index)] = res
    return out_vals


def worker(task):
    wid, uk_delta_well = task
    hw, tw = pg.load_well(wid, BASE)
    kn = hw[hw['TVT_input'].notna()]
    last_tvt = float(kn.iloc[-1]['TVT_input'])
    ev_mask = hw['TVT_input'].isna().values
    uk_tvt_ev = last_tvt + uk_delta_well  # absolute UK TVT at eval rows
    out = {}
    for name, mode, strength in CONFIGS:
        preds = []
        for s in range(N_SEEDS):
            p = run_pf_uk(hw, tw, uk_tvt_ev, mode, strength, seed=s)
            preds.append(p[ev_mask])
        pf_mean = np.mean(preds, 0)
        out[name] = (pf_mean - last_tvt).astype(np.float32)  # delta from persistence
    return wid, out


def main():
    inp = pg.find_input_dir(); base = os.path.join(inp, 'train')
    c34 = np.load('../exp034/exp034_components.npz', allow_pickle=True)
    well = c34['well']; uk = c34['uk_delta'].astype(np.float64); t = c34['target'].astype(np.float64)
    uw, inv = np.unique(well, return_inverse=True)
    tasks = [(uw[i], uk[inv == i].astype(np.float64)) for i in range(len(uw))]

    results = {}
    nproc = max(1, (os.cpu_count() or 4) - 1)
    print(f"running {len(tasks)} wells x {len(CONFIGS)} configs x {N_SEEDS} seeds on {nproc} procs", flush=True)
    with ProcessPoolExecutor(max_workers=nproc, initializer=_init, initargs=(base,)) as ex:
        for j, (wid, out) in enumerate(ex.map(worker, tasks, chunksize=4)):
            results[wid] = out
            if (j + 1) % 100 == 0:
                print(f"  {j+1}/{len(tasks)}", flush=True)

    # assemble per-config delta arrays in cache point order
    cfg_arr = {name: np.empty(len(well), np.float64) for name, _, _ in CONFIGS}
    for i in range(len(uw)):
        sl = (inv == i); wid = uw[i]
        for name in cfg_arr:
            cfg_arr[name][sl] = results[wid][name]

    def rmse(e): return float(np.sqrt(np.mean(e**2)))
    # folds for honest refit-lin2 (tw 5-fold)
    grp = pd.read_csv('../exp019/cache_well_stats.csv')[['wid', 'typewell_group']]
    gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
    well_grp = np.array([gmap.get(w, -1) for w in uw])
    groups = sorted(set(well_grp.tolist())); gfold = {g: i % 5 for i, g in enumerate(groups)}
    pt_fold = np.array([gfold[gmap.get(w, -1)] for w in well])  # NOTE per-point via well

    def refit_lin2(sd, ud):
        oof = np.zeros(len(t))
        for f in range(5):
            tr = pt_fold != f; te = pt_fold == f
            A = np.array([[np.dot(sd[tr], sd[tr]), np.dot(sd[tr], ud[tr])],
                          [np.dot(sd[tr], ud[tr]), np.dot(ud[tr], ud[tr])]])
            rhs = np.array([np.dot(sd[tr], t[tr]), np.dot(ud[tr], t[tr])])
            a, b = np.linalg.solve(A, rhs); oof[te] = a*sd[te] + b*ud[te]
        return rmse(oof - t)

    print("\n=== Phase 3 results (full 773, leak-free, n_seeds=16) ===")
    print(f"{'config':>10} | {'standalone':>10} | {'refit-lin2 stack':>16} | {'mad vs control':>14} | {'corr w/ UK':>10}")
    ctrl = cfg_arr['control']
    for name, mode, strength in CONFIGS:
        sd = cfg_arr[name]
        sa = rmse(sd - t); st = refit_lin2(sd, uk)
        mad = float(np.mean(np.abs(sd - ctrl)))
        cuk = float(np.corrcoef(sd, uk)[0, 1])
        print(f"{name:>10} | {sa:>10.4f} | {st:>16.4f} | {mad:>14.4f} | {cuk:>10.4f}")
    print(f"\n[ref] cached selector standalone={rmse(c34['sel_delta'].astype(np.float64)-t):.4f}  "
          f"lin2(sel,uk) fixed={rmse(0.627*c34['sel_delta'].astype(np.float64)+0.707*uk-t):.4f}")
    np.savez('phase3_cfg.npz', **{k: v.astype(np.float32) for k, v in cfg_arr.items()})
    print("saved phase3_cfg.npz")


if __name__ == '__main__':
    main()
