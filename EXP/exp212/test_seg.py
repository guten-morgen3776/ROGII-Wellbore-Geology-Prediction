import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp160"))
import numpy as np, math
from pf_common import prep_well, list_train_wells
import beam

wells = list_train_wells()[:10]
Ss = [(w, prep_well(w)) for w in wells]
Ss = [(w, S) for w, S in Ss if S is not None and S["true"] is not None]
print("ir values:", [round(S["ir"], 4) for _, S in Ss])

# monkeypatch seg_beam to test init-rate=0 + stronger persistence via params we expose
def seg2(S, use_cauchy, sig_r, rate_span, seg_cost_mult):
    # reimplement inline with init rate 0 and tunable seg_cost
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    gs, lo, hi = S["gs"], S["lo"], S["hi"]
    last_tvt, last_MD = S["last_tvt"], S["last_MD"]
    n = len(md_v); n_rate = 21; K_ = 256
    rate_grid = np.linspace(-rate_span, rate_span, n_rate)
    seg_cost = seg_cost_mult
    pos = np.full(n_rate, last_tvt, float)
    rate = rate_grid.copy()                      # init around 0 (eval TVT flat)
    cost = 0.5 * (rate / sig_r) ** 2
    bp = np.empty((n, K_), np.int32); bpos = np.empty((n, K_), np.float64)
    prevMD = last_MD
    for i in range(n):
        dm = md_v[i] - prevMD
        if dm < 1.0:
            dm = 1.0
        H = len(pos)
        cont_pos = pos + rate * dm; cont_cost = cost.copy(); cont_par = np.arange(H)
        br_rate = (rate[:, None] + rate_grid[None, :]).ravel(); br_par = np.repeat(np.arange(H), n_rate)
        br_pos = pos[br_par] + br_rate * dm
        br_cost = cost[br_par] + seg_cost + 0.5 * ((br_rate - rate[br_par]) / sig_r) ** 2
        c_pos = np.concatenate([cont_pos, br_pos]); c_rate = np.concatenate([rate, br_rate])
        c_cost = np.concatenate([cont_cost, br_cost]); c_par = np.concatenate([cont_par, br_par])
        tvt = np.clip(c_pos, lo, hi); c_pos = tvt
        eg = np.interp(tvt, tw_tvt, tw_gr); d = (gr_v[i] - eg) / gs
        c_cost = c_cost + (np.log1p(d * d) if use_cauchy else 0.5 * np.minimum(d * d, 600.0))
        keep = np.argpartition(c_cost, min(K_, len(c_cost) - 1))[:K_] if len(c_cost) > K_ else np.arange(len(c_cost))
        pos = c_pos[keep]; rate = c_rate[keep]; cost = c_cost[keep]; m = len(keep)
        bp[i, :m] = c_par[keep]; bpos[i, :m] = pos
        if m < bp.shape[1]:
            bp[i, m:] = -1
        prevMD = md_v[i]
    pred = np.empty(n); j = int(np.argmin(cost))
    for i in range(n - 1, -1, -1):
        pred[i] = bpos[i, j]; j = int(bp[i, j]); j = 0 if j < 0 else j
    return pred

for sig_r, rs, sc in [(0.005, 0.02, 3.0), (0.003, 0.01, 6.0), (0.008, 0.03, 4.0)]:
    sse = 0.0; nn = 0
    for w, S in Ss:
        t = S["true"]; p = seg2(S, 1, sig_r, rs, sc); sse += np.sum((t - p) ** 2); nn += len(t)
    print(f"sig_r={sig_r} span={rs} seg_cost={sc} | cauchy pooled10={np.sqrt(sse/nn):.3f}", flush=True)
