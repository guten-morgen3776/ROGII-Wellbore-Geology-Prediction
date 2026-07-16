#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp245 — local port of public NB "nb4: gated engine v1.0"
(pub_nb/rogii-nb2-cv-harness-baselines.ipynb).

Algorithm functions are transcribed VERBATIM from the notebook.
Local-only adaptations (do NOT change the algorithm or results):
  - paths: /kaggle/input/... -> repo input/train, input/test
  - Cell-6 CV loop parallelised per-well (fork + single-thread BLAS). Per-well
    FILTER/pseudo/gating are deterministic & well-independent => bit-identical to serial.
  - submission cell (Cell-8) is off by default (local test = 3 sample wells only).

Usage:
  python exp245_gated_engine.py [--limit N] [--workers K] [--submit]
"""
import os
# --- single-thread BLAS/OMP so fork + numpy is safe on macOS ---
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys, json, glob, math, time, argparse, warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import convolve1d
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

NB = "exp245 nb4_engine_gated v1.0 (local port)"
T0 = time.time()
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

CONFIG = dict(
    N_FOLDS=5, THIN=100, K_NEI=24, NUGGET=25.0, ANCHOR_FT=1000,
    DELTA=25, H=40, BIN=0.5, PADD=80, KHW_FT=12, SIG_S=0.5,
    P_FAULT_PER_FT=5e-5, DT_TW=0.25, ESUB=2, TAU=2.0,
    DIP_MAX=0.09, DIP_STEP=0.015, DIP_MIX=0.05, DIP_SWITCH=0.005, N_EGROUP=5,
    TEMP_GRID=[4.0, 10.0], SIGP_GRID=[25.0, 50.0], SIGP0=30.0,
    PS_FRAC=0.6, GATE_RULES=["1.0", "0.9", "0.75", "soft"],
    SUBSET_STEP=4, SUBMIT_RULE="auto",
)
K, NUG = CONFIG["K_NEI"], CONFIG["NUGGET"]

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def find_root():
    cands = ["/kaggle/input/rogii-wellbore-geology-prediction",
             "/kaggle/input/competitions/rogii-wellbore-geology-prediction",
             os.path.join(ROOT, "input")]
    for c in cands:
        if os.path.isdir(os.path.join(c, "train")):
            return c
    raise FileNotFoundError("competition data not found")


DATA = find_root()
TRAIN_DIR, TEST_DIR = os.path.join(DATA, "train"), os.path.join(DATA, "test")


def qdict(a, qs=(0.05, 0.25, 0.50, 0.75, 0.95, 0.99)):
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    if a.size == 0: return {"n": 0}
    d = {"p%02d" % int(q * 100): float(np.quantile(a, q)) for q in qs}
    d["mean"] = float(a.mean()); d["max"] = float(a.max()); d["n"] = int(a.size)
    return d


def sanitize(o):
    if isinstance(o, dict): return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [sanitize(v) for v in list(o)[:60]]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_, bool)): return bool(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if not math.isfinite(f): return None
        return round(f, 4) if abs(f) < 1e6 else round(f, 1)
    if isinstance(o, np.ndarray): return sanitize(o.tolist())
    return o


def sec(name):
    print(); print("=" * 78)
    print("[%6.1fs] %s" % (time.time() - T0, name)); print("=" * 78)


# ======================= 1. LOAD (verbatim) =======================
def load_hz(path):
    hz = pd.read_csv(path)
    def col(c):
        return hz[c].to_numpy(np.float64) if c in hz.columns else np.full(len(hz), np.nan)
    r = dict(md=col("MD"), x=col("X"), y=col("Y"), z=col("Z"), gr=col("GR"),
             tvt=col("TVT"), tvti=col("TVT_input"))
    r["frm"] = {c: hz[c].to_numpy(np.float64) for c in FORMS if c in hz.columns}
    r["n"] = len(hz)
    fin = np.where(np.isfinite(r["tvti"]))[0]
    r["es"] = 0 if fin.size == 0 else int(fin[-1]) + 1
    r["ev"] = ~np.isfinite(r["tvti"])
    return r


def load_tw(path):
    tw = pd.read_csv(path).dropna(subset=["TVT", "GR"]).sort_values("TVT")
    return tw["TVT"].to_numpy(np.float64), tw["GR"].to_numpy(np.float64)


def wells_in(d):
    return sorted(f[:-len("__horizontal_well.csv")] for f in os.listdir(d)
                  if f.endswith("__horizontal_well.csv"))


# ======================= 2. A-FIELD (verbatim) =======================
def build_tree(wells, WD):
    pts, vals = [], []
    for w in wells:
        r = WD[w]
        if "ANCC" not in r["frm"]:
            continue
        a = r["frm"]["ANCC"]
        fin = np.isfinite(a)
        idx = np.where(fin)[0][::CONFIG["THIN"]]
        if idx.size == 0:
            continue
        pts.append(np.c_[r["x"][idx], r["y"][idx]])
        vals.append(a[idx])
    return cKDTree(np.vstack(pts)), np.concatenate(vals)


def idw(tree, vals, xy):
    d, j = tree.query(xy, k=K)
    wgt = 1.0 / (d ** 2 + NUG ** 2)
    return (wgt * vals[j]).sum(1) / wgt.sum(1), d[:, 0]


# ======================= filter core v3 (verbatim) =======================
def build_tw_grid(tw_tvt, tw_gr, dt):
    t0, t1 = float(tw_tvt[0]), float(tw_tvt[-1])
    g = np.arange(t0, t1 + dt, dt)
    return t0, dt, np.interp(g, tw_tvt, tw_gr)


def build_s_kernel(bin_ft, cfg):
    hw = max(2, int(round(cfg["KHW_FT"] / bin_ft)))
    off = np.arange(-hw, hw + 1) * bin_ft
    core = np.exp(-0.5 * (off / max(cfg["SIG_S"], 1e-6)) ** 2)
    pf = min(0.05, cfg["P_FAULT_PER_FT"] * cfg["DELTA"])
    tail = (np.abs(off) >= 2.0).astype(float)
    k = (1 - pf) * core / core.sum()
    if tail.sum() > 0:
        k = k + pf * tail / tail.sum()
    return k / k.sum()


def build_dip_axis(cfg):
    return np.arange(-cfg["DIP_MAX"], cfg["DIP_MAX"] + 1e-9, cfg["DIP_STEP"])


def build_dip_kernel(nD, cfg):
    M = np.eye(nD) * (1.0 - 2 * cfg["DIP_MIX"])
    for i in range(nD - 1):
        M[i, i + 1] += cfg["DIP_MIX"]
        M[i + 1, i] += cfg["DIP_MIX"]
    M[0, 0] += cfg["DIP_MIX"]
    M[-1, -1] += cfg["DIP_MIX"]
    M = (1 - cfg["DIP_SWITCH"]) * M + cfg["DIP_SWITCH"] / nD
    return M


def shift1(col, k):
    n = col.size
    out = np.zeros(n)
    if k == 0:
        out[:] = col
    elif k > 0:
        if k < n:
            out[k:] = col[:n - k]
    else:
        k = -k
        if k < n:
            out[:n - k] = col[k:]
    return out


def shift_cols(A, shifts_bins):
    out = np.empty_like(A)
    for d in range(A.shape[1]):
        s = shifts_bins[d]
        k = int(np.floor(s))
        f = s - k
        out[:, d] = (1 - f) * shift1(A[:, d], k) + f * shift1(A[:, d], k + 1)
    return out


def fit_transfer(r, twg):
    # per-well GR transfer gl ~ a*gt + b fitted on the known prefix
    t0, dt, G = twg
    pre = np.where(np.isfinite(r["tvti"]) & np.isfinite(r["gr"]))[0]
    if pre.size < 100:
        return 1.0, 0.0, 15.0
    k = np.clip(np.round((r["tvti"][pre] - t0) / dt), 0, G.size - 1).astype(np.int64)
    gt = G[k]
    gl = r["gr"][pre]
    if np.std(gt) < 1e-6:
        return 1.0, float(np.median(gl - gt)), 15.0
    a = float(np.clip(np.polyfit(gt, gl, 1)[0], 0.3, 2.0))
    b = float(np.median(gl - a * gt))
    sig = float(np.std(gl - (a * gt + b)))
    return a, b, max(5.0, min(sig, 30.0))


def compute_emission(r, twg, S, nodes, slope_path, cfg, trans, slope_offsets=(0.0,)):
    # calibrated GR level match + NCC shape bonus; window mapping includes dip
    n = r["n"]
    t0, dt, G = twg
    H = cfg["H"]
    a_tr, b_tr, sig_e = trans
    sub = max(1, int(cfg.get("ESUB", 2)))
    Ssub = S[::sub]
    E = np.zeros((nodes.size, S.size))
    for ii, i in enumerate(nodes):
        j0, j1 = max(0, i - H), min(n, i + H + 1)
        gl = r["gr"][j0:j1]
        v = np.isfinite(gl)
        if v.sum() < 20:
            continue
        gl = gl[v]
        gl0 = gl - gl.mean()
        sl = gl0.std()
        mdw = r["md"][j0:j1][v] - r["md"][i]
        zz = r["z"][j0:j1][v]
        best = np.full(Ssub.size, -1e18)
        for so in slope_offsets:
            slp = float(np.clip(slope_path[ii] + so, -0.15, 0.15))
            base = slp * mdw - zz
            tv = Ssub[:, None] + base[None, :]
            k = np.clip(np.round((tv - t0) / dt), 0, G.size - 1).astype(np.int64)
            gt = G[k]
            pred = a_tr * gt + b_tr
            res2 = np.mean((gl[None, :] - pred) ** 2, axis=1)
            e_lvl = -0.5 * res2 / (sig_e ** 2 * cfg["TEMP"])
            if cfg["TAU"] > 0 and sl > 1e-6:
                gt0 = gt - gt.mean(axis=1, keepdims=True)
                st = gt0.std(axis=1)
                ncc = (gt0 @ gl0) / (gl0.size * np.maximum(st, 1e-6) * sl)
                ncc[st < 1e-6] = 0.0
                e_lvl = e_lvl + cfg["TAU"] * np.clip(ncc, -1.0, 1.0)
            best = np.maximum(best, e_lvl)
        E[ii] = best if sub == 1 else np.interp(S, Ssub, best)
    return E


def fwd_bwd_joint(obs, kernS, Mdip, shifts, S, D, anchor_S, dip0, dip0_sd):
    T, nS, nD = obs.shape
    alpha = np.zeros_like(obs)
    a = (np.exp(-0.5 * ((S - anchor_S) / 1.0) ** 2)[:, None]
         * np.exp(-0.5 * ((D - dip0) / dip0_sd) ** 2)[None, :])
    a /= a.sum() + 1e-300
    a = a * obs[0]
    a /= a.sum() + 1e-300
    alpha[0] = a
    for t in range(1, T):
        a = a @ Mdip
        a = shift_cols(a, shifts)
        a = convolve1d(a, kernS, axis=0, mode="constant")
        a = a * obs[t]
        s = a.sum()
        if not np.isfinite(s) or s < 1e-300:
            a = convolve1d(shift_cols(alpha[t - 1] @ Mdip, shifts), kernS,
                           axis=0, mode="constant") + 1e-12
            s = a.sum()
        a /= s
        alpha[t] = a
    gams = np.zeros_like(alpha)
    gams[-1] = alpha[-1]
    b = np.ones((nS, nD))
    for t in range(T - 2, -1, -1):
        v = b * obs[t + 1]
        v = convolve1d(v, kernS, axis=0, mode="constant")
        v = shift_cols(v, -shifts)
        v = v @ Mdip.T
        m = v.max()
        if not np.isfinite(m) or m < 1e-300:
            v = np.ones((nS, nD)); m = 1.0
        b = v / m
        g = alpha[t] * b
        gs = g.sum()
        gams[t] = g / gs if gs > 1e-300 else alpha[t]
    w_s = gams.sum(axis=2)
    mean = w_s @ S
    var = w_s @ (S ** 2) - mean ** 2
    return mean, np.sqrt(np.maximum(var, 0.0))


def run_filter(r, twg, priors, cfg):
    # joint (S,dip) smoother with a MIXTURE of soft priors (B4 surface + B0 path)
    es, n = r["es"], r["n"]
    nodes = np.arange(es, n, cfg["DELTA"])
    if nodes.size == 0 or nodes[-1] != n - 1:
        nodes = np.r_[nodes, n - 1].astype(int)
    anchor_S = float(r["tvti"][es - 1] + r["z"][es - 1])
    paths = [np.where(np.isfinite(m), m, anchor_S) for (m, s, w) in priors]
    S_b0 = r["tvti"][es - 1] + r["z"][nodes]
    padd = max(cfg["PADD"], 0.05 * (n - es))
    lo = min(min(float(p.min()) for p in paths), float(S_b0.min()), anchor_S) - padd
    hi = max(max(float(p.max()) for p in paths), float(S_b0.max()), anchor_S) + padd
    bin_ft = cfg["BIN"]
    if (hi - lo) / bin_ft > 1200:
        bin_ft = (hi - lo) / 1200.0
    S = np.arange(lo, hi + bin_ft, bin_ft)
    D = build_dip_axis(cfg)
    trans = fit_transfer(r, twg)
    groups = np.linspace(-cfg["DIP_MAX"], cfg["DIP_MAX"], int(cfg["N_EGROUP"]))
    zeros = np.zeros(nodes.size)
    Eg = [compute_emission(r, twg, S, nodes, zeros, cfg, trans, slope_offsets=(float(g),))
          for g in groups]
    gidx = np.argmin(np.abs(D[None, :] - groups[:, None]), axis=0)
    P = np.full((nodes.size, S.size), -np.inf)
    for (m, s, w), pth in zip(priors, paths):
        s = np.asarray(s, dtype=float)
        if s.ndim == 0:
            s = np.full(nodes.size, float(s))
        s = np.maximum(s, 1e-3)
        Pi = (math.log(max(w, 1e-9)) - np.log(s)[:, None]
              - 0.5 * ((S[None, :] - pth[:, None]) / s[:, None]) ** 2)
        P = np.logaddexp(P, Pi)
    obs = np.zeros((nodes.size, S.size, D.size))
    for d in range(D.size):
        obs[:, :, d] = Eg[gidx[d]] + P
    obs -= obs.max(axis=(1, 2), keepdims=True)
    np.exp(obs, out=obs)
    kernS = build_s_kernel(bin_ft, cfg)
    Mdip = build_dip_kernel(D.size, cfg)
    shifts = D * cfg["DELTA"] / bin_ft
    j0 = max(0, es - 500)
    pre = np.arange(j0, es)
    sp = r["tvti"][pre] + r["z"][pre]
    ok = np.isfinite(sp)
    if ok.sum() > 50:
        dip0 = float(np.clip(np.polyfit(r["md"][pre][ok], sp[ok], 1)[0],
                             -cfg["DIP_MAX"], cfg["DIP_MAX"]))
    else:
        dip0 = 0.0
    mean, sd = fwd_bwd_joint(obs, kernS, Mdip, shifts, S, D, anchor_S, dip0, 0.02)
    return nodes, mean, sd


def filter_predict_tvt(r, twg, priors, cfg):
    nodes, smean, ssd = run_filter(r, twg, priors, cfg)
    ev = np.where(r["ev"])[0]
    S_ev = np.interp(r["md"][ev], r["md"][nodes], smean)
    sd_ev = np.interp(r["md"][ev], r["md"][nodes], ssd)
    tvt = S_ev - r["z"][ev]
    t0, dt, G = twg
    tvt = np.clip(tvt, t0 - 100.0, t0 + dt * (G.size - 1) + 100.0)
    return tvt, sd_ev


# ======================= candidates + gating (verbatim) =======================
def truncate_prefix(r, frac, min_keep=300, min_hold=150):
    es = r["es"]
    es2 = max(min_keep, int(es * frac))
    if es2 >= es - min_hold:
        return None
    tvti2 = r["tvti"][:es].copy()
    tvti2[es2:] = np.nan
    return dict(md=r["md"][:es], x=r["x"][:es], y=r["y"][:es], z=r["z"][:es],
                gr=r["gr"][:es], tvti=tvti2, n=es, es=es2, ev=~np.isfinite(tvti2))


def predict_candidates(r, twg, cfg, spatial=None):
    es, n = r["es"], r["n"]
    ev = np.where(r["ev"])[0]
    a_tvt = float(r["tvti"][es - 1])
    nodes = np.arange(es, n, cfg["DELTA"])
    if nodes.size == 0 or nodes[-1] != n - 1:
        nodes = np.r_[nodes, n - 1].astype(int)
    dmd_n = r["md"][nodes] - r["md"][es - 1]
    cands = {"B0": np.full(ev.size, a_tvt)}
    priors = [(a_tvt + r["z"][nodes],
               cfg["SIGP0"] * (1.0 + dmd_n / 2000.0), 0.5)]
    if spatial is not None:
        cands["B4"] = (spatial["a_ev"] + spatial["c_w"]) - r["z"][ev]
        s1 = (cfg["SIGP"] * np.maximum(1.0, spatial["d0n"] / 500.0)
              * (1.0 + dmd_n / 4000.0))
        priors.append((spatial["a_nod"] + spatial["c_w"], s1, 0.5))
    pf, sd = filter_predict_tvt(r, twg, priors, cfg)
    cands["FILTER"] = pf
    if "B4" in cands:
        cands["FILTERxB4"] = 0.5 * (pf + cands["B4"])
    return cands, sd


def pseudo_eval(r, twg, cfg, spatial_fn=None):
    r2 = truncate_prefix(r, cfg["PS_FRAC"])
    if r2 is None:
        return None
    sp2 = spatial_fn(r2) if spatial_fn is not None else None
    cands, _ = predict_candidates(r2, twg, cfg, sp2)
    truth = r["tvti"][r2["es"]:r2["n"]]
    out = {}
    for k, p in cands.items():
        e = p - truth
        e = e[np.isfinite(e)]
        if e.size:
            out[k] = float(np.sqrt(np.mean(e * e)))
    return out


def gate_pick(ps, rule):
    # returns (candidate_key, weight); prediction = w*cand + (1-w)*B0
    if not ps or "B0" not in ps:
        return "B0", 1.0
    eng = [k for k in ("FILTER", "FILTERxB4", "B4") if k in ps]
    if not eng:
        return "B0", 1.0
    k = min(eng, key=lambda q: ps[q])
    if rule == "soft":
        w = ps["B0"] ** 2 / (ps[k] ** 2 + ps["B0"] ** 2 + 1e-12)
        return k, float(w)
    return (k, 1.0) if ps[k] <= float(rule) * ps["B0"] else ("B0", 1.0)


def spatial_for(r, tree, vals):
    es, n = r["es"], r["n"]
    if es < 10:
        return None
    ev = np.where(r["ev"])[0]
    j0 = max(0, es - CONFIG["ANCHOR_FT"])
    pr = np.arange(j0, es, 10)
    a_pr, _ = idw(tree, vals, np.c_[r["x"][pr], r["y"][pr]])
    c = r["tvti"][pr] + r["z"][pr] - a_pr
    c = c[np.isfinite(c)]
    if c.size < 5:
        return None
    nodes = np.arange(es, n, CONFIG["DELTA"])
    if nodes.size == 0 or nodes[-1] != n - 1:
        nodes = np.r_[nodes, n - 1].astype(int)
    a_ev, d0 = idw(tree, vals, np.c_[r["x"][ev], r["y"][ev]])
    a_nod, d0n = idw(tree, vals, np.c_[r["x"][nodes], r["y"][nodes]])
    return dict(a_ev=a_ev, c_w=float(np.median(c)), d0=d0, a_nod=a_nod, d0n=d0n)


# ======================= parallel harness (local) =======================
# populated in setup(); inherited by fork'd workers
_W, _TWD, _TWG, _FOLD, _FTREE = {}, {}, {}, {}, {}


def _rmse_sse(pred, truth):
    e = pred - truth
    e = e[np.isfinite(e)]
    if e.size == 0:
        return None, 0
    return float(np.sum(e * e)), int(e.size)


def work(task):
    """task = (well, cfg, mode). mode in {'tune','cv'}."""
    w, cfg, mode = task
    r = _W[w]
    twg = _TWG[w]
    tree, vals = _FTREE[_FOLD[w]]
    truth = r["tvt"][r["ev"]]
    if mode == "tune":
        try:
            spat = spatial_for(r, tree, vals)
            cands, _ = predict_candidates(r, twg, cfg, spat)
            sse, nn = _rmse_sse(cands["FILTER"], truth)
            return dict(w=w, sse=sse, n=nn)
        except Exception as e:
            return dict(w=w, error=repr(e))
    # mode == "cv"
    try:
        spat = spatial_for(r, tree, vals)
        cands, sd = predict_candidates(r, twg, cfg, spat)
        ps = pseudo_eval(r, twg, cfg, lambda rr: spatial_for(rr, tree, vals))
        sse, nk, rmse = {}, {}, {}
        for k, p in cands.items():
            s, nn = _rmse_sse(p, truth)
            if s is not None:
                sse[k] = s; nk[k] = nn; rmse[k] = math.sqrt(s / nn)
        for rule in CONFIG["GATE_RULES"]:
            k, wgt = gate_pick(ps, rule)
            p = wgt * cands[k] + (1 - wgt) * cands["B0"]
            s, nn = _rmse_sse(p, truth)
            if s is not None:
                mk = "GATED_" + rule
                sse[mk] = s; nk[mk] = nn; rmse[mk] = math.sqrt(s / nn)
        return dict(w=w, sse=sse, nk=nk, rmse=rmse, ps=ps, sd=float(np.mean(sd)))
    except Exception as e:
        n = int(r["ev"].sum())
        b0 = np.full(n, float(r["tvti"][r["es"] - 1]))
        s, nn = _rmse_sse(b0, truth)
        sse, nk, rmse = {}, {}, {}
        for rule in CONFIG["GATE_RULES"]:
            mk = "GATED_" + rule
            sse[mk] = s; nk[mk] = nn; rmse[mk] = math.sqrt(s / nn) if nn else float("nan")
        return dict(w=w, sse=sse, nk=nk, rmse=rmse, ps=None, error=repr(e))


def pooled_table(results):
    ssq, cnt, perwell = {}, {}, {}
    for res in results:
        for m, s in res.get("sse", {}).items():
            ssq[m] = ssq.get(m, 0.0) + s
            cnt[m] = cnt.get(m, 0) + res["nk"][m]
            perwell.setdefault(m, {})[res["w"]] = res["rmse"][m]
    tab = {m: math.sqrt(ssq[m] / cnt[m]) for m in ssq if cnt[m]}
    return tab, perwell


# ======================= main =======================
def setup(limit=None):
    sec("1. LOAD (%s | DATA=%s)" % (NB, DATA))
    tr_w = wells_in(TRAIN_DIR)
    if limit:
        tr_w = tr_w[:limit]
    errors = 0
    for w in tr_w:
        try:
            _W[w] = load_hz(os.path.join(TRAIN_DIR, w + "__horizontal_well.csv"))
            _TWD[w] = load_tw(os.path.join(TRAIN_DIR, w + "__typewell.csv"))
        except Exception:
            errors += 1
    cvw = sorted(_W.keys())
    for i, w in enumerate(cvw):
        _FOLD[w] = i % CONFIG["N_FOLDS"]
    for w in cvw:
        tt, tg = _TWD[w]
        if tt.size >= 10:
            _TWG[w] = build_tw_grid(tt, tg, CONFIG["DT_TW"])
    print("loaded %d wells (%d errors) | typewell grids: %d"
          % (len(_W), errors, len(_TWG)))
    sec("2. A-FIELD (fold trees)")
    for f in range(CONFIG["N_FOLDS"]):
        _FTREE[f] = build_tree([w for w in cvw if _FOLD[w] != f], _W)
    print("fold trees built [%.1fs]" % (time.time() - T0))
    return cvw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="use only first N wells (smoke)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--submit", action="store_true", help="also write submission.csv (local test = sample only)")
    args = ap.parse_args()

    REPORT = {"nb": NB, "config": {k: v for k, v in CONFIG.items()}}
    cvw = setup(args.limit)
    valid = [w for w in cvw if _W[w]["es"] >= 10 and _W[w]["ev"].sum() > 0 and w in _TWG]
    print("valid wells for CV:", len(valid))

    ex = ProcessPoolExecutor(max_workers=args.workers)

    # ---- 4. tuning TEMP x SIGP on subset (FILTER only) ----
    sec("4. TUNING (subset, FILTER only)")
    subset = valid[::CONFIG["SUBSET_STEP"]]
    tune = {}
    for temp in CONFIG["TEMP_GRID"]:
        for sp_ in CONFIG["SIGP_GRID"]:
            cfg = dict(CONFIG); cfg["TEMP"], cfg["SIGP"] = temp, sp_
            tasks = [(w, cfg, "tune") for w in subset]
            ssq = 0.0; cnt = 0
            for res in ex.map(work, tasks):
                if res.get("sse") is not None:
                    ssq += res["sse"]; cnt += res["n"]
            tune[(temp, sp_)] = math.sqrt(ssq / cnt) if cnt else float("nan")
            print("temp=%g sigp=%g -> subset FILTER RMSE %.3f [%.0fs]"
                  % (temp, sp_, tune[(temp, sp_)], time.time() - T0))
    best_temp, best_sp = min(tune, key=tune.get)
    CFG = dict(CONFIG); CFG["TEMP"], CFG["SIGP"] = best_temp, best_sp
    REPORT["tuning"] = {"grid": {("temp%g_sp%g" % k): round(v, 4) for k, v in tune.items()},
                        "best": {"temp": best_temp, "sigp": best_sp}}
    print("best: temp=%g sigp=%g" % (best_temp, best_sp))

    # ---- 5+6. full CV with gating ----
    sec("5. FULL CV WITH GATING")
    tasks = [(w, CFG, "cv") for w in valid]
    results, fails, PSTORE = [], [], {}
    done = 0
    for res in ex.map(work, tasks):
        results.append(res)
        if "error" in res:
            fails.append((res["w"], res["error"]))
        PSTORE[res["w"]] = res.get("ps")
        done += 1
        if done % 50 == 0:
            print("  ...%d/%d [%.0fs]" % (done, len(tasks), time.time() - T0))
    ex.shutdown()

    tab, perwell = pooled_table(results)
    print("failures:", len(fails), fails[:3])
    print()
    for m in sorted(tab, key=tab.get):
        print("  %-14s %.4f" % (m, tab[m]))
    REPORT["cv_table"] = {m: round(tab[m], 4) for m in tab}
    REPORT["cv_failures"] = len(fails)

    gated = {m: tab[m] for m in tab if m.startswith("GATED_")}
    BEST_RULE = (min(gated, key=gated.get)[len("GATED_"):]
                 if CONFIG["SUBMIT_RULE"] == "auto" else CONFIG["SUBMIT_RULE"])
    print("best gating rule:", BEST_RULE)
    REPORT["best_rule"] = BEST_RULE
    useng = [1 for w in PSTORE if PSTORE[w] and gate_pick(PSTORE[w], BEST_RULE)[0] != "B0"]
    REPORT["engine_used_frac"] = round(len(useng) / max(1, sum(1 for v in PSTORE.values() if v)), 3)
    print("engine deployed on %.0f%% of wells (of those with pseudo-eval)"
          % (100 * REPORT["engine_used_frac"]))

    # ---- 6. error analysis ----
    sec("6. ERROR ANALYSIS")
    bm = "GATED_" + BEST_RULE
    pw = pd.Series(perwell[bm]).sort_values(ascending=False)
    print("per-well RMSE (%s):" % bm, {k: round(v, 2) for k, v in qdict(pw.values).items()})
    wtab = pd.DataFrame({"rmse": pw.head(12)})
    wtab["b0"] = [perwell.get("B0", {}).get(w, np.nan) for w in wtab.index]
    wtab["filter"] = [perwell.get("FILTER", {}).get(w, np.nan) for w in wtab.index]
    wtab["ps_b0"] = [(PSTORE.get(w) or {}).get("B0", np.nan) for w in wtab.index]
    wtab["ps_flt"] = [(PSTORE.get(w) or {}).get("FILTER", np.nan) for w in wtab.index]
    print(wtab.to_string(float_format="%.2f"))
    REPORT["error_analysis"] = {"perwell": qdict(pw.values),
                                "worst12": {w: round(float(pw[w]), 2) for w in wtab.index}}

    # gate validity: does pseudo-eval predict real performance?
    ok = [w for w in pw.index
          if PSTORE.get(w) and "FILTER" in PSTORE[w] and w in perwell.get("FILTER", {})]
    cal = None
    if len(ok) > 20:
        psr = np.array([PSTORE[w]["FILTER"] / max(PSTORE[w]["B0"], 1e-9) for w in ok])
        rr = np.array([perwell["FILTER"][w] / max(perwell["B0"][w], 1e-9) for w in ok])
        cal = float(np.corrcoef(np.log(psr), np.log(rr))[0, 1])
        print("gate validity: corr(log pseudo ratio, log real ratio) = %.3f" % cal)
        REPORT["gate_validity_corr"] = round(cal, 3)

    # ---- plots ----
    make_plots(tab, perwell, PSTORE, BEST_RULE, ok, cal)

    # ---- optional submission (local test = 3 sample wells) ----
    if args.submit:
        write_submission(CFG, BEST_RULE, cvw, REPORT)

    REPORT["runtime_s"] = round(time.time() - T0, 1)
    outp = os.path.join(HERE, "artifacts", "report.json")
    with open(outp, "w") as f:
        json.dump(sanitize(REPORT), f, indent=1)
    sec("8. FINAL REPORT -> %s" % outp)
    print("=====BEGIN_ROGII_EXP245_REPORT=====")
    print(json.dumps(sanitize(REPORT), indent=1))
    print("=====END_ROGII_EXP245_REPORT=====")


def write_submission(CFG, BEST_RULE, cvw, REPORT):
    sec("7. SUBMISSION (local test only)")
    sub = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))
    parts = sub["id"].str.rsplit("_", n=1, expand=True)
    sub["well"], sub["row"] = parts[0], parts[1].astype(int)
    sub_wells = set(sub["well"].unique())
    ctrl = [w for w in cvw if w not in sub_wells]
    tree_all = build_tree(ctrl if ctrl else cvw, _W)
    gmed = float(np.nanmedian([_W[w]["tvti"][_W[w]["es"] - 1] for w in cvw if _W[w]["es"] > 0]))
    out = np.full(len(sub), np.nan)
    counts = {}
    for w, g in sub.groupby("well"):
        rows = g["row"].to_numpy()
        try:
            r = load_hz(os.path.join(TEST_DIR, w + "__horizontal_well.csv"))
            tt, tg = load_tw(os.path.join(TEST_DIR, w + "__typewell.csv"))
            twg = build_tw_grid(tt, tg, CONFIG["DT_TW"])
            spat = spatial_for(r, *tree_all)
            cands, sd = predict_candidates(r, twg, CFG, spat)
            ps = pseudo_eval(r, twg, CFG, lambda rr: spatial_for(rr, *tree_all))
            k, wgt = gate_pick(ps, BEST_RULE)
            pred_ev = wgt * cands[k] + (1 - wgt) * cands["B0"]
            counts[k] = counts.get(k, 0) + 1
            lut = np.full(r["n"], np.nan)
            lut[np.where(r["ev"])[0]] = pred_ev
            p = lut[np.clip(rows, 0, r["n"] - 1)]
            hold = float(r["tvti"][r["es"] - 1]) if r["es"] > 0 else gmed
            p = np.where(np.isfinite(p), p, hold)
        except Exception:
            counts["FALLBACK"] = counts.get("FALLBACK", 0) + 1
            p = np.full(rows.size, gmed)
        p = np.where(np.isfinite(p), p, gmed)
        out[g.index.to_numpy()] = p
    outp = os.path.join(HERE, "artifacts", "submission.csv")
    pd.DataFrame({"id": sub["id"], "tvt": out}).to_csv(outp, index=False)
    print("submission ->", outp, "| choices:", counts)
    REPORT["submission"] = {"rule": BEST_RULE, "choices": counts}


def _setup_font():
    import matplotlib
    matplotlib.use("Agg")
    try:
        import japanize_matplotlib  # noqa
        return
    except Exception:
        pass
    try:
        from matplotlib import font_manager
        for f in glob.glob(os.path.expanduser("~") + "/**/ipaexg.ttf", recursive=True):
            font_manager.fontManager.addfont(f)
            matplotlib.rcParams["font.family"] = "IPAexGothic"
            break
    except Exception:
        pass


def make_plots(tab, perwell, PSTORE, BEST_RULE, ok, cal):
    _setup_font()
    import matplotlib.pyplot as plt
    outdir = os.path.join(HERE, "artifacts")
    # 1) CV RMSE per method
    order = ["B0", "B4", "FILTER", "FILTERxB4"] + ["GATED_" + r for r in CONFIG["GATE_RULES"]]
    order = [m for m in order if m in tab]
    fig, axp = plt.subplots(figsize=(9, 3.5))
    vals = [tab[m] for m in order]
    cols = ["#999999" if not m.startswith("GATED") else "#0072B2" for m in order]
    best_m = "GATED_" + BEST_RULE
    cols = ["#D55E00" if m == best_m else c for m, c in zip(order, cols)]
    axp.bar(order, vals, color=cols)
    axp.axhline(tab.get("B0", np.nan), ls="--", c="k", lw=0.8, label="B0 床")
    for i, v in enumerate(vals):
        axp.text(i, v, "%.3f" % v, ha="center", va="bottom", fontsize=7)
    axp.set_ylabel("pooled RMSE (ft)"); axp.set_title("exp245 手法別 honest CV RMSE")
    axp.tick_params(axis="x", rotation=30); axp.legend(); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "cv_rmse_by_method.png"), dpi=120); plt.close(fig)
    # 2) gate validity scatter
    if cal is not None and len(ok) > 20:
        psr = np.array([PSTORE[w]["FILTER"] / max(PSTORE[w]["B0"], 1e-9) for w in ok])
        rr = np.array([perwell["FILTER"][w] / max(perwell["B0"][w], 1e-9) for w in ok])
        fig, axp = plt.subplots(figsize=(5, 5))
        axp.scatter(psr, rr, s=10, alpha=0.5, c="#0072B2")
        axp.axhline(1, ls="--", c="k", lw=0.6); axp.axvline(1, ls="--", c="k", lw=0.6)
        lim = [min(psr.min(), rr.min()) * 0.9, max(psr.max(), rr.max()) * 1.1]
        axp.plot(lim, lim, c="#D55E00", lw=0.8)
        axp.set_xscale("log"); axp.set_yscale("log")
        axp.set_xlabel("pseudo FILTER/B0 比 (リハーサル)")
        axp.set_ylabel("real FILTER/B0 比 (評価ゾーン)")
        axp.set_title("ゲート妥当性 corr(log,log)=%.3f" % cal)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "gate_validity.png"), dpi=120); plt.close(fig)
    # 3) per-well RMSE distribution best vs B0
    fig, axp = plt.subplots(figsize=(8, 3.5))
    bw = np.array(list(perwell[best_m].values()))
    b0 = np.array([perwell.get("B0", {}).get(w, np.nan) for w in perwell[best_m]])
    bins = np.linspace(0, np.nanpercentile(np.r_[bw, b0], 99), 40)
    axp.hist(b0, bins=bins, alpha=0.5, label="B0", color="#999999")
    axp.hist(bw, bins=bins, alpha=0.5, label=best_m, color="#D55E00")
    axp.set_xlabel("per-well RMSE (ft)"); axp.set_ylabel("井数")
    axp.set_title("exp245 井別RMSE分布 (B0 vs %s)" % best_m)
    axp.legend(); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "perwell_hist.png"), dpi=120); plt.close(fig)
    print("plots ->", outdir)


if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method("fork", force=True)
    except RuntimeError:
        pass
    main()
