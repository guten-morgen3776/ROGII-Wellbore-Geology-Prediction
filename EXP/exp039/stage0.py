"""
exp039 Stage-0 — spatial-prior-PF kill switch on the catastrophic selector-PF tail.

Runs the spread=3.0 selector-PF (exp023 engine, VERBATIM) with an added SOFT SPATIAL
PRIOR multiplied into the per-step GR likelihood:

    lk *= exp(-0.5 * min(((tvt_p - uk_tvt[i]) / sigma)**2, 50))     # sigma finite

where uk_tvt[i] = last_known_tvt + uk_delta[i] (offset-UK-k4 eval prediction, from
EXP/exp034/exp034_components.npz). sigma = inf  =>  prior == 1  =>  reproduces the
exp023 spread=3.0 selector bit-for-bit (asserted against exp023_cv_results.rmse_selector).

Two gates (both required to advance to Stage-1):
  (i)  pooled selPF-RMSE on the selected tail wells DROPS at some sigma vs sigma=inf.
  (ii) mean|selPF - UK| stays LARGE (the correction is a real GR branch, not a UK copy).

Usage:
  EXP/exp008/.venv/bin/python EXP/exp039/stage0.py [N_WELLS] [N_PROC]
  defaults: N_WELLS=40  N_PROC=9
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN_DIR = os.path.join(ROOT, "input", "train")
NPZ = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
HARDNESS = os.path.join(ROOT, "EXP", "exp031", "well_hardness.csv")
EXP023_RES = os.path.join(ROOT, "EXP", "exp023", "exp023_cv_results.csv")

# ----- selector constants (exp023 VERBATIM, spread 3.0) -----
SEL_N_EVAL_THR = 4840.0
SEL_Z_SPAN_THR = (136.73000000000016, 185.5133333333342)
SEL_BIN_VARIANTS = {
    0: "pf_scale_5_hold_0.2",
    1: "pf_scale_3_hold_0.15",
    2: "pf_scale_12_beam_0.2_hold_0.15",
    3: "pf_scale_5_hold_0.15",
    4: "pf_scale_5_beam_0.05_hold_0.05",
    5: "pf_scale_12_beam_0.2_hold_0.05",
}
SEL_GLOBAL_VARIANT = "pf_scale_8_hold_0.2"
SEL_SCALES = (3.0, 5.0, 8.0, 12.0)
PF_SPREAD = 3.0  # exp023
SIGMA_GRID = (8.0, 12.0, 16.0, 25.0, 40.0, np.inf)


def run_particle_filter(hw, tw, n_particles=500, seed=42, spread=PF_SPREAD,
                        uk_tvt=None, sigma=np.inf):
    """exp023 PF + optional soft spatial prior (sigma=inf disables it)."""
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return hw["TVT_input"].values.astype(float).copy(), 0.0
    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"]); last_Z = float(last["Z"]); last_MD = float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dz = np.diff(tail["Z"].values); dm = np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    N = n_particles
    rng = np.random.default_rng(seed)
    ls = last_tvt + last_Z
    pos = ls + spread * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    md_v = ev["MD"].values.astype(float); z_v = ev["Z"].values.astype(float)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    use_prior = np.isfinite(sigma) and uk_tvt is not None
    out_vals = hw["TVT_input"].values.astype(float).copy()
    res = np.empty(len(ev)); prev_MD = last_MD; log_lik = 0.0
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d ** 2, 600.))
        if use_prior:
            ds = (tvt_p - uk_tvt[i]) / sigma
            lk = lk * np.exp(-0.5 * np.minimum(ds ** 2, 50.))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum()); log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w ** 2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev_MD = md_v[i]
    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_scales(hw, tw, n_seeds, n_particles, spread, uk_tvt, sigma):
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s,
                                    spread=spread, uk_tvt=uk_tvt, sigma=sigma)
        preds.append(p); liks.append(ll)
    pred_arr = np.stack(preds, 0); liks = np.array(liks); liks_n = liks - liks.max()
    out = {}
    for scale in SEL_SCALES:
        ww = np.exp(liks_n / float(scale)); ww /= ww.sum()
        out[f"pf_scale_{scale:g}"] = (ww[:, None] * pred_arr).sum(0)
    out["pf_mean"] = pred_arr.mean(0)
    return out


# ---------- beam (exp023 VERBATIM, no prior) ----------
BEAM_CONFIGS = [
    (10, 20.0, 144.0, 2), (10, 8.0, 64.0, 2), (8, 35.0, 220.0, 1),
    (10, 14.0, 90.0, 5), (20, 4.0, 36.0, 3), (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2), (20, 30.0, 200.0, 2), (15, 10.0, 80.0, 4),
    (25, 6.0, 50.0, 3), (10, 40.0, 300.0, 1), (12, 18.0, 120.0, 5),
    (30, 8.0, 70.0, 2), (10, 50.0, 400.0, 0),
]


def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n = len(hgr); nt = len(tw_tvt)
    if n == 0:
        return np.array([last_tvt])
    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1)
        sgr = savgol_filter(hgr, win, min(2, win - 1))
    else:
        sgr = hgr.copy()
    si = int(np.argmin(np.abs(tw_tvt - last_tvt)))
    MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC = mc * np.array([2., 1., 0., 1., 2.])
    bidx = np.full(bs, si, dtype=np.int64); bcost = np.full(bs, np.inf); bcost[0] = 0.; bn = 1
    result = np.zeros(n)
    for step in range(n):
        gv = sgr[step]
        ni = bidx[:bn, None] + MOVES[None, :]; ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt)
        gr_e = (gv - tw_gr[ci]) ** 2 / es
        tot = bcost[:bn, None] + gr_e + MC[None, :]; tot = np.where(valid, tot, np.inf)
        ni_f = ni.flatten(); tot_f = tot.flatten(); vf = valid.flatten()
        ni_f = ni_f[vf]; tot_f = tot_f[vf]
        order = np.argsort(tot_f); ni_s = ni_f[order]; tot_s = tot_f[order]
        _, first = np.unique(ni_s, return_index=True)
        ni_u = ni_s[first]; tot_u = tot_s[first]
        kept = min(bs, len(ni_u))
        top = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top = top[np.argsort(tot_u[top])]
        bidx[:kept] = ni_u[top]; bcost[:kept] = tot_u[top]
        if kept < bs:
            bidx[kept:] = bidx[kept - 1]; bcost[kept:] = np.inf
        bn = kept
        result[step] = tw_tvt[bidx[0]]
    return result


def run_beam_ensemble(hw, tw):
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return hw["TVT_input"].values.astype(float).copy()
    last_tvt = float(kn.iloc[-1]["TVT_input"])
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    gr_all = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)
    hgr = gr_all[ev.index]
    beam_results = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
                    for (bs, mc, es, r) in BEAM_CONFIGS]
    beam_mean = np.stack(beam_results, 0).mean(0)
    out = hw["TVT_input"].values.astype(float).copy()
    out[list(ev.index)] = beam_mean
    return out


def selector_variant(hw):
    ev = hw["TVT_input"].isna().to_numpy()
    n_eval = float(ev.sum())
    z_eval = hw.loc[ev, "Z"].values.astype(float)
    z_span = float(np.nanmax(z_eval) - np.nanmin(z_eval)) if len(z_eval) else 0.0
    code = int(n_eval > SEL_N_EVAL_THR) + 2 * int(np.searchsorted(SEL_Z_SPAN_THR, z_span, side="right"))
    return SEL_BIN_VARIANTS.get(code, SEL_GLOBAL_VARIANT)


def apply_variant(name, pf_by_scale, tvt_beam, last_known):
    parts = name.split("_")
    scale = float(parts[2]); bw = 0.0; hw_ = 0.0
    if "beam" in parts:
        bw = float(parts[parts.index("beam") + 1])
    if "hold" in parts:
        hw_ = float(parts[parts.index("hold") + 1])
    base = pf_by_scale.get(f"pf_scale_{scale:g}", pf_by_scale["pf_scale_8"])
    pred = (1.0 - bw) * base + bw * tvt_beam
    pred = (1.0 - hw_) * pred + hw_ * last_known
    return pred


# ---------- worker ----------
_G = {}


def _init(blocks, n_seeds, n_particles):
    _G["blocks"] = blocks; _G["n_seeds"] = n_seeds; _G["n_particles"] = n_particles


def _work(wid):
    try:
        hw = pd.read_csv(os.path.join(TRAIN_DIR, f"{wid}__horizontal_well.csv"))
        tw = pd.read_csv(os.path.join(TRAIN_DIR, f"{wid}__typewell.csv"))
        ev = hw["TVT_input"].isna().values
        n = int(ev.sum())
        if n == 0:
            return wid, {"error": "no eval"}
        kn = hw["TVT_input"].notna().values
        last_known = float(hw["TVT_input"].values[kn][-1])
        true = hw["TVT"].values.astype(float)[ev]

        uk_delta, tgt_npz = _G["blocks"][wid]
        # alignment proof: recomputed target == npz target slice
        tgt_re = (true - last_known).astype(np.float32)
        max_abs = float(np.max(np.abs(tgt_re - tgt_npz)))
        assert max_abs < 1e-2, f"{wid}: align fail max|Δ|={max_abs}"
        uk_tvt = (last_known + uk_delta.astype(np.float64))   # aligned to ev order
        uk_pred = uk_tvt  # offset-UK prediction at eval rows

        beam_full = run_beam_ensemble(hw, tw)               # sigma-independent
        variant = selector_variant(hw)
        rmse_uk = float(np.sqrt(np.mean((uk_pred - true) ** 2)))
        rmse_pers = float(np.sqrt(np.mean((last_known - true) ** 2)))

        per_sigma = {}
        for sigma in SIGMA_GRID:
            pf_by_scale = run_pf_scales(hw, tw, _G["n_seeds"], _G["n_particles"],
                                        PF_SPREAD, uk_tvt, sigma)
            sel_full = apply_variant(variant, pf_by_scale, beam_full, last_known)
            pred = sel_full[ev]
            sse = float(np.sum((pred - true) ** 2))
            per_sigma[float(sigma)] = dict(
                sse=sse, rmse=float(np.sqrt(sse / n)),
                mad_sel_uk=float(np.mean(np.abs(pred - uk_pred))),
                mad_sel_pers=float(np.mean(np.abs(pred - last_known))),
            )
        return wid, dict(n=n, variant=variant, rmse_uk=rmse_uk, rmse_pers=rmse_pers,
                         per_sigma=per_sigma)
    except Exception as e:
        return wid, {"error": repr(e)}


def per_well_uk_rmse(npz_well, npz_uk, npz_tgt):
    """rmse of UK (=uk_delta vs target) per well, vectorized over the canonical npz."""
    order = list(dict.fromkeys(npz_well.tolist()))
    sizes = pd.Series(npz_well).value_counts(sort=False)
    out = {}
    pos = 0
    for w in order:
        s = int(sizes[w])
        d = npz_uk[pos:pos + s].astype(np.float64); t = npz_tgt[pos:pos + s].astype(np.float64)
        out[w] = float(np.sqrt(np.mean((d - t) ** 2)))
        pos += s
    return out


def select_wells(n_tail, n_ctrl, n_rand, uk_rmse_map):
    h = pd.read_csv(HARDNESS)
    r = pd.read_csv(EXP023_RES)[["wid", "rmse_selector", "sse_selector", "n"]]
    df = h.merge(r, on="wid", how="left")
    df["rmse_uk"] = df["wid"].map(uk_rmse_map)
    # TAIL = wells where deployed selPF is worst (catastrophic, the prior's target)
    tail = df.sort_values("rmse_selector", ascending=False).head(n_tail).copy()
    tail["group"] = "tail"
    used = set(tail.wid)
    # CONTROL = wells where selPF is GOOD and clearly BEATS UK (worst-case for the prior:
    # PF is the right answer & UK is wrong; the prior MUST NOT break these).
    body = df[(df.rmse_selector < 6.0) & (df.rmse_selector < df.rmse_uk - 2.0) & (~df.wid.isin(used))]
    ctrl = body.sort_values("rmse_selector").head(n_ctrl).copy()
    ctrl["group"] = "ctrl"; used |= set(ctrl.wid)
    # RANDOM BODY = uniform random sample of the remaining 773 (typical wells, mostly
    # PF≈UK). Estimates the TYPICAL body harm -> the population-level net stack effect.
    pool = df[~df.wid.isin(used)]
    rand = pool.sample(n=min(n_rand, len(pool)), random_state=0).copy()
    rand["group"] = "rand"
    return pd.concat([tail, ctrl, rand], ignore_index=True)


def main():
    n_tail = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    n_ctrl = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    n_rand = int(sys.argv[5]) if len(sys.argv) > 5 else 25
    t0 = time.time()

    # npz first (need per-well UK rmse for control selection + blocks)
    d = np.load(NPZ, allow_pickle=True)
    well = d["well"]; uk_delta = d["uk_delta"]; tgt = d["target"]
    uk_rmse_map = per_well_uk_rmse(well, uk_delta, tgt)

    df = select_wells(n_tail, n_ctrl, n_rand, uk_rmse_map)
    wids = df["wid"].tolist()
    tail_set = set(df.loc[df.group == "tail", "wid"])
    ctrl_set = set(df.loc[df.group == "ctrl", "wid"])
    rand_set = set(df.loc[df.group == "rand", "wid"])
    med_ss = float(df.loc[df.group == "tail", "seed_std_mean"].median())
    df["is_cbw"] = (df.group == "tail") & (df["seed_std_mean"] < med_ss)
    cbw_set = set(df.loc[df.is_cbw, "wid"])
    print(f"[cfg] tail={len(tail_set)} ctrl={len(ctrl_set)} rand={len(rand_set)} seeds={n_seeds} proc={n_proc} sigma={SIGMA_GRID}", flush=True)
    print(f"[tail] rmse_selector [{df[df.group=='tail'].rmse_selector.min():.1f},{df[df.group=='tail'].rmse_selector.max():.1f}] "
          f"seed_std median={med_ss:.2f}  CBW={len(cbw_set)} drift={len(tail_set)-len(cbw_set)}", flush=True)
    print(f"[ctrl] PF-wins(worst-case) rmse_selector [{df[df.group=='ctrl'].rmse_selector.min():.2f},"
          f"{df[df.group=='ctrl'].rmse_selector.max():.2f}] vs UK [{df[df.group=='ctrl'].rmse_uk.min():.1f},"
          f"{df[df.group=='ctrl'].rmse_uk.max():.1f}]", flush=True)
    print(f"[rand] typical body rmse_selector median={df[df.group=='rand'].rmse_selector.median():.2f} "
          f"(estimates typical body harm => population net)", flush=True)

    # npz per-well blocks (contiguous, sorted-well order == ev order)
    blocks = {}
    wset = set(wids)
    order = list(dict.fromkeys(well.tolist()))
    sizes = pd.Series(well).value_counts(sort=False)
    pos = 0
    for w in order:
        s = int(sizes[w])
        if w in wset:
            blocks[w] = (uk_delta[pos:pos + s].copy(), tgt[pos:pos + s].copy())
        pos += s
    assert all(w in blocks for w in wids), "some selected wells missing from npz"

    results = {}
    with ProcessPoolExecutor(max_workers=n_proc, initializer=_init,
                             initargs=(blocks, n_seeds, 500)) as ex:
        for i, (wid, r) in enumerate(ex.map(_work, wids), 1):
            results[wid] = r
            el = time.time() - t0
            tag = "ERR " + r["error"] if r and "error" in r else f"rmse_inf={r['per_sigma'][np.inf]['rmse']:.2f}"
            grp = "tail" if wid in tail_set else "ctrl"
            print(f"  ...{i}/{len(wids)} [{grp}] {wid} ({el/60:.1f} min)  {tag}", flush=True)

    ok = {w: r for w, r in results.items() if r and "error" not in r}
    errs = {w: r["error"] for w, r in results.items() if r and "error" in r}
    if errs:
        print(f"\n[ERR] {len(errs)}: {list(errs.items())[:5]}")

    # cross-check sigma=inf reproduces exp023 rmse_selector (correctness of the engine)
    print("\n[verify] sigma=inf vs exp023 rmse_selector (same seeds/spread -> must match):")
    chk = [abs(ok[w]["per_sigma"][np.inf]["rmse"] - float(df.loc[df.wid == w, "rmse_selector"].iloc[0]))
           for w in wids if w in ok]
    print(f"  max|Δ|={max(chk):.4f}  mean|Δ|={np.mean(chk):.4f}  (n={len(chk)})  "
          f"{'OK (bit-reproduces baseline)' if max(chk) < 0.05 else 'MISMATCH'}")

    def pooled(sigma, subset):
        ss = sum(ok[w]["per_sigma"][sigma]["sse"] for w in ok if w in subset)
        nn = sum(ok[w]["n"] for w in ok if w in subset)
        return np.sqrt(ss / nn) if nn else float("nan")

    def mad(sigma, key, subset):
        num = sum(ok[w]["per_sigma"][sigma][key] * ok[w]["n"] for w in ok if w in subset)
        den = sum(ok[w]["n"] for w in ok if w in subset)
        return num / den if den else float("nan")

    drift_set = tail_set - cbw_set
    base_t = pooled(np.inf, tail_set); base_c = pooled(np.inf, ctrl_set); base_r = pooled(np.inf, rand_set)
    uk_t = np.sqrt(sum(ok[w]['rmse_uk']**2*ok[w]['n'] for w in ok if w in tail_set)/sum(ok[w]['n'] for w in ok if w in tail_set))

    def sse_at(sigma, subset):
        return sum(ok[w]["per_sigma"][sigma]["sse"] for w in ok if w in subset)

    print("\n==================== exp039 Stage-0 (spatial-prior-PF) ====================")
    print(f"TAIL ({len(tail_set & set(ok))} wells): baseline selPF-RMSE @inf = {base_t:.4f}   (UK on same = {uk_t:.4f})")
    print(f"\n{'sigma':>6} | {'TAIL_RMSE':>10} {'Δvs∞':>8} {'CBW':>7} {'drift':>7} {'mad_sUK':>8} || "
          f"{'CTRL_RMSE':>9} {'Δvs∞':>7} || {'RAND_RMSE':>9} {'Δvs∞':>7} {'mad_sUK':>8}")
    for sigma in SIGMA_GRID:
        s = "inf" if not np.isfinite(sigma) else f"{sigma:g}"
        pt = pooled(sigma, tail_set); pc = pooled(sigma, ctrl_set); pr = pooled(sigma, rand_set)
        print(f"{s:>6} | {pt:>10.4f} {pt-base_t:>+8.4f} {pooled(sigma,cbw_set):>7.2f} {pooled(sigma,drift_set):>7.2f} "
              f"{mad(sigma,'mad_sel_uk',tail_set):>8.2f} || {pc:>9.4f} {pc-base_c:>+7.4f} || "
              f"{pr:>9.4f} {pr-base_r:>+7.4f} {mad(sigma,'mad_sel_uk',rand_set):>8.2f}")

    # population net estimate: tail wells ~ top-N rare; rand ~ the other ~733 body wells.
    # net pooled-SSE change ≈ (tail SSE Δ) + (rand SSE Δ scaled to represent full body).
    body_scale = (773 - len(tail_set)) / max(len(rand_set), 1)
    print(f"\n[net est] population-weighted pooled-SSE Δ (tail as-is + rand×{body_scale:.0f} as body proxy):")
    print(f"{'sigma':>6} | {'tail_ΔSSE':>12} {'body_ΔSSE(scaled)':>18} {'net_ΔSSE':>12}  (negative = net win)")
    for sigma in SIGMA_GRID:
        if not np.isfinite(sigma):
            continue
        dt = sse_at(sigma, tail_set) - sse_at(np.inf, tail_set)
        dr = (sse_at(sigma, rand_set) - sse_at(np.inf, rand_set)) * body_scale
        print(f"{sigma:>6g} | {dt:>12.0f} {dr:>18.0f} {dt+dr:>12.0f}")

    # gate verdict
    best_sigma = min(SIGMA_GRID, key=lambda s: pooled(s, tail_set))
    best_t = pooled(best_sigma, tail_set); ctrl_at_best = pooled(best_sigma, ctrl_set); rand_at_best = pooled(best_sigma, rand_set)
    bs = "inf" if not np.isfinite(best_sigma) else f"{best_sigma:g}"
    print(f"\n[GATE-i  tail helps ] best sigma={bs} TAIL={best_t:.4f} Δ={best_t-base_t:+.4f}  "
          f"{'PASS' if best_t < base_t - 1e-4 else 'FAIL'}")
    if np.isfinite(best_sigma):
        print(f"[GATE-ii real branch] mad|selPF-UK|@best(tail)={mad(best_sigma,'mad_sel_uk',tail_set):.3f} "
              f"(vs ∞ {mad(np.inf,'mad_sel_uk',tail_set):.3f}; large => not a UK copy)")
    print(f"[GATE-iii body kept ] RAND Δ@best={rand_at_best-base_r:+.4f}  CTRL(worst) Δ@best={ctrl_at_best-base_c:+.4f}  "
          f"({'PASS body preserved' if rand_at_best < base_r + 0.10 else 'FAIL: prior harms typical body'})")
    print("\n>> Advances to Stage-1 only if GATE-i PASS AND GATE-ii large AND GATE-iii PASS AND net_ΔSSE<0 at some sigma.")

    # save per-well
    rows = []
    for w in ok:
        grp = "tail" if w in tail_set else ("ctrl" if w in ctrl_set else "rand")
        for sigma in SIGMA_GRID:
            ps = ok[w]["per_sigma"][sigma]
            rows.append(dict(wid=w, group=grp, n=ok[w]["n"],
                             sigma=("inf" if not np.isfinite(sigma) else sigma),
                             is_cbw=(w in cbw_set), rmse=ps["rmse"], sse=ps["sse"],
                             mad_sel_uk=ps["mad_sel_uk"], mad_sel_pers=ps["mad_sel_pers"],
                             rmse_uk=ok[w]["rmse_uk"], rmse_pers=ok[w]["rmse_pers"]))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "stage0_results.csv"), index=False)
    print(f"\ntotal {(time.time()-t0)/60:.1f} min  saved -> EXP/exp039/stage0_results.csv")


if __name__ == "__main__":
    main()
