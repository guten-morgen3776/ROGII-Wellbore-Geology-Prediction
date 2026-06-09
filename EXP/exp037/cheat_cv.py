"""
exp037 - "Cheat method" verification: GR scale-transform fit instead of trajectory tracking.

Core idea (idea.md):
  normal  = track the horizontal trajectory sequentially (hard)
  cheat   = exploit "it only moves in a narrow range" -> linearly transform the
            typewell GR(TVT) profile to fit the horizontal GR, read off TVT.

Step 2 (the headline): fit (a, offset) so that  TVT(i) = a*base(i) + offset
matches horizontal GR to typewell GR, then output that TVT.

This script evaluates the idea (and a clean decomposition of it) leak-free on the
full 773 train wells, pooled RMSE, vs the persistence anchor and the flat-level
oracle ceiling.

Leak discipline: predictors see only MD, X, Y, Z, GR, TVT_input (NaN in eval) and
the typewell (TVT, GR). True TVT is used ONLY for scoring (and the oracle line).
"""
import sys, glob, math
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool

INPUT = Path("input/train")
BAND = 40.0          # "narrow range" half-window (ft) around the persistence anchor
SMOOTH_WIN = 11      # GR smoothing window (samples)
MAX_FIT_PTS = 400    # subsample cap for the affine GR objective


def load(wid):
    hw = pd.read_csv(INPUT / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(INPUT / f"{wid}__typewell.csv")
    return hw, tw


def smooth(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def prep(hw, tw):
    """Return everything a predictor needs (leak-free)."""
    ev = hw["TVT_input"].isna().values
    kn = ~ev
    Z = hw["Z"].values.astype(float)
    gr = hw["GR"].values.astype(float)
    # interpolate NaN GR over row index for smoothing only
    idx = np.arange(len(gr))
    valid = ~np.isnan(gr)
    gr_f = gr.copy()
    if valid.sum() >= 2:
        gr_f[~valid] = np.interp(idx[~valid], idx[valid], gr[valid])
    else:
        gr_f[~valid] = np.nanmedian(gr) if valid.any() else 0.0
    gr_s = smooth(gr_f, SMOOTH_WIN)

    tw_T = tw["TVT"].values.astype(float)
    order = np.argsort(tw_T)
    tw_T = tw_T[order]
    tw_G = tw["GR"].values.astype(float)[order]

    anchor = float(hw["TVT_input"].values[kn][-1])

    # leak-free amplitude calibration: in the KNOWN zone we have horizontal GR and
    # true TVT (=TVT_input), so we know the typewell GR there -> fit horiz = A*twGR + B,
    # then map horizontal GR into typewell-GR scale as (grh - B)/A.
    A, B = 1.0, 0.0
    kv = kn & valid
    if kv.sum() >= 30:
        t_known = hw["TVT_input"].values[kv].astype(float)
        twg_known = np.interp(t_known, tw_T, tw_G)
        gh_known = gr_s[kv]
        # regress gh_known ~ A*twg_known + B
        if np.std(twg_known) > 1e-6:
            A = np.cov(twg_known, gh_known)[0, 1] / np.var(twg_known)
            B = gh_known.mean() - A * twg_known.mean()
            if abs(A) < 1e-3:
                A, B = 1.0, 0.0
    gr_in_tw = (gr_s - B) / A  # horizontal GR mapped to typewell GR scale

    return dict(ev=ev, kn=kn, Z=Z, valid=valid, gr_in_tw=gr_in_tw,
                tw_T=tw_T, tw_G=tw_G, anchor=anchor)


def tw_lookup(t, tw_T, tw_G):
    return np.interp(t, tw_T, tw_G)


# ---------------- predictors: return eval-zone TVT predictions ----------------

def p_flat(P):
    n = P["ev"].sum()
    return np.full(n, P["anchor"])


def p_zfollow(P):
    ev = P["ev"]
    dz = -P["Z"][ev]
    dz = dz - dz.mean()
    return P["anchor"] + dz      # level=anchor, shape follows -Z (a=1)


def _level_grid(P, lo, hi):
    """argmin over c0 in [lo,hi] of |twGR(c0) - target|, target = median calibrated
    horizontal GR in eval zone. (constant-TVT GR matching)."""
    ev = P["ev"]; valid = P["valid"]
    m = ev & valid
    if m.sum() < 5:
        return P["anchor"]
    target = np.median(P["gr_in_tw"][m])
    tw_T, tw_G = P["tw_T"], P["tw_G"]
    sel = (tw_T >= lo) & (tw_T <= hi)
    if sel.sum() < 2:
        return float(np.clip(P["anchor"], tw_T.min(), tw_T.max()))
    cand_T = tw_T[sel]; cand_G = tw_G[sel]
    j = np.argmin(np.abs(cand_G - target))
    return float(cand_T[j])


def p_gr_level_wide(P):
    c0 = _level_grid(P, P["tw_T"].min(), P["tw_T"].max())
    return np.full(P["ev"].sum(), c0)


def p_gr_level_narrow(P):
    a = P["anchor"]
    c0 = _level_grid(P, a - BAND, a + BAND)
    return np.full(P["ev"].sum(), c0)


def p_gr_affine(P):
    """Literal Step 2: TVT(i)=a*(-Z centered)+c0, fit (a,c0) to GR (narrow c0)."""
    ev = P["ev"]; valid = P["valid"]
    m = ev & valid
    n = ev.sum()
    if m.sum() < 10:
        return np.full(n, P["anchor"])
    dz_all = -P["Z"][ev]; dz_all = dz_all - dz_all.mean()
    # fit points (subsample)
    fit_mask = valid[ev]
    fit_dz = dz_all[fit_mask]
    fit_g = P["gr_in_tw"][ev][fit_mask]
    if len(fit_dz) > MAX_FIT_PTS:
        step = len(fit_dz) // MAX_FIT_PTS
        fit_dz = fit_dz[::step]; fit_g = fit_g[::step]
    tw_T, tw_G = P["tw_T"], P["tw_G"]
    a0 = P["anchor"]
    c0_grid = np.arange(a0 - BAND, a0 + BAND + 1e-9, 0.5)
    a_grid = [0.0, 0.5, 1.0, 1.5]
    best = (1e18, a0, 0.0)
    for a in a_grid:
        base = fit_dz * a
        for c0 in c0_grid:
            pred_g = tw_lookup(c0 + base, tw_T, tw_G)
            err = np.mean((pred_g - fit_g) ** 2)
            if err < best[0]:
                best = (err, c0, a)
    _, c0, a = best
    return c0 + a * dz_all


def p_oracle_flat(P, true_ev):
    return np.full(P["ev"].sum(), true_ev.mean())


PREDS = ["flat", "zfollow", "gr_level_wide", "gr_level_narrow", "gr_affine", "oracle_flat"]


def score_one(wid):
    hw, tw = load(wid)
    ev = hw["TVT_input"].isna().values
    n = int(ev.sum())
    if n == 0:
        return None
    true_ev = hw["TVT"].values.astype(float)[ev]
    P = prep(hw, tw)
    out = {"wid": wid, "n": n}
    preds = {
        "flat": p_flat(P),
        "zfollow": p_zfollow(P),
        "gr_level_wide": p_gr_level_wide(P),
        "gr_level_narrow": p_gr_level_narrow(P),
        "gr_affine": p_gr_affine(P),
        "oracle_flat": p_oracle_flat(P, true_ev),
    }
    for k, pr in preds.items():
        d = pr - true_ev
        out[f"sse_{k}"] = float(np.dot(d, d))
    # diagnostics for the level game
    out["anchor"] = P["anchor"]
    out["oracle_level"] = float(true_ev.mean())
    out["drift"] = out["oracle_level"] - P["anchor"]
    out["gr_level_pred"] = float(preds["gr_level_narrow"][0])
    out["gr_move"] = out["gr_level_pred"] - P["anchor"]
    return out


def pooled(rows, k):
    s = sum(r[f"sse_{k}"] for r in rows)
    nn = sum(r["n"] for r in rows)
    return math.sqrt(s / nn)


def main():
    n_wells = int(sys.argv[1]) if len(sys.argv) > 1 else 773
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    files = sorted(glob.glob(str(INPUT / "*__horizontal_well.csv")))
    wids = [f.split("/")[-1].split("__")[0] for f in files][:n_wells]
    print(f"[exp037] scoring {len(wids)} wells, BAND={BAND}ft, procs={procs}")
    with Pool(procs) as pool:
        rows = [r for r in pool.map(score_one, wids) if r is not None]
    print(f"[exp037] scored {len(rows)} wells, {sum(r['n'] for r in rows)} eval pts\n")

    print("=== POOLED RMSE (full 773 leak-free) ===")
    for k in PREDS:
        print(f"  {k:18s} {pooled(rows,k):8.4f}")
    print(f"  {'(persistence chk)':18s} 15.9099  <- exp001 anchor")

    df = pd.DataFrame(rows)
    df.to_csv("EXP/exp037/cheat_cv_results.csv", index=False)

    # --- the coin-toss test (exp036 thesis): does GR matching move the LEVEL
    #     in the correct direction, on wells where the level genuinely should move?
    print("\n=== LEVEL-PICKING DIAGNOSTIC (GR narrow matcher) ===")
    for thr in [0, 5, 10, 20]:
        sub = df[df["drift"].abs() >= thr]
        if len(sub) == 0:
            continue
        correct = np.sign(sub["gr_move"]) == np.sign(sub["drift"])
        # also: did the GR move help vs hurt vs anchor (in level MSE terms)?
        anc_err = sub["drift"].abs()
        new_err = (sub["gr_level_pred"] - sub["oracle_level"]).abs()
        helped = (new_err < anc_err).mean()
        print(f"  |drift|>={thr:2d}ft  n={len(sub):3d}  dir-correct={correct.mean():.3f}"
              f"  GR-level-closer-than-anchor={helped:.3f}")
    print("  (dir-correct ~0.5 => coin toss => GR cannot resolve the level / aliasing)")

    # correlation between GR-chosen move and the true needed move
    c = np.corrcoef(df["gr_move"], df["drift"])[0, 1]
    print(f"\n  corr(GR move, true needed move) = {c:.3f}  (want >>0; ~0 => no signal)")


if __name__ == "__main__":
    main()
