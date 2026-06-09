"""
Adversarial verification of exp036b mechanism hypothesis:
  "residual |e_lin2| (median ~8-30ft) EXCEEDS the vertical correlation length L_corr
   of typewell-GR (~few to ~tens of ft) => local GR slope cannot identify offset
   => GR aliasing => sign-correction fails."

Tasks:
 1. Per-well L_corr = TVT-lag at which typewell-GR ACF drops to 1/e (~0.37).
    GR resampled on uniform TVT grid, ACF computed, interpolate to 1/e crossing.
 2. Per-well |e_lin2| stats (median, p90, RMS).
 3. ratio |e_lin2| / L_corr aggregate. >1 mostly => supports aliasing.
 4. Direct test: does typGR(lin2_abs+e) - typGR(lin2_abs) ~ slope*e?
    R^2 of linear approx and sign-agreement of (typGR_true-typGR_pred) vs (slope*e),
    split by |e|<L_corr vs |e|>L_corr. Should hold for small, break for large.

All features legal: only uses typewell TVT/GR, predicted lin2_abs, known TVT_input.
True TVT (target/e generation) NOT used as model input; e is the residual being explained.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
LIN2_A, LIN2_B = 0.62727, 0.70731


def smooth(x, w):
    if w <= 1 or len(x) < w:
        return x.copy()
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def acf_1e_length(gr, dtvt):
    """ACF of GR (on uniform TVT grid spacing dtvt) -> lag (ft) where ACF crosses 1/e."""
    x = gr - np.mean(gr)
    n = len(x)
    if n < 16 or np.std(x) < 1e-9:
        return np.nan
    # full autocovariance via FFT
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    f = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(f * np.conj(f), nfft)[:n]
    ac = ac / ac[0]  # normalize -> ACF, ac[0]=1
    thr = 1.0 / np.e
    # first lag index where ac drops below thr
    below = np.where(ac < thr)[0]
    if len(below) == 0:
        return np.nan  # never decorrelates within window
    k = below[0]
    if k == 0:
        return 0.0
    # linear interpolation between k-1 (>=thr) and k (<thr)
    a0, a1 = ac[k - 1], ac[k]
    frac = (a0 - thr) / (a0 - a1) if (a0 - a1) > 1e-12 else 0.0
    lag = (k - 1 + frac) * dtvt
    return float(lag)


def main():
    z = np.load(HERE / "exp036b_implied.npz", allow_pickle=True)
    bounds = [(str(w), int(a), int(b)) for w, a, b in z["bounds"]]
    e = z["e"].astype(np.float64)
    lin2 = z["lin2"].astype(np.float64)

    rows = []
    # per-point accumulators for the direct linear-approx test (split by band)
    # band: 0 = |e|<L, 1 = |e|>L
    bandsum = {0: dict(n=0, sse=0.0, sst=0.0, sign_ok=0, cov_xy=0.0, var_x=0.0, var_y=0.0,
                       sx=0.0, sy=0.0),
               1: dict(n=0, sse=0.0, sst=0.0, sign_ok=0, cov_xy=0.0, var_x=0.0, var_y=0.0,
                       sx=0.0, sy=0.0)}
    # store pooled arrays for global R2 by band (collect deltas)
    pool = {0: dict(dy=[], dyhat=[]), 1: dict(dy=[], dyhat=[])}

    for k, (wid, a, b) in enumerate(bounds):
        ev = e[a:b]
        l2 = lin2[a:b]
        sz = b - a

        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv")
        evmask = hw["TVT_input"].isna().values
        kn = ~evmask
        assert int(evmask.sum()) == sz, (wid, evmask.sum(), sz)
        last_known = float(hw["TVT_input"].values[kn][-1])

        tw_s = tw.sort_values("TVT")
        tw_tvt = tw_s["TVT"].values.astype(float)
        tw_gr_raw = tw_s["GR"].values.astype(float)
        tw_gr_mean = np.nanmean(tw_gr_raw)
        tw_gr = np.where(np.isfinite(tw_gr_raw), tw_gr_raw, tw_gr_mean)

        # ---- 1. L_corr from typewell GR ACF along TVT ----
        # resample to a clean uniform grid (use native median spacing ~0.5ft)
        dt = np.median(np.diff(tw_tvt))
        if not np.isfinite(dt) or dt <= 0:
            dt = 0.5
        grid = np.arange(tw_tvt.min(), tw_tvt.max(), dt)
        gr_u = np.interp(grid, tw_tvt, tw_gr)
        L_corr = acf_1e_length(gr_u, dt)

        # ---- 2. |e| stats ----
        abse = np.abs(ev)
        e_med = float(np.median(abse))
        e_p90 = float(np.percentile(abse, 90))
        e_rms = float(np.sqrt(np.mean(ev ** 2)))

        # ---- typewell slope (matches exp036b construction: smoothed GR derivative) ----
        tw_gr_sm = smooth(tw_gr, 7)
        tw_slope = np.gradient(tw_gr_sm, tw_tvt) if len(tw_tvt) > 3 else np.zeros_like(tw_tvt)

        lin2_abs = last_known + l2
        tvt_true = lin2_abs + ev  # = last_known + target  (this is GROUND TRUTH; used ONLY to test the approx, not as a feature)
        gr_pred = np.interp(lin2_abs, tw_tvt, tw_gr)
        gr_true = np.interp(tvt_true, tw_tvt, tw_gr)
        slope_at = np.interp(lin2_abs, tw_tvt, tw_slope)

        dy = gr_true - gr_pred          # actual typewell-GR change over e
        dyhat = slope_at * ev           # first-order (linear) prediction of that change

        rows.append(dict(wid=wid, n=sz, L_corr=L_corr, e_med=e_med, e_p90=e_p90,
                         e_rms=e_rms,
                         ratio_med=(e_med / L_corr) if (L_corr and L_corr > 0) else np.nan,
                         ratio_rms=(e_rms / L_corr) if (L_corr and L_corr > 0) else np.nan,
                         ratio_p90=(e_p90 / L_corr) if (L_corr and L_corr > 0) else np.nan,
                         tw_dt=dt, ngrid=len(grid)))

        # ---- 4. band-split linear-approx accuracy ----
        if L_corr and np.isfinite(L_corr) and L_corr > 0:
            band = (abse > L_corr).astype(int)
            for bnd in (0, 1):
                m = band == bnd
                if not np.any(m):
                    continue
                d_y = dy[m]; d_h = dyhat[m]
                acc = bandsum[bnd]
                acc["n"] += int(m.sum())
                acc["sse"] += float(np.sum((d_y - d_h) ** 2))
                # sign agreement (ignore exact zeros)
                nz = (np.sign(d_y) != 0) & (np.sign(d_h) != 0)
                acc["sign_ok"] += int(np.sum(np.sign(d_y[nz]) == np.sign(d_h[nz])))
                # accumulate for sst later we need mean; store sums
                acc["sx"] += float(np.sum(d_h)); acc["sy"] += float(np.sum(d_y))
                acc["var_x"] += float(np.sum(d_h ** 2)); acc["var_y"] += float(np.sum(d_y ** 2))
                acc["cov_xy"] += float(np.sum(d_h * d_y))
            # also stash for pooled-zero-mean R2 of dy explained by dyhat
            # keep memory bounded: subsample if huge
            for bnd in (0, 1):
                m = band == bnd
                if np.any(m):
                    pool[bnd]["dy"].append(dy[m])
                    pool[bnd]["dyhat"].append(dyhat[m])

        if (k + 1) % 150 == 0:
            print(f"  ...{k+1}/{len(bounds)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "_verify_aliasing_wells.csv", index=False)

    nfin = df["L_corr"].notna().sum()
    print(f"\n=== L_corr coverage: {nfin}/{len(df)} wells have finite 1/e crossing ===")
    print(f"  (NaN = ACF never drops below 1/e within typewell window)")

    def q(s):
        s = s.dropna().values
        return (np.percentile(s, 25), np.median(s), np.percentile(s, 75), np.mean(s))

    print("\n=== 1. L_corr (ft) distribution (typewell-GR vertical correlation length) ===")
    p25, p50, p75, mu = q(df["L_corr"])
    print(f"  L_corr:  q25={p25:.2f}  median={p50:.2f}  q75={p75:.2f}  mean={mu:.2f}  (ft)")

    print("\n=== 2. |e_lin2| distribution (per-well) ===")
    for col, lab in [("e_med", "median|e|"), ("e_p90", "p90|e|"), ("e_rms", "RMS(e)")]:
        p25, p50, p75, mu = q(df[col])
        print(f"  {lab:>10}:  q25={p25:.2f}  median={p50:.2f}  q75={p75:.2f}  mean={mu:.2f}  (ft)")
    # pooled RMS check
    print(f"  pooled RMS(e) overall = {np.sqrt(np.mean(e**2)):.4f}  (should ~8.5676)")

    print("\n=== 3. ratio |e_lin2| / L_corr (per-well, finite L_corr only) ===")
    for col, lab in [("ratio_med", "median|e|/L"), ("ratio_rms", "RMS(e)/L"), ("ratio_p90", "p90|e|/L")]:
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        p25, p50, p75, mu = (np.percentile(s, 25), np.median(s), np.percentile(s, 75), np.mean(s))
        frac_gt1 = float(np.mean(s.values > 1.0))
        print(f"  {lab:>14}:  q25={p25:.2f}  median={p50:.2f}  q75={p75:.2f}  | frac(>1)={frac_gt1:.1%}")
    print("  -> frac(>1) large => residual spans >1 GR decorrelation length => aliasing")

    print("\n=== 4. linear-approx test: typGR(lin2_abs+e)-typGR(lin2_abs) vs slope*e ===")
    print("    (R2 = 1 - SSE/SST of dy explained by dyhat; corr; sign-agreement)")
    print(f"  {'band':>14} | {'n_pts':>9} | {'R2':>7} | {'corr':>6} | {'sign-agree':>10} | {'reg slope':>9}")
    for bnd, lab in [(0, "|e| < L_corr"), (1, "|e| > L_corr")]:
        acc = bandsum[bnd]
        n = acc["n"]
        if n == 0:
            print(f"  {lab:>14} | {0:>9} | (empty)")
            continue
        mx, my = acc["sx"] / n, acc["sy"] / n
        var_x = acc["var_x"] - n * mx * mx
        var_y = acc["var_y"] - n * my * my
        cov = acc["cov_xy"] - n * mx * my
        # R2 of dy ~ dyhat (1:1 line, since linear approx predicts dy=dyhat directly): use raw SSE vs SST about mean(dy)
        sst = acc["var_y"] - n * my * my
        r2 = 1.0 - acc["sse"] / sst if sst > 1e-12 else np.nan
        corr = cov / np.sqrt(var_x * var_y) if (var_x > 0 and var_y > 0) else np.nan
        regslope = cov / var_x if var_x > 1e-12 else np.nan
        sign_agree = acc["sign_ok"] / n
        print(f"  {lab:>14} | {n:>9} | {r2:>7.3f} | {corr:>6.3f} | {sign_agree:>10.1%} | {regslope:>9.3f}")

    # pooled global R2 by band (true zero-mean fit of dy = beta*dyhat, plus direct 1:1)
    print("\n  [pooled per-point, dy explained by dyhat as 1:1 direct prediction]")
    for bnd, lab in [(0, "|e| < L_corr"), (1, "|e| > L_corr")]:
        if not pool[bnd]["dy"]:
            continue
        dy = np.concatenate(pool[bnd]["dy"])
        dh = np.concatenate(pool[bnd]["dyhat"])
        sse = np.sum((dy - dh) ** 2)
        sst = np.sum((dy - dy.mean()) ** 2)
        r2_direct = 1 - sse / sst if sst > 0 else np.nan
        # also: how much of the magnitude does linear approx recover
        mag_ratio = np.sqrt(np.mean(dh ** 2)) / (np.sqrt(np.mean(dy ** 2)) + 1e-12)
        print(f"  {lab:>14} | n={len(dy):>9} | R2(1:1 direct)={r2_direct:>7.3f} | "
              f"RMS(dyhat)/RMS(dy)={mag_ratio:>6.3f}")

    print("\n=== VERDICT inputs ===")
    s = df.dropna(subset=["L_corr"])
    frac_med = float(np.mean((s["e_med"] / s["L_corr"]).values > 1.0))
    frac_rms = float(np.mean((s["e_rms"] / s["L_corr"]).values > 1.0))
    print(f"  wells with median|e| > L_corr : {frac_med:.1%}")
    print(f"  wells with RMS(e)   > L_corr : {frac_rms:.1%}")


if __name__ == "__main__":
    main()
