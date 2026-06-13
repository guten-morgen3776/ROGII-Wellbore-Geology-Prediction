"""
exp049 INDEPENDENT CROSS-CHECK of the column-correlation length of false valleys.

The original probe (probe_valley_viterbi.py) measured column-correlation of the
per-column argmin row-error signal e[j] via RUN-LENGTH + LAG-AUTOCORRELATION.

This script re-measures the SAME e[j] signal with THREE DIFFERENT estimators that
do NOT rely on run-length thresholding or simple lag-k autocorrelation:

  (a) PERIODOGRAM / PSD of e[j].
      - Detrend (remove mean) each well's e[j], compute the periodogram, and measure
        the LOW-FREQUENCY MASS FRACTION = power in the lowest 20% of frequencies / total.
      - White noise (single-column, type B) -> flat spectrum -> low-freq fraction ~= 0.20.
      - Long correlation (type C runs) -> red/low-frequency-dominated -> fraction >> 0.20.
      - Also report the spectral centroid (mean frequency) normalized to [0, 0.5]:
        white ~ 0.25, red << 0.25.

  (b) VARIOGRAM gamma(h) of e[j] over column lag h.
      - gamma(h) = 0.5 * mean[(e[j+h]-e[j])^2].
      - Pure white noise: gamma(h) = sigma^2 (constant) for ALL h>=1, i.e. gamma jumps
        to the sill at lag 1 (NUGGET-dominated => short correlation).
      - Correlated runs: gamma rises SLOWLY from a small nugget to the sill over several
        lags. Estimate the practical CORRELATION RANGE = smallest h where gamma(h)
        reaches 0.95 * sill (sill = variance of e). range~1 => short, range>>1 => long.
      - Also report nugget fraction = gamma(1)/sill: ~1 => white/short, <1 => correlated.

  (c) BLOCK-BOOTSTRAP vs I.I.D.-SHUFFLE comparison of run-length.
      - For the SAME false-valley boolean mask f[j] (|e|>5ft), compare the observed
        mean run length to the distribution of mean run lengths under an i.i.d. shuffle
        (destroys ordering) and under a moving-block bootstrap (preserves local order in
        blocks). If observed >> i.i.d.-shuffle mean run, the runs are genuinely
        column-correlated, NOT an artifact of the marginal false fraction.
      - Report a z-score of observed-vs-shuffle so it is independent of the absolute
        false fraction.

CONCLUSION FORK:
  SHORT correlation length (mostly single-column, type B):
    low-freq frac ~ 0.2, spectral centroid ~ 0.25, variogram range ~1, nugget frac ~1,
    observed run length ~= i.i.d.-shuffle run length (z ~ 0).
  LONG correlation length (substantial type C runs):
    low-freq frac >> 0.2, centroid << 0.25, variogram range >> 1, nugget frac < 1,
    observed run length >> shuffle (z large positive).

Reuses decode_well() from probe_valley_viterbi.py => IDENTICAL panel + cost-volume +
argmin + valley_e construction. Run with exp042 venv python.
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp049"
sys.path.insert(0, HERE)
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp042")

# reuse the EXACT panel + decode + valley_e construction
from probe_valley_viterbi import decode_well, stratified_wells, FALSE_VALLEY_FT  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import japanize_matplotlib  # noqa: F401,E402

OUT_DIR = HERE
RNG = np.random.RandomState(12345)


# ─────────────────────────────────────────────────────────────────────────
# (a) PERIODOGRAM / PSD
# ─────────────────────────────────────────────────────────────────────────
def periodogram_stats(e, lowfrac_cut=0.20):
    """Return (lowfreq_mass_fraction, spectral_centroid_norm).
    Detrend by mean, FFT periodogram over non-DC frequencies in (0, 0.5].
    lowfreq_mass_fraction = power in lowest lowfrac_cut of the freq band / total power.
    spectral_centroid_norm = sum(f*P)/sum(P), in cycles/column (0..0.5)."""
    e = np.asarray(e, float)
    n = len(e)
    if n < 8:
        return np.nan, np.nan
    e = e - e.mean()
    F = np.fft.rfft(e)
    P = (np.abs(F) ** 2)
    freqs = np.fft.rfftfreq(n)            # 0 .. 0.5
    # drop DC (index 0; it's 0 after de-mean anyway)
    P = P[1:]
    f = freqs[1:]
    tot = P.sum()
    if tot <= 0:
        return np.nan, np.nan
    fmax = f.max()                        # ~0.5
    low_mask = f <= (lowfrac_cut * fmax)  # lowest lowfrac_cut of the band
    lowfrac = float(P[low_mask].sum() / tot)
    centroid = float((f * P).sum() / tot)
    return lowfrac, centroid


# ─────────────────────────────────────────────────────────────────────────
# (b) VARIOGRAM
# ─────────────────────────────────────────────────────────────────────────
def variogram_stats(e, maxlag=15, sill_q=0.95):
    """Return (corr_range_cols, nugget_frac, gamma_curve).
    gamma(h)=0.5*mean[(e[j+h]-e[j])^2]; sill = var(e).
    corr_range = smallest h with gamma(h) >= sill_q*sill (else maxlag+1 sentinel).
    nugget_frac = gamma(1)/sill (>=~1 => white; <1 => correlated)."""
    e = np.asarray(e, float)
    n = len(e)
    if n < 6:
        return np.nan, np.nan, None
    sill = e.var()
    if sill <= 0:
        return np.nan, np.nan, None
    ml = min(maxlag, n - 1)
    g = np.full(ml + 1, np.nan)
    g[0] = 0.0
    for h in range(1, ml + 1):
        d = e[h:] - e[:-h]
        g[h] = 0.5 * np.mean(d * d)
    nugget_frac = float(g[1] / sill)
    thr = sill_q * sill
    rng = None
    for h in range(1, ml + 1):
        if g[h] >= thr:
            rng = h
            break
    if rng is None:
        rng = ml + 1   # never reached sill within maxlag => long range (censored)
    return float(rng), nugget_frac, g / sill   # normalized gamma


# ─────────────────────────────────────────────────────────────────────────
# (c) BLOCK-BOOTSTRAP vs I.I.D.-SHUFFLE of run length
# ─────────────────────────────────────────────────────────────────────────
def _mean_run_true(mask):
    """mean length of consecutive-True runs (0 if none)."""
    runs = []
    c = 0
    for v in mask:
        if v:
            c += 1
        elif c > 0:
            runs.append(c); c = 0
    if c > 0:
        runs.append(c)
    return np.mean(runs) if runs else 0.0


def runlength_shuffle_z(mask, n_boot=300, block=6, rng=RNG):
    """Compare observed mean-run to i.i.d. shuffle and moving-block bootstrap.
    Returns (obs_mean_run, iid_mean_run, iid_z, block_mean_run, ratio_obs_iid).
    i.i.d.-shuffle destroys ordering (null = same marginal false fraction, no
    column correlation). If runs are correlation-driven, obs >> iid.
    Moving-block bootstrap preserves local order; sanity that obs ~ block."""
    mask = np.asarray(mask, bool)
    n = len(mask)
    obs = _mean_run_true(mask)
    if n < 8 or mask.sum() < 2 or mask.sum() >= n:
        return obs, np.nan, np.nan, np.nan, np.nan
    # i.i.d. shuffle null
    iid_runs = np.empty(n_boot)
    for b in range(n_boot):
        perm = rng.permutation(mask)
        iid_runs[b] = _mean_run_true(perm)
    iid_mean = iid_runs.mean()
    iid_sd = iid_runs.std()
    iid_z = (obs - iid_mean) / iid_sd if iid_sd > 1e-9 else np.nan
    # moving-block bootstrap (preserves local correlation)
    nblocks = int(np.ceil(n / block))
    blk_runs = np.empty(n_boot)
    starts_max = n - block
    for b in range(n_boot):
        if starts_max <= 0:
            blk_runs[b] = obs
            continue
        starts = rng.randint(0, starts_max + 1, size=nblocks)
        seg = np.concatenate([mask[s:s + block] for s in starts])[:n]
        blk_runs[b] = _mean_run_true(seg)
    blk_mean = blk_runs.mean()
    ratio = obs / iid_mean if iid_mean > 1e-9 else np.nan
    return obs, iid_mean, iid_z, blk_mean, ratio


# ─────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    n_target = 10_000 if args.all else args.n
    wells, w2g = stratified_wells(n_target)
    print(f"selected {len(wells)} wells (target {n_target})", flush=True)

    rows = []
    pooled_gamma = []          # per-well normalized gamma curves (var-normalized)
    pooled_e_for_global = []   # not pooling raw e across wells (column index resets)
    n_ok = 0
    for wi, w in enumerate(wells):
        try:
            d = decode_well(w)
        except Exception as ex:
            print(f"  well {w} failed: {ex}", flush=True)
            continue
        if d is None:
            continue
        e = d.get("valley_e", np.array([]))
        if len(e) < 8:
            continue
        n_ok += 1
        lowfrac, centroid = periodogram_stats(e)
        vrange, nugfrac, gnorm = variogram_stats(e)
        mask = np.abs(e) > FALSE_VALLEY_FT
        obs_run, iid_run, iid_z, blk_run, ratio = runlength_shuffle_z(mask)
        if gnorm is not None and len(gnorm) >= 11:
            pooled_gamma.append(gnorm[:11])
        rows.append(dict(
            well=w, group=w2g.get(w, -1), n=len(e),
            false_frac=float(mask.mean()),
            psd_lowfreq_frac=lowfrac, psd_centroid=centroid,
            vario_range=vrange, vario_nugget_frac=nugfrac,
            run_obs=obs_run, run_iid=iid_run, run_iid_z=iid_z,
            run_block=blk_run, run_ratio=ratio,
        ))
        if (wi + 1) % 20 == 0:
            print(f"  {wi+1}/{len(wells)} ({n_ok} ok) {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "crosscheck_corr_metrics.csv")
    df.to_csv(csv_path, index=False)

    # ── white-noise reference baselines (analytic / simulated) ──
    # periodogram low-freq frac for white noise ~= lowfrac_cut (0.20); centroid ~0.25
    # variogram range for white noise = 1 (gamma hits sill at lag 1); nugget frac ~1
    # build a simulated white-noise reference matched in length to measure expected vals
    sim_low, sim_cen, sim_rng, sim_nug, sim_z = [], [], [], [], []
    rng2 = np.random.RandomState(999)
    for L in df["n"].values:
        L = int(L)
        we = rng2.standard_normal(L)
        lf, ce = periodogram_stats(we)
        rg, nf, _ = variogram_stats(we)
        sim_low.append(lf); sim_cen.append(ce); sim_rng.append(rg); sim_nug.append(nf)
        # matched-marginal i.i.d. mask for run z baseline
        ff = 0.86  # pooled false frac from original probe
        m = rng2.random(L) < ff
        _, _, z, _, _ = runlength_shuffle_z(m, n_boot=120)
        if not np.isnan(z):
            sim_z.append(z)

    def med(x):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        return float(np.median(x)) if len(x) else float("nan")

    print("\n=== INDEPENDENT COLUMN-CORRELATION CROSS-CHECK (n_ok wells) ===", flush=True)
    print(f"  n wells used                : {n_ok}", flush=True)
    print(f"  median eval cols per well   : {med(df['n'])}", flush=True)
    print(f"  median false_frac           : {med(df['false_frac']):.3f}", flush=True)
    print("\n  (a) PERIODOGRAM / PSD", flush=True)
    print(f"    low-freq mass frac (obs)  : {med(df['psd_lowfreq_frac']):.3f}", flush=True)
    print(f"    low-freq mass frac (WHITE): {med(sim_low):.3f}   [white ref]", flush=True)
    print(f"    spectral centroid  (obs)  : {med(df['psd_centroid']):.3f}", flush=True)
    print(f"    spectral centroid  (WHITE): {med(sim_cen):.3f}   [white ref ~0.25]", flush=True)
    print("\n  (b) VARIOGRAM", flush=True)
    print(f"    corr range cols    (obs)  : {med(df['vario_range']):.2f}", flush=True)
    print(f"    corr range cols    (WHITE): {med(sim_rng):.2f}   [white ref =1]", flush=True)
    print(f"    nugget frac g(1)/sill obs : {med(df['vario_nugget_frac']):.3f}", flush=True)
    print(f"    nugget frac g(1)/sill WHT : {med(sim_nug):.3f}   [white ref ~1]", flush=True)
    print("\n  (c) BLOCK-BOOTSTRAP vs I.I.D.-SHUFFLE (false-mask run length)", flush=True)
    print(f"    obs mean run len          : {med(df['run_obs']):.3f}", flush=True)
    print(f"    iid-shuffle mean run len  : {med(df['run_iid']):.3f}", flush=True)
    print(f"    obs/iid ratio             : {med(df['run_ratio']):.3f}", flush=True)
    print(f"    obs-vs-iid z-score (med)  : {med(df['run_iid_z']):.2f}", flush=True)
    print(f"    block-bootstrap mean run  : {med(df['run_block']):.3f}", flush=True)
    print(f"    WHITE-mask z-score (ref)  : {med(sim_z):.2f}   [white ref ~0]", flush=True)

    # pooled gamma curve plot
    pooled_gamma = np.array(pooled_gamma) if pooled_gamma else np.zeros((0, 11))
    med_gamma = np.nanmedian(pooled_gamma, axis=0) if len(pooled_gamma) else np.full(11, np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    # variogram
    ax = axes[0]
    lags = np.arange(11)
    ax.plot(lags, med_gamma, "o-", color="#2f72d9", label="観測 e[j] (井中央値)")
    ax.axhline(1.0, color="k", ls="--", lw=1, label="sill (=分散)")
    ax.axhline(0.95, color="gray", ls=":", lw=1, label="0.95*sill")
    # white-noise reference variogram = jumps to 1 at lag1
    wref = np.ones(11); wref[0] = 0.0
    ax.plot(lags, wref, "s--", color="#d9772f", alpha=0.7, label="白色ノイズ参照")
    ax.set_xlabel("列ラグ h"); ax.set_ylabel("正規化バリオグラム γ(h)/sill")
    ax.set_title("(b) バリオグラム: 短相関なら lag1 で sill 到達")
    ax.legend(fontsize=8)

    # PSD low-freq frac distribution
    ax = axes[1]
    obsv = df["psd_lowfreq_frac"].dropna().values
    ax.hist(obsv, bins=20, color="#2f72d9", alpha=0.8, edgecolor="k")
    ax.axvline(med(sim_low), color="#d9772f", ls="--", lw=2,
               label=f"白色参照 {med(sim_low):.2f}")
    ax.axvline(med(df['psd_lowfreq_frac']), color="navy", ls="-", lw=2,
               label=f"観測中央 {med(df['psd_lowfreq_frac']):.2f}")
    ax.set_xlabel("低周波質量比 (最低20%帯)")
    ax.set_ylabel("井数")
    ax.set_title("(a) PSD 低周波質量: 大きいほど長相関")
    ax.legend(fontsize=8)

    # run z distribution
    ax = axes[2]
    zv = df["run_iid_z"].dropna().values
    ax.hist(zv, bins=20, color="#2f72d9", alpha=0.8, edgecolor="k")
    ax.axvline(0, color="#d9772f", ls="--", lw=2, label="白色参照 z~0")
    ax.axvline(med(df['run_iid_z']), color="navy", ls="-", lw=2,
               label=f"観測中央 z={med(df['run_iid_z']):.1f}")
    ax.set_xlabel("obs vs iid-shuffle z")
    ax.set_ylabel("井数")
    ax.set_title("(c) ラン長: obs >> iid なら相関由来")
    ax.legend(fontsize=8)
    fig.tight_layout()
    pp = os.path.join(OUT_DIR, "crosscheck_corr.png")
    fig.savefig(pp, dpi=130); plt.close(fig)
    print(f"\nwrote {csv_path}\nwrote {pp}", flush=True)
    print(f"DONE. n_ok={n_ok} runtime={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
