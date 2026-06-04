"""
exp021 — Part A: variogram structure & anisotropy of the offset-well surface.

Decisive questions this answers EMPIRICALLY (no assumptions):
  Q1  Is the 1st-order-plane residual spatially STRUCTURED at the inter-well scale
      (>=468 ft), or pure nugget? -> nugget/sill ratio + effective range.
      If structure range >> well spacing -> kriging (UK) can correct the target
      trajectory. If range << well spacing or nugget dominates -> UK ~ plane.
  Q2  OK vs UK: does the RAW depth field sill (stationary, OK ok) or grow without
      bound (trend present, OK mismatched)?  -> compare raw vs residual variogram.
  Q3  Anisotropy: do directional variograms differ, and is any difference a TRUE
      residual property or a sampling artifact of the ~120-deg well alignment?
      -> directional variograms on DETRENDED residuals + pair-count audit.

Method: replicate exp004's K=3 offset cloud for a large well sample; per cloud fit a
local OLS plane (the exp004 trend), take residuals, accumulate WITHIN-cloud
empirical variogram SUMS (so pooling is exact), then fit global models per formation.
"""
from __future__ import annotations
import glob, os, json
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geostat import empirical_variogram, fit_variogram_model, MODELS

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
STEP = 25
K = 3
N_SAMPLE = 250            # target wells whose K=3 clouds we pool
CLOUD_CAP = 250           # cap points per cloud (keep pairs tractable)
BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                 1000, 1250, 1500, 2000, 2500, 3000, 4000], float)
AZ = [30.0, 75.0, 120.0, 165.0]   # 30~cross-well, 120~along-well
ATOL = 22.5


def build():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    recs, clouds = [], {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        recs.append(rec)
        ds = df.iloc[::STEP]
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float),
                     **{c: ds[c].values.astype(float) for c in FORMS}}
    return pd.DataFrame(recs).set_index("w"), clouds


def cloud_for(w, ref, clouds, rng):
    tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
    oth = ref.drop(index=w)
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = oth.index.values[np.argsort(dd)[:K]]
    X = np.concatenate([clouds[n]["X"] for n in nbw])
    Y = np.concatenate([clouds[n]["Y"] for n in nbw])
    F = {c: np.concatenate([clouds[n][c] for n in nbw]) for c in FORMS}
    if len(X) > CLOUD_CAP:
        sel = rng.choice(len(X), CLOUD_CAP, replace=False)
        X, Y = X[sel], Y[sel]
        F = {c: v[sel] for c, v in F.items()}
    return X, Y, F


def accumulate(values_key, detrend, ref, clouds, sample, azimuth=None):
    """Pool within-cloud variogram sums over the sample. detrend=True -> OLS-plane
    residual variogram (UK); False -> raw field variogram (OK)."""
    rng = np.random.default_rng(0)
    nb = len(BINS) - 1
    Ssum = np.zeros(nb); Scnt = np.zeros(nb, int); Slag = np.zeros(nb)
    for w in sample:
        X, Y, F = cloud_for(w, ref, clouds, rng)
        v = F[values_key]
        m = np.isfinite(v)
        if m.sum() < 10:
            continue
        Xc, Yc, vc = X[m], Y[m], v[m]
        if detrend:
            A = np.c_[Xc, Yc, np.ones(len(Xc))]
            coef, *_ = np.linalg.lstsq(A, vc, rcond=None)
            vc = vc - A @ coef
        lags, sums, cnts = empirical_variogram(Xc, Yc, vc, BINS,
                                               azimuth=azimuth, atol_deg=ATOL, rng=rng)
        Ssum += sums; Scnt += cnts
        Slag += lags * cnts
    g = np.where(Scnt > 0, Ssum / np.maximum(Scnt, 1), np.nan)
    lag = np.where(Scnt > 0, Slag / np.maximum(Scnt, 1), np.nan)
    return lag, g, Scnt


def eff_range(fit):
    return 3 * fit["a"] if fit["model"] == "exp" else fit["a"]


def main():
    ref, clouds = build()
    rng = np.random.default_rng(0)
    sample = rng.choice(ref.index.values, size=min(N_SAMPLE, len(ref)), replace=False)
    print(f"pooling within-cloud variograms over {len(sample)} K={K} clouds "
          f"(<= {CLOUD_CAP} pts each)\n")

    summary = {}
    print("=" * 92)
    print("Q1/Q2  OMNIDIRECTIONAL variogram per formation: RESIDUAL (UK) vs RAW (OK)")
    print("=" * 92)
    for c in FORMS:
        lagR, gR, cntR = accumulate(c, True, ref, clouds, sample)
        lagW, gW, cntW = accumulate(c, False, ref, clouds, sample)
        fitR = min((fit_variogram_model(lagR, gR, cntR, model=m) for m in ("exp", "sph")),
                   key=lambda d: d["rmse"])
        # raw-field variogram fit (for an honest Ordinary Kriging — uses raw depths)
        fitW = min((fit_variogram_model(lagW, gW, cntW, model=m) for m in ("exp", "sph")),
                   key=lambda d: d["rmse"])
        sill = fitR["c0"] + fitR["c"]
        ngr = fitR["c0"] / sill if sill > 0 else np.nan
        rng_eff = eff_range(fitR)
        # raw-field growth: ratio of variogram at long lag vs short lag (trend => grows)
        gw_short = np.nanmean(gW[:3]); gw_long = np.nanmean(gW[-4:])
        gr_short = np.nanmean(gR[:3]); gr_long = np.nanmean(gR[-4:])
        summary[c] = {"resid_fit": fitR, "raw_fit": fitW, "resid_sill": sill,
                      "nugget_ratio": ngr, "eff_range_ft": rng_eff,
                      "raw_growth": float(gw_long / max(gw_short, 1e-9)),
                      "resid_growth": float(gr_long / max(gr_short, 1e-9))}
        print(f"\n  [{c}]  residual vgm: model={fitR['model']} nugget c0={fitR['c0']:.2f} "
              f"sill={sill:.2f}  nugget/sill={ngr:.2f}  eff.range={rng_eff:.0f} ft")
        print(f"        residual semivariance by lag (ft -> gamma):")
        row = "        "
        for L, g, n in zip(lagR, gR, cntR):
            if n > 0:
                row += f"{L:.0f}:{g:.1f}  "
        print(row)
        print(f"        RAW field grows x{gw_long/max(gw_short,1e-9):.1f} (short->long lag) "
              f"| RESIDUAL grows x{gr_long/max(gr_short,1e-9):.1f}  "
              f"[raw>>resid => trend present => OK mismatched, UK indicated]")

    print("\n" + "=" * 92)
    print("Q3  DIRECTIONAL residual variograms (anisotropy)  [az 30=cross-well, 120=along-well]")
    print("=" * 92)
    aniso = {}
    for c in FORMS:
        print(f"\n  [{c}] effective range by azimuth (residual):")
        ranges = {}
        for az in AZ:
            lag, g, cnt = accumulate(c, True, ref, clouds, sample, azimuth=az)
            if (cnt > 0).sum() < 3:
                print(f"     az {az:3.0f}: too few pairs"); continue
            fit = min((fit_variogram_model(lag, g, cnt, model=m) for m in ("exp", "sph")),
                      key=lambda d: d["rmse"])
            r = eff_range(fit); s = fit["c0"] + fit["c"]
            ranges[az] = {"range": r, "sill": s, "npairs": int(cnt.sum()),
                          "nugget_ratio": fit["c0"]/s if s>0 else np.nan}
            print(f"     az {az:3.0f}: eff.range={r:7.0f} ft  sill={s:6.2f}  "
                  f"nugget/sill={ranges[az]['nugget_ratio']:.2f}  npairs={int(cnt.sum()):>7d}")
        if len(ranges) >= 2:
            rmax = max(ranges.values(), key=lambda d: d["range"])
            rmin = min(ranges.values(), key=lambda d: d["range"])
            az_major = [a for a, d in ranges.items() if d is rmax][0]
            ratio = rmax["range"] / max(rmin["range"], 1e-9)
            aniso[c] = {"angle_major_deg": float(az_major), "ratio": float(ratio),
                        "ranges": {str(a): ranges[a] for a in ranges}}
            print(f"     -> anisotropy ratio (max/min range) = {ratio:.2f} "
                  f"major axis ~ az {az_major:.0f}")
    # global anisotropy (median across formations)
    if aniso:
        ratios = [aniso[c]["ratio"] for c in aniso]
        angs = [aniso[c]["angle_major_deg"] for c in aniso]
        print(f"\n  GLOBAL anisotropy: median ratio={np.median(ratios):.2f}  "
              f"major axes={sorted(set(angs))}")
        print("  CAVEAT: ~75% of wells run ~120 deg, so az-120 pairs are dominated by")
        print("  dense WITHIN-well points (short lag, smooth) and az-30 by CROSS-well")
        print("  pairs. Check npairs balance above before trusting the ratio as geology.")

    out = {"forms": summary, "anisotropy": aniso,
           "well_spacing_ft": {"nn_median": 468, "k3_edge_median": 1292},
           "bins": BINS.tolist(), "n_sample": int(len(sample))}
    (OUT / "partA_variogram.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {OUT/'partA_variogram.json'}")


if __name__ == "__main__":
    main()
