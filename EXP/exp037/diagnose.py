"""
exp037 deep diagnostic — the root question behind the cheat:

The cheat reads TVT off the typewell GR(TVT) profile by matching horizontal GR.
That can only work if the typewell GR profile actually predicts the horizontal GR
at the TRUE position. So measure, per well, over eval-zone valid-GR points:

  r_true   = corr( horizontal_GR(i) , typewell_GR( TRUE_TVT(i) ) )

If r_true ~ 0, GR matching is hopeless EVEN WITH PERFECT TVT KNOWLEDGE — the
typewell is not a local analog for the lateral GR. This is the ceiling on the
whole "GR scale-transform" family.

Also:
  - band sweep for the narrow GR level matcher (does any window beat persistence?)
  - amplitude calibration on/off
  - aliasing count: how many typewell TVT positions (within band) match the
    observed median GR equally well (multi-valued inverse).
"""
import glob, math
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool

INPUT = Path("input/train")
SMOOTH_WIN = 11


def smooth(x, w):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def one(wid):
    hw = pd.read_csv(INPUT / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(INPUT / f"{wid}__typewell.csv")
    ev = hw["TVT_input"].isna().values
    kn = ~ev
    if ev.sum() < 20 or kn.sum() < 5:
        return None
    gr = hw["GR"].values.astype(float)
    idx = np.arange(len(gr)); valid = ~np.isnan(gr)
    if valid.sum() < 30:
        return None
    gr_f = gr.copy(); gr_f[~valid] = np.interp(idx[~valid], idx[valid], gr[valid])
    gr_s = smooth(gr_f, SMOOTH_WIN)
    tw_T = tw["TVT"].values.astype(float); o = np.argsort(tw_T)
    tw_T = tw_T[o]; tw_G = tw["GR"].values.astype(float)[o]
    true = hw["TVT"].values.astype(float)
    anchor = float(hw["TVT_input"].values[kn][-1])

    m = ev & valid
    grh = gr_s[m]
    twg_at_true = np.interp(true[m], tw_T, tw_G)
    r_true = np.corrcoef(grh, twg_at_true)[0, 1] if np.std(grh) > 1e-6 and np.std(twg_at_true) > 1e-6 else np.nan

    # how steep is the typewell locally (GR change per ft) around the true level?
    lvl = true[m].mean()
    dt = 7.5
    g_local = abs(np.interp(lvl + dt, tw_T, tw_G) - np.interp(lvl - dt, tw_T, tw_G)) / (2 * dt)

    # aliasing: within anchor +/- 40ft, how many TVT positions give GR within 5 API of median horiz GR?
    target = np.median(grh)
    sel = (tw_T >= anchor - 40) & (tw_T <= anchor + 40)
    n_alias = int(np.sum(np.abs(tw_G[sel] - target) < 5.0)) if sel.sum() else 0

    return dict(wid=wid, n=int(ev.sum()), r_true=r_true,
                gr_grad_local=g_local, drift=float(true[m].mean() - anchor),
                n_alias=n_alias, band_span=float(sel.sum()) * 0.5)


def main():
    files = sorted(glob.glob(str(INPUT / "*__horizontal_well.csv")))
    wids = [f.split("/")[-1].split("__")[0] for f in files]
    with Pool(8) as p:
        rows = [r for r in p.map(one, wids) if r is not None]
    df = pd.DataFrame(rows)
    df.to_csv("EXP/exp037/diagnose_results.csv", index=False)
    print(f"wells={len(df)}\n")
    print("=== r_true = corr(horizontal GR, typewell GR @ TRUE TVT) in eval zone ===")
    print("  (the ceiling on GR-matching: if ~0, the cheat cannot work even with perfect TVT)")
    print(df["r_true"].describe().round(3).to_string())
    print(f"\n  frac |r_true| < 0.1 : {(df['r_true'].abs()<0.1).mean():.3f}")
    print(f"  frac  r_true  > 0.3 : {(df['r_true']>0.3).mean():.3f}")
    print(f"  frac  r_true  > 0.5 : {(df['r_true']>0.5).mean():.3f}")
    print(f"  median r_true       : {df['r_true'].median():.3f}")

    print("\n=== local typewell GR gradient at true level (API/ft) ===")
    print("  a 7.5ft TVT wiggle changes typewell GR by ~ 2*7.5*grad API:")
    print(df["gr_grad_local"].describe().round(3).to_string())
    print(f"  median GR change for a full +-7.5ft TVT move = {2*7.5*df['gr_grad_local'].median():.2f} API")

    print("\n=== aliasing: #typewell TVT positions within anchor+-40ft matching median GR (<5 API) ===")
    print(df["n_alias"].describe().round(2).to_string())
    print(f"  median band has {df['band_span'].median():.0f}ft of candidates; "
          f"median {df['n_alias'].median():.0f} of them match the GR equally")

    return df


if __name__ == "__main__":
    main()
