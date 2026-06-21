"""
exp101 Probe 2 — GR<->pos chain-rule analysis (mirror of exp050's GR<->TVT).

Question (user): PF corrects the DIP of the slow variable pos = TVT + Z, not TVT.
So analyze GR vs the CHANGE of pos, not GR vs TVT change.

Forward model:  GR_h(MD) = GR_tw( TVT(MD) ) = GR_tw( pos(MD) - Z(MD) )
Chain rule:     dGR/dMD = GR_tw'(TVT) * dTVT/dMD = GR_tw'(TVT) * (dpos/dMD - dZ/dMD)

Geology (and the typewell GR curve) is indexed by TVT, NOT by pos.

Probe 2 (FULL 773 wells, W=8ft, EVAL ZONE = TVT_input NaN, both GR endpoints present):
Build typewell GR(TVT) and sensitivity GR'(TVT) (resample 0.5ft, smooth ~3.5ft).
Evaluate GR' at the window-midpoint TRUE TVT.
Compute corr(observed dGR, X) for predictors X:
  (a) GR' * dTVT          (chain rule, the "correct" predictor)
  (b) GR' * dpos          (pretend GR tracks pos-change)
  (c) GR' * (dpos - dZ)   (= GR' * dTVT identically; sanity / numeric check)
  (d) -GR' * dZ           (the dZ term alone, with sign)
  (e) raw dpos
  (f) raw dTVT

KEY: does GR'*dpos correlate with dGR as well as GR'*dTVT, or must we keep -dZ?
This tests whether GR-change tracks pos-change or only TVT-change.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp050"))

# Reuse exp050's loaders verbatim (load_well, tw_slope_at).
import matplotlib
matplotlib.use("Agg")
from visualize_gr_change import load_well, tw_slope_at, DATA_DIR

PRIMARY_W = 8


def windowed_pos(well, W):
    """W-ft windowed diffs restricted to the EVAL ZONE with both GR endpoints present.

    Returns dGR(obs), dTVT(true), dpos(true), dZ(known), slope=GR'(TVT@midpoint).
    pos = TVT + Z.  Eval zone = TVT_input NaN  (well['ps_mask'] is True up to PS).
    """
    md = well["md"]; gr = well["gr"]; tvt = well["tvt"]; Z = well["Z"]
    pres = well["grpresent"]; ps = well["ps_mask"]
    n = len(md)
    if n <= W:
        return None
    pos = tvt + Z

    dgr = gr[W:] - gr[:-W]
    dtvt = tvt[W:] - tvt[:-W]
    dpos = pos[W:] - pos[:-W]
    dz = Z[W:] - Z[:-W]
    tvt_mid = 0.5 * (tvt[W:] + tvt[:-W])
    slope = tw_slope_at(well, tvt_mid)

    eval_zone = ~ps                       # both endpoints in eval zone
    ok = (pres[W:] & pres[:-W] & np.isfinite(slope)
          & eval_zone[W:] & eval_zone[:-W])
    return dict(dgr=dgr[ok], dtvt=dtvt[ok], dpos=dpos[ok], dz=dz[ok],
                slope=slope[ok], tvt_mid=tvt_mid[ok])


def main():
    nwells = None
    if len(sys.argv) > 1:
        nwells = int(sys.argv[1])
    W = PRIMARY_W

    sids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))
    if nwells:
        sids = sids[:nwells]

    parts = []
    nused = 0
    for i, sid in enumerate(sids):
        w = load_well(sid)
        if w is None:
            continue
        p = windowed_pos(w, W)
        if p is None or len(p["dgr"]) == 0:
            continue
        parts.append(p)
        nused += 1
        if (i + 1) % 200 == 0:
            print(f"  loaded {i+1}/{len(sids)} ({nused} usable)")

    P = {k: np.concatenate([p[k] for p in parts]) for k in
         ("dgr", "dtvt", "dpos", "dz", "slope", "tvt_mid")}
    print(f"\nusable wells: {nused}   pooled eval-zone window pairs: {len(P['dgr'])}")

    dgr = P["dgr"]; dtvt = P["dtvt"]; dpos = P["dpos"]; dz = P["dz"]; slope = P["slope"]

    predictors = {
        "(a) GR' * dTVT":        slope * dtvt,
        "(b) GR' * dpos":        slope * dpos,
        "(c) GR' * (dpos-dZ)":   slope * (dpos - dz),
        "(d) -GR' * dZ":         -slope * dz,
        "(e) raw dpos":          dpos,
        "(f) raw dTVT":          dtvt,
    }

    print("\n=== corr(observed dGR, X) — FULL 773, W=8ft, EVAL ZONE, both GR endpoints ===")
    results = {}
    for name, x in predictors.items():
        m = np.isfinite(x) & np.isfinite(dgr)
        r = np.corrcoef(x[m], dgr[m])[0, 1]
        results[name] = float(r)
        print(f"  {name:24s}  r = {r:+.4f}   (n={m.sum()})")

    # Diagnostics on the magnitudes (confirm the eval-zone regime).
    def med_abs(a):
        return float(np.median(np.abs(a)))
    print("\n=== eval-zone movement diagnostics (W=8ft) ===")
    print(f"  |dpos| median = {med_abs(dpos):.3f} ft")
    print(f"  |dZ|   median = {med_abs(dz):.3f} ft")
    print(f"  |dTVT| median = {med_abs(dtvt):.3f} ft")
    print(f"  corr(dpos, dZ)   = {np.corrcoef(dpos, dz)[0,1]:+.3f}")
    print(f"  corr(dpos, dTVT) = {np.corrcoef(dpos, dtvt)[0,1]:+.3f}")
    print(f"  corr(dGR, dpos)  = {np.corrcoef(dgr, dpos)[0,1]:+.3f}")
    print(f"  corr(dGR, dTVT)  = {np.corrcoef(dgr, dtvt)[0,1]:+.3f}")
    print(f"  corr(dGR, dZ)    = {np.corrcoef(dgr, dz)[0,1]:+.3f}")
    print(f"  std(dpos)={np.std(dpos):.3f}  std(dZ)={np.std(dz):.3f}  std(dTVT)={np.std(dtvt):.3f}")
    print(f"  var(dpos) decomposition: var(dZ)+var(dTVT)+2cov = "
          f"{np.var(dz):.3f}+{np.var(dtvt):.3f}+{2*np.cov(dz,dtvt)[0,1]:.3f} = "
          f"{np.var(dz)+np.var(dtvt)+2*np.cov(dz,dtvt)[0,1]:.3f}  (var(dpos)={np.var(dpos):.3f})")

    pd.DataFrame([{**results,
                   "n_wells": nused, "n_pairs": len(dgr), "W_ft": W,
                   "med_abs_dpos": med_abs(dpos), "med_abs_dZ": med_abs(dz),
                   "med_abs_dTVT": med_abs(dtvt),
                   "corr_dpos_dZ": float(np.corrcoef(dpos, dz)[0,1]),
                   }]).to_csv(os.path.join(HERE, "probe2_results.csv"), index=False)
    print("\nwrote probe2_results.csv")


if __name__ == "__main__":
    main()
