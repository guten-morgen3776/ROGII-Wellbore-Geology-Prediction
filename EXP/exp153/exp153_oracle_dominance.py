"""
exp153 v3 — DIAGNOSE the EGFDL-restricted registration: oracle ceiling + dominance.

Question: does restricting to EGFDL reduce non-uniqueness ENOUGH to beat exp116 (12.15)?
Answer the mechanism precisely:
  1) ORACLE: if we restrict GR match to a window around the TRUE eval TVT (within +-W),
     how well does nearest-GR match do? (best case the registration could ever achieve)
  2) DOMINANCE: at each eval point, ratio of 2nd-best to best GR mismatch within EGFDL
     window. dominance ~ 1.0 => non-unique (exp074 found 1.10 full-column).
  3) ANCHOR floor: even with perfect anchor (true TVT_PS), is the typewell EGFDL GR
     a faithful map of the well's GR? Compute GR residual std when sampling typewell
     EGFDL at the TRUE eval TVT vs actual eval GR (cross-well GR mismatch = the wall).
"""
import pandas as pd, numpy as np, os, sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = f"{ROOT}/input/train"


def load_well(wid):
    return (pd.read_csv(f"{TRAIN}/{wid}__horizontal_well.csv"),
            pd.read_csv(f"{TRAIN}/{wid}__typewell.csv"))


def build_ref(tw, restrict=True):
    ref = tw[tw["Geology"] == "EGFDL"] if restrict else tw
    ref = ref.dropna(subset=["GR", "TVT"])
    if len(ref) < 5:
        return None, None
    t = ref["TVT"].values.astype(float); g = ref["GR"].values.astype(float)
    o = np.argsort(t); return t[o], g[o]


def main():
    D = H.load()
    wids = pd.unique(D["well"])
    W = 8.0
    # accumulate
    oracle_err = []   # |argmin-in-truewindow TVT - true TVT|
    dom = []          # 2nd/1st mismatch ratio in window around true
    grres = []        # |eval_gr - typewell_egfdl_gr(true_tvt)|  cross-well GR fidelity
    frac_in_eg = []   # per-well: frac eval TVT inside typewell EGFDL range
    for wid in wids:
        hw, tw = load_well(wid)
        ref_tvt, ref_gr = build_ref(tw, restrict=True)
        if ref_tvt is None:
            continue
        ez = hw[hw["TVT_input"].isna()]
        true_tvt = ez["TVT"].values.astype(float)
        eg = ez["GR"].values.astype(float)
        m = np.isfinite(eg) & np.isfinite(true_tvt)
        if m.sum() < 5:
            continue
        true_tvt, eg = true_tvt[m], eg[m]
        in_rng = (true_tvt >= ref_tvt.min()) & (true_tvt <= ref_tvt.max())
        frac_in_eg.append(in_rng.mean())
        # cross-well GR fidelity at TRUE tvt
        gi = np.interp(true_tvt, ref_tvt, ref_gr, left=np.nan, right=np.nan)
        ok = np.isfinite(gi)
        grres.extend(np.abs(eg[ok] - gi[ok]).tolist())
        # oracle: window around true tvt, nearest GR
        for i in range(len(true_tvt)):
            tt = true_tvt[i]; g = eg[i]
            sel = np.abs(ref_tvt - tt) <= W
            if sel.sum() < 3:
                continue
            d = np.abs(ref_gr[sel] - g)
            order = np.argsort(d)
            tmatch = ref_tvt[sel][order[0]]
            oracle_err.append(abs(tmatch - tt))
            if len(order) > 1 and d[order[0]] > 1e-6:
                dom.append(d[order[1]] / d[order[0]])
    oracle_err = np.array(oracle_err); dom = np.array(dom); grres = np.array(grres)
    print("=== EGFDL-restricted registration diagnostics ===")
    print(f"frac eval TVT inside typewell EGFDL range: median {np.median(frac_in_eg):.2f} mean {np.mean(frac_in_eg):.2f}")
    print(f"   wells with frac<0.5: {(np.array(frac_in_eg)<0.5).mean():.2f}  frac==0: {(np.array(frac_in_eg)==0).mean():.2f}")
    print(f"ORACLE err (window +-{W:.0f}ft around TRUE tvt, nearest GR): "
          f"RMS {np.sqrt(np.mean(oracle_err**2)):.2f}ft median {np.median(oracle_err):.2f}ft")
    print(f"DOMINANCE (2nd/1st mismatch in window): median {np.median(dom):.3f} "
          f"frac<1.2: {(dom<1.2).mean():.2f}  (exp074 full-col=1.10)")
    print(f"CROSS-WELL GR fidelity at TRUE tvt: residual |eval_gr - tw_egfdl_gr(true)| "
          f"RMS {np.sqrt(np.mean(grres**2)):.2f}API median {np.median(grres):.2f}API")
    print(f"  (exp073 full-col GR residual std ~11.6API; lower=better posed)")


if __name__ == "__main__":
    main()
