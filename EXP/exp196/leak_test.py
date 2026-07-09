"""LEAK AUDIT of UK drift signal.

Question: does UK's kriging for target well w use w's OWN eval-zone FORM surfaces
(EGFDL etc., which encode true TVT via TVT+Z=EGFDL+C, exp116/exp119)? If yes, UK's
9.50 headroom / 10.6217 deployed number would be a leak.

Test: for a handful of wells compute
  (a) NORMAL UK drift  (kriging control set = NEIGHBOR wells' FORM cloud only)
  (b) LEAKED UK drift  (control set = NEIGHBOR cloud + TARGET's OWN downsampled FORM cloud)
Then RMSE( anchor+drift , true TVT ) over the eval zone for both.
If (b) collapses far below (a), the normal path is NOT using the target's own forms.
"""
from __future__ import annotations
import glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "input"
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
import group_uk as guk

TRAIN = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
STEP = guk.STEP


def uk_drift(df, w, ref, cloud, clouds, vgm, sp, inject_own=False):
    """Return (drift_ev, true_ev, anchor). If inject_own, add target's OWN downsampled
    FORM cloud into the kriging control set (a deliberate leak)."""
    kn = df.TVT_input.notna().values
    ev = ~kn
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg
    nbw = guk.select_neighbors(oth.index.values, d, same, sp)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = guk._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    own = clouds[w]  # target's own downsampled cloud (X,Y + 6 FORMS)
    preds, knerr = [], []
    for c in guk.FORMS:
        fv = cloud[c][sel]
        if inject_own:
            oX = np.concatenate([nX, own["X"]])
            oY = np.concatenate([nY, own["Y"]])
            ofv = np.concatenate([fv, own[c]])
        else:
            oX, oY, ofv = nX, nY, fv
        mm = np.isfinite(ofv)
        if mm.sum() < guk.MIN_NB_PTS:
            continue
        form_all = guk.krige_uk(oX[mm], oY[mm], ofv[mm], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(guk.rmse(p[kn], TVTin[kn]))
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -guk.DRIFT_CAP, guk.DRIFT_CAP)
    return drift[ev], df.TVT.values[ev], anchor, knerr.min()


def main():
    print("[build] reference/variogram/groups ...", flush=True)
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    sp = dict(mode="augment", k=4, n_aug=1)  # exp117 canonical

    # a spread of wells (deterministic)
    idxs = [0, 50, 120, 200, 333, 450, 500, 611, 700, 772]
    print(f"\n{'well':40s} {'normal':>9s} {'LEAK':>9s} {'flat':>9s}  {'kn_norm':>7s} {'kn_leak':>7s}")
    agg = {"norm": [], "leak": [], "flat": [], "true": []}
    for i in idxs:
        fp = TRAIN[i]
        w = os.path.basename(fp).split("__")[0]
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        dr_n, true, anchor, kn_n = uk_drift(df, w, ref, cloud, clouds, vgm, sp, inject_own=False)
        dr_l, _, _, kn_l = uk_drift(df, w, ref, cloud, clouds, vgm, sp, inject_own=True)
        rn = guk.rmse(anchor + dr_n, true)
        rl = guk.rmse(anchor + dr_l, true)
        rf = guk.rmse(np.full(len(true), anchor), true)
        print(f"{w[:40]:40s} {rn:9.3f} {rl:9.3f} {rf:9.3f}  {kn_n:7.3f} {kn_l:7.3f}")
        agg["norm"].append(anchor + dr_n); agg["leak"].append(anchor + dr_l)
        agg["flat"].append(np.full(len(true), anchor)); agg["true"].append(true)
    for k in agg: agg[k] = np.concatenate(agg[k])
    print("-" * 90)
    print(f"{'POOLED (these wells)':40s} {guk.rmse(agg['norm'],agg['true']):9.3f} "
          f"{guk.rmse(agg['leak'],agg['true']):9.3f} {guk.rmse(agg['flat'],agg['true']):9.3f}")
    print("\nInterpretation: if LEAK << normal (near 0), the normal path does NOT use the")
    print("target's own eval-zone FORMS -> UK raw-drift signal is leak-free.")


if __name__ == "__main__":
    main()
