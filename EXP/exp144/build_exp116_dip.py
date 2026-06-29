"""
exp144 — exp116 leak-free structural dip-term, per eval point (aligned by md_since).

exp116 identity:  TVT = EGFDL - Z + C  =>  dTVT = dEGFDL - dZ.  Over the eval zone the
structural surface EGFDL changes ~linearly with MD at rate b (dip projected on the drilling
azimuth). So a structural prediction in delta space is

    tvt116_dip_d(point) = b_nb * dN - dZ            (persistence when b_nb=0, dZ=0)

where dN = MD_ev - MD_PS (= md_since), dZ = Z_ev - Z_PS (both known at deploy), and b_nb is the
NEIGHBOR-inferred dip rate projected onto the target well's azimuth (exp116 neighbor_ab_final):

  - each well's b_am1 = argmin_b || (dTVT+dZ) - b*dN ||  (the well's own eval-optimal dip rate;
    legitimately KNOWN for a *neighbor* train well, never used for the target itself),
  - for target i: fit dip vector D on its K nearest wells (self excluded) by IDW-weighted
    lstsq of b_am1 ~ U=[sin(az),cos(az)],  then  b_nb[i] = D . U[i].

Leak-free for the target: b_nb[i] excludes well i, exactly like offset-UK / the spatial imputers
already used by the U2Net 56-feat builder. Geometry (ps_x, ps_y, azimuth) is leak-free input.
Standalone honest ~12.15 (nested OOF, exp116) — weaker than UK but orthogonal; here it is a
per-eval feature for the net to weight, not a standalone predictor.

Out: EXP/exp144/exp116_dip.pkl = {wid: dict(md_since, dip_term, b_nb)}

Run: EXP/exp008/.venv/bin/python EXP/exp144/build_exp116_dip.py
"""
import os, sys, glob, time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
K_NB = 80   # exp116 best drift-only neighbourhood


def main():
    t0 = time.time()
    ref = pd.read_csv(ROOT / "EXP" / "exp116" / "well_features.csv").set_index("case")
    az = np.radians(ref["azimuth"].values)
    U_all = np.c_[np.sin(az), np.cos(az)]
    PSxy_all = ref[["ps_x", "ps_y"]].values
    cidx = {c: i for i, c in enumerate(ref.index.to_numpy())}

    # ---- per-well: b_am1 (neighbor dip, leak-free as a neighbor value) + per-eval geometry ----
    W = {}
    for f in sorted(glob.glob(str(TRAIN / "*__horizontal_well.csv"))):
        case = os.path.basename(f).split("__")[0]
        if case not in cidx:
            continue
        df = pd.read_csv(f)
        md, Z, TVT, TI = (df["MD"].values, df["Z"].values,
                          df["TVT"].values, df["TVT_input"].values)
        known = ~np.isnan(TI)
        ev = ~known
        if ev.sum() == 0 or known.sum() < 20:
            continue
        ps = np.where(known)[0][-1]
        dZ = Z[ev] - Z[ps]
        dN = md[ev] - md[ps]          # == md_since
        true = TVT[ev]
        tps = TVT[ps]
        dtvt = true - tps
        denom = float(np.sum(dN * dN))
        b_am1 = float(np.sum(dN * (dtvt + dZ)) / denom) if denom > 0 else 0.0
        W[case] = dict(dZ=dZ.astype(np.float64), dN=dN.astype(np.float64),
                       true=true.astype(np.float64), tps=float(tps), b_am1=b_am1)

    cases = list(W.keys())
    N = len(cases)
    pos = PSxy_all[[cidx[c] for c in cases]]
    U = U_all[[cidx[c] for c in cases]]
    b_am1 = np.array([W[c]["b_am1"] for c in cases])
    tree = cKDTree(pos)
    print(f"[exp116_dip] {N} wells, K_nb={K_NB}", flush=True)

    # ---- leak-free neighbor dip projection b_nb (self excluded) ----
    b_nb = np.empty(N)
    for i in range(N):
        d, nn = tree.query(pos[i], k=K_NB + 1)
        nb = np.array([j for j in nn if j != i][:K_NB])
        dd = np.hypot(*(pos[nb] - pos[i]).T)
        w = 1.0 / np.maximum(dd, 1.0) ** 2
        w /= w.sum()
        Uw = U[nb] * np.sqrt(w)[:, None]
        bw = b_am1[nb] * np.sqrt(w)
        D, *_ = np.linalg.lstsq(Uw, bw, rcond=None)
        b_nb[i] = D @ U[i]

    # ---- per-eval dip-term delta + sanity standalone RMSE ----
    out = {}
    sse_pers = sse_dip = sse_dipc = n_tot = 0.0
    C_SHRINK = 0.5   # exp116 nested-OOF best shrink (for the sanity row only)
    for i, case in enumerate(cases):
        w = W[case]
        dip_term = (b_nb[i] * w["dN"] - w["dZ"]).astype(np.float32)   # delta space
        out[case] = dict(md_since=w["dN"].astype(np.float64),
                         dip_term=dip_term,
                         b_nb=np.float32(b_nb[i]))
        # sanity (true only for diagnostics, not stored)
        dtrue = w["true"] - w["tps"]
        sse_pers += float(np.sum(dtrue ** 2))
        sse_dip += float(np.sum((dip_term - dtrue) ** 2))
        sse_dipc += float(np.sum((C_SHRINK * dip_term - dtrue) ** 2))
        n_tot += len(dtrue)

    import joblib
    joblib.dump(out, HERE / "exp116_dip.pkl")
    print(f"[exp116_dip] sanity pooled RMSE (delta-space, true):", flush=True)
    print(f"    persistence       = {np.sqrt(sse_pers/n_tot):.4f}   (expect 15.9099)")
    print(f"    raw dip-term      = {np.sqrt(sse_dip/n_tot):.4f}")
    print(f"    dip*{C_SHRINK} (shrunk) = {np.sqrt(sse_dipc/n_tot):.4f}   (exp116 honest ~12.15)")
    print(f"[exp116_dip] saved exp116_dip.pkl ({N} wells, {int(n_tot):,} pts, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
