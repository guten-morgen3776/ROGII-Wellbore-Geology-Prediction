"""
exp038 fix — reconstruct dense50's OWN bias-corrected known-zone fit error
(faithful damp driver), validating the reconstruction by matching the recomputed
dense50 eval delta against method_preds.parquet.

dense50 (nbcore): pred = -z + d_ancc + b_late, b_late = median((ktvt+z_kn-d_kn)[-50:]).
faithful known-zone fit RMSE = RMSE( (ktvt+z_kn-d_kn) - b_late )  [same bias the pred uses]
This lands on the same ~1-100 ft scale as cloud's best_kn (unlike the stored dense_rmse
which never subtracts the ~10000 ft bias and collapses damp to a constant 0.2).
"""
import sys, glob
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent.parent / "input" / "train"
DENSE_SPW = 60
DENSE_K = 20


class DenseANCCImputer:
    def __init__(self, well_ids, spw=DENSE_SPW):
        xs, ys, anccs, wids = [], [], [], []
        for wid in well_ids:
            try:
                df = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv", usecols=["X", "Y", "ANCC"]).dropna()
            except Exception:
                continue
            if len(df) == 0:
                continue
            ix = np.linspace(0, len(df) - 1, min(spw, len(df)), dtype=int)
            s = df.iloc[ix]
            xs.append(s["X"].values); ys.append(s["Y"].values)
            anccs.append(s["ANCC"].values); wids.extend([wid] * len(s))
        self.xy = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
        self.ancc = np.concatenate(anccs).astype(np.float32)
        self.wids = np.array(wids)
        self.scale = np.where(self.xy.std(0) < 1e-3, 1.0, self.xy.std(0))
        self.tree = cKDTree(self.xy / self.scale)

    def impute(self, xy_q, self_wid=None, k=DENSE_K, nfetch=5000):
        xy_q = np.atleast_2d(xy_q); q = xy_q / self.scale; nf = min(nfetch, len(self.ancc))
        dist, idx = self.tree.query(q, k=nf, workers=-1)
        if self_wid:
            dist = np.where(self.wids[idx] == self_wid, np.inf, dist)
        ordr = np.argpartition(dist, min(k - 1, nf - 1), 1)[:, :k]
        dk = np.take_along_axis(dist, ordr, 1); ik = np.take_along_axis(idx, ordr, 1)
        vk = np.isfinite(dk); w = np.where(vk, 1.0 / (dk + 1e-3), 0.0)
        sw = w.sum(1); safe = np.where(sw < 1e-9, 1.0, sw); an = self.ancc[ik]
        ap = (an * w).sum(1) / safe; ap = np.where(sw < 1e-9, float(self.ancc.mean()), ap)
        return ap.astype(np.float32)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 773
    files = sorted(glob.glob(str(TRAIN / "*__horizontal_well.csv")))
    wids = [Path(f).stem.replace("__horizontal_well", "") for f in files]
    print(f"[build] DenseANCCImputer from {len(wids)} wells ...", flush=True)
    DI = DenseANCCImputer(wids)
    print(f"  cloud points = {len(DI.ancc)}", flush=True)

    # validation against parquet
    mp = pd.read_parquet(HERE / "method_preds.parquet")
    mp_dd = {w: g["m__tvt_dense50_d"].to_numpy(np.float64) for w, g in mp.groupby("well")}

    rows = []
    val_err = []
    for i, wid in enumerate(wids[:n]):
        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        kn = hw["TVT_input"].notna().values
        ev = ~kn
        if kn.sum() == 0 or ev.sum() == 0:
            continue
        z = hw["Z"].to_numpy(np.float64)
        ktvt = hw["TVT_input"].to_numpy(np.float64)[kn]
        last_tvt = float(ktvt[-1])
        xy_kn = hw.loc[kn, ["X", "Y"]].to_numpy(np.float64)
        xy_ev = hw.loc[ev, ["X", "Y"]].to_numpy(np.float64)
        d_kn = DI.impute(xy_kn, self_wid=wid, nfetch=300)
        d_ev = DI.impute(xy_ev, self_wid=wid, nfetch=300)
        bv = ktvt + z[kn] - d_kn
        nbv = len(bv)
        b_late = float(np.median(bv[max(0, nbv - 50):])) if nbv >= 5 else float(np.median(bv))
        # recomputed dense50 eval delta (validate)
        dd_recon = (-z[ev] + d_ev + b_late) - last_tvt
        if wid in mp_dd and len(mp_dd[wid]) == len(dd_recon):
            val_err.append(float(np.max(np.abs(dd_recon - mp_dd[wid]))))
        fit_err = float(np.sqrt(np.mean((bv - b_late) ** 2)))   # faithful, bias-corrected
        rows.append({"well": wid, "dense_fit_err": fit_err})
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{n}  median val|Δ|={np.median(val_err):.4g}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "dense_fit_err.csv", index=False)
    print(f"\n[validation] recomputed dense50 eval delta vs parquet:")
    print(f"  wells validated={len(val_err)}  median max|Δ|={np.median(val_err):.4g}  "
          f"p95={np.percentile(val_err,95):.4g}  max={np.max(val_err):.4g}")
    print(f"[fit_err] median={out.dense_fit_err.median():.2f} range "
          f"[{out.dense_fit_err.min():.2f},{out.dense_fit_err.max():.2f}]  "
          f"(cloud best_kn was median 11.11, range 1.13-97.24)")
    print(f"[saved] dense_fit_err.csv ({len(out)} wells)")


if __name__ == "__main__":
    main()
