"""exp238: セグメント数 K のスイープ(著者は K=16 固定)。K を変えると井表現・場が変わるので
K を cache key に含めて安全に再計算。theta_loc も K 依存なので毎回計算(engine の固定キャッシュは使わない)。"""
import glob
import os
import time
import numpy as np
import pandas as pd
import exp238_engine as E


def theta_loc_K(wells, SP, K):
    Xc = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
    gb = np.linalg.lstsq(Xc, SP[:, 2], rcond=None)[0]
    th_global = np.arctan2(gb[2], gb[1])
    TH = {}
    rad2 = (4 * E.H_SURF) ** 2
    for wd in wells:
        th = np.empty(K)
        other = SP[:, 3] != wd["wi"]
        sx, sy, sz = SP[other, 0], SP[other, 1], SP[other, 2]
        for j in range(K):
            d2 = (sx - wd["mid"][j, 0]) ** 2 + (sy - wd["mid"][j, 1]) ** 2
            mm = d2 < rad2
            if mm.sum() < 30:
                th[j] = th_global
                continue
            w = np.exp(-d2[mm] / (2 * E.H_SURF * E.H_SURF))
            x = sx[mm] - wd["mid"][j, 0]; y = sy[mm] - wd["mid"][j, 1]; z = sz[mm]
            A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                          [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                          [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
            r = np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)])
            b = np.linalg.solve(A, r)
            th[j] = np.arctan2(b[2], b[1])
        TH[wd["wi"]] = th
    return TH


t0 = time.time()
ALPHA = 0.2
DBASE = dict(gate="hard", gate_thresh=0.35, shrink=["sqrtpos"], kbins=E.KBINS_DEFAULT)
rows = []
for k in (12, 16, 20, 24):
    E.K = k
    files = sorted(glob.glob(os.path.join(E.DATA, "train", "*__horizontal_well.csv")))
    wells = [E.load_well(fp, i) for i, fp in enumerate(files)]
    wids = [os.path.basename(fp).split("__")[0] for fp in files]
    SP = np.vstack([wd["sp"] for wd in wells])
    TH = theta_loc_K(wells, SP, k)
    fcfg = dict(kernel="iso", h=500.0, ll_k=50, ll_alpha=ALPHA, order="linear", robust=None, K=k)
    FE = E.compute_fields(wells, fcfg)
    res = E.honest_cv(wells, FE, TH, wids, DBASE, models=("M2",))
    cv = res["rmse"]["M2"]
    print(f"  K={k:>3d}  M2={cv:.4f}   (ll_alpha={ALPHA})   {time.time()-t0:.1f}s", flush=True)
    rows.append(dict(K=k, cv=cv))

E.K = 16  # restore
pd.DataFrame(rows).to_csv(E.OUTDIR / "exp238_ksweep_results.csv", index=False)
print(f"[done] {time.time()-t0:.1f}s")
