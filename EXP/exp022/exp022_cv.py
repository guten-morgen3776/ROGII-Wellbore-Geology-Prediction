"""
exp022 — Part B: full-773 honest CV with the REAL exp021 machinery (drift cap / damp /
flat blend), swapping only the bias model r_hat (1点アンカー → 既知ゾーン多点/トレンド).

M0 (point) == exp021 (10.8638 を再現). 他は施策バリアント。後処理込みで M0 を超えるかを検証。
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as uk
from exp022_diag import bias_rhat, compute_base_comb, rmse

FORMS = uk.FORMS

# name -> (method, cfg)
VARIANTS = {
    "M0_point":          ("point", {}),
    "median":            ("median", {}),
    "wmean_L800":        ("wmean", {"L": 800}),
    "wmean_L2000":       ("wmean", {"L": 2000}),
    "lin_full_cap15":    ("linear", {"cap": 15}),
    "lin_win2000_cap15": ("linear", {"window": 2000, "cap": 15}),
    "lin_win1000_cap10": ("linear", {"window": 1000, "cap": 10}),
}


def predict_eval(df, w, ref, cloud, vgm, method, cfg):
    d = compute_base_comb(df, w, ref, cloud, vgm)
    if d is None:
        return None
    kn, ev, aidx = d["kn"], d["ev"], d["aidx"]
    MD = d["MD"]; bc = d["base_comb"]; TVTin = d["TVTin"]
    anchor = TVTin[aidx]
    # bias model on combined residual
    r_kn = TVTin[kn] - bc[kn]
    r_hat = bias_rhat(method, r_kn, MD[kn], MD, **cfg)
    pred = bc + r_hat
    # exp021/exp004 machinery (unchanged)
    pred = anchor + np.clip(pred - anchor, -uk.DRIFT_CAP, uk.DRIFT_CAP)
    # best_kn for damp = exp021 single-point knerr min; recompute from bases? use combined
    best_kn = rmse((bc + (anchor - bc[aidx]))[kn], TVTin[kn])
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    Xe, Ye = df.X.values, df.Y.values
    dist = np.hypot(Xe - Xe[aidx], Ye - Ye[aidx])
    wgt = damp * np.exp(-dist / uk.BLEND_L)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred[ev], df.TVT.values[ev], anchor


_G = {}
def _init(ref, cloud, vgm, method, cfg): _G.update(ref=ref, cloud=cloud, vgm=vgm, method=method, cfg=cfg)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_eval(df, w, _G["ref"], _G["cloud"], _G["vgm"], _G["method"], _G["cfg"])
    if out is None:
        return None
    sp, true, anchor = out
    return rmse(sp, true), float(np.sum((sp - true) ** 2)), len(sp), rmse(np.full(len(true), anchor), true)


def run(name, ref, cloud, vgm, files, procs=9):
    method, cfg = VARIANTS[name]
    sse = 0.0; n = 0; pw = []; fl = []
    with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm, method, cfg)) as pool:
        for r in pool.imap_unordered(_work, files, chunksize=4):
            if r is None:
                continue
            pwe, s, c, fle = r
            sse += s; n += c; pw.append(pwe); fl.append(fle)
    pooled = np.sqrt(sse / n)
    print(f"[{name:18s}] pooled={pooled:.4f}  pwmed={np.median(pw):.4f}  "
          f"wins_vs_flat={int(np.sum(np.array(pw) < np.array(fl)))}/{len(pw)}")
    return pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of variant names")
    ap.add_argument("--procs", type=int, default=9)
    a = ap.parse_args()
    files = sorted(glob.glob(str(uk.INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[CV] {len(files)} wells; exp021 UK core + bias-model swap")
    ref, cloud, clouds = uk.build_reference(files)
    vgm = uk.fit_global_variograms(ref, clouds, verbose=True)
    names = a.only.split(",") if a.only else list(VARIANTS)
    print("ref exp021(M0)=10.8638\n")
    for nm in names:
        run(nm, ref, cloud, vgm, files, procs=a.procs)


if __name__ == "__main__":
    main()
