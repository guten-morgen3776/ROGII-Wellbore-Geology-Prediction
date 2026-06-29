"""
exp156 追加: offset-UK(exp117 augment_k4_a1 base, own=off)の STEP / N_CAP チューニング。

目的: 面クリギングに入る制御点の「密度(STEP)」と「上限(N_CAP)」を結合掃引し、精度(honest 773 pooled
RMSE)と計算時間のトレードオフを測る。前提知見(exp156): N_CAP=200 は全井で効き、実効解像度は STEP でなく
N_CAP 律速。STEP↓ だけでは N_CAP が頭打ち → 両者を結合して掃引する。

base = exp117 augment_k4_a1(STEP=25, N_CAP=200)= honest 10.6217 / flat 15.9099 を再現すること(parity)。
krige_uk / select_neighbors / variogram は exp156_own_uk から流用(数値は完全同一)。
"""
from __future__ import annotations
import argparse, glob, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp156_own_uk as M

HERE = Path(__file__).resolve().parent
INPUT = M.INPUT
FORMS = M.FORMS
BLEND_L = M.BLEND_L
DRIFT_CAP = M.DRIFT_CAP
MIN_NB_PTS = M.MIN_NB_PTS
SP = dict(mode="augment", k=4, n_aug=1)          # exp117 augment_k4_a1 固定


def build_reference(files, step):
    """STEP 明示で cloud 構築(M.build_reference の軽量版, 面クリギングに必要な分だけ)。"""
    recs = []; cX, cY, cW = [], [], []; cF = {c: [] for c in FORMS}; clouds = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::step]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float)}
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud, clouds


def cap_idx(idx_arr, cap):
    n = len(idx_arr)
    if cap is None or cap <= 0 or n <= cap:
        return idx_arr
    return idx_arr[::int(np.ceil(n / cap))]


def predict(df, w, ref, cloud, vgm, ncap):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg
    nbw = M.select_neighbors(oth.index.values, d, same, SP)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = cap_idx(np.where(mask)[0], ncap)
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn, len(nX)
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < MIN_NB_PTS:
            continue
        form_all = M.krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(M.rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn, len(nX)
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / BLEND_L)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn, len(nX)


_G = {}


def _init(ref, cloud, vgm):
    _G["ref"], _G["cloud"], _G["vgm"] = ref, cloud, vgm


def _work(args):
    f, ncap = args
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict(df, w, _G["ref"], _G["cloud"], _G["vgm"], ncap)
    if out is None:
        return None
    pred, anchor, kn, npts = out; ev = ~kn
    return (M.rmse(pred[ev], df.TVT.values[ev]), pred[ev], df.TVT.values[ev], anchor,
            int(ev.sum()), npts)


def run_config(files, pool, ncap):
    results = [r for r in pool.imap_unordered(_work, [(f, ncap) for f in files], chunksize=4) if r]
    pp, pt, fp, perwell, flatwell, npts = [], [], [], [], [], []
    for pwe, spd, true, anchor, nev, np_ in results:
        pp.append(spd); pt.append(true); fp.append(np.full(nev, anchor))
        perwell.append(pwe); flatwell.append(M.rmse(np.full(nev, anchor), true)); npts.append(np_)
    pp = np.concatenate(pp); pt = np.concatenate(pt); fp = np.concatenate(fp)
    perwell = np.array(perwell); flatwell = np.array(flatwell)
    return dict(pooled=M.rmse(pp, pt), flat=M.rmse(fp, pt),
                per_well_median=float(np.median(perwell)),
                wins=int(np.sum(perwell < flatwell)), n=len(results),
                npts_median=float(np.median(npts)), npts_max=int(np.max(npts)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--grid", default="25:200,25:400,25:800,10:200,10:400,10:800,50:200,50:400",
                    help="step:ncap カンマ区切り。ncap=0 で無制限")
    ap.add_argument("--out", default=str(HERE / "tune_results.csv"))
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    groups = M.load_groups()
    grid = []
    for tok in args.grid.split(","):
        s, c = tok.split(":")
        grid.append((int(s), int(c)))
    # step ごとに build をまとめる
    from itertools import groupby
    from multiprocessing import Pool
    rows = []
    by_step = {}
    for s, c in grid:
        by_step.setdefault(s, []).append(c)
    for step in sorted(by_step):
        t0 = time.time()
        ref, cloud, clouds = build_reference(files, step)
        vgm = M.fit_global_variograms(ref, clouds, verbose=False)
        ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
        tb = time.time() - t0
        cloud_pts = len(cloud["X"])
        print(f"[BUILD] STEP={step}: cloud {cloud_pts} pts ({tb:.1f}s)", flush=True)
        with Pool(args.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            for ncap in by_step[step]:
                t1 = time.time()
                r = run_config(files, pool, ncap)
                dt = time.time() - t1
                ncap_disp = ncap if ncap > 0 else -1
                rows.append({"step": step, "ncap": ncap_disp, **r, "sec": round(dt, 1)})
                print(f"  STEP={step:3d} N_CAP={ncap if ncap>0 else 'inf':>5} -> pooled={r['pooled']:.4f} "
                      f"flat={r['flat']:.4f} npts(med/max)={r['npts_median']:.0f}/{r['npts_max']} "
                      f"({dt:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)

    out = pd.DataFrame(rows)
    base_mask = (out.step == 25) & (out.ncap == 200)
    base = out[base_mask].pooled.iloc[0] if base_mask.any() else np.nan
    out["delta_vs_base"] = out.pooled - base
    out = out.sort_values("pooled")
    out.to_csv(args.out, index=False)
    print(f"\n=== sorted by pooled (base STEP25/N_CAP200={base:.4f}) ===", flush=True)
    print(out[["step", "ncap", "pooled", "delta_vs_base", "npts_median", "sec"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


if __name__ == "__main__":
    main()
