"""
exp108 rawuk-level 結合の独立確認(敵対検証が見つけた本命)

検証で「FINAL レベル結合は無益だが RAWUK(面)レベル結合は効く」と判明。独立に厳密再現して確かめる。
★公平性の肝: 単一 near_4 を rawuk 経路で通したとき exp029 10.6414 を**厳密再現**させる(さもないと
  利得が『結合』でなく『dampの当て方の違い』に化ける)。そのため:
    member m: rawuk_m(cap前, anchored 面), kmin_m=knerr.min()(地層間最小=damp用trust)
    ens: rawuk_ens=mean(rawuk_m), kmin_ens=mean(kmin_m)
    1回だけ cap/damp/flat-blend を適用。
  → 単一memberなら rawuk_ens=rawuk_m, kmin_ens=kmin_m で exp104 と完全一致(=10.6414健全性)。

実行: EXP/exp008/.venv/bin/python EXP/exp108/exp108_rawuk.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
from exp108_compute import directional_select  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
MPOOL = 12


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def member_rawuk(nbw_names, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn, TVTin):
    """cap前 rawuk(anchored 面)+ kmin(地層間最小 knerr)。"""
    nbw = set(nbw_names)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None, None
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return None, None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)
    return rawuk, float(knerr.min())


CONFIGS = {
    "single_near4": ["near_4"],
    "single_near5": ["near_5"],
    "single_dir4": ["dir_4"],
    "near4_dir4": ["near_4", "dir_4"],
    "near4_near5": ["near_4", "near_5"],
    "near45_dir4": ["near_4", "near_5", "dir_4"],
    "near4_dir4_dir6": ["near_4", "dir_4", "dir_6"],
    "near345_dir4": ["near_3", "near_4", "near_5", "dir_4"],
}


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    cx, cy = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - cx, oth.my.values - cy)
    order = np.argsort(dd); names = oth.index.values[order]
    pool = list(names[:MPOOL])
    if len(pool) < 6:
        return None
    msets = {f"near_{k}": list(names[:k]) for k in [3, 4, 5, 6]}
    msets["dir_4"] = directional_select(pool, cx, cy, ref, 4)
    msets["dir_6"] = directional_select(pool, cx, cy, ref, 6)
    members = {}
    for key, nm in msets.items():
        r, km = member_rawuk(nm, cloud, vgm, anchor, aidx, Xe, Ye, Ze, kn, TVTin)
        if r is not None:
            members[key] = (r, km)

    def apply_pipeline(rawuk, kmin):
        drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
        damp = float(np.clip(1 - (kmin - 3) / 20, 0.2, 1.0))
        wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
        return wgt * pcap + (1 - wgt) * anchor

    rec = {"wid": w, "n": int(ev.sum()), "flat": rmse(np.full(ev.sum(), anchor), TVT[ev])}
    for name, keys in CONFIGS.items():
        avail = [k for k in keys if k in members]
        if not avail:
            rec[f"rmse_{name}"] = np.nan; continue
        ru = np.mean([members[k][0] for k in avail], axis=0)
        km = np.mean([members[k][1] for k in avail])
        fin = apply_pipeline(ru, km)
        rec[f"rmse_{name}"] = rmse(fin[ev], TVT[ev])
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    well = pd.DataFrame(res).set_index("wid")
    well.to_csv(HERE / "exp108_rawuk_well.csv")
    n = well["n"].values
    def pooled(c):
        v = well[c].values; m = np.isfinite(v)
        return float(np.sqrt(np.sum(v[m] ** 2 * n[m]) / n[m].sum()))
    base = pooled("rmse_single_near4")
    print(f"\n[rawuk] wells={len(well)} flat={pooled('flat'):.4f}(期待15.9099)")
    print(f"[rawuk] single_near4(rawuk経路) = {base:.4f}  ← exp029 10.6414 を厳密再現すべき(健全性)")
    print(f"[rawuk] === rawuk(面)レベル結合 pooled RMSE ===")
    rows = sorted([(nm, pooled(f"rmse_{nm}")) for nm in CONFIGS], key=lambda t: t[1])
    for nm, v in rows:
        flag = "  ★改善" if v - base < -0.005 else ("  (≈)" if abs(v - base) <= 0.005 else "")
        print(f"   {nm:18} = {v:.4f}  Δ={v-base:+.4f}{flag}")
    # 頑健性: best config の井別/group別 改善率
    best = rows[0][0]
    d = well[f"rmse_{best}"] - well["rmse_single_near4"]
    print(f"\n[rawuk] best={best} {rows[0][1]:.4f} (Δ{rows[0][1]-base:+.4f}): "
          f"井別改善率={ (d<0).mean()*100:.0f}% 中央Δ={d.median():+.4f} n加重平均Δ={np.sum(d*n)/n.sum():+.4f}")
    print("[done] exp108_rawuk_well.csv")


if __name__ == "__main__":
    main()
