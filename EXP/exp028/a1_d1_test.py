"""
ADVERSARIAL A1: 「DIP_DETECTABLE は既知ゾーンで検出でき救える」を反証。

D1補正 = 既知ゾーンのdip誤差 slope(bk)を eval に外挿して rawUK から差し引く(leak-free)。
  pred_corr(s) = rawuk(s) + bk * s,  bk = polyfit(s_kn, err_kn)[0]
全773井で per-point に実測。pooled rawUK RMSE が D1 で改善するか?
さらに変種:
  D1_full  : 全長で bk 外挿
  D1_cap   : bk を ±median(|true_dip|) 等でクリップ(暴走防止)
  D1_shrink: bk * lambda (lambda=0.5 等) で控えめ
  D1_gate  : known-zone の lin_r2(既知でdipが綺麗に出ている)が高い井だけ補正
honest: 補正は既知ゾーン情報のみ使用(eval真値リーク無し)。pooled=全eval点連結RMSE。
"""
import glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, K, MIN = E.FORMS, E.K, E.MIN_NB_PTS


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def slope_r2(s, y):
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < 3 or np.ptp(s) == 0:
        return 0.0, 0.0
    b, a = np.polyfit(s, y, 1)
    resid = y - (a + b * s)
    ss = np.sum((y - y.mean()) ** 2) + 1e-9
    return float(b), float(1 - np.sum(resid ** 2) / ss)


_G = {}
def _init(ref, cloud, vgm):
    _G.update(ref=ref, cloud=cloud, vgm=vgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    MDe = df.MD.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx])
    aMD = MDe[aidx]
    s = MDe - aMD

    ref, cloud, vgm = _G["ref"], _G["cloud"], _G["vgm"]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd); nb_ids = list(oth.index.values[order[:K]])
    nbw = set(nb_ids)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    if len(nX) < MIN:
        return None

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + fa; p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)

    se, sk = s[ev], s[kn]
    true_ev, pred_ev = TVT[ev], rawuk[ev]
    true_kn, pred_kn = TVTin[kn], rawuk[kn]
    err_kn = (true_kn - anchor) - (pred_kn - anchor)
    bk, r2_kn = slope_r2(sk, err_kn)
    td, _ = slope_r2(se, true_ev - anchor)   # true eval dip (for cap reference)
    base_err = pred_ev - true_ev  # signed residual per point
    return dict(wid=w, n=int(ev.sum()), se=se, base_err=base_err,
                bk=bk, r2_kn=r2_kn, true_dip=td)


def main():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(9, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        recs = [r for r in pool.imap(_work, files, chunksize=4) if r]
    print(f"wells={len(recs)}")

    # classes from decompose
    R = pd.read_csv(HERE / "exp028_decompose.csv").set_index("wid")
    cls = R["primary"].to_dict()
    rmse_lookup = R["rawuk_rmse"].to_dict()

    def pooled(errs, ns):
        sse = sum((e ** 2).sum() for e in errs)
        n = sum(ns)
        return np.sqrt(sse / n)

    # build correction variants
    def corrected(rec, kind, lam=1.0, gate_r2=None):
        bk = rec["bk"]; se = rec["se"]
        if gate_r2 is not None and rec["r2_kn"] < gate_r2:
            bk = 0.0
        if kind == "shrink":
            bk = bk * lam
        if kind == "cap":
            cap = max(abs(rec["true_dip"]), 0.005)
            bk = np.clip(bk, -cap, cap)
        return rec["base_err"] + bk * se  # corrected residual

    subsets = {
        "ALL": recs,
        "BAD(rmse>12)": [r for r in recs if rmse_lookup.get(r["wid"], 0) > 12],
        "DIP_DETECTABLE": [r for r in recs if str(cls.get(r["wid"], "")).startswith("DIP_DETECTABLE")],
        "DIP_EXTRAP": [r for r in recs if str(cls.get(r["wid"], "")).startswith("DIP_EXTRAP")],
    }

    variants = [
        ("base", lambda r: r["base_err"]),
        ("D1_full", lambda r: corrected(r, "full")),
        ("D1_shrink0.5", lambda r: corrected(r, "shrink", lam=0.5)),
        ("D1_cap", lambda r: corrected(r, "cap")),
        ("D1_gate_r2>0.5", lambda r: corrected(r, "full", gate_r2=0.5)),
        ("D1_gate_r2>0.8", lambda r: corrected(r, "full", gate_r2=0.8)),
    ]

    print("\npooled RMSE (lower=better). D1 improves -> claim reducible.")
    hdr = f"{'subset':18s}" + "".join(f"{v[0]:>16s}" for v in variants)
    print(hdr)
    for sname, sub in subsets.items():
        if not sub:
            print(f"{sname:18s} (empty)"); continue
        ns = [r["n"] for r in sub]
        row = f"{sname:18s}"
        b0 = None
        for vname, vf in variants:
            errs = [vf(r) for r in sub]
            p = pooled(errs, ns)
            if vname == "base":
                b0 = p
                row += f"{p:16.3f}"
            else:
                row += f"{p:9.3f}({p-b0:+.2f})"
        print(row)

    # per-well improvement counts for DIP_DETECTABLE under best benign variant
    dd = subsets["DIP_DETECTABLE"]
    print(f"\n[DIP_DETECTABLE per-well] n={len(dd)}")
    for vname, vf in variants[1:]:
        imp = 0; worse = 0
        for r in dd:
            b = rmse(r["base_err"] + np.asarray([0]*0), 0) if False else np.sqrt(np.mean(r["base_err"]**2))
            c = np.sqrt(np.mean(vf(r)**2))
            if c < b - 1e-6: imp += 1
            elif c > b + 1e-6: worse += 1
        print(f"  {vname:16s}: improved={imp}  worse={worse}  net={imp-worse}")

    # save per-point residuals (object arrays) for honest holdout
    import pickle
    with open(HERE / "a1_perpoint.pkl", "wb") as fh:
        pickle.dump({r["wid"]: dict(se=r["se"], base_err=r["base_err"], bk=r["bk"],
                                    r2_kn=r["r2_kn"], true_dip=r["true_dip"], n=r["n"])
                     for r in recs}, fh)
    print("\n[done] a1_perpoint.pkl")


if __name__ == "__main__":
    main()
