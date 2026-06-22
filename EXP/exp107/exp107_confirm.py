"""
exp107 confirm — 勝ち/負け config を **本番6地層 knerr-blend**(exp104/exp029 厳密同一)で確定 + 機序診断

掃引(exp107_compute, EGFDL単独)は「局所バリオグラムは単調悪化」。本スクリプトは:
  1) 本番パイプライン(6地層 knerr加重blend + anchor/cap/damp)で global vs 局所 を full773 で確定
     → 検算 flat=15.9099, global final=10.6414(exp029)に一致するはず。
  2) 機序診断: K_vgm=20 の局所バリオグラム params(c0,c,a)の井間ばらつきを集計
     (なぜ局所が悪いか= range/nugget が不安定 or トラック幾何アーティファクト)。
  3) gentler 変種 "local-nugget-only"(c0のみ局所, c/a はグローバル維持)も試す。

実行: EXP/exp008/.venv/bin/python EXP/exp107/exp107_confirm.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
from exp107_compute import emp_semivariance, fit_blended, gfun  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
K_PRED = 4

# 確定する config 群
CONFIGS = [
    ("global",          dict(mode="global")),
    ("local_k12_a1",    dict(mode="local", kvg=12, alpha=1.0)),
    ("local_k20_a1",    dict(mode="local", kvg=20, alpha=1.0)),
    ("local_k50_a1",    dict(mode="local", kvg=50, alpha=1.0)),
    ("local_k20_a05",   dict(mode="local", kvg=20, alpha=0.5)),
    ("localnugget_k20", dict(mode="localnugget", kvg=20, alpha=1.0)),
]


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def local_vgm_per_form(names_order, clouds, gvgm_all, kvg, alpha, mode, rng):
    """地層別 局所バリオグラム(mode=local/localnugget)。"""
    out = {}
    vw = names_order[:kvg]
    for c in FORMS:
        g = gvgm_all[c]
        Xp = np.concatenate([clouds[n]["X"] for n in vw])
        Yp = np.concatenate([clouds[n]["Y"] for n in vw])
        vp = np.concatenate([clouds[n][c] for n in vw])
        e = emp_semivariance(Xp, Yp, vp, rng)
        if e is None:
            out[c] = g; continue
        loc = fit_blended(e[0], e[1], e[2], g, alpha)
        if mode == "localnugget":
            # c0 のみ局所、c/a/model はグローバル維持(短ラグnuggetだけ地域化)
            out[c] = {"model": g["model"], "c0": float(np.clip(loc["c0"], 0, g["c0"] + g["c"])),
                      "c": g["c"], "a": g["a"]}
        else:
            out[c] = loc
    return out


_G = {}
def _init(ref, cloud, clouds, gvgm): _G.update(ref=ref, cloud=cloud, clouds=clouds, gvgm=gvgm)


def predict_final(df, vgm_byform, cloud, sel_cache, anchor, aidx, Xe, Ye, Ze, kn, ev):
    nX = cloud["X"][sel_cache]; nY = cloud["Y"][sel_cache]
    ax, ay = Xe[aidx], Ye[aidx]
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel_cache]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm_byform[c]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], df.TVT_input.values[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)
    drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
    damp = float(np.clip(1 - (knerr.min() - 3) / 20, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
    final = wgt * pcap + (1 - wgt) * anchor
    return final


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, clouds, gvgm = _G["ref"], _G["cloud"], _G["clouds"], _G["gvgm"]
    rng = np.random.default_rng(abs(hash(w)) % (2**32))
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    aidx = np.where(kn)[0][-1]; anchor = float(df.TVT_input.values[aidx])
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(dd); names = oth.index.values[order]
    nbw_pred = set(names[:K_PRED].tolist())
    mask = np.fromiter((ww in nbw_pred for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    if (np.isfinite(cloud[FORMS[0]][sel]).sum()) < MIN:
        return None
    TVT = df.TVT.values
    rec = {"wid": w, "n": int(ev.sum()), "flat": rmse(np.full(ev.sum(), anchor), TVT[ev])}
    # 局所 vgm params 診断(K_vgm=20)
    lv20 = local_vgm_per_form(names, clouds, gvgm, 20, 1.0, "local", rng)
    rec["loc_c0_egfdl"] = lv20["EGFDL"]["c0"]; rec["loc_c_egfdl"] = lv20["EGFDL"]["c"]
    rec["loc_a_egfdl"] = lv20["EGFDL"]["a"]
    for name, cfg in CONFIGS:
        if cfg["mode"] == "global":
            vbf = gvgm
        else:
            vbf = local_vgm_per_form(names, clouds, gvgm, cfg["kvg"], cfg["alpha"], cfg["mode"], rng)
        fin = predict_final(df, vbf, cloud, sel, anchor, aidx, Xe, Ye, Ze, kn, ev)
        rec[f"rmse_{name}"] = rmse(fin[ev], TVT[ev]) if fin is not None else np.nan
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    gvgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, clouds, gvgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    well = pd.DataFrame(res).set_index("wid")
    well.to_csv(HERE / "exp107_confirm_well.csv")
    n = well["n"].values
    def pooled(col): return float(np.sqrt(np.sum(well[col].values ** 2 * n) / n.sum()))
    print(f"\n[confirm] wells={len(well)}  flat pooled={pooled('flat'):.4f} (期待15.9099)")
    print(f"[confirm] === 本番6地層blend final pooled RMSE ===")
    base = pooled("rmse_global")
    for name, _ in CONFIGS:
        v = pooled(f"rmse_{name}")
        print(f"   {name:18} = {v:.4f}   Δvs_global={v-base:+.4f}")
    print(f"\n[confirm] global=10.6414(exp029)に一致するか: {base:.4f}")
    g = gvgm["EGFDL"]
    print(f"\n[diag] グローバル EGFDL: c0={g['c0']:.1f} c={g['c']:.1f} a={g['a']:.0f}")
    print(f"[diag] 局所(K_vgm=20) EGFDL params の井間ばらつき(なぜ局所が不安定か):")
    for col, gv in [("loc_c0_egfdl", g['c0']), ("loc_c_egfdl", g['c']), ("loc_a_egfdl", g['a'])]:
        s = well[col]
        print(f"   {col:14} median={s.median():7.1f} (global {gv:7.1f})  "
              f"p10={s.quantile(.1):7.1f} p90={s.quantile(.9):7.1f}  CV={s.std()/ (abs(s.mean())+1e-9):.2f}")
    print("[done] exp107_confirm_well.csv")


if __name__ == "__main__":
    main()
