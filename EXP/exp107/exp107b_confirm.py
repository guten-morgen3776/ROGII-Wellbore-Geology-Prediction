"""
exp107b confirm — proxy で唯一 global を上回った heavy-shrinkage 変種を
本番6地層 knerr-blend(exp029 厳密同一)で確定。検算 flat=15.9099, global=10.6414。

proxy(single-EGFDL)結果: shr_k20_a0.1 のみ global を -0.0465 で上回り、他は全て悪化。
本番 blend で本当に global(10.6414)を割るか、fine α(0.05/0.1/0.15/0.2)× K_vgm(12/20)で確認。

実行: EXP/exp008/.venv/bin/python EXP/exp107/exp107b_confirm.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
from exp107_compute import emp_semivariance, fit_blended  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
K_PRED = 4

CONFIGS = [("global", None)]
for kvg in (12, 20):
    for al in (0.05, 0.1, 0.15, 0.2):
        CONFIGS.append((f"shr_k{kvg}_a{al}", dict(kvg=kvg, alpha=al)))


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def local_vgm_per_form(names_order, clouds, gvgm_all, kvg, alpha, rng):
    out = {}
    vw = names_order[:kvg]
    for c in FORMS:
        g = gvgm_all[c]
        Xp = np.concatenate([clouds[n]["X"] for n in vw])
        Yp = np.concatenate([clouds[n]["Y"] for n in vw])
        vp = np.concatenate([clouds[n][c] for n in vw])
        e = emp_semivariance(Xp, Yp, vp, rng)
        out[c] = g if e is None else fit_blended(e[0], e[1], e[2], g, alpha)
    return out


_G = {}
def _init(ref, cloud, clouds, gvgm): _G.update(ref=ref, cloud=cloud, clouds=clouds, gvgm=gvgm)


def predict_final(df, vgm_byform, cloud, sel_cache, anchor, aidx, Xe, Ye, Ze, kn):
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
    return wgt * pcap + (1 - wgt) * anchor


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
    for name, cfg in CONFIGS:
        vbf = gvgm if cfg is None else local_vgm_per_form(names, clouds, gvgm, cfg["kvg"], cfg["alpha"], rng)
        fin = predict_final(df, vbf, cloud, sel, anchor, aidx, Xe, Ye, Ze, kn)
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
    well.to_csv(HERE / "exp107b_confirm_well.csv")
    n = well["n"].values
    def pooled(col): return float(np.sqrt(np.nansum(well[col].values ** 2 * n) / n.sum()))
    base = pooled("rmse_global")
    print(f"\n[confirm] wells={len(well)}  flat pooled={pooled('flat'):.4f} (期待15.9099)")
    print(f"[confirm] global 6-blend = {base:.4f} (期待10.6414 exp029)")
    print(f"\n{'config':18} {'pooled':>9} {'Δvs_global':>11}")
    print(f"{'global':18} {base:9.4f} {0.0:11.4f}")
    rows = []
    for name, cfg in CONFIGS:
        if cfg is None:
            continue
        v = pooled(f"rmse_{name}"); rows.append((name, v, v - base))
    rows.sort(key=lambda r: r[1])
    for name, v, d in rows:
        flag = "  <<< BEATS" if d < -1e-4 else ""
        print(f"{name:18} {v:9.4f} {d:+11.4f}{flag}")
    beats = [r for r in rows if r[2] < -1e-4]
    best = rows[0]
    print(f"\n[confirm] best = {best[0]} {best[1]:.4f} Δ={best[2]:+.4f}")
    print(f"[confirm] variants beating global on 6-blend: {len(beats)}")
    json.dump({"global": base, "best": best[0], "best_rmse": best[1],
               "beats": [list(r) for r in beats]},
              open(HERE / "exp107b_confirm_summary.json", "w"), indent=2)
    print("[done]")


if __name__ == "__main__":
    main()
