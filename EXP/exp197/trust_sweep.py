"""exp197 trust掃引: 「UK のままで exp195 くらい信用しなかったらどうなるか」を測る。
   同時に「exp197 の失敗は private でも回帰する系統誤差か、public 52井だけの draw か」を切り分ける。

方法: UK 生ドリフトを一度だけ計算しキャッシュ(LOO / 空間ブロック holdout の2条件)、
  収縮スケジュール(信用度)を掃引して両条件の pooled RMSE を測る。
  - ランダム LOO = 内挿性能(= これまでの honest CV が測っていたもの)
  - 空間ブロック holdout = 外挿性能(= test/private の spatial shift 相似形)
  スケジュール: exp197 κ(信用強), exp195 κ(信用弱), 大域 α∈{1..0.2}。exp195 自身と persistence も併記。

判定: block-holdout(転移proxy)は「favorable draw か 系統誤差か」の判別に使う。
  block と LOO の差が全 spatial 手法で大きい(persistは0)なら = 系統的 spatial 脆さ = private でも回帰する。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
sys.path.insert(0, str(ROOT / "EXP" / "exp196"))
import group_uk as guk
import attribution as at

TRAIN = at.TRAIN
KBINS = np.array([0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18])
KAP197 = np.array([0.7723, 0.7504, 0.8498, 0.6291, 0.3358])   # exp197 fitted(信用強)
KAP195 = np.array([0.812, 0.722, 0.618, 0.372, 0.109])        # exp195 の κ(信用弱=遠方で捨てる)
SP = dict(mode="augment", k=4, n_aug=1)
NX, NY = 4, 4


def uk_raw(df, w, exclude, ref, cloud, vgm):
    """UK 収縮前 累積ドリフト(eval) + dd(最近傍参照井) + R0 を返す。block/LOO 除外対応。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    tvt = df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=[x for x in exclude if x in ref.index], errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg
    nbw = guk.select_neighbors(oth.index.values, d, same, SP)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = guk._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < guk.MIN_NB_PTS:
        return None
    preds, knerr = [], []
    for c in guk.FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < guk.MIN_NB_PTS:
            continue
        form_all = guk.krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(guk.rmse(p[kn], TVTin[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -guk.DRIFT_CAP, guk.DRIFT_CAP)
    nbw_arr = list(nbw)
    nbx = ref.loc[nbw_arr, "mx"].to_numpy(); nby = ref.loc[nbw_arr, "my"].to_numpy()
    dd = np.min(np.hypot(Xe[ev, None] - nbx[None, :], Ye[ev, None] - nby[None, :]), axis=1)
    return drift[ev], dd, tvt[ev] - anchor


# ---- exp195(自ドリフト)を block/LOO 対応で(参照点として) ----
def build195():
    train = at._load_train(16)
    field = np.array([(wd["mid"][j, 0], wd["mid"][j, 1], wd["c"][j] / wd["proj"][j], wd["wi"])
                      for wd in train for j in range(16) if abs(wd["proj"][j]) > 0.3])
    return train, field


def knn_ex(field, exclude_idx, mid, min_dist=0.0):
    keep = ~np.isin(field[:, 3], list(exclude_idx))
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    Dh = np.empty(16); dd = np.empty(16)
    for j in range(16):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        kk = min(15, len(cand) - 1)
        sel = cand[np.argpartition(d2[cand], kk)[:15]]
        wts = np.exp(np.maximum(-d2[sel] / (2 * 500.0 ** 2), -700))
        Dh[j] = np.sum(wts * fD[sel]) / np.sum(wts); dd[j] = np.sqrt(np.median(d2[sel]))
    return Dh, dd


def fit_kappa195(train, field):
    A = np.zeros((5, 5)); y = np.zeros(5)
    for wd in train:
        for R in [0.0, 1000.0, 1500.0, 2000.0]:
            Dh, dd = knn_ex(field, {wd["wi"]}, wd["mid"], min_dist=R)
            g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
            g = np.where(np.abs(wd["proj"][wd["segid"]]) < 0.35, 0.0, g)
            b = np.digitize(dd, KBINS[1:-1])[wd["segid"]]
            G = np.column_stack([np.cumsum(np.where(b == k, g, 0.0)) for k in range(5)])
            A += G.T @ G; y += G.T @ wd["R0"]
    return np.linalg.solve(A, y)


def exp195_err(wd, field, kappa, exclude_idx):
    Dh, dd = knn_ex(field, exclude_idx, wd["mid"], min_dist=0.0)
    g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
    g = np.where(np.abs(wd["proj"][wd["segid"]]) < 0.35, 0.0, g)
    b = np.digitize(dd, KBINS[1:-1])
    pred = np.cumsum(kappa[b][wd["segid"]] * g)
    return pred - wd["R0"], np.abs(pred)


def rmse(errs):
    e = np.concatenate(errs); return float(np.sqrt(np.mean(e ** 2)))


def main():
    t0 = time.time()
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    train195, field = build195()
    kap195_own = fit_kappa195(train195, field)
    wname2idx = {wd["well"]: wd["wi"] for wd in train195}

    # blocks(均等 4x4)
    mx = ref["mx"].to_numpy(); my = ref["my"].to_numpy(); n = len(mx)
    ox = np.argsort(mx); xb = np.empty(n, int); xb[ox] = np.arange(n) * NX // n
    blk = np.empty(n, int)
    for xi in range(NX):
        idx = np.where(xb == xi)[0]; o = idx[np.argsort(my[idx])]
        blk[o] = xi * NY + (np.arange(len(o)) * NY // len(o))
    ref["block"] = blk
    w2blk = ref["block"].to_dict()
    blk2idx = {}
    for wd in train195:
        blk2idx.setdefault(w2blk[wd["well"]], []).append(wd["wi"])
    print(f"[build] blocks={ref['block'].nunique()} ({time.time()-t0:.0f}s)  caching UK drift ...", flush=True)

    # --- キャッシュ: UK 生ドリフト(LOO / block) と exp195 誤差(参照) ---
    cache = {"LOO": [], "block": []}
    e195 = {"LOO": [], "block": []}; d195 = {"LOO": [], "block": []}
    for i, fp in enumerate(TRAIN):
        w = os.path.basename(fp).split("__")[0]
        b = w2blk.get(w, -1)
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        wd = train195[wname2idx[w]]
        for mode, exN, exI in [("LOO", {w}, {wname2idx[w]}),
                               ("block", set(ref.index[ref.block == b]), set(blk2idx.get(b, [])))]:
            o = uk_raw(df, w, exN, ref, cloud, vgm)
            if o is not None:
                cache[mode].append(o)
            er, dr = exp195_err(wd, field, kap195_own, exI)
            e195[mode].append(er); d195[mode].append(dr)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(TRAIN)} ({time.time()-t0:.0f}s)", flush=True)

    # --- スケジュール適用(キャッシュに対して即時) ---
    def apply_kappa(mode, kappa):
        errs, drifts = [], []
        for drift, dd, R0 in cache[mode]:
            incr = np.diff(drift, prepend=0.0)
            b = np.digitize(dd, KBINS[1:-1])
            pred = np.cumsum(kappa[b] * incr)
            errs.append(pred - R0); drifts.append(np.abs(pred))
        return rmse(errs), float(np.mean(np.concatenate(drifts)))

    def apply_alpha(mode, a):
        errs, drifts = [], []
        for drift, dd, R0 in cache[mode]:
            pred = a * drift
            errs.append(pred - R0); drifts.append(np.abs(pred))
        return rmse(errs), float(np.mean(np.concatenate(drifts)))

    rows = []
    # persistence
    epL = rmse([-R0 for _, _, R0 in cache["LOO"]]); epB = rmse([-R0 for _, _, R0 in cache["block"]])
    rows.append(("persistence(信用0)", 0.0, epL, epB))
    # UK schedules
    for name, kap in [("UK+exp197 κ(信用強)", KAP197), ("UK+exp195 κ(信用弱)", KAP195)]:
        cvL, dmL = apply_kappa("LOO", kap); cvB, _ = apply_kappa("block", kap)
        rows.append((name, dmL, cvL, cvB))
    for a in [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2]:
        cvL, dmL = apply_alpha("LOO", a); cvB, _ = apply_alpha("block", a)
        rows.append((f"UK×α={a}", dmL, cvL, cvB))
    # exp195 自身
    r195L = rmse(e195["LOO"]); r195B = rmse(e195["block"])
    dm195 = float(np.mean(np.concatenate(d195["LOO"])))
    rows.append(("exp195(自ドリフト+κ)", dm195, r195L, r195B))

    print("\n" + "=" * 78)
    print("信用度スイープ:  内挿(ランダムLOO=従来CV)  vs  外挿(空間ブロック=test/private相似)")
    print("=" * 78)
    print(f"  {'schedule':24s} {'|drift|':>8s} {'LOO(内挿)':>10s} {'block(外挿)':>11s} {'転移損Δ':>8s}")
    for name, dm, cvL, cvB in rows:
        print(f"  {name:24s} {dm:8.2f} {cvL:10.4f} {cvB:11.4f} {cvB-cvL:+8.4f}")
    print("=" * 78)
    print("  実測LB: persist15.88 / exp117 UK 11.52 / exp197 11.37 / exp195 10.79")
    _plot(rows)
    print(f"\n[done] {time.time()-t0:.0f}s")


def _plot(rows):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam; break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    names = [r[0] for r in rows]; dm = [r[1] for r in rows]
    cvL = [r[2] for r in rows]; cvB = [r[3] for r in rows]
    # (1) 信用度(drift量) vs 両性能
    order = np.argsort(dm)
    dm_s = np.array(dm)[order]; cvL_s = np.array(cvL)[order]; cvB_s = np.array(cvB)[order]
    ax[0].plot(dm_s, cvL_s, "o-", color="#4c78a8", label="内挿(ランダムLOO=従来CV)")
    ax[0].plot(dm_s, cvB_s, "s-", color="#e45756", label="外挿(空間ブロック=test/private相似)")
    for r in rows:
        if "exp195" in r[0] or "exp197 κ" in r[0]:
            ax[0].annotate(r[0].split("(")[0], (r[1], r[2]), fontsize=8, color="#4c78a8")
    ax[0].set_xlabel("信用度 = 平均ドリフト量 |pred-anchor| (ft)")
    ax[0].set_ylabel("pooled RMSE (ft)"); ax[0].legend()
    ax[0].set_title("UK を信じるほど: 内挿CVは改善するが 外挿(転移)は悪化\n(信用度=右ほど信じる)")
    # (2) 内挿CV vs 外挿 の frontier
    ax[1].scatter(cvL, cvB, s=50, color="#333")
    for name, _, x, y in rows:
        tag = name.split("(")[0].replace("UK+", "").replace("UK×", "")
        ax[1].annotate(tag, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[1].set_xlabel("内挿 CV (ランダムLOO, ft)"); ax[1].set_ylabel("外挿 (空間ブロック, ft)")
    ax[1].set_title("内挿CV と 外挿(転移)の trade-off\n左下ほど良い; UKを信じるほど右上へ流れる")
    fig.tight_layout(); fig.savefig(HERE / "fig_trust_sweep.png", dpi=120)
    print(f"[plot] {HERE / 'fig_trust_sweep.png'}")


if __name__ == "__main__":
    main()
