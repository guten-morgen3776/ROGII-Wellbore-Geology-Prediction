"""exp197 extrap-gate: ユーザ案「内挿/外挿は事前に分かる(leak-free幾何)ので、それで信用度κを調整」を検証。

exp195 の κ はドナー"距離"で収縮するが、距離は2状況を混同する:
  (i) 遠いが全方位に donors(疎な内挿) → UK OK
  (ii) 近いが片側だけ donors(端=外挿) → UK 大域線形trend 暴走
外挿検知は leak-free で test でも計算可。距離より UK の脆さを当てるか?

★v2: 検知量を per-eval-point で計算し、UK 自身の kriging variance(=最も原理的な外挿信頼度)を追加。
  krig_var : UK クリギング分散(幾何のみ, 遠/hull外で大)= leak-free
  one_sided: 各eval点→最近傍12 donor 井の単位ベクトル和 (0=全方位,1=片側)
  leverage : |eval - donor重心| / donor広がり
  donor_dist: 最近傍参照井距離(=exp195 軸, 比較対象)

(A) ブロック holdout の per-well UK 誤差を各検知量が予測するか(距離との偏相関)。
(B) κ を各軸でゲートし honest well-2-fold で block(外挿=test相似)/LOO(内挿) を測る。距離軸を超えるか。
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
SP = dict(mode="augment", k=4, n_aug=1)
NX, NY = 4, 4
VG = {"model": "exp", "c0": 61.66, "c": 172.09, "a": 2858.85}   # EGFDL(幾何駆動の代表 variogram)


def krige_uk_var(Xs, Ys, vs, Xt, Yt, vgm):
    """UK クリギング推定 + per-target kriging variance(=幾何のみの外挿信頼度)。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    nS = len(Xs); M = len(Xt); f = guk.MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(nS), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((nS + p, nS + p)); A[:nS, :nS] = G + 1e-6 * np.eye(nS)
    A[:nS, nS:] = F; A[nS:, :nS] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((nS + p, M)); rhs[:nS, :] = g0; rhs[nS:, :] = f0
    try:
        from scipy.linalg import lu_factor, lu_solve
        lu, piv = lu_factor(A, check_finite=False); sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    est = (sol[:nS, :] * vs[:, None]).sum(0)
    var = (sol * rhs).sum(0)            # = λᵀg0 + μᵀf0 = kriging variance(variogram form)
    return est, var


def one_sided_pts(Xe, Ye, ax, ay, M=12):
    m = min(M, len(ax))
    D2 = (ax[None, :] - Xe[:, None]) ** 2 + (ay[None, :] - Ye[:, None]) ** 2
    idx = np.argpartition(D2, m - 1, axis=1)[:, :m]
    vx = ax[idx] - Xe[:, None]; vy = ay[idx] - Ye[:, None]
    nn = np.hypot(vx, vy); nn[nn == 0] = 1.0
    return np.hypot((vx / nn).mean(1), (vy / nn).mean(1))


def uk_raw(df, w, exclude, ref, cloud, vgm):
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
    # kriging variance(幾何のみ, 代表 variogram で1回, eval点で)
    _, kvar = krige_uk_var(nX, nY, np.zeros(len(nX)), Xe[ev], Ye[ev], VG)
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -guk.DRIFT_CAP, guk.DRIFT_CAP)
    nbw_arr = list(nbw)
    nbx = ref.loc[nbw_arr, "mx"].to_numpy(); nby = ref.loc[nbw_arr, "my"].to_numpy()
    dd = np.min(np.hypot(Xe[ev, None] - nbx[None, :], Ye[ev, None] - nby[None, :]), axis=1)
    os_pt = one_sided_pts(Xe[ev], Ye[ev], oth.mx.values, oth.my.values)
    cx, cy = oth.mx.values.mean(), oth.my.values.mean()
    sx, sy = oth.mx.values.std() + 1, oth.my.values.std() + 1
    lev = np.hypot((Xe[ev] - cx) / sx, (Ye[ev] - cy) / sy)
    return dict(drift=drift[ev], dd=dd, R0=tvt[ev] - anchor,
                one_sided=os_pt, leverage=lev, krig_var=np.sqrt(np.maximum(kvar, 0)))


def fold_of(w):
    return sum(ord(c) for c in w) % 2


def main():
    t0 = time.time()
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    mx = ref["mx"].to_numpy(); my = ref["my"].to_numpy(); n = len(mx)
    ox = np.argsort(mx); xb = np.empty(n, int); xb[ox] = np.arange(n) * NX // n
    blk = np.empty(n, int)
    for xi in range(NX):
        idx = np.where(xb == xi)[0]; o = idx[np.argsort(my[idx])]
        blk[o] = xi * NY + (np.arange(len(o)) * NY // len(o))
    ref["block"] = blk; w2blk = ref["block"].to_dict()
    print(f"[build] ({time.time()-t0:.0f}s)  UK drift + per-eval detectors ...", flush=True)

    idxvals = ref.index.values; MXV = ref["mx"].to_numpy(); MYV = ref["my"].to_numpy()
    recs = []
    for i, fp in enumerate(TRAIN):
        w = os.path.basename(fp).split("__")[0]; b = w2blk.get(w, -1)
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        # 方向 holdout: 近い donor を残しつつ片側半平面を除外(=近いが片側だけ=ユーザ案の状況ii)
        txw, tyw = ref.at[w, "mx"], ref.at[w, "my"]
        ang = np.degrees(np.arctan2(MYV - tyw, MXV - txw)) % 360
        theta = (sum(ord(ch) for ch in w) * 137) % 360
        half = set(idxvals[((ang - theta) % 360) < 180]) | {w}
        for cond, exN in [("LOO", {w}), ("block", set(ref.index[ref.block == b])), ("half", half)]:
            o = uk_raw(df, w, exN, ref, cloud, vgm)
            if o is None:
                continue
            o.update(well=w, cond=cond, fold=fold_of(w)); recs.append(o)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(TRAIN)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[cache] {len(recs)} records ({time.time()-t0:.0f}s)")

    DETS = ["dd", "one_sided", "leverage", "krig_var"]

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    def pcorr(a, b, ctrl):
        ra = a - np.polyval(np.polyfit(ctrl, a, 1), ctrl)
        rb = b - np.polyval(np.polyfit(ctrl, b, 1), ctrl)
        return corr(ra, rb)

    for cond in ["block", "half"]:
        cr = [r for r in recs if r["cond"] == cond]
        werr = np.array([np.sqrt(np.mean((r["drift"] - r["R0"]) ** 2)) for r in cr])
        wdet = {a: np.array([np.mean(r[a]) for r in cr]) for a in DETS}
        tag = "ブロック(遠+片側)" if cond == "block" else "方向(近いが片側だけ=ユーザ案の状況)"
        print(f"\n[A] {tag} holdout: per-well UK誤差 の予測力(corr) / 距離統制の偏相関")
        for a in DETS:
            pc = "" if a == "dd" else f"   偏相関|dd={pcorr(wdet[a], werr, wdet['dd']):+.3f}"
            print(f"  {a:10s} corr={corr(wdet[a], werr):+.3f}{pc}   (corr with dd={corr(wdet[a], wdet['dd']):+.3f})")
        if cond == "block":
            blkrec, werrB, wdetB = cr, werr, wdet

    # ---- (B) κ ゲート(honest well-2-fold) ----
    def qedges(axis, nb):
        allv = np.concatenate([r[axis] for r in recs])
        e = np.quantile(allv, np.linspace(0, 1, nb + 1)); e[0] = -1e18; e[-1] = 1e18
        return e

    def eval_gate(bin_of, nb, label):
        kap = {}
        for test in (0, 1):
            A = np.zeros((nb, nb)); y = np.zeros(nb)
            for r in recs:
                if r["fold"] == test:
                    continue
                incr = np.diff(r["drift"], prepend=0.0); bi = bin_of(r)
                G = np.column_stack([np.cumsum(np.where(bi == k, incr, 0.0)) for k in range(nb)])
                A += G.T @ G; y += G.T @ r["R0"]
            kap[test] = np.linalg.solve(A + 1e-6 * np.eye(nb), y)
        from collections import defaultdict
        err = defaultdict(list)
        for r in recs:
            incr = np.diff(r["drift"], prepend=0.0); bi = bin_of(r)
            G = np.column_stack([np.cumsum(np.where(bi == k, incr, 0.0)) for k in range(nb)])
            err[r["cond"]].append(G @ kap[r["fold"]] - r["R0"])
        rL = float(np.sqrt(np.mean(np.concatenate(err["LOO"]) ** 2)))
        rB = float(np.sqrt(np.mean(np.concatenate(err["block"]) ** 2)))
        rH = float(np.sqrt(np.mean(np.concatenate(err["half"]) ** 2)))
        print(f"  {label:30s} LOO(内挿)={rL:.4f}  block(外挿)={rB:.4f}  half(片側)={rH:.4f}")
        return rL, rB

    print("\n[B] κ ゲート比較(honest well-2-fold, 5 bins)")
    e = {a: qedges(a, 5) for a in DETS}
    res = {}
    res["dd(=exp195軸)"] = eval_gate(lambda r: np.digitize(r["dd"], KBINS[1:-1]), 5, "κ(donor_dist)=exp195軸")
    for a in ["one_sided", "leverage", "krig_var"]:
        res[a] = eval_gate(lambda r, a=a: np.digitize(r[a], e[a][1:-1]), 5, f"κ({a})")
    # 2D: dd × krig_var
    dd3 = qedges("dd", 3); kv3 = qedges("krig_var", 3)
    res["dd×krig_var"] = eval_gate(
        lambda r: np.digitize(r["dd"], dd3[1:-1]) * 3 + np.digitize(r["krig_var"], kv3[1:-1]), 9,
        "κ(donor_dist × krig_var) 2D")

    print("\n  参考: exp197 κ→block14.90/LOO9.36 / exp195 κ→block14.66/LOO9.71")
    print("  実測LB: exp117 UK 11.52 / exp197 11.37 / exp195 10.79 / persist 15.88")
    _plot(blkrec, werrB, wdetB, res)
    print(f"[done] {time.time()-t0:.0f}s")


def _plot(blkrec, werr, wdet, res):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam; break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ax[0].scatter(wdet["dd"], werr, s=14, alpha=0.5, label=f"donor_dist (r={np.corrcoef(wdet['dd'],werr)[0,1]:.2f})", color="#4c78a8")
    ax[0].scatter(wdet["krig_var"], werr, s=14, alpha=0.5, label=f"krig_var (r={np.corrcoef(wdet['krig_var'],werr)[0,1]:.2f})", color="#e45756")
    ax[0].set_xlabel("検知量(距離 / krig分散)"); ax[0].set_ylabel("block per-well UK誤差(ft)")
    ax[0].set_title("どの検知量が UK の外挿破綻を当てるか"); ax[0].legend()
    names = list(res.keys()); L = [res[k][0] for k in names]; B = [res[k][1] for k in names]
    x = np.arange(len(names)); wd = 0.36
    ax[1].bar(x - wd / 2, L, wd, label="LOO(内挿)", color="#4c78a8")
    ax[1].bar(x + wd / 2, B, wd, label="block(外挿=test相似)", color="#e45756")
    ax[1].axhline(14.66, color="#e45756", ls="--", lw=1); ax[1].axhline(9.71, color="#4c78a8", ls="--", lw=1)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=20, fontsize=8)
    ax[1].set_ylabel("pooled RMSE (ft)"); ax[1].legend(fontsize=8)
    ax[1].set_title("κ ゲート軸: 外挿検知は距離を超えるか(点線=exp195)")
    fig.tight_layout(); fig.savefig(HERE / "fig_extrap.png", dpi=120)
    print(f"[plot] {HERE / 'fig_extrap.png'}")


if __name__ == "__main__":
    main()
