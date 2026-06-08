"""
exp028 — トレンド外挿の距離減衰(面の過外挿を直接抑制) × K=5

exp028 の根本原因: UK=GLS 1次トレンド面+残差krig で、**trend項が外挿で線形に伸び dip を過外挿(overshoot)**。
本施策: UK を const + slope(=トレンド傾斜) + resid に分解し、**slope だけを外挿距離 d で減衰**:
    form_f(x) = const + γ(d(x))·slope(x) + resid(x),   γ(d) = gmin + (1-gmin)·exp(-d/D)
予測は p=anchor+(-Z+form_f)-base[aidx] で **const は相殺** → 効果は「外挿点で dip を緩める」。
d は外挿距離: d_nn(最近接ソース点距離) か d_bbox(ソース点群bboxの外側距離)。gmin=1 で無減衰(=plain UK)。
K=5 と併用(exp028_ksweep で面が最良の近傍数)。すべて eval 真値不使用=leak-free。

sanity: krige_uk_parts(共分散GLS分解)が exp021.krige_uk を厳密再現することを assert。
実行:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp028/exp028_trenddecay.py --sanity
  $PY EXP/exp028/exp028_trenddecay.py --run --procs 9
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa: E402
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L, RIDGE = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L, E.RIDGE
KUSE = 5


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def krige_uk_parts(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    """UK を trend(const+slope)+residual に分解して target で評価。
    共分散 C(h)=sill-γ(h)(sill=c0+c)を使う GLS 形。plain UK は const+slope+resid。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = E.MODELS[vgm["model"]]; c0, c, a = vgm["c0"], vgm["c"], vgm["a"]; sill = c0 + c
    cx, cy = Xs.mean(), Ys.mean()
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    Cdd = sill - f(Hdd, c0, c, a)                      # 対角は sill (γ(0)=0)
    Cdd[np.diag_indices(n)] += ridge
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]            # n x 3
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    Cdt = sill - f(Hdt, c0, c, a)                      # n x M
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy]           # M x 3
    try:
        Cinv = np.linalg.inv(Cdd)
    except Exception:
        Cinv = np.linalg.pinv(Cdd)
    FtCi = F.T @ Cinv                                   # 3 x n
    beta = np.linalg.solve(FtCi @ F, FtCi @ vs)        # 3
    w_resid = Cinv @ (vs - F @ beta)                   # n
    resid_t = Cdt.T @ w_resid                          # M
    trend_t = f0 @ beta                                # M
    const = float(beta[0])
    slope_t = trend_t - const                          # = f0[:,1:]@beta[1:]
    return const, slope_t, resid_t, trend_t + resid_t


def neighbors_k5(df, w, ref, cloud, k=KUSE):
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(dd)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    return cloud["X"][sel], cloud["Y"][sel], sel


# ---- 減衰バリアント定義(gmin, D, dist種) ----
def build_variants():
    V = {"k5_plain": ("plain", 1.0, 0.0)}
    for dist in ("nn", "bbox"):
        for gmin in (0.5, 0.3, 0.0):
            for D in (1000.0, 2000.0, 4000.0):
                V[f"k5_{dist}_g{gmin}_D{int(D)}"] = (dist, gmin, D)
    # 定数 dip 縮小(overshootが一律~1.5倍ならsで直るはず, の直接検証; 距離非依存)
    for s in (0.6, 0.7, 0.8, 0.9):
        V[f"k5_constshrink_{s}"] = ("const", s, 0.0)
    # 既知ゾーン dip レンジへのクランプ(極端なovershootのみ抑制)
    for c in (1.0, 1.5, 2.0):
        V[f"k5_clamp_{c}"] = ("clamp", c, 0.0)
    return V

VARIANTS = build_variants()


def predict_variants(df, w, ref, cloud, vgm):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    nX, nY, sel = neighbors_k5(df, w, ref, cloud)
    if len(nX) < MIN:
        return None
    # 外挿距離(全点)
    dnn = np.min(np.hypot(Xe[:, None] - nX[None, :], Ye[:, None] - nY[None, :]), axis=1)
    dx = np.maximum.reduce([nX.min() - Xe, Xe - nX.max(), np.zeros_like(Xe)])
    dy = np.maximum.reduce([nY.min() - Ye, Ye - nY.max(), np.zeros_like(Ye)])
    dbbox = np.hypot(dx, dy)
    # 各 form の分解(1回だけ; 全点で評価)
    parts = {}
    for cc in FORMS:
        fv = cloud[cc][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        const, slope, resid, full = krige_uk_parts(nX[m], nY[m], fv[m], Xe, Ye, vgm[cc])
        parts[cc] = (slope, resid, full)
    if not parts:
        return None
    dist_blend = np.exp(-np.hypot(Xe - ax, Ye - ay) / L)

    out = {}
    for name, (dtype, p1, p2) in VARIANTS.items():
        gamma = None
        if dtype == "plain":
            gamma = np.ones_like(Xe)
        elif dtype in ("nn", "bbox"):
            d = dnn if dtype == "nn" else dbbox
            gamma = p1 + (1.0 - p1) * np.exp(-d / p2)     # p1=gmin, p2=D
        elif dtype == "const":
            gamma = np.full_like(Xe, p1)                   # p1=s(一律縮小)
        preds, knerr = [], []
        for cc, (slope, resid, full) in parts.items():
            # ★アンカーからのトレンド変化(slope-slope[aidx])を操作。slope絶対だと
            #   p=anchor+(form_f-form_f[aidx]) で -slope[aidx] が相殺されず偽オフセット爆発。
            contrib = slope - slope[aidx]
            if dtype == "clamp":
                R = p1 * np.max(np.abs(contrib[kn])) if kn.sum() else np.inf  # 既知レンジ×c
                contrib = np.clip(contrib, -R, R)
                form_f = contrib + resid
            else:
                form_f = gamma * contrib + resid
            base = -Ze + form_f
            p = anchor + base - base[aidx]
            preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
        preds = np.array(preds); knerr = np.array(knerr)
        wts = 1 / (knerr + 1); wts /= wts.sum()
        rawuk = (preds * wts[:, None]).sum(0)
        drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
        damp = float(np.clip(1 - (knerr.min() - 3) / 20, 0.2, 1.0))
        wgt = damp * dist_blend
        final = wgt * pcap + (1 - wgt) * anchor
        out[name] = {"rawuk": rawuk[ev].astype(np.float32), "final": final[ev].astype(np.float32)}
    return {"wid": w, "n": int(ev.sum()), "true": TVT[ev].astype(np.float32),
            "bbox3": None, "preds": out}


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)
def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    return predict_variants(df, w, _G["ref"], _G["cloud"], _G["vgm"])


def sanity():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))[:40]
    ref, cloud, clouds = E.build_reference(
        sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv"))))
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    maxerr = 0.0; ntest = 0
    for f in files[:12]:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        nX, nY, sel = neighbors_k5(df, w, ref, cloud)
        if len(nX) < MIN:
            continue
        Xe, Ye = df.X.values, df.Y.values
        for cc in FORMS:
            fv = cloud[cc][sel]; m = np.isfinite(fv)
            if m.sum() < MIN:
                continue
            _, _, _, full = krige_uk_parts(nX[m], nY[m], fv[m], Xe, Ye, vgm[cc])
            ref_uk = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[cc])
            e = float(np.max(np.abs(full - ref_uk))); maxerr = max(maxerr, e); ntest += 1
    print(f"[sanity] krige_uk_parts vs exp021.krige_uk: max|Δ|={maxerr:.3e} over {ntest} surfaces "
          f"→ {'OK(厳密再現)' if maxerr < 1e-3 else 'MISMATCH!'}")


def run(procs):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    names = list(VARIANTS.keys())
    true = np.concatenate([r["true"] for r in res])

    # strata: K=5 plain の bbox 外挿度を ksweep の per-well から借用(同一 K=5 幾何)
    pw = pd.read_pickle(HERE / "exp028_ksweep_perwell.pkl")
    wid2bbox3 = pw["bbox3"].to_dict()
    tg = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    tg = tg[tg.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]

    def pooled(name, key, wells=None):
        sub = res if wells is None else [r for r in res if r["wid"] in wells]
        p = np.concatenate([r["preds"][name][key] for r in sub])
        t = np.concatenate([r["true"] for r in sub])
        return rmse(p, t)

    interior = {r["wid"] for r in res if wid2bbox3.get(r["wid"], 0) <= 0.01}
    extrap = {r["wid"] for r in res if wid2bbox3.get(r["wid"], 0) > 0.25}

    print("=" * 92)
    print("トレンド距離減衰 × K=5 — 全773 honest CV (k3_plain final=10.864 / k5_plain は下に)")
    print("=" * 92)
    print(f"{'variant':26} {'rawuk全体':>9} {'final全体':>9} {'rawuk外挿':>9} {'final外挿':>9} {'final内挿':>9}")
    base = sorted(names, key=lambda nm: pooled(nm, "final"))
    for nm in ["k5_plain"] + [x for x in base if x != "k5_plain"][:14]:
        print(f"{nm:26} {pooled(nm,'rawuk'):>9.3f} {pooled(nm,'final'):>9.3f} "
              f"{pooled(nm,'rawuk',extrap):>9.3f} {pooled(nm,'final',extrap):>9.3f} "
              f"{pooled(nm,'final',interior):>9.3f}")
    print(f"  (内挿{len(interior)}井 / 外挿{len(extrap)}井; flat=15.9099)")

    # honest typewell-group holdout: 減衰込みで final 最良 variant を選び OOS 評価
    grp = np.array([tg.get(r["wid"], -1) for r in res]); wids = [r["wid"] for r in res]
    gids = sorted(set(grp.tolist()) - {-1}); A = set(gids[::2]); B = set(gids[1::2])
    wA = {w for w, g in zip(wids, grp) if g in A}; wB = {w for w, g in zip(wids, grp) if g in B}
    print("\n[honest holdout] 片foldでfinal最良variantを選び他foldで評価(vs k5_plain / k3_plain)")
    for nm, tu, te in [("A->B", wA, wB), ("B->A", wB, wA)]:
        bestv = min(names, key=lambda v: pooled(v, "final", tu))
        oos = pooled(bestv, "final", te); oos5 = pooled("k5_plain", "final", te)
        print(f"  {nm}: best={bestv}  OOS final={oos:.3f}  k5_plain={oos5:.3f}  Δ_vs_k5={oos-oos5:+.3f}")

    import pickle
    with open(HERE / "exp028_trenddecay_res.pkl", "wb") as fh:
        pickle.dump({"res": res, "variants": VARIANTS}, fh)
    print("\n[done] wrote exp028_trenddecay_res.pkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--procs", type=int, default=9); a = ap.parse_args()
    if a.sanity:
        sanity()
    if a.run:
        run(a.procs)


if __name__ == "__main__":
    main()
