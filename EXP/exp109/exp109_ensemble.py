"""
exp109 補足2 — 「UK に単体で負ける面推定法でも、UK と混ぜれば強くなるか?」(ユーザ問い)

単体精度が劣っても **UK と誤差が直交** していれば、ブレンドで UK 単体(10.6414)を下回りうる
([[exp093-blend-orthogonality-ceiling]] の直交性天井の論点)。これを point-level で honest に測る。

手順:
  1) 全773井で各手法の **eval点ごとの final 予測** を計算(neighbors 共有, exp109 と同一後処理)。
  2) e_method = pred-true の **UK 誤差との相関** corr(e_uk, e_method)。
  3) 2-arm  UK×method  の最良ブレンド:
       - oracle(全点で最適 w を後知恵で選ぶ=上限)
       - honest(typewell-group 5-fold で train 点から w 決定 → OOF 評価)
  4) 多-arm 凸結合(UK+全手法, 非負・和1):oracle と honest(group-fold)。
  検算: w=UK単独(=uk pooled)が 10.6414 を再現すること。

実行: EXP/exp008/.venv/bin/python EXP/exp109/exp109_ensemble.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp109_interp_compare as X  # noqa: E402

E = X.E
FORMS, MIN, K = X.FORMS, X.MIN, X.K
ROOT, INPUT = X.ROOT, X.INPUT
METHODS = X.METHODS                       # uk が先頭
NONUK = [m for m in METHODS if m != "uk"]
UK_REF = 10.6414


def predict_points(df, w, ref, cloud, vgm):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    sel = X.neighbors(df, w, ref, cloud)
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    n_ev = int(ev.sum())
    preds = {}
    if len(nX) < MIN:
        flatv = np.full(n_ev, anchor)
        return {"true": TVT[ev].astype(np.float32),
                **{m: flatv.astype(np.float32) for m in METHODS}}
    fvs = {c: cloud[c][sel] for c in FORMS}
    for mname in METHODS:
        plist, knerr = [], []
        for c in FORMS:
            fv = fvs[c]; mf = np.isfinite(fv)
            if mf.sum() < MIN:
                continue
            form_all, _ = X.interp_surface(mname, nX[mf], nY[mf], fv[mf], Xe, Ye, vgm[c])
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            plist.append(p); knerr.append(X.rmse(p[kn], TVTin[kn]))
        if not plist:
            preds[mname] = np.full(n_ev, anchor)
            continue
        plist = np.array(plist); knerr = np.array(knerr)
        wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
        rawuk = (plist * wts[:, None]).sum(0)
        final = X.finalize(rawuk, anchor, knerr, Xe, Ye, ax, ay)
        preds[mname] = final[ev]
    out = {"true": TVT[ev].astype(np.float32)}
    for m in METHODS:
        out[m] = preds[m].astype(np.float32)
    return out


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values
    if (~kn).sum() == 0 or kn.sum() == 0:
        return None
    out = predict_points(df, w, _G["ref"], _G["cloud"], _G["vgm"])
    if out is None:
        return None
    return w, out


def rmse_pool(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def convex_fit(A, y):
    """min ||A w - y||^2  s.t. w>=0, sum w =1。Gram を MSE スケールに正規化して SLSQP。
    UK 単独 (w=e_uk) は実行可能集合に含まれるので、最適値は必ず UK 単体 RMSE 以下になる。"""
    N = len(y)
    G = (A.T @ A) / N; b = (A.T @ y) / N             # MSE スケール(~RMSE^2 オーダ)
    M = A.shape[1]
    obj = lambda w: float(w @ G @ w - 2 * b @ w)
    jac = lambda w: 2 * (G @ w - b)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(M)},)
    bnd = [(0, 1)] * M
    starts = [np.full(M, 1.0 / M)]
    starts += [np.eye(M)[i] for i in range(M)]       # 各 arm 単独からも開始
    best_w, best_o = None, np.inf
    for x0 in starts:
        res = minimize(obj, x0, jac=jac, method="SLSQP", bounds=bnd,
                       constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
        w = np.clip(res.x, 0, None); s = w.sum()
        w = w / s if s > 0 else np.full(M, 1.0 / M)
        o = obj(w)
        if o < best_o:
            best_o, best_w = o, w
    return best_w


def two_arm_best_w(p_uk, p_m, y):
    """2-arm  w*uk+(1-w)*m  の解析最適 w(クリップ[0,1])。"""
    d = p_uk - p_m; r = p_m - y
    dd = float(d @ d)
    if dd <= 0:
        return 1.0
    return float(np.clip(-(d @ r) / dd, 0.0, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reuse", action="store_true", help="保存済 npz を再利用")
    a = ap.parse_args()
    npz = HERE / "exp109_ens_points.npz"
    t0 = time.time()

    if a.reuse and npz.exists():
        d = np.load(npz, allow_pickle=True)
        true = d["true"]; P = {m: d[m] for m in METHODS}; grp = d["grp"]
        print(f"[ens] reuse {npz.name}  N={len(true)}")
    else:
        files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
        if a.limit:
            files = files[:a.limit]
        ref, cloud, clouds = E.build_reference(files)
        vgm = E.fit_global_variograms(ref, clouds, verbose=False)
        from multiprocessing import Pool
        with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            res = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
        tg = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
        tg = tg[tg.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
        true = np.concatenate([r[1]["true"] for r in res])
        P = {m: np.concatenate([r[1][m] for r in res]) for m in METHODS}
        grp = np.concatenate([np.full(len(r[1]["true"]), int(tg.get(r[0], -1))) for r in res])
        np.savez_compressed(npz, true=true, grp=grp, **{m: P[m] for m in METHODS})
        print(f"[ens] computed N={len(true)} pts, saved {npz.name}")

    true = true.astype(np.float64)
    P = {m: P[m].astype(np.float64) for m in METHODS}
    e = {m: P[m] - true for m in METHODS}

    uk_pool = rmse_pool(P["uk"], true)
    print(f"\n[ens] checksum: UK pooled = {uk_pool:.4f} (期待 {UK_REF})  "
          + ("OK" if abs(uk_pool - UK_REF) < 0.02 else "NG"))

    # === 1) 誤差相関 + 2-arm oracle/honest ===
    print(f"\n{'method':<13}{'single':>8}{'corr(e_uk,e)':>13}{'2arm_oracle':>12}{'w*':>6}"
          f"{'2arm_honest':>12}")
    groups = np.unique(grp)
    rng = np.random.default_rng(0)
    gshuf = rng.permutation(groups)
    folds = np.array_split(gshuf, 5)

    rows = []
    for m in NONUK:
        single = rmse_pool(P[m], true)
        cc = float(np.corrcoef(e["uk"], e[m])[0, 1])
        # oracle: 全点 best w
        wo = two_arm_best_w(P["uk"], P[m], true)
        orc = rmse_pool(wo * P["uk"] + (1 - wo) * P[m], true)
        # honest: group-fold で w を train から
        oof = np.empty_like(true)
        for fk in folds:
            te = np.isin(grp, fk); tr = ~te
            wf = two_arm_best_w(P["uk"][tr], P[m][tr], true[tr])
            oof[te] = wf * P["uk"][te] + (1 - wf) * P[m][te]
        hon = rmse_pool(oof, true)
        rows.append({"method": m, "single": single, "corr": cc,
                     "oracle2": orc, "w": wo, "honest2": hon})
        print(f"{m:<13}{single:>8.3f}{cc:>13.4f}{orc:>12.4f}{wo:>6.2f}{hon:>12.4f}")

    # === 2) 多-arm 凸結合(UK+全手法) ===
    A = np.column_stack([P[m] for m in METHODS])
    w_all = convex_fit(A, true)
    multi_oracle = rmse_pool(A @ w_all, true)
    oof = np.empty_like(true)
    for fk in folds:
        te = np.isin(grp, fk); tr = ~te
        wf = convex_fit(A[tr], true[tr])
        oof[te] = A[te] @ wf
    multi_honest = rmse_pool(oof, true)

    print(f"\n[ens] 多-arm 凸結合(UK+{len(NONUK)}手法):")
    print("   oracle weights = " + ", ".join(f"{m}:{w:.3f}" for m, w in zip(METHODS, w_all)))
    print(f"   multi-arm  oracle = {multi_oracle:.4f} (Δ vs UK {multi_oracle-uk_pool:+.4f})")
    print(f"   multi-arm  honest = {multi_honest:.4f} (Δ vs UK {multi_honest-uk_pool:+.4f})")

    best2_honest = min(rows, key=lambda r: r["honest2"])
    print(f"\n[ens] === 判定 ===  UK単体={uk_pool:.4f}")
    print(f"   best 2-arm honest = {best2_honest['honest2']:.4f} ({best2_honest['method']}, "
          f"Δ{best2_honest['honest2']-uk_pool:+.4f})")
    print(f"   multi-arm honest  = {multi_honest:.4f} (Δ{multi_honest-uk_pool:+.4f})")
    verdict = "改善あり(GO)" if min(best2_honest['honest2'], multi_honest) < uk_pool - 0.02 \
        else "改善なし(NO-GO)"
    print(f"   → {verdict}")

    summ = pd.DataFrame(rows)
    summ.to_csv(HERE / "exp109_ensemble.csv", index=False)
    pd.DataFrame([{"kind": "uk_single", "rmse": uk_pool},
                  {"kind": "multi_oracle", "rmse": multi_oracle},
                  {"kind": "multi_honest", "rmse": multi_honest}]).to_csv(
        HERE / "exp109_ensemble_multi.csv", index=False)
    print(f"\n[ens] elapsed {time.time()-t0:.1f}s -> exp109_ensemble.csv, exp109_ens_points.npz")


if __name__ == "__main__":
    main()
