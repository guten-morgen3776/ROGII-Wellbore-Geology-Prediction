"""
exp070 — exp050/066/067/068/069 で得た知見『だけ』で特徴設計し HistGradientBoostingRegressor で
ΔTVT(=TVT−persistence)を予測。GR と近傍井(幾何/地層)の説明力の『実際の予測効果』をアブレーションで見る。

★使った知見(出典 exp のみ):
  exp050: GR は値でなく『変化』。平滑GR(σ≈7ft)+多スケール ΔGR / |ΔGR|(WHEN検出)。typewell GR との照合。
  exp066: WHICH=ΔTVT=ΔRsurf−Δz。Rsurf=6地層トップ(subsea)de-mean 合成(datum-free)。GR は WHICH に効かず幾何が効く。
  exp067: フィールドは単斜(一様dip)。WHICH=近傍の*局所*構造ドリフト(PSアンカー Rsurf 内挿, clip±60, damp)。
          全域dip投影/along-dip/strike/Δz。近傍距離・近傍Rsurfばらつき=予測可能性ゲート。WHEN=|ΔRsurf−Δz|。
  exp068: 地層ラベル(トップ列+Z)。近傍トップ内挿で運用ラベル。層内正規化GR。reldepth(PSアンカー)。
  exp069: GR変化は WHEN に非線形寄与(signed ΔGR の V字)。Δz/along は WHICH に非線形寄与。→ HGB(非線形)に投入。

★他 exp の知見は注入しない(PF, seed_std, 特定スタック等は不使用)。

評価: honest GroupKFold(typewell 54群)OOF, pooled RMSE(persistence=15.91 と比較)。
近傍特徴は optimistic(全近傍)と conservative(同 typewell-group 除外)の2通り(exp067)。
"""
import os, sys, time, math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp068"))
import geo_common as G   # formation_label, smooth_gr, FORMS
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp066"))
import loader

HERE = os.path.dirname(os.path.abspath(__file__))
FORMS = G.FORMS
EVAL_STRIDE = 10        # 評価点の間引き(pooled 重み付けを保つため stride)


def global_dip(wells):
    X = np.array([w["evX"] for w in wells]); Y = np.array([w["evY"] for w in wells]); R = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(R)
    A = np.c_[X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean(), np.ones(ok.sum())]
    cf, *_ = np.linalg.lstsq(A, R[ok], rcond=None)
    mag = math.hypot(cf[0], cf[1]); return mag, np.array([cf[0], cf[1]]) / mag


def tw_gr_at(w, tvt):
    return np.interp(tvt, w["tw_grid"], w["tw_gr"], left=np.nan, right=np.nan)


def build(wells):
    dmag, dhat = global_dip(wells)
    # 全井点群: X,Y,Rsurf,6tops,wid,group
    Xc, Yc, Rc, TOP, Wd, Gp = [], [], [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"]); idx = np.where(ok)[0][::4]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx])
        TOP.append(np.c_[[w["forms"][f][idx] if f in w["forms"] else np.full(len(idx), np.nan) for f in FORMS]].T)
        Wd.append(np.full(len(idx), wi, np.int32)); Gp.append(np.full(len(idx), w["group"], np.int32))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); TOP = np.concatenate(TOP)
    Wd = np.concatenate(Wd); Gp = np.concatenate(Gp)
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); ct = cKDTree(cent)
    # 地層別 GR ロバスト統計(層内正規化用)
    by = {fi: [] for fi in range(len(FORMS))}
    for w in wells:
        lab = G.formation_label(w); s = G.smooth_gr(w); ok = np.isfinite(s)
        for fi in range(len(FORMS)):
            mm = ok & (lab == fi)
            if mm.sum():
                by[fi].append(s[mm])
    fmed = {fi: (np.median(np.concatenate(v)) if v else 80.0) for fi, v in by.items()}
    fiqr = {fi: (max(1.0, np.subtract(*np.percentile(np.concatenate(v), [75, 25]))) if v else 30.0) for fi, v in by.items()}

    def nbr_geo(wi, w, idx, exclude_group):
        """近傍井(opt/cons)で 幾何ドリフト・近傍距離・近傍Rsurfばらつき・reldepthドリフト・地層ラベル を計算。"""
        _, ii = ct.query(cent[wi], k=min(24 + 90, len(wells)))
        nbrs = []
        for j in np.atleast_1d(ii):
            if j == wi:
                continue
            if exclude_group and wells[j]["group"] == w["group"] and w["group"] >= 0:
                continue
            nbrs.append(j)
            if len(nbrs) >= 24:
                break
        sel = np.isin(Wd, np.array(nbrs, np.int32))
        nx, ny, nr, nt = Xc[sel], Yc[sel], Rc[sel], TOP[sel]
        xps, yps, zps = w["ps_X"], w["ps_Y"], w["ps_Z"]
        din = np.hypot(nx - xps, ny - yps); rin = din <= 4000.0
        if rin.sum() >= 30:
            nx, ny, nr, nt = nx[rin], ny[rin], nr[rin], nt[rin]
        xp = w["X"][idx]; yp = w["Y"][idx]; zp = w["Z"][idx]; dz = zp - zps
        n = len(idx)
        if len(nx) < 30:
            return dict(geom_drift=np.zeros(n), nbr_dist=np.full(n, 4000.0), nbr_rstd=np.full(n, np.nan),
                        reld_EGFDL=np.zeros(n), reld_EGFDU=np.zeros(n), lab_nbr=G.formation_label(w)[idx].astype(float))
        tl = cKDTree(np.c_[nx, ny]); mm = min(40, len(nx))
        qd, qj = tl.query(np.c_[xp, yp], k=mm); qd = np.atleast_2d(qd); qj = np.atleast_2d(qj)
        ws = np.exp(-0.5 * (qd / 600.0) ** 2)
        Rq = np.sum(ws * nr[qj], 1) / (np.sum(ws, 1) + 1e-9)
        rstd = np.std(nr[qj], axis=1)
        pd0, pj0 = tl.query([xps, yps], k=mm); ws0 = np.exp(-0.5 * (pd0 / 600.0) ** 2)
        Rps = np.sum(ws0 * nr[pj0]) / (np.sum(ws0) + 1e-9)
        conf = np.exp(-0.5 * (qd[:, 0] / 1200.0) ** 2)
        geom_drift = conf * np.clip((Rq - Rps) - dz, -60.0, 60.0)
        # reldepth ドリフト(近傍トップ内挿, PSアンカー)& 地層ラベル
        nts = nt[qj]
        num = np.nansum(ws[:, :, None] * np.where(np.isfinite(nts), nts, 0.0), 1)
        den = np.nansum(ws[:, :, None] * np.isfinite(nts), 1) + 1e-9
        topi = num / den                                   # (n,6)
        nts0 = nt[pj0]; num0 = np.nansum(ws0[:, None] * np.where(np.isfinite(nts0), nts0, 0.0), 0)
        den0 = np.nansum(ws0[:, None] * np.isfinite(nts0), 0) + 1e-9; topps = num0 / den0
        reld = (zp[:, None] - topi) - (zps - topps)         # PSアンカー reldepth ドリフト(≈ −ΔTVT 寄り)
        above = np.sum(topi >= zp[:, None], axis=1); lab_nbr = np.clip(above - 1, 0, len(FORMS) - 1).astype(float)
        return dict(geom_drift=geom_drift, nbr_dist=qd[:, 0], nbr_rstd=rstd,
                    reld_EGFDL=reld[:, FORMS.index("EGFDL")], reld_EGFDU=reld[:, FORMS.index("EGFDU")], lab_nbr=lab_nbr)

    rows = []; t0 = time.time()
    for wi, w in enumerate(wells):
        s = G.smooth_gr(w); n = len(w["md"]); ev = w["eval_mask"]
        idx = np.where(ev & np.isfinite(s))[0][::EVAL_STRIDE]
        if len(idx) < 5:
            continue
        last_ti = w["last_ti"]; xps, yps, zps = w["ps_X"], w["ps_Y"], w["ps_Z"]
        zp = w["Z"][idx]; dz = zp - zps
        dxy = np.c_[w["X"][idx] - xps, w["Y"][idx] - yps]
        along = dxy @ dhat; strike = dxy @ np.array([-dhat[1], dhat[0]])

        def dG(W, ab=False):
            a = np.full(n, np.nan)
            if n > W:
                a[W:] = s[W:] - s[:-W]
            return np.abs(a[idx]) if ab else a[idx]
        wmed = np.nanmedian(s[ev]); wiqr = max(1.0, np.subtract(*np.nanpercentile(s[ev], [75, 25])))
        path = last_ti + zps - zp                            # follow-bit パス(exp066)
        tw_anom = s[idx] - tw_gr_at(w, path)                 # typewell との GR 異常(exp050/066)

        go = nbr_geo(wi, w, idx, exclude_group=False)
        gc = nbr_geo(wi, w, idx, exclude_group=True)
        labo = go["lab_nbr"].astype(int)
        gr_formnorm = (s[idx] - np.array([fmed[l] for l in labo])) / np.array([fiqr[l] for l in labo])

        feat = dict(
            # ── GR(exp050/068/069; 近傍不要) ──
            sgr=s[idx], gr_wnorm=(s[idx] - wmed) / wiqr, tw_anom=tw_anom,
            dgr8=dG(8), dgr16=dG(16), dgr32=dG(32), dgr64=dG(64), dgr128=dG(128),
            absdgr16=dG(16, True), absdgr32=dG(32, True), absdgr64=dG(64, True), absdgr128=dG(128, True),
            # ── 幾何(近傍不要; exp067/069) ──
            dz=dz, along=along, strike=strike, md_from_ps=w["md"][idx] - w["md"][np.where(ev)[0][0]],
            geom_drift_global=np.clip(dmag * along - dz, -60, 60),
            # ── 幾何(近傍; opt) ──
            geom_drift_o=go["geom_drift"], nbr_dist_o=go["nbr_dist"], nbr_rstd_o=go["nbr_rstd"],
            reld_EGFDL_o=go["reld_EGFDL"], reld_EGFDU_o=go["reld_EGFDU"],
            # ── 幾何(近傍; cons=同group除外) ──
            geom_drift_c=gc["geom_drift"], nbr_dist_c=gc["nbr_dist"], nbr_rstd_c=gc["nbr_rstd"],
            reld_EGFDL_c=gc["reld_EGFDL"], reld_EGFDU_c=gc["reld_EGFDU"],
            # ── 地層(exp068; 近傍ラベル) ──
            lab_nbr=go["lab_nbr"], gr_formnorm=gr_formnorm,
            # 目的 / group
            y=w["tvt"][idx] - last_ti, grp=np.full(len(idx), w["group"]),
        )
        rows.append(pd.DataFrame(feat))
        if (wi + 1) % 200 == 0:
            print(f"  build {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")
    return pd.concat(rows, ignore_index=True)


# 特徴セット(出典 exp で設計)
GR = ["sgr", "gr_wnorm", "tw_anom", "dgr8", "dgr16", "dgr32", "dgr64", "dgr128",
      "absdgr16", "absdgr32", "absdgr64", "absdgr128"]
GEOM_SHARED = ["dz", "along", "strike", "md_from_ps", "geom_drift_global"]
GEOM_NBR_O = ["geom_drift_o", "nbr_dist_o", "nbr_rstd_o", "reld_EGFDL_o", "reld_EGFDU_o"]
GEOM_NBR_C = ["geom_drift_c", "nbr_dist_c", "nbr_rstd_c", "reld_EGFDL_c", "reld_EGFDU_c"]
GEOL = ["lab_nbr", "gr_formnorm"]


def oof_rmse(X, y, grp, cols, seed=0):
    pred = np.full(len(y), np.nan)
    for tr, va in GroupKFold(5).split(X, y, groups=grp):
        m = HistGradientBoostingRegressor(max_iter=300, max_depth=3, learning_rate=0.05,
                                          l2_regularization=1.0, random_state=seed)
        m.fit(X.iloc[tr][cols], y[tr]); pred[va] = m.predict(X.iloc[va][cols])
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    return rmse, 1 - np.mean((pred - y) ** 2) / np.mean(y ** 2), pred


def main():
    wells = loader.load_cached()
    print(f"=== exp070: HGB predictor from exp050/066/067/068/069 features (stride={EVAL_STRIDE}) ===")
    df = build(wells)
    y = df["y"].values; grp = df["grp"].values
    persr = float(np.sqrt(np.mean(y ** 2)))
    print(f"  {len(df)} pts  persistence pooled RMSE={persr:.3f}  (公式 15.91)")

    configs = [
        ("persistence", None),
        ("GR のみ", GR),
        ("幾何(近傍なし: 軌道+全域dip)", GEOM_SHARED),
        ("幾何(opt: +近傍構造)", GEOM_SHARED + GEOM_NBR_O),
        ("GR + 幾何(opt)", GR + GEOM_SHARED + GEOM_NBR_O),
        ("FULL(opt: GR+幾何+地層)", GR + GEOM_SHARED + GEOM_NBR_O + GEOL),
        ("幾何(cons: 同group除外)", GEOM_SHARED + GEOM_NBR_C),
        ("FULL(cons)", GR + GEOM_SHARED + GEOM_NBR_C + GEOL),
    ]
    res = {}
    full_pred = None
    for name, cols in configs:
        if cols is None:
            res[name] = dict(rmse=persr, r2=0.0); continue
        rmse, r2, pred = oof_rmse(df, y, grp, cols)
        res[name] = dict(rmse=rmse, r2=r2)
        if name.startswith("FULL(opt"):
            full_pred = pred
        print(f"  {name:30} RMSE={rmse:6.3f}  ΔvsPers={rmse-persr:+.3f}  R²={r2*100:5.1f}%")

    # 図1: ablation bar
    names = [c[0] for c in configs]; rmses = [res[n]["rmse"] for n in names]
    fig, ax = plt.subplots(figsize=(13, 6))
    colors = ["#666", "#d62728", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#74c476", "#238b45"]
    ax.bar(range(len(names)), rmses, 0.62, color=colors)
    ax.axhline(persr, color="k", ls="--", lw=1.2, label=f"persistence {persr:.2f}")
    for i, n in enumerate(names):
        ax.text(i, rmses[i] + 0.05, f"{rmses[i]:.2f}\n({res[n]['r2']*100:.0f}%)", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("honest GroupKFold OOF pooled RMSE [ft]"); ax.set_ylim(11.5, 16.4)
    ax.set_title("exp050/066/067/068/069 の知見だけで設計した HGB 予測: GR/近傍幾何/地層 の実予測効果\n"
                 "WHICH を下げるのは近傍幾何(構造)。GR/地層単体はほぼ persistence のまま", fontsize=12)
    ax.legend(fontsize=10); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = os.path.join(HERE, "fig_ablation.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[fig] -> {p}")

    # 図2: permutation importance (FULL opt)
    try:
        from sklearn.inspection import permutation_importance
        cols = GR + GEOM_SHARED + GEOM_NBR_O + GEOL
        rng = np.random.RandomState(0); sub = rng.choice(len(df), min(60000, len(df)), replace=False)
        tr, va = next(GroupKFold(5).split(df, y, groups=grp))
        m = HistGradientBoostingRegressor(max_iter=300, max_depth=3, learning_rate=0.05, l2_regularization=1.0, random_state=0)
        m.fit(df.iloc[tr][cols], y[tr])
        vasub = np.intersect1d(va, sub)
        pi = permutation_importance(m, df.iloc[vasub][cols], y[vasub], n_repeats=5, random_state=0, n_jobs=-1)
        imp = pd.Series(pi.importances_mean, index=cols).sort_values()
        fig, ax = plt.subplots(figsize=(9, 9))
        cc = ["#d62728" if c in GR else ("#08519c" if c in GEOM_NBR_O else ("#9ecae1" if c in GEOM_SHARED else "#74c476")) for c in imp.index]
        ax.barh(range(len(imp)), imp.values, color=cc)
        ax.set_yticks(range(len(imp))); ax.set_yticklabels(imp.index, fontsize=8)
        ax.set_xlabel("permutation importance (MSE 増加)")
        ax.set_title("FULL(opt) 特徴重要度: 赤=GR / 濃青=近傍幾何 / 淡青=軌道+全域dip / 緑=地層", fontsize=11)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color="#d62728", label="GR(exp050/068/069)"), Patch(color="#08519c", label="近傍幾何(exp067/068)"),
                           Patch(color="#9ecae1", label="軌道+全域dip(exp067)"), Patch(color="#74c476", label="地層(exp068)")], fontsize=9)
        fig.tight_layout()
        p2 = os.path.join(HERE, "fig_importance.png"); fig.savefig(p2, dpi=130, bbox_inches="tight"); plt.close(fig)
        print(f"[fig2] -> {p2}")
        imp.iloc[::-1].to_csv(os.path.join(HERE, "feature_importance.csv"))
    except Exception as e:
        print("perm importance skipped:", e)

    pd.DataFrame([dict(config=n, **res[n]) for n in names]).to_csv(os.path.join(HERE, "metrics_ablation.csv"), index=False)
    print(f"persistence={persr:.3f}  done")


if __name__ == "__main__":
    main()
