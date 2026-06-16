"""
exp068 / Part3 — 地層ラベルを考慮した GR の WHEN(大移動検出)説明力。

ドメイン知識のアイデア(層内ロバスト正規化=U異常補正 / 層境界 / 層×微分の交互作用)を WHEN に適用:
  ・plain |ΔGR平滑|(exp050 ≈0.67)
  ・地層内正規化 |Δ(GR_formnorm)|(oracle/近傍ラベル; Eagle Ford U 補正)
  ・地層境界までの距離(境界でTVT変化が起きやすいか=ドメイン#3)
参照: 幾何 |ΔRsurf_nbr − Δz|(exp067 ≈0.82)。

★Part1: 評価ゾーンは 93% 単一地層(EGFDL)→ 層内正規化は定数スケール=|ΔGR| の順位を変えず AUC 不変、
  境界は評価ゾーンにほぼ無い。よって地層ラベルは WHEN も改善しないはず、を実測確認する。

出力: fig_geo3_when.png / metrics_geo_when.csv
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_common as G
import loader

HERE = os.path.dirname(os.path.abspath(__file__))
FORMS = G.FORMS


def auc(score, label):
    score = np.nan_to_num(score)
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    return (r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def main():
    wells = loader.load_cached()
    W = 64
    # global per-formation GR robust stats
    by = {fi: [] for fi in range(len(FORMS))}
    for w in wells:
        lab = G.formation_label(w); s = G.smooth_gr(w); ok = np.isfinite(s)
        for fi in range(len(FORMS)):
            m = ok & (lab == fi)
            if m.sum():
                by[fi].append(s[m])
    fmed = {fi: (np.median(np.concatenate(v)) if v else 80.0) for fi, v in by.items()}
    fiqr = {fi: (max(1.0, np.subtract(*np.percentile(np.concatenate(v), [75, 25]))) if v else 30.0) for fi, v in by.items()}

    # neighbor Rsurf cloud (geometry reference)
    Xc, Yc, Rc, Wd = [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"]); idx = np.where(ok)[0][::4]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx]); Wd.append(np.full(len(idx), wi))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); Wd = np.concatenate(Wd)
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); ct = cKDTree(cent)

    AD, P_gr, P_fno, P_fnn, P_bnd, P_geom = [], [], [], [], [], []
    rng = np.random.RandomState(0); t0 = time.time()
    for wi, w in enumerate(wells):
        n = len(w["md"]); ev = w["eval_mask"]
        if n <= W:
            continue
        s = G.smooth_gr(w); lab = G.formation_label(w)
        dt = np.full(n, np.nan); dt[W:] = np.abs(w["tvt"][W:] - w["tvt"][:-W])
        dz = np.full(n, np.nan); dz[W:] = w["Z"][W:] - w["Z"][:-W]
        dgr = np.full(n, np.nan); dgr[W:] = np.abs(s[W:] - s[:-W])
        # formation-normalized GR (oracle) then diff
        gfn_o = (s - np.array([fmed[l] for l in lab])) / np.array([fiqr[l] for l in lab])
        dfno = np.full(n, np.nan); dfno[W:] = np.abs(gfn_o[W:] - gfn_o[:-W])
        # boundary distance
        bnd = np.where(np.diff(lab) != 0)[0]
        d2b = np.full(n, 1e9)
        if len(bnd):
            ia = np.arange(n); d2b = np.min(np.abs(ia[:, None] - bnd[None, :]), axis=1)
        # geometry reference: neighbor Rsurf interp
        _, ii = ct.query(cent[wi], k=26); nbrs = [j for j in np.atleast_1d(ii) if j != wi][:24]
        sel = np.isin(Wd, np.array(nbrs)); nx, ny, nr = Xc[sel], Yc[sel], Rc[sel]
        dgeom = np.full(n, np.nan)
        if len(nx) >= 30:
            tl = cKDTree(np.c_[nx, ny]); qd, qj = tl.query(np.c_[w["X"], w["Y"]], k=min(30, len(nx)))
            ws = np.exp(-0.5 * (qd / 600.) ** 2); Rint = np.sum(ws * nr[qj], 1) / (np.sum(ws, 1) + 1e-9)
            dRn = np.full(n, np.nan); dRn[W:] = Rint[W:] - Rint[:-W]
            dgeom[W:] = np.abs(dRn[W:] - dz[W:])
        # neighbor-label formation-normalized: in single-formation eval ≈ oracle; 近似に oracle を使い注記
        m = ev & np.isfinite(dt) & np.isfinite(dgr) & np.isfinite(dgeom)
        idx = np.where(m)[0]
        if len(idx) > 150:
            idx = rng.choice(idx, 150, replace=False)
        AD.append(dt[idx]); P_gr.append(dgr[idx]); P_fno.append(dfno[idx]); P_bnd.append(-d2b[idx])
        P_geom.append(dgeom[idx])
        if (wi + 1) % 200 == 0:
            print(f"  {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")
    AD = np.concatenate(AD); P_gr = np.concatenate(P_gr); P_fno = np.concatenate(P_fno)
    P_bnd = np.concatenate(P_bnd); P_geom = np.concatenate(P_geom)
    lab = (AD >= np.quantile(AD, 0.90)).astype(int)
    res = dict(plain_GR=auc(P_gr, lab), formnorm_GR_oracle=auc(P_fno, lab),
               boundary_proximity=auc(P_bnd, lab), geometry=auc(P_geom, lab))
    for k, v in res.items():
        print(f"  WHEN AUC {k:24} = {v:.3f}")

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    names = ["plain |ΔGR|", "地層内正規化|ΔGR|\n(oracle, U補正)", "地層境界への近さ", "幾何|ΔRsurf−Δz|\n(参照, exp067)"]
    vals = [res["plain_GR"], res["formnorm_GR_oracle"], res["boundary_proximity"], res["geometry"]]
    ax.bar(range(4), vals, 0.6, color=["#2ca02c", "#98df8a", "#c49c94", "#1f77b4"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.006, f"{v:.2f}", ha="center", fontsize=10)
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0.45, 0.9); ax.set_ylabel("大移動 WHEN 検出 AUC (W=64ft)")
    ax.set_title("地層ラベルを考慮しても GR の WHEN は改善しない\n"
                 "(評価ゾーンは単一地層→層内正規化は定数スケールで順位不変・境界も無い)。WHEN は幾何が最強",
                 fontsize=11.5)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = os.path.join(HERE, "fig_geo3_when.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[geo3] -> {p}")
    pd.DataFrame([dict(predictor=k, auc=v) for k, v in res.items()]).to_csv(
        os.path.join(HERE, "metrics_geo_when.csv"), index=False)
    print("done part3")


if __name__ == "__main__":
    main()
