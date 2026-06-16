"""
exp066 / Part3 — ユーザー反論への再分析:
  「単一坑道で WHEN は typewell GR 照合で多少読める(exp050)。近傍井でも同じで、しかも
   近傍井は *真の TVT が見える* から、近傍井で『GR ↔ 真TVT 移動』の関係を *教師ありで* 追える。
   それで WHICH を説明できるのでは?」

これは Part2 の C(静的 GR→位置 曲線)より強い主張 = **動的・教師あり**の GR変化→TVT移動 を
近傍ラベルで学習し転移する。本スクリプトは3点を測る:

  (Q1) WHEN(移動の *大きさ*): 近傍教師ありで |ΔTVT| の大移動を |ΔGR| で検出できるか(AUC)。
       → exp050 と同じく『多少読める』はずで、近傍ラベルでも成立するか確認。
  (Q2) WHICH-WAY(移動の *向き/符号*): 近傍教師ありで sign(ΔTVT) を当てられるか。
       → exp050 §8.3「運用ではコイン(位置が循環)」が、近傍の真TVTラベルを足すと破れるか。
  (Q3) WHICH(絶対レベル)の上限: ΔTVT(PS基準)を GBDT で予測。特徴を GR系 / 幾何系 / 両方 に
       アブレーションし、honest GroupKFold(typewell 54群)OOF の R² で『GR が WHICH を説明するか』を測る。

出力: fig_p3_when_vs_whichway.png / metrics_part3.csv
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_cached

HERE = os.path.dirname(os.path.abspath(__file__))


def smooth_gr(w, sig=7.0):
    gr = w["gr"].astype(float); ok = np.isfinite(gr).astype(float)
    g = np.where(np.isfinite(gr), gr, 0.0)
    rad = int(4 * sig); x = np.arange(-rad, rad + 1); k = np.exp(-0.5 * (x / sig) ** 2)
    num = np.convolve(g * ok, k, "same"); den = np.convolve(ok, k, "same")
    return np.where(den > 1e-6, num / den, np.nan)


def auc(score, label):
    """大移動検出の ROC-AUC(Mann-Whitney)。"""
    order = np.argsort(score); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ════════════════════════════════════════════════════════════════════════
# Q1/Q2 — 近傍教師あり 局所 β(ΔTVT~ΔGR)で 移動の大きさ・向き を転移
# ════════════════════════════════════════════════════════════════════════
def transfer_movement(wells, W=16, sig=7.0, K=300, sp_bw=600.0):
    sm = [smooth_gr(w, sig) for w in wells]
    XS, YS, DG, DT, WD = [], [], [], [], []
    for wi, w in enumerate(wells):
        s = sm[wi]; n = len(w["md"])
        if n <= W:
            continue
        dg = s[W:] - s[:-W]; dt = w["tvt"][W:] - w["tvt"][:-W]
        xx = 0.5 * (w["X"][W:] + w["X"][:-W]); yy = 0.5 * (w["Y"][W:] + w["Y"][:-W])
        ok = np.isfinite(dg) & np.isfinite(dt) & np.isfinite(xx) & np.isfinite(yy)
        idx = np.where(ok)[0][::3]
        XS.append(xx[idx]); YS.append(yy[idx]); DG.append(dg[idx]); DT.append(dt[idx])
        WD.append(np.full(len(idx), wi))
    X = np.concatenate(XS); Y = np.concatenate(YS); dGc = np.concatenate(DG)
    dTc = np.concatenate(DT); Wc = np.concatenate(WD)
    tree = cKDTree(np.c_[X, Y])

    rng = np.random.RandomState(0); samp = []
    for wi, w in enumerate(wells):
        s = sm[wi]; ev = w["eval_mask"]; n = len(w["md"])
        if n <= W:
            continue
        dg = s[W:] - s[:-W]; dt = w["tvt"][W:] - w["tvt"][:-W]
        xx = 0.5 * (w["X"][W:] + w["X"][:-W]); yy = 0.5 * (w["Y"][W:] + w["Y"][:-W])
        evm = ev[W:] & np.isfinite(dg) & np.isfinite(dt) & np.isfinite(xx)
        ii = np.where(evm)[0]
        if len(ii) == 0:
            continue
        pick = rng.choice(ii, min(70, len(ii)), replace=False)
        for k in pick:
            samp.append((xx[k], yy[k], dg[k], dt[k], wi))
    samp = np.array(samp)
    qd, qi = tree.query(samp[:, :2], k=K)
    pred_dt = np.full(len(samp), np.nan); pred_absmag = np.full(len(samp), np.nan)
    for r in range(len(samp)):
        wi = samp[r, 4]; j = qi[r]; mask = Wc[j] != wi
        dgn = dGc[j][mask]; dtn = dTc[j][mask]; dd = qd[r][mask]
        if len(dgn) < 30:
            continue
        wsp = np.exp(-0.5 * (dd / sp_bw) ** 2); mb = np.sum(wsp) + 1e-9
        mg = np.sum(wsp * dgn) / mb; mt = np.sum(wsp * dtn) / mb
        cov = np.sum(wsp * (dgn - mg) * (dtn - mt)); var = np.sum(wsp * (dgn - mg) ** 2) + 1e-9
        beta = cov / var
        pred_dt[r] = beta * samp[r, 2]
        # 大きさ転移: 近傍の |ΔTVT| の |ΔGR| 条件付き期待(回帰)
        bmag = (np.sum(wsp * np.abs(dgn) * np.abs(dtn)) / mb) / (np.sum(wsp * np.abs(dgn) ** 2) / mb + 1e-9)
        pred_absmag[r] = bmag * abs(samp[r, 2])
    m = np.isfinite(pred_dt)
    true_dt = samp[m, 3]; pred = pred_dt[m]; absmag = pred_absmag[m]; obs_absdg = np.abs(samp[m, 2])
    # Q2 direction
    res_dir = {}
    amove = np.abs(true_dt)
    for q in [0.0, 0.8, 0.9]:
        thr = np.quantile(amove, q); sel = amove >= thr
        res_dir[q] = (float(np.mean(np.sign(pred[sel]) == np.sign(true_dt[sel]))), int(sel.sum()))
    corr_dir = float(np.corrcoef(pred, true_dt)[0, 1])
    # Q1 magnitude: detect large move (top10% |ΔTVT|) with neighbor-supervised |pred| and raw |ΔGR|
    lab = (amove >= np.quantile(amove, 0.90)).astype(int)
    auc_nbr = auc(absmag, lab); auc_rawdg = auc(obs_absdg, lab)
    corr_mag = float(np.corrcoef(np.abs(pred), amove)[0, 1])
    return dict(corr_dir=corr_dir, dir=res_dir, auc_nbr_mag=auc_nbr, auc_raw_dg=auc_rawdg,
                corr_mag=corr_mag, n=int(m.sum()))


# ════════════════════════════════════════════════════════════════════════
# Q3 — 教師あり GBDT で ΔTVT(PS基準) を予測, 特徴アブレーション (honest GroupKFold)
# ════════════════════════════════════════════════════════════════════════
def build_features(wells):
    sm7 = [smooth_gr(w, 7.0) for w in wells]
    rows_X, rows_y, rows_g, rows_w = [], [], [], []
    # 近傍 Rsurf 内挿(幾何チャネル)を再利用するため簡易点群
    Xc, Yc, Rc, Wc = [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"])
        idx = np.where(ok)[0][::4]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx]); Wc.append(np.full(len(idx), wi))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); Wc = np.concatenate(Wc)
    ctree = cKDTree(np.c_[Xc, Yc])
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); cent_tree = cKDTree(cent)

    rng = np.random.RandomState(0)
    for wi, w in enumerate(wells):
        s = sm7[wi]; n = len(w["md"]); ev = w["eval_mask"]
        ii = np.where(ev & np.isfinite(s))[0]
        if len(ii) < 20:
            continue
        ii = rng.choice(ii, min(700, len(ii)), replace=False)   # 井あたり最大700点(計算量制御)
        last_ti = w["last_ti"]; psZ = w["ps_Z"]; psX = w["ps_X"]; psY = w["ps_Y"]
        gr_ps = w["gr"][w["ps_mask"]][-1]
        gr_ps = gr_ps if np.isfinite(gr_ps) else np.nanmean(s[ii])
        # 近傍 Rsurf 内挿ドリフト(幾何)
        _, nbi = cent_tree.query(cent[wi], k=26); nbrs = [j for j in np.atleast_1d(nbi) if j != wi][:24]
        selc = np.isin(Wc, np.array(nbrs)); nx, ny, nr = Xc[selc], Yc[selc], Rc[selc]
        if len(nx) >= 30:
            tl = cKDTree(np.c_[nx, ny])
            qd, qj = tl.query(np.c_[w["X"][ii], w["Y"][ii]], k=min(40, len(nx)))
            ws = np.exp(-0.5 * (qd / 600.) ** 2); Rq = np.sum(ws * nr[qj], 1) / (np.sum(ws, 1) + 1e-9)
            pd0, pj0 = tl.query([psX, psY], k=min(40, len(nx))); ws0 = np.exp(-0.5 * (pd0 / 600.) ** 2)
            Rps = np.sum(ws0 * nr[pj0]) / (np.sum(ws0) + 1e-9)
            geom_drift = (Rq - Rps) - (w["Z"][ii] - psZ)        # ΔRsurf − Δz = 幾何 ΔTVT 予測
        else:
            geom_drift = np.zeros(len(ii))

        def dG(Wd):
            a = np.full(n, np.nan)
            if n > Wd:
                a[Wd:] = s[Wd:] - s[:-Wd]
            return a[ii]
        feat = dict(
            # ── GR 系(値・多スケール変化・typewell 異常・PSからの累積) ──
            gr=s[ii], dgr8=dG(8), dgr16=dG(16), dgr32=dG(32), dgr64=dG(64),
            absdgr16=np.abs(dG(16)), absdgr32=np.abs(dG(32)),
            gr_anom=s[ii] - gr_ps, gr_cum=s[ii] - gr_ps,
            # ── 幾何系(座標・ビット深度ドリフト・PSからの距離・近傍構造面ドリフト) ──
            X=w["X"][ii], Y=w["Y"][ii], Z=w["Z"][ii], dZ=w["Z"][ii] - psZ,
            md_from_ps=w["md"][ii] - w["md"][w["ps_mask"]][-1],
            xy_from_ps=np.hypot(w["X"][ii] - psX, w["Y"][ii] - psY),
            geom_drift=geom_drift,
        )
        rows_X.append(pd.DataFrame(feat))
        rows_y.append(w["tvt"][ii] - last_ti)        # ΔTVT(PS基準)= WHICH
        rows_g.append(np.full(len(ii), w["group"]))
        rows_w.append(np.full(len(ii), wi))
    Xdf = pd.concat(rows_X, ignore_index=True)
    y = np.concatenate(rows_y); g = np.concatenate(rows_g); wid = np.concatenate(rows_w)
    return Xdf, y, g, wid


GR_COLS = ["gr", "dgr8", "dgr16", "dgr32", "dgr64", "absdgr16", "absdgr32", "gr_anom", "gr_cum"]
GEOM_COLS = ["X", "Y", "Z", "dZ", "md_from_ps", "xy_from_ps", "geom_drift"]


def oof_r2(Xdf, y, g, cols):
    pred = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(Xdf, y, groups=g):
        m = HistGradientBoostingRegressor(max_iter=250, max_depth=3, learning_rate=0.06,
                                          l2_regularization=1.0, random_state=0)
        m.fit(Xdf.iloc[tr][cols], y[tr])
        pred[va] = m.predict(Xdf.iloc[va][cols])
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = 1 - np.mean((pred - y) ** 2) / np.mean((y - 0.0) ** 2)   # vs persistence(ΔTVT=0)
    return r2, rmse, pred


def main():
    wells = load_cached()
    t0 = time.time()
    print("=== Part3 Q1/Q2: neighbor-supervised movement transfer ===")
    mv = transfer_movement(wells)
    print(f"  WHEN(大きさ)  AUC: 近傍教師あり |pred|={mv['auc_nbr_mag']:.3f} / 生|ΔGR|={mv['auc_raw_dg']:.3f}"
          f"  corr(|pred|,|ΔTVT|)={mv['corr_mag']:.3f}")
    print(f"  WHICH-WAY(向き) corr(pred,true ΔTVT)={mv['corr_dir']:.3f}")
    for q, (a, nn) in mv["dir"].items():
        print(f"     dir acc |ΔTVT|>=q{q*100:.0f}: {a:.3f} (n={nn})")

    print(f"\n=== Part3 Q3: supervised GBDT WHICH ablation (honest GroupKFold) === ({time.time()-t0:.0f}s)")
    Xdf, y, g, wid = build_features(wells)
    print(f"  features: {len(y)} pts, std(ΔTVT)={np.std(y):.2f}  persistence RMSE={np.sqrt(np.mean(y**2)):.2f}")
    res = {}
    for name, cols in [("GR-only", GR_COLS), ("GEOM-only", GEOM_COLS), ("GR+GEOM", GR_COLS + GEOM_COLS)]:
        r2, rmse, _ = oof_r2(Xdf, y, g, cols)
        res[name] = dict(r2=r2, rmse=rmse)
        print(f"  {name:10}  OOF R²={r2*100:6.1f}%   RMSE={rmse:.3f}  ({time.time()-t0:.0f}s)")
    persr = float(np.sqrt(np.mean(y ** 2)))

    # ── figure ──
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    # (a) WHEN vs WHICH-WAY
    ax[0].bar([0, 1], [mv["auc_nbr_mag"], mv["auc_raw_dg"]], 0.5, color=["#1f77b4", "#9ecae1"])
    ax[0].axhline(0.5, color="k", ls=":", lw=1)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["近傍教師あり\n|pred|", "生 |ΔGR|\n(exp050)"], fontsize=9)
    ax[0].set_ylim(0.45, 0.75); ax[0].set_ylabel("大移動(上位10%)検出 ROC-AUC")
    ax[0].set_title(f"(a) WHEN(移動の大きさ)は読める\nAUC≈{mv['auc_nbr_mag']:.2f}(コイン0.5)", fontsize=11)
    ax[0].grid(alpha=0.3, axis="y")
    # (b) direction accuracy
    qs = list(mv["dir"].keys()); accs = [mv["dir"][q][0] for q in qs]
    ax[1].bar(range(len(qs)), accs, 0.5, color="#d62728")
    ax[1].axhline(0.5, color="k", ls=":", lw=1, label="コインフリップ")
    ax[1].set_xticks(range(len(qs)))
    ax[1].set_xticklabels(["全移動", "大移動\n上位20%", "大移動\n上位10%"], fontsize=9)
    ax[1].set_ylim(0.40, 0.65); ax[1].set_ylabel("移動の『向き』正答率")
    ax[1].set_title(f"(b) WHICH-WAY(向き)は近傍ラベルでもコイン\ncorr(pred,true)={mv['corr_dir']:.3f}", fontsize=11)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, axis="y")
    # (c) GBDT ablation
    names = ["GR-only", "GEOM-only", "GR+GEOM"]; r2s = [res[n]["r2"] * 100 for n in names]
    ax[2].bar(range(3), r2s, 0.55, color=["#d62728", "#2ca02c", "#1f77b4"])
    for i, v in enumerate(r2s):
        ax[2].text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(names, fontsize=9)
    ax[2].set_ylabel("WHICH(ΔTVT)OOF R² [%]")
    ax[2].set_title("(c) 教師あり GBDT でも GR は WHICH を説明しない\n説明は幾何のみ・GR は上乗せ≈0", fontsize=11)
    ax[2].grid(alpha=0.3, axis="y")
    fig.suptitle("Part3: 近傍井の真TVTで教師あり学習しても — WHEN(大きさ)は読めるが WHICH-WAY(向き)/WHICH(レベル)は GR で説明できない",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_p3_when_vs_whichway.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[P3] -> {p}")

    pd.DataFrame([
        dict(metric="AUC_when_neighbor", value=mv["auc_nbr_mag"]),
        dict(metric="AUC_when_raw_dGR", value=mv["auc_raw_dg"]),
        dict(metric="corr_mag", value=mv["corr_mag"]),
        dict(metric="corr_direction", value=mv["corr_dir"]),
        dict(metric="diracc_allmoves", value=mv["dir"][0.0][0]),
        dict(metric="diracc_top10", value=mv["dir"][0.9][0]),
        dict(metric="GBDT_R2_GRonly", value=res["GR-only"]["r2"]),
        dict(metric="GBDT_R2_GEOMonly", value=res["GEOM-only"]["r2"]),
        dict(metric="GBDT_R2_GRGEOM", value=res["GR+GEOM"]["r2"]),
        dict(metric="GBDT_RMSE_GRonly", value=res["GR-only"]["rmse"]),
        dict(metric="GBDT_RMSE_GEOMonly", value=res["GEOM-only"]["rmse"]),
        dict(metric="GBDT_RMSE_GRGEOM", value=res["GR+GEOM"]["rmse"]),
        dict(metric="persistence_RMSE", value=persr),
    ]).to_csv(os.path.join(HERE, "metrics_part3.csv"), index=False)
    print(f"done ({time.time()-t0:.0f}s)  persistence RMSE={persr:.3f}")


if __name__ == "__main__":
    main()
