"""
exp067 / Part3 — 幾何で『WHEN(=TVT がいつ/どこで大きく変化するか)』をどれだけ説明できるか。

★Part1 の機構: 窓 W の TVT 変化 ΔTVT_W = ΔRsurf_W − Δz_W。Δz は既知。
  ⇒ 大移動 WHEN = **ビットの上下動 Δz が構造の傾斜トレンド ΔRsurf から外れる所**。
  予測器 |ΔRsurf_pred − Δz| が大きい所 = TVT が動く所。

本 Part の結論(下記実測):
  ・**WHEN は幾何でよく読める(AUC≈0.82)**。しかも *全域 dip でほぼ足りる*(近傍≈全域)
    = WHEN は『坑道が一様傾斜から外れる』という大域構造で決まる。GR の WHEN(0.6-0.69, exp050)より強い。
  ・対して **WHICH(レベル)は局所構造が要る(Part2: 近傍31% vs 全域7%)**。
  ・WHICH の *大きさ* は along-dip 露出(掘る方向×傾斜)で育つ。

出力: fig_when1_scale.png / fig_when2_detect_cumulative.png / metrics_when.csv
"""
import os, sys, math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp066"))
import loader

HERE = os.path.dirname(os.path.abspath(__file__))


def auc(score, label):
    score = np.nan_to_num(score)
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    return (r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def global_dip(wells):
    X = np.array([w["evX"] for w in wells]); Y = np.array([w["evY"] for w in wells])
    R = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(R)
    A = np.c_[X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean(), np.ones(ok.sum())]
    cf, *_ = np.linalg.lstsq(A, R[ok], rcond=None)
    mag = math.hypot(cf[0], cf[1]); return mag, np.array([cf[0], cf[1]]) / mag


def smooth_gr(w, sig=7.0):
    gr = w["gr"].astype(float); ok = np.isfinite(gr).astype(float); g = np.where(np.isfinite(gr), gr, 0.0)
    rad = int(4 * sig); x = np.arange(-rad, rad + 1); k = np.exp(-0.5 * (x / sig) ** 2)
    num = np.convolve(g * ok, k, "same"); den = np.convolve(ok, k, "same")
    return np.where(den > 1e-6, num / den, np.nan)


def main():
    wells = loader.load_cached()
    dmag, dhat = global_dip(wells)

    # 近傍 Rsurf 内挿(各井 全点)を前計算 + 平滑GR + along-dip
    Xc, Yc, Rc, Wd = [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"]); idx = np.where(ok)[0][::4]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx]); Wd.append(np.full(len(idx), wi))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); Wd = np.concatenate(Wd)
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); ct = cKDTree(cent)

    per = []
    for wi, w in enumerate(wells):
        n = len(w["md"])
        _, ii = ct.query(cent[wi], k=26); nbrs = [j for j in np.atleast_1d(ii) if j != wi][:24]
        selc = np.isin(Wd, np.array(nbrs)); nx, ny, nr = Xc[selc], Yc[selc], Rc[selc]
        Rint = np.full(n, np.nan)
        if len(nx) >= 30:
            tl = cKDTree(np.c_[nx, ny]); qd, qj = tl.query(np.c_[w["X"], w["Y"]], k=min(30, len(nx)))
            ws = np.exp(-0.5 * (qd / 600.) ** 2); Rint = np.sum(ws * nr[qj], 1) / (np.sum(ws, 1) + 1e-9)
        al = (np.c_[w["X"], w["Y"]] @ dhat) * dmag
        per.append(dict(ev=w["eval_mask"], tvt=w["tvt"], Z=w["Z"], Rint=Rint, Rtrue=w["Rsurf"],
                        al=al, gr=smooth_gr(w), n=n, last_ti=w["last_ti"]))

    # ── スケール掃引: 各予測器の WHEN(大|ΔTVT|上位10%)検出 AUC + 相殺マグニチュード ──
    Ws = [16, 32, 64, 128, 256, 512]
    rows = []
    rng = np.random.RandomState(0)
    for W in Ws:
        AD, Pn, Pg, Pb, Pgr, SR, SZ = [], [], [], [], [], [], []
        for d in per:
            n = d["n"]
            if n <= 2 * W:
                continue
            ev = d["ev"]
            dt = np.full(n, np.nan); dt[W:] = d["tvt"][W:] - d["tvt"][:-W]
            dz = np.full(n, np.nan); dz[W:] = d["Z"][W:] - d["Z"][:-W]
            dRn = np.full(n, np.nan); dRn[W:] = d["Rint"][W:] - d["Rint"][:-W]
            dRt = np.full(n, np.nan); dRt[W:] = d["Rtrue"][W:] - d["Rtrue"][:-W]
            dRg = np.full(n, np.nan); dRg[W:] = d["al"][W:] - d["al"][:-W]
            dgr = np.full(n, np.nan); dgr[W:] = d["gr"][W:] - d["gr"][:-W]
            m = ev & np.isfinite(dt) & np.isfinite(dz) & np.isfinite(dRn) & np.isfinite(dgr)
            idx = np.where(m)[0]
            if len(idx) > 150:
                idx = rng.choice(idx, 150, replace=False)
            AD.append(np.abs(dt[idx]))
            Pn.append(np.abs(dRn[idx] - dz[idx]))     # 近傍構造の移動予測
            Pg.append(np.abs(dRg[idx] - dz[idx]))     # 全域 dip の移動予測
            Pb.append(np.abs(dz[idx]))                # ビットのみ
            Pgr.append(np.abs(dgr[idx]))              # GR 変化(参照)
            mm = ev & np.isfinite(dRt) & np.isfinite(dz)
            SR.append(dRt[mm]); SZ.append(dz[mm])
        AD = np.concatenate(AD); Pn = np.concatenate(Pn); Pg = np.concatenate(Pg)
        Pb = np.concatenate(Pb); Pgr = np.concatenate(Pgr); SR = np.concatenate(SR); SZ = np.concatenate(SZ)
        lab = (AD >= np.quantile(AD, 0.90)).astype(int)
        rows.append(dict(W=W, auc_nbr=auc(Pn, lab), auc_glob=auc(Pg, lab), auc_bit=auc(Pb, lab),
                         auc_gr=auc(Pgr, lab), std_dR=np.std(SR), std_dz=np.std(SZ),
                         std_dtvt=np.std(np.concatenate([np.abs(AD)]))))
    sc = pd.DataFrame(rows)
    print(sc.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(13.8, 5.6))
    ax[0].plot(sc.W, sc.auc_nbr, "o-", color="#1f77b4", label="幾何(近傍構造) |ΔRsurf_nbr−Δz|")
    ax[0].plot(sc.W, sc.auc_glob, "s-", color="#08519c", label="幾何(全域 dip) |dip·along−Δz|")
    ax[0].plot(sc.W, sc.auc_gr, "^-", color="#2ca02c", label="GR 変化 |ΔGR|(参照, exp050)")
    ax[0].plot(sc.W, sc.auc_bit, "x--", color="#999999", label="ビットのみ |Δz|")
    ax[0].axhline(0.5, color="k", ls=":", lw=1)
    ax[0].set_xscale("log"); ax[0].set_xlabel("窓 W [ft](log)"); ax[0].set_ylabel("大移動 WHEN 検出 AUC")
    ax[0].set_title("(a) WHEN は幾何でよく読める(AUC≈0.82)\n全域 dip でほぼ足り GR(0.6-0.69)より強い", fontsize=11)
    ax[0].legend(fontsize=8.5); ax[0].grid(alpha=0.3)
    ax[1].plot(sc.W, sc.std_dR, "s-", color="#d62728", label="std ΔRsurf(構造)")
    ax[1].plot(sc.W, sc.std_dz, "^-", color="#1f77b4", label="std Δz(ビット)")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("窓 W [ft]"); ax[1].set_ylabel("std [ft]")
    ax[1].set_title("(b) 構造ドリフトとビット上下動はほぼ等しい(相殺)\nWHEN=その差(ビットが傾斜から外れる所)", fontsize=11)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, which="both")
    fig.suptitle("Part3: WHEN(TVTが動く所)は幾何で強く読める — ビットが一様傾斜トレンドから外れる所", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_when1_scale.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[when1] -> {p}")

    # ── (2) WHEN 検出バー(W=64) + 累積 WHICH ドリフト vs along-dip ──
    r64 = sc[sc.W == 64].iloc[0]
    cum_abs, cum_along = [], []
    for d in per:
        ev = d["ev"]; ie = np.where(ev)[0]
        if len(ie) < 80:
            continue
        ie = ie[::max(1, len(ie) // 80)]
        cum_abs.append(np.abs(d["tvt"][ie] - d["last_ti"]))
        cum_along.append(np.abs(d["al"][ie] - d["al"][np.where(ev)[0][0]]))
    cum_abs = np.concatenate(cum_abs); cum_along = np.concatenate(cum_along)

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.6))
    vals = [r64.auc_nbr, r64.auc_glob, r64.auc_gr, r64.auc_bit]
    ax[0].bar(range(4), vals, 0.6, color=["#1f77b4", "#08519c", "#2ca02c", "#999999"])
    for i, v in enumerate(vals):
        ax[0].text(i, v + 0.006, f"{v:.2f}", ha="center", fontsize=10)
    ax[0].axhline(0.5, color="k", ls=":", lw=1)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["幾何\n近傍", "幾何\n全域dip", "GR変化\n(参照)", "ビット\n|Δz|"], fontsize=9)
    ax[0].set_ylim(0.45, 0.9); ax[0].set_ylabel("大移動 WHEN 検出 AUC (W=64ft)")
    ax[0].set_title("(a) WHEN: 幾何(0.81)> GR(0.67)> ビット単独(0.55)\n=TVTが動く『場所』は構造×坑道で決まる", fontsize=11)
    ax[0].grid(alpha=0.3, axis="y")
    bins = np.quantile(cum_along, np.linspace(0, 1, 9)); bx, bm, bp = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (cum_along >= lo) & (cum_along < hi)
        if s.sum() < 200:
            continue
        bx.append(np.median(cum_along[s])); bm.append(np.median(cum_abs[s])); bp.append(np.percentile(cum_abs[s], 90))
    ax[1].plot(bx, bm, "o-", color="#1f77b4", label="median |ΔTVT|")
    ax[1].plot(bx, bp, "s--", color="#9ecae1", label="p90 |ΔTVT|")
    ax[1].set_xlabel("PS からの along-dip 変位 [ft](=構造露出)"); ax[1].set_ylabel("累積 |ΔTVT|(=WHICH の大きさ)[ft]")
    ax[1].set_title("(b) WHICH(累積ドリフト)の大きさは along-dip 露出で育つ\n=掘る方向×一様傾斜が WHICH の規模を決める", fontsize=11)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)
    fig.suptitle("Part3(続): WHEN は幾何>GR / WHICH の大きさは along-dip 露出(掘る方向×傾斜)が決める", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_when2_detect_cumulative.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[when2] AUC(W64): nbr={r64.auc_nbr:.3f} glob={r64.auc_glob:.3f} gr={r64.auc_gr:.3f} bit={r64.auc_bit:.3f} -> {p}")

    sc.to_csv(os.path.join(HERE, "metrics_when.csv"), index=False)
    print("done part3")


if __name__ == "__main__":
    main()
