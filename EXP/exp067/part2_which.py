"""
exp067 / Part2 — 幾何で『WHICH(=絶対 TVT レベル)』をどれだけ・どんな時に説明できるか。

★Part1 の機構: ΔTVT = ΔRsurf − Δz。ΔRsurf の 91% は一様 dip(フィールド共有)で決まるが、
  それは Δz とほぼ相殺するので **全域 dip だけでは WHICH を説明できない**。効くのは局所のズレ。

本 Part は WHICH の説明を分解:
  (Global)  全域 dip モデル: ΔTVT = |dip|·(along-dip 変位) − Δz   … 近傍井 *不要*(フィールド1枚)
  (Local)   近傍井 Rsurf 空間内挿(PSアンカー, damp) − Δz          … 近傍井『局所構造』
そして **どんな時に効くか** を条件別に測る:
  ・近傍密度(最近傍点距離) ・掘削方向 vs dip 角 ・局所構造の予測可能性(近傍 Rsurf 一致度)

出力: fig_w1_global_vs_local.png / fig_w2_conditions.png / metrics_which.csv
"""
import os, sys, math, time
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


def global_dip(wells):
    X = np.array([w["evX"] for w in wells]); Y = np.array([w["evY"] for w in wells])
    R = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(R)
    A = np.c_[X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean(), np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(A, R[ok], rcond=None)
    a, b = coef[0], coef[1]; mag = math.hypot(a, b)
    return mag, np.array([a, b]) / mag


def run(wells, KW=24, RAD=4000.0, M=60, sp_bw=600.0, damp=1200.0, exclude_group=False):
    dmag, dhat = global_dip(wells)
    Xc, Yc, Rc, Wd = [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Y"]) & np.isfinite(w["Rsurf"])
        idx = np.where(ok)[0][::3]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx]); Wd.append(np.full(len(idx), wi, np.int32))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); Wd = np.concatenate(Wd)
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); ct = cKDTree(cent)

    out = {k: [] for k in ["true", "pglob", "ploc", "nbr_d", "along", "cosang", "nbr_std", "wid"]}
    t0 = time.time()
    for wi, w in enumerate(wells):
        ev = w["eval_mask"]; n = int(ev.sum())
        xp = w["X"][ev]; yp = w["Y"][ev]; zp = w["Z"][ev]
        true = w["tvt"][ev] - w["last_ti"]
        xps, yps, zps = w["ps_X"], w["ps_Y"], w["ps_Z"]
        dz = zp - zps
        dxy = np.c_[xp - xps, yp - yps]
        along = dxy @ dhat
        dvec = np.array([w["evX"] - xps, w["evY"] - yps])
        cosang = float(np.dot(dvec, dhat) / (np.hypot(*dvec) + 1e-9))
        # Global: ΔTVT = |dip|*along − Δz
        pglob = dmag * along - dz
        # Local: neighbor Rsurf interp (PS-anchored, damped) − Δz
        _, ii = ct.query(cent[wi], k=min(KW + 80, len(wells)))
        nbrs = []
        for j in np.atleast_1d(ii):
            if j == wi:
                continue
            if exclude_group and wells[j]["group"] == w["group"] and w["group"] >= 0:
                continue
            nbrs.append(j)
            if len(nbrs) >= KW:
                break
        sel = np.isin(Wd, np.array(nbrs, np.int32))
        nx = Xc[sel]; ny = Yc[sel]; nr = Rc[sel]
        din = np.hypot(nx - xps, ny - yps); rin = din <= RAD
        if rin.sum() >= 30:
            nx, ny, nr = nx[rin], ny[rin], nr[rin]
        if len(nx) >= 30:
            tl = cKDTree(np.c_[nx, ny]); mm = min(M, len(nx))
            qd, qi = tl.query(np.c_[xp, yp], k=mm); qd = np.atleast_2d(qd); qi = np.atleast_2d(qi)
            ws = np.exp(-0.5 * (qd / sp_bw) ** 2)
            Rq = np.sum(ws * nr[qi], 1) / (np.sum(ws, 1) + 1e-9)
            pd0, pj0 = tl.query([xps, yps], k=mm); ws0 = np.exp(-0.5 * (pd0 / sp_bw) ** 2)
            Rps = np.sum(ws0 * nr[pj0]) / (np.sum(ws0) + 1e-9)
            conf = np.exp(-0.5 * (qd[:, 0] / damp) ** 2)
            ploc = conf * np.clip((Rq - Rps) - dz, -60.0, 60.0)   # clip: 暴れた外挿を抑える(必須)
            nbr_d = qd[:, 0]
            nbr_std = np.std(nr[qi], axis=1)          # 近傍 Rsurf のばらつき(局所予測可能性の逆指標)
        else:
            ploc = np.zeros(n); nbr_d = np.full(n, np.nan); nbr_std = np.full(n, np.nan)

        out["true"].append(true); out["pglob"].append(pglob); out["ploc"].append(ploc)
        out["nbr_d"].append(nbr_d); out["along"].append(along)
        out["cosang"].append(np.full(n, cosang)); out["nbr_std"].append(nbr_std)
        out["wid"].append(np.full(n, wi))
        if (wi + 1) % 200 == 0:
            print(f"  {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")
    for k in out:
        out[k] = np.concatenate(out[k])
    return out


def r2corr(pred, true):
    c = np.corrcoef(pred, true)[0, 1]
    return c, c * c


def main():
    wells = loader.load_cached()
    print("=== Part2 WHICH: global dip vs neighbor-local geometry ===")
    out = run(wells)
    print("=== conservative (exclude same typewell-group) ===")
    outc = run(wells, exclude_group=True)
    true = out["true"]; sd = np.std(true)
    cg, r2g = r2corr(out["pglob"], true)
    cl, r2l = r2corr(out["ploc"], true)
    # partial: local beyond global
    A = np.c_[out["pglob"], out["ploc"]]
    coef, *_ = np.linalg.lstsq(A, true, rcond=None); both = A @ coef
    r2both = 1 - np.var(true - both) / np.var(true)
    clc = r2corr(outc["ploc"], true)[1]
    print(f"\nstd(ΔTVT)={sd:.2f}  persistence RMSE={np.sqrt(np.mean(true**2)):.3f}")
    print(f"  Global dip (no neighbor):  corr={cg:.3f}  R²={r2g*100:5.1f}%  optRMSE={sd*math.sqrt(1-r2g):.2f}")
    print(f"  Neighbor-local geometry :  corr={cl:.3f}  R²={r2l*100:5.1f}%  optRMSE={sd*math.sqrt(1-r2l):.2f}")
    print(f"  Global+Local (2var)     :  R²={r2both*100:5.1f}%   (local の限界寄与)")
    print(f"  Neighbor-local [excl group]: R²={clc*100:5.1f}%  (=同フィールド近傍が無い時=保守)")

    # ── Fig W1: global vs local vs both, opt/cons ──
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.8))
    labels = ["全域 dip\n(近傍不要)", "近傍局所構造", "全域+局所", "近傍局所\n[同group除外]"]
    vals = [r2g * 100, r2l * 100, r2both * 100, clc * 100]
    cols = ["#9ecae1", "#1f77b4", "#08519c", "#c6dbef"]
    ax[0].bar(range(4), vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax[0].text(i, v + 0.4, f"{v:.0f}%", ha="center", fontsize=10)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labels, fontsize=9)
    ax[0].set_ylabel("WHICH(ΔTVT)説明率 R² [%]")
    ax[0].set_title("WHICH を幾何で説明: 全域 dip は相殺で 7%\n→ 効くのは近傍井の『局所構造』(31%)", fontsize=11)
    ax[0].grid(alpha=0.3, axis="y")
    # local pred vs true scatter
    from matplotlib.colors import LogNorm
    s = np.random.RandomState(0).choice(len(true), min(70000, len(true)), replace=False)
    hb = ax[1].hexbin(out["ploc"][s], true[s], gridsize=60, cmap="viridis", norm=LogNorm(), mincnt=1)
    lim = 40; ax[1].plot([-lim, lim], [-lim, lim], "w--", lw=1)
    ax[1].set_xlim(-lim, lim); ax[1].set_ylim(-lim, lim)
    ax[1].set_xlabel("近傍局所構造の予測 ΔTVT [ft]"); ax[1].set_ylabel("真の ΔTVT(WHICH)[ft]")
    ax[1].set_title(f"近傍局所構造 ↔ 真 WHICH  r={cl:.2f}", fontsize=11)
    fig.colorbar(hb, ax=ax[1], label="点数(log)")
    fig.suptitle("Part2: WHICH は『局所構造』が説明する(全域一様傾斜は Δz と相殺して効かない)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_w1_global_vs_local.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[W1] -> {p}")

    # ── Fig W2: いつ効くか(近傍距離 / 掘削角 / 近傍一致度) ──
    ploc = out["ploc"]; nbr_d = out["nbr_d"]; cosang = np.abs(out["cosang"]); nbr_std = out["nbr_std"]
    def cond_corr(x, bins):
        bx, bc = [], []
        for lo, hi in bins:
            sel = (x >= lo) & (x < hi) & np.isfinite(ploc) & np.isfinite(true)
            if sel.sum() < 3000:
                bx.append(np.nan); bc.append(np.nan); continue
            bx.append(np.median(x[sel])); bc.append(np.corrcoef(ploc[sel], true[sel])[0, 1])
        return bx, bc
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    bx, bc = cond_corr(nbr_d, [(0, 300), (300, 700), (700, 1500), (1500, 3000), (3000, 1e9)])
    ax[0].plot(bx, bc, "o-", color="#1f77b4")
    ax[0].set_xlabel("最近傍井点までの距離 [ft]"); ax[0].set_ylabel("局所幾何 ↔ 真WHICH の相関")
    ax[0].set_title("(a) 近傍が近いほど WHICH を説明\n=同フィールド近傍の有無が決定的", fontsize=11); ax[0].grid(alpha=0.3)
    bx2, bc2 = cond_corr(cosang, [(0, 0.5), (0.5, 0.8), (0.8, 0.93), (0.93, 1.01)])
    ax[1].plot(["斜行<0.5", "0.5-0.8", "0.8-0.93", "along-dip>0.93"], bc2, "o-", color="#2ca02c")
    ax[1].set_xlabel("掘削方向 vs dip の |cos|(1=along-dip)"); ax[1].set_ylabel("局所幾何 ↔ 真WHICH の相関")
    ax[1].set_title("(b) 掘る方向と WHICH 説明力\n(along-dip 掘削=フィールドの大勢)", fontsize=11); ax[1].grid(alpha=0.3)
    aalong = np.abs(out["along"])
    bx3, bc3 = cond_corr(aalong, [(0, 1000), (1000, 2500), (2500, 4000), (4000, 6000), (6000, 1e9)])
    ax[2].plot(bx3, bc3, "o-", color="#d62728")
    ax[2].set_xlabel("PS からの along-dip 変位 [ft](=構造露出)"); ax[2].set_ylabel("局所幾何 ↔ 真WHICH の相関")
    ax[2].set_title("(c) along-dip に深く掘るほど構造ドリフトが大きく\n幾何が WHICH を強く説明(露出が増える)", fontsize=11); ax[2].grid(alpha=0.3)
    fig.suptitle("Part2(続): 幾何が WHICH を説明『できる時』= 近傍が近い × 局所構造が滑らか(掘削方向は大勢が along-dip)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_w2_conditions.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[W2] -> {p}")

    pd.DataFrame(dict(metric=["std_dtvt", "R2_global", "R2_local", "R2_both", "R2_local_consv",
                              "corr_global", "corr_local"],
                      value=[sd, r2g, r2l, r2both, clc, cg, cl])).to_csv(
        os.path.join(HERE, "metrics_which.csv"), index=False)
    print("done part2")


if __name__ == "__main__":
    main()
