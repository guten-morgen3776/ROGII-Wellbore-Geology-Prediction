"""
exp067 / Part1 — 近傍井との『幾何的関係』の解剖と TVT 変化(WHICH/WHEN)の構造。

exp066 で「WHICH を説明するのは GR でなく近傍井の幾何(構造面)」と決着した。本 exp は
その *幾何* を掘り下げる: 近傍井は『どう』似ているのか、掘る方向・フィールドの一定傾斜を
どう使うと TVT 変化の WHICH/WHEN が説明できるのか。

★前提(直前の分析で確立):
  - 構造面 Rsurf(X,Y) = 6地層トップ(subsea, datum-free)の de-mean 合成。
  - **フィールドは一様傾斜の単斜**: 平面フィット R²=0.92, dip≈2.1°(37ft/1000ft), up-dip 方位≈318°(NW)。
  - 773 井中 758 が **along-dip(傾斜方向に沿って)掘られている**。

★中心となる恒等式と機構(Part1 で図解):
  ΔTVT(q) = ΔRsurf(q) − Δz(q)   (PS 基準, Δz は評価ゾーンで既知)
  ・ΔRsurf(構造ドリフト)と Δz(ビット深度ドリフト)は **どちらも ~106ft で corr=0.989**
    = ドリラーが地層に沿うよう geosteer → TVT ほぼ一定(persistence が効く理由)。
  ・**WHICH = この『ほぼ完全な相殺の残差』(std 15.8)** = だから難しい。
  ・ΔRsurf は一様 dip 投影 (|dip|·along-dip変位) で 91% 説明できるが、それは Δz と相殺するので
    **全域 dip だけでは WHICH を説明できない(後述 Part2: 7%)。効くのは局所のズレ**。

出力(Part1): fig_g1_cancellation.png / fig_g2_geom_similarity.png / metrics_geom1.csv
"""
import os, sys, math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp066"))
import loader  # exp066 のローダ(Rsurf/h 付与込み)

HERE = os.path.dirname(os.path.abspath(__file__))


def global_dip(wells):
    X = np.array([w["evX"] for w in wells]); Y = np.array([w["evY"] for w in wells])
    R = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(R)
    A = np.c_[X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean(), np.ones(ok.sum())]
    coef, *_ = np.linalg.lstsq(A, R[ok], rcond=None)
    a, b = coef[0], coef[1]; mag = math.hypot(a, b)
    return np.array([a, b]), mag, np.array([a, b]) / mag


def drill_vec(w):
    return np.array([w["evX"] - w["ps_X"], w["evY"] - w["ps_Y"]])


def main():
    wells = loader.load_cached()
    dvec, dmag, dhat = global_dip(wells)
    print(f"global dip |∇Rsurf|={dmag:.4f} ft/ft  up-dip=({dhat[0]:.3f},{dhat[1]:.3f})  dip≈{math.degrees(math.atan(dmag)):.2f}°")

    # ── (G1) 相殺機構: ΔRsurf vs Δz (PS基準), 残差=ΔTVT ──
    aT, aR, aZ = [], [], []
    for w in wells:
        ps = w["ps_mask"]; ev = w["eval_mask"]
        Rps = w["Rsurf"][ps][-1]
        aT.append(w["tvt"][ev] - w["last_ti"])
        aR.append(w["Rsurf"][ev] - Rps)
        aZ.append(w["Z"][ev] - w["ps_Z"])
    T = np.concatenate(aT); R = np.concatenate(aR); Z = np.concatenate(aZ)
    corr_RZ = np.corrcoef(R, Z)[0, 1]

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    s = np.random.RandomState(0).choice(len(R), min(80000, len(R)), replace=False)
    hb = ax[0].hexbin(Z[s], R[s], gridsize=70, cmap="magma", norm=LogNorm(), mincnt=1)
    lim = np.percentile(np.abs(np.r_[Z[s], R[s]]), 99.5)
    ax[0].plot([-lim, lim], [-lim, lim], "w--", lw=1, label="ΔRsurf=Δz(完全追従)")
    ax[0].set_xlim(-lim, lim); ax[0].set_ylim(-lim, lim)
    ax[0].set_xlabel("Δz: ビット深度ドリフト(PS基準)[ft]")
    ax[0].set_ylabel("ΔRsurf: 構造面ドリフト [ft]")
    ax[0].set_title(f"(a) ビットは地層に沿う(geosteer): ΔRsurf↔Δz  corr={corr_RZ:.3f}\n両者 ~106ft で対角に張り付く", fontsize=11)
    ax[0].legend(fontsize=9, loc="upper left"); fig.colorbar(hb, ax=ax[0], label="点数(log)")

    ax[1].hist(T, bins=120, color="#1f77b4", alpha=0.85)
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set_xlim(-60, 60); ax[1].set_xlabel("ΔTVT = ΔRsurf − Δz(=WHICH)[ft]")
    ax[1].set_ylabel("点数")
    ax[1].set_title(f"(b) WHICH は『ほぼ完全な相殺の残差』\nstd(ΔRsurf)={np.std(R):.0f} − std(Δz)={np.std(Z):.0f} → std(ΔTVT)={np.std(T):.1f}", fontsize=11)

    # (c) 一様 dip 投影で ΔRsurf を説明(=構造の大半は1枚の傾斜板)
    aAl = []
    for w in wells:
        ev = w["eval_mask"]
        dxy = np.c_[w["X"][ev] - w["ps_X"], w["Y"][ev] - w["ps_Y"]]
        aAl.append((dxy @ dhat) * dmag)
    Al = np.concatenate(aAl)
    s2 = np.random.RandomState(1).choice(len(R), min(80000, len(R)), replace=False)
    hb2 = ax[2].hexbin(Al[s2], R[s2], gridsize=70, cmap="viridis", norm=LogNorm(), mincnt=1)
    ax[2].plot([-lim, lim], [-lim, lim], "w--", lw=1)
    ax[2].set_xlim(-lim, lim); ax[2].set_ylim(-lim, lim)
    ax[2].set_xlabel("一様 dip 投影  |dip|·(along-dip 変位)[ft]")
    ax[2].set_ylabel("ΔRsurf 実測 [ft]")
    ax[2].set_title(f"(c) 構造ドリフトの 91% は一様傾斜で決まる\ncorr={np.corrcoef(Al,R)[0,1]:.3f}(=フィールドは単斜)", fontsize=11)
    fig.colorbar(hb2, ax=ax[2], label="点数(log)")
    fig.suptitle("Part1: TVT 変化の幾何 — ビットが一様傾斜の地層を geosteer で追従し、WHICH はその追従残差", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_g1_cancellation.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[G1] corr(ΔRsurf,Δz)={corr_RZ:.3f}  corr(dip投影,ΔRsurf)={np.corrcoef(Al,R)[0,1]:.3f} -> {p}")

    # ── (G2) 幾何的『どう似てるか』分解: 距離 vs (構造レベル / 局所残差 / 掘る方位) ──
    cent = np.array([[w["evX"], w["evY"]] for w in wells]); ct = cKDTree(cent)
    dvecs = np.array([drill_vec(w) for w in wells])
    azim = np.array([math.degrees(math.atan2(v[0], v[1])) % 360 for v in dvecs])  # from +Y(N)
    Rmed = np.array([np.nanmedian(w["Rsurf"]) for w in wells])

    # 点群に一様平面を当て、局所残差 ρ=Rsurf−plane(=非平面の局所構造ズレ) を作る
    Xc, Yc, Rc, Wd = [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"]); idx = np.where(ok)[0][::8]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx]); Wd.append(np.full(len(idx), wi))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); Wd = np.concatenate(Wd)
    A = np.c_[Xc - Xc.mean(), Yc - Yc.mean(), np.ones(len(Xc))]
    cf, *_ = np.linalg.lstsq(A, Rc, rcond=None)
    rho = Rc - (A @ cf)                       # 局所構造残差(非平面ズレ)
    print(f"  局所残差 std(ρ)={np.std(rho):.1f}ft (=構造の非平面成分; 全Rsurf std {np.std(Rc):.0f})")
    tree = cKDTree(np.c_[Xc, Yc])
    rng = np.random.RandomState(3); qs = rng.choice(len(Xc), 16000, replace=False)
    qd, qi = tree.query(np.c_[Xc[qs], Yc[qs]], k=80)
    rho_bins = {b: [] for b in [(0, 300), (300, 800), (800, 2000), (2000, 5000), (5000, 12000), (12000, 1e9)]}
    for r, i in enumerate(qs):
        wi = Wd[i]; seen = set()
        for c in range(1, 80):
            j = qi[r, c]
            if Wd[j] == wi:
                continue
            dist = qd[r, c]
            for b in rho_bins:
                if b[0] <= dist < b[1] and b not in seen:
                    rho_bins[b].append(abs(rho[i] - rho[j])); seen.add(b)
    rbx = [0.5 * (b[0] + min(b[1], 16000)) for b in rho_bins]
    rby = [np.median(v) if len(v) > 30 else np.nan for v in rho_bins.values()]

    pd_, dLevel, dAzi = [], [], []
    for wi, w in enumerate(wells):
        _, ii = ct.query(cent[wi], k=14)
        for j in np.atleast_1d(ii):
            if j <= wi:
                continue
            d = math.hypot(cent[wi, 0] - cent[j, 0], cent[wi, 1] - cent[j, 1])
            pd_.append(d); dLevel.append(abs(Rmed[wi] - Rmed[j]))
            da = abs(azim[wi] - azim[j]) % 360; da = min(da, 360 - da); dAzi.append(da)
    pd_ = np.array(pd_); dLevel = np.array(dLevel); dAzi = np.array(dAzi)
    bins = [(0, 500), (500, 1500), (1500, 3000), (3000, 6000), (6000, 12000), (12000, 1e9)]
    bx = [np.median(pd_[(pd_ >= lo) & (pd_ < hi)]) if ((pd_ >= lo) & (pd_ < hi)).sum() else np.nan for lo, hi in bins]
    bLevel = [np.median(dLevel[(pd_ >= lo) & (pd_ < hi)]) if ((pd_ >= lo) & (pd_ < hi)).sum() else np.nan for lo, hi in bins]
    bAzi = [np.nanmedian(dAzi[(pd_ >= lo) & (pd_ < hi)]) if ((pd_ >= lo) & (pd_ < hi)).sum() else np.nan for lo, hi in bins]

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    ax[0].plot(bx, bLevel, "o-", color="#1f77b4")
    ax[0].set_xscale("log"); ax[0].set_xlabel("井間 XY 距離 [ft]"); ax[0].set_ylabel("構造レベル差 |Δ median Rsurf| [ft]")
    ax[0].set_title("(a) 構造レベル(全体)は近いほど一致\n=大半は一様傾斜で予測可・近傍で微調整", fontsize=11); ax[0].grid(alpha=0.3)
    ax[1].plot(rbx, rby, "o-", color="#2ca02c")
    ax[1].set_xscale("log"); ax[1].set_xlabel("井間 XY 距離 [ft]"); ax[1].set_ylabel("局所構造残差の食い違い |Δρ| [ft]")
    ax[1].set_title(f"(b) ★非平面の『局所ズレ』ρ(std {np.std(rho):.0f}ft)も近接で一致\n=近傍井だけが供給できる WHICH の核(一様傾斜では不可)", fontsize=10.5); ax[1].grid(alpha=0.3)
    ax[2].plot(bx, bAzi, "o-", color="#d62728")
    ax[2].set_xscale("log"); ax[2].set_xlabel("井間 XY 距離 [ft]"); ax[2].set_ylabel("掘削方位の差 [deg]")
    ax[2].set_title("(c) 掘る方向(方位)も近いほど揃う\n(同パッド井は平行に掘られる)", fontsize=11); ax[2].grid(alpha=0.3)
    fig.suptitle("Part1(続): 近傍井は『どう』似ているか — 構造レベル+ 非平面の局所ズレ ρ(近傍特有)+ 掘削方位(近接で揃う)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_g2_geom_similarity.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[G2] level<500ft={bLevel[0]:.1f}ft  ρ-coherence<300ft={rby[0]:.1f}ft  azi<500ft={bAzi[0]:.0f}deg -> {p}")

    pd.DataFrame(dict(metric=["corr_dRsurf_dz", "std_dRsurf", "std_dz", "std_dtvt",
                              "corr_dipproj_dRsurf", "dip_mag", "dip_deg",
                              "level_diff_lt500", "azi_diff_lt500", "rho_std", "rho_coh_lt300"],
                      value=[corr_RZ, np.std(R), np.std(Z), np.std(T),
                             np.corrcoef(Al, R)[0, 1], dmag, math.degrees(math.atan(dmag)),
                             bLevel[0], bAzi[0], np.std(rho), rby[0]])
                 ).to_csv(os.path.join(HERE, "metrics_geom1.csv"), index=False)
    print("done part1")


if __name__ == "__main__":
    main()
