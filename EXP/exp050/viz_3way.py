"""
exp050 追補 — 3変数の関係をデータから可視化:
   A = |GR'(TVT)|  (typewell 感度)
   B = |ΔGR|       (実際に観測される GR 変化)
   C = |ΔTVT|      (本物の地層移動)

連鎖律は  B ≈ A·C (+ 横方向不均質ノイズ床)  を予測する。
本スクリプトは A・B・C を全773井からプールし、

  fig7: (A,C) グリッド上の median(B) ヒートマップ + 周辺スライス + 積 A·C への崩れ
  fig8: 信号(A·C)とノイズ床の分解 / 偏相関 / 経験ゲイン B/C vs A の連鎖律検証

を出力する。exp050 の visualize_gr_change.py のローダを再利用。

使い方:  python3 EXP/exp050/viz_3way.py [--nwells N] [--scale W]
"""

import os
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from matplotlib.colors import LogNorm
from scipy.stats import rankdata

import visualize_gr_change as V   # 同フォルダのローダ

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def gather(wells, W):
    """全井プールの A=|GR'|, B=|ΔGR|, C=|ΔTVT| を返す。"""
    P = V.pool(wells, W)
    A = np.abs(P["slope"])
    B = np.abs(P["dgr"])
    C = np.abs(P["dtvt"])
    m = np.isfinite(A) & np.isfinite(B) & np.isfinite(C)
    return A[m], B[m], C[m]


def qbin_edges(x, nb):
    e = np.quantile(x, np.linspace(0, 1, nb + 1))
    return np.unique(e)


# ════════════════════════════════════════════════════════════════════════
# Fig 7 — 3変数の関係(核心)
# ════════════════════════════════════════════════════════════════════════
def fig7_threeway(A, B, C, W):
    nb = 12
    ea = qbin_edges(A, nb)
    ec = qbin_edges(C, nb)
    ia = np.clip(np.digitize(A, ea[1:-1]), 0, len(ea) - 2)
    ic = np.clip(np.digitize(C, ec[1:-1]), 0, len(ec) - 2)

    # (a) median(B) over (A,C) グリッド
    grid = np.full((len(ec) - 1, len(ea) - 1), np.nan)
    cnt = np.zeros_like(grid)
    for r in range(len(ec) - 1):
        for c in range(len(ea) - 1):
            sel = (ic == r) & (ia == c)
            if sel.sum() >= 50:
                grid[r, c] = np.median(B[sel])
                cnt[r, c] = sel.sum()

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12))

    ax = axes[0, 0]
    ac = 0.5 * (ea[:-1] + ea[1:])
    cc = 0.5 * (ec[:-1] + ec[1:])
    im = ax.pcolormesh(np.arange(len(ea)), np.arange(len(ec)), grid,
                       cmap="inferno", shading="flat")
    ax.set_xticks(np.arange(len(ea))[::2]); ax.set_xticklabels([f"{v:.1f}" for v in ea[::2]], fontsize=8)
    ax.set_yticks(np.arange(len(ec))[::2]); ax.set_yticklabels([f"{v:.2f}" for v in ec[::2]], fontsize=8)
    ax.set_xlabel("A = typewell 感度 |GR'(TVT)| [GR/ft]")
    ax.set_ylabel("C = 本物の地層移動 |ΔTVT| [ft]")
    ax.set_title("(a) 観測 GR 変化 median|ΔGR| は\n感度 A と 移動 C の『両方』で増える", fontsize=11)
    fig.colorbar(im, ax=ax, label="median |ΔGR|")
    # 連鎖律の等値線 A·C = const を重ねる(ビン index 空間で近似描画)
    Xc, Yc = np.meshgrid(ac, cc)
    prod = Xc * Yc
    cs = ax.contour(np.arange(len(ea) - 1) + 0.5, np.arange(len(ec) - 1) + 0.5,
                    prod, levels=6, colors="cyan", linewidths=0.8, alpha=0.7)
    ax.clabel(cs, fontsize=7, fmt="A·C=%.1f")

    # (b) B vs C、感度 A の層別(扇形に開く=傾き∝A)
    ax = axes[0, 1]
    a_strata = qbin_edges(A, 5)
    cmap = plt.cm.viridis(np.linspace(0, 1, len(a_strata) - 1))
    for k in range(len(a_strata) - 1):
        sa = (A >= a_strata[k]) & (A < a_strata[k + 1] if k < len(a_strata) - 2 else A <= a_strata[k + 1])
        cc2, bb2 = _binned_median(C[sa], B[sa], ec)
        ax.plot(cc2, bb2, "o-", color=cmap[k], ms=3,
                label=f"A∈[{a_strata[k]:.1f},{a_strata[k+1]:.1f})")
    ax.set_xlabel("C = |ΔTVT| [ft]"); ax.set_ylabel("median |ΔGR|")
    ax.set_title("(b) 移動 C に対する GR 変化\n感度 A が高いほど傾きが急(=ゲイン大)", fontsize=11)
    ax.legend(fontsize=7, title="感度 A")

    # (c) B vs A、移動 C の層別
    ax = axes[1, 0]
    c_strata = qbin_edges(C, 5)
    cmap = plt.cm.plasma(np.linspace(0, 1, len(c_strata) - 1))
    for k in range(len(c_strata) - 1):
        sc = (C >= c_strata[k]) & (C < c_strata[k + 1] if k < len(c_strata) - 2 else C <= c_strata[k + 1])
        aa2, bb2 = _binned_median(A[sc], B[sc], ea)
        ax.plot(aa2, bb2, "o-", color=cmap[k], ms=3,
                label=f"C∈[{c_strata[k]:.2f},{c_strata[k+1]:.2f})")
    ax.set_xlabel("A = |GR'(TVT)| [GR/ft]"); ax.set_ylabel("median |ΔGR|")
    ax.set_title("(c) 感度 A に対する GR 変化\n移動 C が大きいほど傾きが急", fontsize=11)
    ax.legend(fontsize=7, title="移動 C")

    # (d) B vs 積 A·C(連鎖律の崩れ)+ ノイズ床
    ax = axes[1, 1]
    prod_all = A * C
    ep = qbin_edges(prod_all, 30)
    pc, pb = _binned_median(prod_all, B, ep)
    ax.plot(pc, pb, "o-", color="#d62728", ms=4, label="median |ΔGR|(データ)")
    # 連鎖律 B=A·C の理想線(median ベースなので参考)
    lim = np.nanpercentile(prod_all, 99)
    ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.6, label="連鎖律 |ΔGR|=A·C")
    floor = np.median(B[C <= np.quantile(C, 0.05)])
    ax.axhline(floor, color="gray", ls=":", lw=1.2,
               label=f"ノイズ床(移動≈0): {floor:.2f}")
    ax.set_xlim(0, lim); ax.set_ylim(0, np.nanpercentile(pb, 100) * 1.1)
    ax.set_xlabel("連鎖律の予測量 A·C = |GR'(TVT)|·|ΔTVT|")
    ax.set_ylabel("median |ΔGR|")
    ax.set_title("(d) GR 変化は積 A·C に沿って増える\n切片=横方向不均質ノイズ床", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(f"typewell感度 A × 本物の移動 C → 観測 GR 変化 B(全773井プール, 窓 {W}ft)"
                 f" — 連鎖律 B≈A·C をデータで可視化", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    p = os.path.join(OUT_DIR, "fig7_threeway.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig7] -> {p}  noise_floor={floor:.3f}")
    return floor


def _binned_median(x, y, edges):
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    xc, yc = [], []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.sum() >= 30:
            xc.append(np.median(x[sel])); yc.append(np.median(y[sel]))
    return np.array(xc), np.array(yc)


# ════════════════════════════════════════════════════════════════════════
# Fig 8 — 信号/ノイズ床の分解・偏相関・経験ゲイン
# ════════════════════════════════════════════════════════════════════════
def fig8_decomp(A, B, C, W, floor):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))

    # (a) 床ロバストなゲイン: 各 A ビンで median|ΔGR| を |ΔTVT| に回帰した傾き → A に比例?
    ax = axes[0]
    ea = qbin_edges(A, 11)
    idx = np.clip(np.digitize(A, ea[1:-1]), 0, len(ea) - 2)
    ec_fit = qbin_edges(C, 12)
    ac, gain = [], []
    for b in range(len(ea) - 1):
        sa = idx == b
        if sa.sum() < 2000:
            continue
        cc, bb = _binned_median(C[sa], B[sa], ec_fit)
        if len(cc) < 4:
            continue
        slope = np.polyfit(cc, bb, 1)[0]   # d median|ΔGR| / d|ΔTVT|(切片=床を吸収)
        ac.append(np.median(A[sa])); gain.append(slope)
    ac = np.array(ac); gain = np.array(gain)
    katt = float(np.polyfit(ac, gain, 1)[0]) if len(ac) >= 2 else float("nan")  # 減衰係数 gain≈k·A
    ax.plot(ac, gain, "o-", color="#1f77b4", label=f"経験ゲイン ≈ {katt:.2f}·A(実測)")
    ax.plot(ac, ac, "k--", lw=1, alpha=0.6, label="連鎖律 理想 gain = A")
    ax.set_xlabel("A = |GR'(TVT)| [GR/ft]"); ax.set_ylabel("経験ゲイン(傾き)[GR/ft]")
    ax.set_title(f"(a) ゲインは A とともに増えるが理想より減衰\n実ゲイン≈{katt:.2f}·A(横不均質で目減り)", fontsize=11)
    ax.legend(fontsize=8)

    # (b) ノイズ床 vs 信号: 移動 C のビンで median|ΔGR| を感度 高/低 別に
    ax = axes[1]
    ec = qbin_edges(C, 12)
    hi = A >= np.quantile(A, 0.66)
    lo = A <= np.quantile(A, 0.34)
    for sel, lab, col in [(hi, "感度 高", "#d62728"), (lo, "感度 低", "#2ca02c")]:
        cc, bb = _binned_median(C[sel], B[sel], ec)
        ax.plot(cc, bb, "o-", color=col, ms=3, label=lab)
    ax.axhline(floor, color="gray", ls=":", lw=1.2, label=f"ノイズ床 {floor:.2f}")
    ax.set_xlabel("C = |ΔTVT| [ft]"); ax.set_ylabel("median |ΔGR|")
    ax.set_title("(b) 移動 0 でも残る GR 変化=ノイズ床\n感度 低だと床に張り付く(移動が出ない)", fontsize=11)
    ax.legend(fontsize=8)

    # (c) 交互作用: 感度 A の各層で corr(|ΔGR|, |ΔTVT|) → A が高いほど移動が GR変化を説明
    ax = axes[2]
    ea2 = qbin_edges(A, 9)
    ia2 = np.clip(np.digitize(A, ea2[1:-1]), 0, len(ea2) - 2)
    ac2, rr = [], []
    for b in range(len(ea2) - 1):
        sa = ia2 == b
        if sa.sum() < 2000:
            continue
        ac2.append(np.median(A[sa]))
        rr.append(np.corrcoef(rankdata(B[sa]), rankdata(C[sa]))[0, 1])
    ax.plot(ac2, rr, "o-", color="#d62728", ms=5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("A = |GR'(TVT)| [GR/ft]")
    ax.set_ylabel("層内 Spearman corr(|ΔGR|, |ΔTVT|)")
    ax.set_title("(c) 移動が GR変化を説明する強さは\n感度 A が高い層ほど増す(=A×C 交互作用)", fontsize=11)

    # 偏相関は数値(CSV/printout)として併せて算出
    rB, rA, rC = rankdata(B), rankdata(A), rankdata(C)
    def partial(x, y, z):
        bx = np.polyfit(z, x, 1); by = np.polyfit(z, y, 1)
        return np.corrcoef(x - np.polyval(bx, z), y - np.polyval(by, z))[0, 1]
    pc_BA = np.corrcoef(rB, rA)[0, 1]; pc_BC = np.corrcoef(rB, rC)[0, 1]
    pcp_BA = partial(rB, rA, rC); pcp_BC = partial(rB, rC, rA)
    pc_Bp = np.corrcoef(rB, rankdata(A * C))[0, 1]

    fig.suptitle(f"GR変化 B = 感度A × 移動C(交互作用)+ 横方向不均質ノイズ床 — 移動が主役・感度がゲイン(全773井, 窓{W}ft)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(OUT_DIR, "fig8_decomposition.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig8] -> {p}")
    print(f"     Spearman  B↔A={pc_BA:.3f} (C統制 {pcp_BA:.3f})  "
          f"B↔C={pc_BC:.3f} (A統制 {pcp_BC:.3f})  B↔(A·C)={pc_Bp:.3f}  gain減衰 k={katt:.3f}")
    return dict(BA=pc_BA, BA_ctrlC=pcp_BA, BC=pc_BC, BC_ctrlA=pcp_BC, B_prod=pc_Bp,
                gain_attenuation_k=katt)


# ════════════════════════════════════════════════════════════════════════
# Fig 9 — 線形(接線)連鎖律 vs 積分(フルカーブ)連鎖律
#   検証クリティックの指摘: 局所接線 GR'(TVT)·ΔTVT は typewell の非線形(鋭さ)を
#   取りこぼし減衰を過大評価する。フルカーブの実差 ΔGR_tw を使うと連鎖律は強まる。
# ════════════════════════════════════════════════════════════════════════
def fig9_integrated(wells, W):
    dgr, dtvt, Plin, Pint = [], [], [], []
    for w in wells:
        md = w["md"]; tvt = w["tvt"]; gr = w["gr"]; pres = w["grpresent"]
        if len(md) <= W:
            continue
        d = gr[W:] - gr[:-W]
        dt = tvt[W:] - tvt[:-W]
        slope = V.tw_slope_at(w, 0.5 * (tvt[W:] + tvt[:-W]))
        g = w["tw_grid"]; gg = w["tw_gr"]
        gint = (np.interp(tvt[W:], g, gg, left=np.nan, right=np.nan)
                - np.interp(tvt[:-W], g, gg, left=np.nan, right=np.nan))
        ok = pres[W:] & pres[:-W] & np.isfinite(slope) & np.isfinite(gint)
        dgr.append(d[ok]); dtvt.append(dt[ok]); Plin.append((slope * dt)[ok]); Pint.append(gint[ok])
    dgr = np.concatenate(dgr); dtvt = np.concatenate(dtvt)
    Plin = np.concatenate(Plin); Pint = np.concatenate(Pint)

    r_t = np.corrcoef(dtvt, dgr)[0, 1]
    r_l = np.corrcoef(Plin, dgr)[0, 1]
    r_i = np.corrcoef(Pint, dgr)[0, 1]
    g_l = np.polyfit(Plin, dgr, 1)[0]
    g_i = np.polyfit(Pint, dgr, 1)[0]

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
    # (a) 連鎖律予測子の強さ(相関)
    labels = ["移動 ΔTVT\n単体", "線形\nGR'(TVT)·ΔTVT", "積分(フルカーブ)\nΔGR_tw"]
    vals = [r_t, r_l, r_i]
    cols = ["#9e9e9e", "#1f77b4", "#d62728"]
    ax[0].bar(labels, vals, color=cols)
    for i, v in enumerate(vals):
        ax[0].text(i, v + 0.008, f"{v:+.3f}", ha="center", fontsize=11)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("corr(予測子, 観測 ΔGR)")
    ax[0].set_title("(a) typewell の『フルカーブ』を使うと連鎖律が強まる\n"
                    "値↔位置は無相関 → 線形 0.24 → 積分 0.37", fontsize=11)

    # (b) 観測 ΔGR vs 積分予測子(ゲイン)
    mm = np.isfinite(Pint) & np.isfinite(dgr)
    x, y = Pint[mm], dgr[mm]
    q = np.percentile(np.abs(x), 99); qy = np.percentile(np.abs(y), 99)
    k = (np.abs(x) < q) & (np.abs(y) < qy)
    ax[1].hexbin(x[k], y[k], gridsize=70, cmap="viridis", norm=LogNorm(), mincnt=1)
    xe = np.quantile(x, np.linspace(0.01, 0.99, 21)); xe = np.unique(xe)
    bc, bm = _binned_median_signed(x, y, xe)
    ax[1].plot(bc, bm, "r-o", lw=2, ms=3, label=f"ビン条件付き平均(ゲイン≈{g_i:.2f})")
    lim = max(abs(xe[0]), abs(xe[-1]))
    ax[1].plot([-lim, lim], [-lim, lim], "w--", lw=1, alpha=0.6, label="連鎖律 y=x(ゲイン1)")
    ax[1].set_xlim(-lim, lim)
    ax[1].set_xlabel("積分連鎖律予測 ΔGR_tw = GR_tw(TVT₂) − GR_tw(TVT₁)")
    ax[1].set_ylabel("観測 ΔGR")
    ax[1].set_title(f"(b) 観測 GR 変化は予測の ~{g_i:.0%}(線形版の {g_l:.0%} より大)\n"
                    "= 減衰の多くは線形近似の人工物", fontsize=11)
    ax[1].legend(fontsize=9, loc="upper left")

    fig.suptitle(f"連鎖律: 局所接線 vs フルカーブ — typewell の非線形(鋭さ)を入れると "
                 f"GR変化↔地層移動 の結びつきは ~1.5倍強い(全773井, 窓{W}ft)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(OUT_DIR, "fig9_integrated_chainrule.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig9] corr ΔTVT={r_t:+.3f} 線形={r_l:+.3f} 積分={r_i:+.3f}  "
          f"gain 線形={g_l:.3f} 積分={g_i:.3f} -> {p}")
    return dict(corr_dtvt=r_t, corr_linear=r_l, corr_integrated=r_i,
                gain_linear=g_l, gain_integrated=g_i)


def _binned_median_signed(x, y, edges):
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    xc, yc = [], []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.sum() >= 100:
            xc.append(np.median(x[sel])); yc.append(np.mean(y[sel]))
    return np.array(xc), np.array(yc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None)
    ap.add_argument("--scale", type=int, default=V.PRIMARY_W)
    args = ap.parse_args()
    W = args.scale
    print(f"=== exp050 3way: A=|GR'| × C=|ΔTVT| → B=|ΔGR| (W={W}) ===")
    wells = V.load_all(args.nwells)
    A, B, C = gather(wells, W)
    print(f"pooled points: {len(A)}")
    floor = fig7_threeway(A, B, C, W)
    stats = fig8_decomp(A, B, C, W, floor)
    istats = fig9_integrated(wells, W)
    pd.DataFrame([{"n_points": len(A), "W": W, "noise_floor": floor, **stats, **istats}]
                 ).to_csv(os.path.join(OUT_DIR, "metrics_3way.csv"), index=False)
    print("done.")


if __name__ == "__main__":
    main()
