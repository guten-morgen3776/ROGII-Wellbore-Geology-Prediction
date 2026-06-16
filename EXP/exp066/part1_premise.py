"""
exp066 / Part1 — 仮説の前提検証 + GR-TVT 関係の『既知性 vs 反転不能(エイリアス)』。

ユーザー仮説の前提: 「近傍井は地質的に似通い、坑道の形も似る。近傍井の GR-TVT 関係はわかるはず」。
本スクリプトはこれを2点で図解する:
  (P1) 前提は正しい: 近接井ほど (a)構造面 Rsurf が一致し (b)GR-層序関係 GR(h) が似る(距離減衰)。
  (P2) だが WHICH には使えない: GR→層序位置 は非単射(エイリアス)。関係が既知でも反転で位置を決められない。

datum-free 座標(Part0):  h = Z − Rsurf,  WHICH=ΔTVT = −(h−h_ps)。GR(h) が GR-TVT 関係の datum-free 版。

出力: fig_p1_premise_decay.png / fig_p2_aliasing.png / metrics_premise.csv
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_cached

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    wells = load_cached()
    cent = np.array([[w["evX"], w["evY"]] for w in wells])
    cent_tree = cKDTree(cent)

    # ─────────────────────────────────────────────────────────────
    # (P1a) 構造面 Rsurf の cross-well 一致 vs XY 距離(点群最近傍, 距離帯別)
    # ─────────────────────────────────────────────────────────────
    Xs, Ys, Rs, Wd = [], [], [], []
    for wi, w in enumerate(wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"])
        idx = np.where(ok)[0][::8]
        Xs.append(w["X"][idx]); Ys.append(w["Y"][idx]); Rs.append(w["Rsurf"][idx])
        Wd.append(np.full(len(idx), wi, np.int32))
    X = np.concatenate(Xs); Y = np.concatenate(Ys); R = np.concatenate(Rs); W = np.concatenate(Wd)
    tree = cKDTree(np.c_[X, Y])
    rng = np.random.RandomState(0); qidx = rng.choice(len(X), 20000, replace=False)
    K = 120
    dd, nn = tree.query(np.c_[X[qidx], Y[qidx]], k=K)
    bands = [(0, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
    band_d = {b: [] for b in bands}
    for r, i in enumerate(qidx):
        wi = W[i]
        seen = set()
        for c in range(1, K):
            j = nn[r, c]
            if W[j] == wi:
                continue
            dist = dd[r, c]
            for b in bands:
                if b[0] <= dist < b[1] and b not in seen:
                    band_d[b].append(abs(R[i] - R[j])); seen.add(b)
        if len(seen) == len(bands):
            continue
    bx = [0.5 * (b[0] + b[1]) for b in bands]
    bmed = [np.median(band_d[b]) if len(band_d[b]) > 30 else np.nan for b in bands]
    bp90 = [np.percentile(band_d[b], 90) if len(band_d[b]) > 30 else np.nan for b in bands]

    # ─────────────────────────────────────────────────────────────
    # (P1b) typewell GR(TVT) 関係の井間類似度 vs XY 距離(datum を NCC ラグで整合)
    #   typewell = まさに「GR-TVT 関係」。datum シフトを当てて重なり区間の相関を測る。
    # ─────────────────────────────────────────────────────────────
    RES = 0.5
    twc = []  # (gr_on_grid, tvt0) 各 typewell を共通刻みに
    for w in wells:
        g = w["tw_grid"]; gr = w["tw_gr"]
        twc.append((gr, g[0]))

    def tw_similarity(i, j, max_lag=120):
        gi, t0i = twc[i]; gj, t0j = twc[j]
        if len(gi) < 80 or len(gj) < 80:
            return np.nan
        gi = (gi - gi.mean()); gj = (gj - gj.mean())
        best = -2.0
        # j を整数ラグ(0.5ft単位)でずらし重なり≥200点で相関最大
        for lag in range(-max_lag, max_lag + 1, 2):
            if lag >= 0:
                a = gi[lag:]; b = gj[:len(a)]
            else:
                b = gj[-lag:]; a = gi[:len(b)]
            n = min(len(a), len(b))
            if n < 200:
                continue
            a = a[:n]; b = b[:n]
            sa, sb = a.std(), b.std()
            if sa < 1e-6 or sb < 1e-6:
                continue
            c = float(np.mean(a * b) / (sa * sb))
            if c > best:
                best = c
        return best if best > -1.9 else np.nan

    pair_dist, pair_corr = [], []
    for wi, w in enumerate(wells):
        _, ii = cent_tree.query(cent[wi], k=10)
        for j in np.atleast_1d(ii):
            if j <= wi:
                continue
            c = tw_similarity(wi, j)
            if not np.isfinite(c):
                continue
            d = np.hypot(cent[wi, 0] - cent[j, 0], cent[wi, 1] - cent[j, 1])
            pair_dist.append(d); pair_corr.append(c)
    pair_dist = np.array(pair_dist); pair_corr = np.array(pair_corr)
    cb = [(0, 500), (500, 1500), (1500, 3000), (3000, 6000), (6000, 12000), (12000, 1e9)]
    cbx = [np.median(pair_dist[(pair_dist >= lo) & (pair_dist < hi)]) if ((pair_dist >= lo) & (pair_dist < hi)).sum() else np.nan for lo, hi in cb]
    cbc = [np.nanmedian(pair_corr[(pair_dist >= lo) & (pair_dist < hi)]) if ((pair_dist >= lo) & (pair_dist < hi)).sum() else np.nan for lo, hi in cb]

    # ── Figure P1 ──
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    ax[0].plot(bx, bmed, "o-", color="#1f77b4", label="median |ΔRsurf|")
    ax[0].plot(bx, bp90, "s--", color="#9ecae1", label="p90 |ΔRsurf|")
    ax[0].set_xscale("log"); ax[0].set_xlabel("井間 XY 距離 [ft](log)")
    ax[0].set_ylabel("構造面の食い違い |ΔRsurf| [ft]")
    ax[0].set_title("(a) 近接井ほど構造面が一致\n=『地質的に似通う』前提は正しい", fontsize=11)
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

    ax[1].plot(cbx, cbc, "o-", color="#2ca02c")
    ax[1].set_xscale("log"); ax[1].set_xlabel("井間 XY 距離 [ft](log)")
    ax[1].set_ylabel("typewell GR(TVT) 関係の井間相関(datum整合後)")
    ax[1].set_ylim(0, 1.0)
    ax[1].set_title("(b) GR-TVT 関係(typewell)はフィールド全体で広く類似 r≈0.55\n=『近傍 GR-TVT 関係はわかる』前提は正しいが、同じ署名で近接ほど鋭くはならない", fontsize=10.5)
    ax[1].grid(alpha=0.3); ax[1].axhline(0, color="k", lw=0.5)

    # (c) 構造レベル Rsurf の空間地図(滑らかさ)
    wm = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
    sc = ax[2].scatter(cent[:, 0], cent[:, 1], c=wm, s=14, cmap="Spectral", alpha=0.85)
    ax[2].set_xlabel("X [ft]"); ax[2].set_ylabel("Y [ft]")
    ax[2].set_title("(c) 構造面レベル Rsurf の空間分布\n=滑らかに変化(空間内挿が効く根拠)", fontsize=11)
    ax[2].set_aspect("equal", "datalim"); fig.colorbar(sc, ax=ax[2], label="median Rsurf [ft]")
    fig.suptitle("Part1: 仮説の前提検証 — 近傍井は構造も GR-TVT 関係も似ている(距離減衰)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p1 = os.path.join(HERE, "fig_p1_premise_decay.png")
    fig.savefig(p1, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[P1] -> {p1}")

    # ─────────────────────────────────────────────────────────────
    # (P2) GR→層序位置 の非単射(エイリアス): 関係が既知でも反転で位置を決められない
    # ─────────────────────────────────────────────────────────────
    GRv, ETAv = [], []
    for w in wells:
        ok = np.isfinite(w["gr"]) & np.isfinite(w["h"])
        if ok.sum() < 200:
            continue
        eta = w["h"][ok] - np.nanmedian(w["h"][ok])
        m = np.abs(eta) < 40
        GRv.append(w["gr"][ok][m]); ETAv.append(eta[m])
    GRv = np.concatenate(GRv); ETAv = np.concatenate(ETAv)
    # 近傍曲線で各点 η を予測(leave-one-well-out)した値 vs 真 η(=反転テスト)
    pred_eta, true_eta = [], []
    for wi, w in enumerate(wells):
        _, ii = cent_tree.query(cent[wi], k=20); nbrs = [j for j in np.atleast_1d(ii) if j != wi][:16]
        NG, NE = [], []
        for j in nbrs:
            ok = np.isfinite(wells[j]["gr"]) & np.isfinite(wells[j]["h"])
            NG.append(wells[j]["gr"][ok]); NE.append(wells[j]["h"][ok] - np.nanmedian(wells[j]["h"][ok]))
        NG = np.concatenate(NG); NE = np.concatenate(NE)
        edges = np.unique(np.quantile(NG, np.linspace(0, 1, 25)))
        cen = 0.5 * (edges[:-1] + edges[1:])
        val = np.array([np.median(NE[(NG >= edges[i]) & (NG <= edges[i + 1])])
                        if ((NG >= edges[i]) & (NG <= edges[i + 1])).sum() > 15 else np.nan
                        for i in range(len(cen))])
        g = np.isfinite(val)
        if g.sum() < 5:
            continue
        ok = w["eval_mask"] & np.isfinite(w["gr"]) & np.isfinite(w["h"])
        pred_eta.append(np.interp(w["gr"][ok], cen[g], val[g]))
        true_eta.append(w["h"][ok] - np.nanmedian(w["h"][ok]))
    pred_eta = np.concatenate(pred_eta); true_eta = np.concatenate(true_eta)
    inv_corr = np.corrcoef(pred_eta, true_eta)[0, 1]

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.8))
    keep = (np.abs(ETAv) < 35)
    hb = ax[0].hexbin(GRv[keep], ETAv[keep], gridsize=70, cmap="magma", norm=LogNorm(), mincnt=1)
    ax[0].set_xlabel("GR [API]"); ax[0].set_ylabel("相対層序高 η = h − median(h) [ft]")
    ax[0].set_title("(a) GR ↔ 層序位置 は『縦に潰れた雲』\n=同じ GR が複数の位置に対応(非単射=エイリアス)", fontsize=11)
    fig.colorbar(hb, ax=ax[0], label="点数(log)")
    mm = np.isfinite(pred_eta) & np.isfinite(true_eta)
    s = np.random.RandomState(1).choice(np.where(mm)[0], min(40000, mm.sum()), replace=False)
    ax[1].hexbin(pred_eta[s], true_eta[s], gridsize=60, cmap="viridis", norm=LogNorm(), mincnt=1)
    ax[1].plot([-30, 30], [-30, 30], "w--", lw=1)
    ax[1].set_xlim(-30, 30); ax[1].set_ylim(-35, 35)
    ax[1].set_xlabel("近傍 GR-TVT 関係で予測した η̂"); ax[1].set_ylabel("真の η")
    ax[1].set_title(f"(b) 既知の近傍 GR-TVT 関係で位置を反転 → corr={inv_corr:+.3f}\n=関係は既知でも WHICH を決められない", fontsize=11)
    fig.suptitle("Part2 核心: GR-TVT 関係は『既知・近傍と類似』でも、GR→位置 が非単射ゆえ WHICH に効かない", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p2 = os.path.join(HERE, "fig_p2_aliasing.png")
    fig.savefig(p2, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[P2] inversion corr(η̂,η)={inv_corr:+.4f} -> {p2}")

    pd.DataFrame(dict(band_center=bx, rsurf_median=bmed, rsurf_p90=bp90)).to_csv(
        os.path.join(HERE, "metrics_premise.csv"), index=False)
    pd.DataFrame(dict(dist=cbx, gr_curve_corr=cbc)).to_csv(
        os.path.join(HERE, "metrics_grcurve_decay.csv"), index=False)
    print(f"[done] GR(η) curve corr <500ft={cbc[0]:.3f}  >12kft={cbc[-1]:.3f}  inversion corr={inv_corr:+.4f}")


if __name__ == "__main__":
    main()
