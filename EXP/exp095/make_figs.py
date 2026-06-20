"""
exp095 — PF の状態量 pos / Z / TVT の「意味と関係」を図で説明する。

出力(EXP/exp095/):
  fig1_concept_cross_section.png : 概念図。地層断面で pos(地層基準面)/ Z(ビット)/ TVT(差)が何を指すか
  fig2_decomposition.png         : 実データ(230eaaa3)で pos / Z / TVT を3段分解
  fig3_pos_is_smooth.png         : pos が「なめらか」な事実(PSからの偏差オーバーレイ + 773井プールの1ステップΔ標準偏差)
  fig4_pf_construction.png       : PFは「滑らかな pos を外挿 → 既知 Z を引く」で TVT を作る(persistence と比較)

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp095/make_figs.py
"""
from __future__ import annotations

import sys
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  日本語フォント
from matplotlib.patches import FancyArrowPatch

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402

OUT = ROOT / "EXP" / "exp095"
OUT.mkdir(parents=True, exist_ok=True)

WID = "230eaaa3"  # README既定の高dip好例(persistence 25.3ft → PF ~1.9ft)

# 配色
C_POS = "#7b3fa0"   # pos(構造)= 紫
C_Z = "#1f77b4"     # Z(軌道)  = 青
C_TVT = "#111111"   # TVT(対象)= 黒
C_PRED = "#e2231a"  # PF予測    = 赤
C_PERS = "#8a8a8a"  # persistence = 灰
C_EVAL = "#ffedd5"  # 評価ゾーン帯 = うすい橙


# ============================================================ 共通ロード
def load(wid):
    hw, tw = pf.load_well(wid, "train")
    MD = hw["MD"].values.astype(float)
    Z = hw["Z"].values.astype(float)
    TVT = hw["TVT"].values.astype(float)
    TVTin = hw["TVT_input"].values.astype(float)
    pos = TVT + Z
    ev = np.isnan(TVTin)
    ps_idx = int(np.where(~ev)[0][-1])
    return dict(hw=hw, tw=tw, MD=MD, Z=Z, TVT=TVT, TVTin=TVTin,
                pos=pos, ev=ev, ps_idx=ps_idx, ps_md=float(MD[ps_idx]))


# ============================================================ FIG1 概念図
def fig1_concept():
    fig, ax = plt.subplots(figsize=(11, 6.6))
    x = np.linspace(0, 10, 500)

    # 地層基準面 pos(なだらかに dip)。elevation(上が＋)で描く。
    E_datum = -2.0 - 0.22 * x + 0.18 * np.sin(0.7 * x)
    # 平行な地層(基準面の上下に等間隔)
    for k, off in enumerate([2.0, 1.0, 0.0, -1.0, -2.0, -3.0]):
        ax.plot(x, E_datum + off, color="#caa46a", lw=1.0, alpha=0.7, zorder=1)
    # 地層の塗り(縞)
    for off, col in zip([1.0, -1.0, -3.0], ["#f3e6cf", "#eadbb6", "#f3e6cf"]):
        ax.fill_between(x, E_datum + off, E_datum + off - 1.0, color=col, alpha=0.6, zorder=0)

    # 坑井(ビット)Z: 入りで潜って地層を横切り、その後ほぼ地層に沿って水平に進む(微小なステアリング揺れ)
    build = np.clip((x - 0.0) / 4.0, 0, 1)
    E_well = -2.1 - 0.22 * x - 1.7 * build + 0.16 * np.sin(2.3 * x) * (x > 1)
    ax.plot(x, E_well, color=C_Z, lw=3.0, zorder=5, solid_capstyle="round")

    # 基準面を強調(pos)
    ax.plot(x, E_datum, color=C_POS, lw=2.6, zorder=4)

    # 地表
    ax.axhline(0.0, color="#5b8c2a", lw=2.0, zorder=2)
    ax.text(0.1, 0.12, "地表(基準)", color="#3d5e1c", fontsize=10)

    # ---- 注釈する2地点
    def annotate_point(xi, show_z=True):
        ed = -2.0 - 0.22 * xi + 0.18 * np.sin(0.7 * xi)
        bd = np.interp(xi, x, E_well)
        # ビット点
        ax.plot([xi], [bd], "o", color=C_Z, ms=9, zorder=6)
        # TVT = 基準面 → ビット の縦の隔たり(pos - Z)
        ax.add_patch(FancyArrowPatch((xi, ed), (xi, bd), arrowstyle="<->",
                                     mutation_scale=14, color=C_TVT, lw=2.0, zorder=7))
        ax.text(xi + 0.12, (ed + bd) / 2, "TVT\n= pos − Z", color=C_TVT,
                fontsize=11, va="center", fontweight="bold")
        # 基準面の点
        ax.plot([xi], [ed], "s", color=C_POS, ms=8, zorder=6)
        if show_z:
            # Z = 地表 → ビット(既知・実測の縦位置)
            ax.add_patch(FancyArrowPatch((xi - 0.0, 0.0), (xi - 0.0, bd), arrowstyle="-|>",
                                         mutation_scale=12, color=C_Z, lw=1.4,
                                         alpha=0.5, linestyle=(0, (4, 3)), zorder=3))

    annotate_point(2.2)
    annotate_point(7.2, show_z=False)

    # ラベル
    ax.text(9.2, np.interp(9.6, x, E_datum) + 0.12, "地層基準面 = pos\n(地層の縦位置・なめらか)",
            color=C_POS, fontsize=11.5, fontweight="bold", ha="right", va="bottom")
    ax.text(9.7, np.interp(9.7, x, E_well) - 0.25, "坑井(ビット)= Z\n(既知・実測)",
            color=C_Z, fontsize=11.5, fontweight="bold", ha="right", va="top")

    # 関係式ボックス
    txt = ("pos = TVT + Z   ⇔   TVT = pos − Z\n"
           "・Z   … ビットの縦位置(固定座標)= 既知(実測)\n"
           "・TVT … 地層の中でのビットの位置 = 未知(予測対象)\n"
           "・pos … 地層そのものの縦位置(構造)= PFが追う未知量")
    ax.text(0.02, -5.55, txt, fontsize=11.3, family="monospace",
            bbox=dict(boxstyle="round", fc="#f7f7f7", ec="#999"))

    ax.set_title("① pos・Z・TVT は地層断面で何を指すか", fontsize=14, fontweight="bold")
    ax.set_xlabel("坑井に沿った距離(MD のイメージ) →")
    ax.set_ylabel("縦位置(elevation, 上＝浅い)")
    ax.set_xlim(0, 10)
    ax.set_ylim(-6.2, 0.5)
    ax.set_xticks([])
    fig.tight_layout()
    fig.savefig(OUT / "fig1_concept_cross_section.png", dpi=140)
    plt.close(fig)
    print("saved fig1")


# ============================================================ FIG2 実データ分解
def fig2_decomposition(d):
    MD, Z, TVT, pos, ev, ps_md = d["MD"], d["Z"], d["TVT"], d["pos"], d["ev"], d["ps_md"]
    TVTin = d["TVTin"]
    last_tvt = float(TVTin[~ev][-1])
    persist = np.where(ev, last_tvt, TVTin)

    fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    def shade(ax):
        ax.axvspan(ps_md, MD.max(), color=C_EVAL, zorder=0, label="評価ゾーン")
        ax.axvline(ps_md, color="#cc7000", lw=1.2, ls="--")

    # A: pos
    shade(axs[0])
    axs[0].plot(MD, pos, color=C_POS, lw=2.2)
    axs[0].set_ylabel("pos = TVT + Z\n(地層基準面 / 構造)", color=C_POS)
    axs[0].set_title(f"② {WID}: pos / Z / TVT の分解 ", fontsize=13, fontweight="bold")
    rng_pos = pos.max() - pos.min()
    axs[0].text(0.01, 0.92, f"全変動幅 ≈ {rng_pos:.0f} ft(なめらか)", transform=axs[0].transAxes,
                color=C_POS, fontweight="bold", va="top")

    # B: Z
    shade(axs[1])
    axs[1].plot(MD, Z, color=C_Z, lw=2.0)
    axs[1].set_ylabel("Z(ビット縦位置)\n= 既知・実測", color=C_Z)
    rng_z = Z.max() - Z.min()
    axs[1].text(0.01, 0.92, f"全変動幅 ≈ {rng_z:.0f} ft(大きく波打つ・既知)", transform=axs[1].transAxes,
                color=C_Z, fontweight="bold", va="top")

    # C: TVT
    shade(axs[2])
    axs[2].plot(MD[~ev], TVT[~ev], color=C_TVT, lw=2.0, label="TVT(既知 = TVT_input)")
    axs[2].plot(MD[ev], TVT[ev], color=C_TVT, lw=2.0, ls=(0, (1, 1)), label="TVT(評価ゾーンの真値)")
    axs[2].plot(MD[ev], persist[ev], color=C_PERS, lw=2.0, label="persistence(横引き)")
    axs[2].set_ylabel("TVT = pos − Z\n= 予測対象", color=C_TVT)
    axs[2].set_xlabel("MD(測定深度) [ft]")
    rng_tvt = TVT.max() - TVT.min()
    axs[2].text(0.01, 0.92, f"全変動幅 ≈ {rng_tvt:.0f} ft(波打つ・未知)", transform=axs[2].transAxes,
                color=C_TVT, fontweight="bold", va="top")
    axs[2].legend(loc="lower left", fontsize=9, ncol=2)

    for ax in axs:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_decomposition.png", dpi=140)
    plt.close(fig)
    print(f"saved fig2  (range pos={rng_pos:.1f}, Z={rng_z:.1f}, TVT={rng_tvt:.1f})")


# ============================================================ 集計: 1ステップΔの標準偏差(773井プール)
def aggregate_step_std():
    files = sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv")))
    s_pos = s_z = s_tvt = 0.0
    n = 0
    for f in files:
        df = pd.read_csv(f, usecols=["MD", "Z", "TVT"])
        df = df.dropna(subset=["Z", "TVT"])
        if len(df) < 3:
            continue
        z = df["Z"].values.astype(float)
        tvt = df["TVT"].values.astype(float)
        pos = tvt + z
        s_pos += np.sum(np.diff(pos) ** 2)
        s_z += np.sum(np.diff(z) ** 2)
        s_tvt += np.sum(np.diff(tvt) ** 2)
        n += len(df) - 1
    return dict(pos=np.sqrt(s_pos / n), z=np.sqrt(s_z / n), tvt=np.sqrt(s_tvt / n), n=n,
                nwell=len(files))


# ============================================================ FIG3 posはなめらか
def fig3_pos_is_smooth(d, agg):
    MD, Z, TVT, pos, ps_idx, ps_md = d["MD"], d["Z"], d["TVT"], d["pos"], d["ps_idx"], d["ps_md"]
    ev = d["ev"]

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [2.0, 1.0]})

    # 左: PS点からの偏差オーバーレイ
    ax = axs[0]
    ax.axvspan(ps_md, MD.max(), color=C_EVAL, zorder=0, label="評価ゾーン")
    ax.axvline(ps_md, color="#cc7000", lw=1.2, ls="--")
    ax.plot(MD, pos - pos[ps_idx], color=C_POS, lw=2.4, label="Δpos(構造)")
    ax.plot(MD, Z - Z[ps_idx], color=C_Z, lw=1.8, label="ΔZ(軌道・既知)")
    ax.plot(MD, TVT - TVT[ps_idx], color=C_TVT, lw=1.8, label="ΔTVT(対象)")
    ax.axhline(0, color="#bbb", lw=0.8)
    ax.set_title(f"③ {WID}: PS点からの変化量\n(pos だけ ほぼ動かない)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("MD [ft]")
    ax.set_ylabel("PS点からの偏差 [ft]")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.25)

    # 右: 773井プールの1ステップΔ標準偏差
    ax = axs[1]
    labels = ["Δpos\n(構造)", "ΔZ\n(軌道)", "ΔTVT\n(対象)"]
    vals = [agg["pos"], agg["z"], agg["tvt"]]
    cols = [C_POS, C_Z, C_TVT]
    bars = ax.bar(labels, vals, color=cols, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_title(f"1ステップ(≈1ft)あたりの変化の大きさ\n773井プール std(Δ)", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("std(Δ per step) [ft]")
    ratio = agg["z"] / agg["pos"]
    ax.text(0.5, 0.86, f"pos は Z より\n≈ {ratio:.0f} 倍 なめらか", transform=ax.transAxes,
            ha="center", color=C_POS, fontsize=12, fontweight="bold",
            bbox=dict(boxstyle="round", fc="#f3eaf7", ec=C_POS))
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(OUT / "fig3_pos_is_smooth.png", dpi=140)
    plt.close(fig)
    print(f"saved fig3  (step std pos={agg['pos']:.3f}, Z={agg['z']:.3f}, TVT={agg['tvt']:.3f}, ratio={ratio:.1f})")


# ============================================================ FIG4 PFの組み立て
def fig4_pf_construction(d):
    hw, tw = d["hw"], d["tw"]
    MD, Z, TVT, ev = d["MD"], d["Z"], d["TVT"], d["ev"]
    ps_md = d["ps_md"]
    TVTin = d["TVTin"]
    last_tvt = float(TVTin[~ev][-1])

    res = pf.instrumented_pf(hw, tw, n_particles=500, seed=0)
    emd = res["ev_md"]
    ez = res["ev_z"]
    pred = res["pred"]                 # TVT予測(eval)
    p05, p95 = res["p05"], res["p95"]  # TVT帯
    tvt_true_ev = res["tvt_true"]

    # pos 空間へ変換
    pos_pred = pred + ez
    pos_p05, pos_p95 = p05 + ez, p95 + ez
    pos_true_ev = tvt_true_ev + ez
    # 既知側 pos
    kmd = MD[~ev]
    kpos = (TVTin[~ev] + Z[~ev])

    persist = np.full_like(pred, last_tvt)
    rmse_pf = pf.rmse(pred, tvt_true_ev)
    rmse_ps = pf.rmse(persist, tvt_true_ev)

    fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    # 上: pos(滑らかに外挿)
    ax = axs[0]
    ax.axvspan(ps_md, MD.max(), color=C_EVAL, zorder=0, label="評価ゾーン")
    ax.axvline(ps_md, color="#cc7000", lw=1.2, ls="--")
    ax.plot(kmd, kpos, color=C_POS, lw=2.2, label="pos(既知)")
    ax.plot(emd, pos_true_ev, color=C_POS, lw=1.6, ls=(0, (1, 1)), label="pos(真値)")
    ax.fill_between(emd, pos_p05, pos_p95, color=C_PRED, alpha=0.18, label="PF: pos の粒子帯 5–95%")
    ax.plot(emd, pos_pred, color=C_PRED, lw=2.0, label="PF: pos 推定(=dip外挿)")
    ax.set_ylabel("pos = TVT + Z\n(構造)", color=C_POS)
    ax.set_title(f"④ {WID}: PFは「滑らかな pos を外挿 → 既知 Z を引く」で TVT を作る",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9, ncol=2)
    ax.grid(alpha=0.25)

    # 下: TVT(= pos - Z)
    ax = axs[1]
    ax.axvspan(ps_md, MD.max(), color=C_EVAL, zorder=0)
    ax.axvline(ps_md, color="#cc7000", lw=1.2, ls="--")
    ax.plot(MD[~ev], TVT[~ev], color=C_TVT, lw=2.0, label="TVT(既知)")
    ax.plot(emd, tvt_true_ev, color=C_TVT, lw=1.8, ls=(0, (1, 1)), label="TVT(真値)")
    ax.plot(emd, persist, color=C_PERS, lw=2.0, label=f"persistence  RMSE={rmse_ps:.1f}ft")
    ax.fill_between(emd, p05, p95, color=C_PRED, alpha=0.18)
    ax.plot(emd, pred, color=C_PRED, lw=2.0, label=f"PF予測 = pos−Z  RMSE={rmse_pf:.1f}ft")
    ax.set_ylabel("TVT = pos − Z\n(予測対象)", color=C_TVT)
    ax.set_xlabel("MD [ft]")
    ax.legend(loc="best", fontsize=9, ncol=2)
    ax.grid(alpha=0.25)

    # 評価ゾーン(+直前のtail)にズーム。build区間で潰れないよう y も窓内で再スケール。
    x0 = ps_md - 700
    posF, tvtF, mdF = d["pos"], d["TVT"], d["MD"]
    win = mdF >= x0
    axs[0].set_xlim(x0, mdF.max() + 30)
    axs[0].set_ylim(posF[win].min() - 12, posF[win].max() + 12)
    tvt_lo = min(float(tvtF[win].min()), float(persist.min()), float(tvt_true_ev.min()))
    tvt_hi = max(float(tvtF[win].max()), float(persist.max()), float(tvt_true_ev.max()))
    mgn = (tvt_hi - tvt_lo) * 0.12 + 2
    axs[1].set_ylim(tvt_lo - mgn, tvt_hi + mgn)
    axs[1].text(0.01, 0.05, f"persistence は dip を取り逃して {rmse_ps:.0f}ft ずれる。\n"
                            f"PF は『滑らかな pos の外挿 − 既知 Z』で真値を追い {rmse_pf:.1f}ft。",
                transform=axs[1].transAxes, fontsize=10, va="bottom",
                bbox=dict(boxstyle="round", fc="#fffbe6", ec="#cc9900"))

    fig.tight_layout()
    fig.savefig(OUT / "fig4_pf_construction.png", dpi=140)
    plt.close(fig)
    print(f"saved fig4  (RMSE persistence={rmse_ps:.2f}, PF={rmse_pf:.2f})")
    return rmse_ps, rmse_pf


# ============================================================ main
if __name__ == "__main__":
    d = load(WID)
    print(f"well {WID}: n={len(d['MD'])}, eval={int(d['ev'].sum())}, PS_MD={d['ps_md']:.0f}")
    fig1_concept()
    fig2_decomposition(d)
    print("aggregating 773-well step std ...")
    agg = aggregate_step_std()
    print(f"  pooled over {agg['nwell']} wells, {agg['n']} steps")
    fig3_pos_is_smooth(d, agg)
    fig4_pf_construction(d)
    print("DONE")
