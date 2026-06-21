"""
exp101 — GR と pos(= TVT + Z)の関係の可視化(exp050 の GR↔TVT 解析の pos 版)。

動機(ユーザー):
  これまでの GR 系の試みは全て「GR → TVT 回帰」に繋げようとしていた。だが PF は TVT でなく
  **変化の小さい pos(= TVT + Z)** を運動モデルで追い、GR で **dip を補正** することで弱い GR を
  活用していた。従って見るべきは「GR と TVT変化」でなく「GR と pos変化」の関係である。
  exp050 が GR↔TVT を解析したのと同様の方法で GR↔pos を解析する。

中心の物理(exp050 との違い):
  地質(typewell GR)は **TVT で索引** される(pos ではない)。forward model は
        GR_h(MD) = GR_tw( TVT(MD) ) = GR_tw( pos(MD) - Z(MD) )
  ⇒ chain rule:  dGR/dMD = GR_tw'(TVT) * (dpos/dMD - dZ/dMD)
  Z は **既知**。よって GR の変化は dpos でなく dTVT = dpos - dZ に応答する。

本スクリプトは train 773 井(TVT 真値が全行ある)で GR↔pos を多角的に実測する。
出力: EXP/exp101/fig*.png と metrics_*.csv。

使い方:  python3 EXP/exp101/analyze_gr_pos.py [--nwells N]
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _pos_data as D  # noqa: E402

OUT = HERE
SCALES = [4, 8, 16, 32, 64]
PRIMARY_W = 8

C_POS = "#7b3fa0"   # pos = 紫
C_Z = "#1f77b4"     # Z   = 青
C_TVT = "#111111"   # TVT = 黒
C_GR = "#2ca02c"    # GR  = 緑
C_PRED = "#e2231a"  # 予測 = 赤


def _corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ════════════════════════════════════════════════════════════════════════
# Fig 1 — setup: 地質は TVT で索引され、GR は pos−Z を見る
# ════════════════════════════════════════════════════════════════════════
def fig1_setup(wells):
    # 高 dip の好例井(なければ pos 変動が大きい井)
    pick = None
    for w in wells:
        if w["sid"] == "230eaaa3":
            pick = w
            break
    if pick is None:
        pick = max(wells, key=lambda w: np.ptp(w["pos"][w["ev"]]) if w["ev"].any() else 0)
    w = pick
    md, Z, tvt, pos, ev = w["md"], w["Z"], w["tvt"], w["pos"], w["ev"]
    gr, pres = w["gr"], w["grpresent"]
    ps_md = md[w["ps_idx"]]

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.0, 1.0], hspace=0.35, wspace=0.25)

    # 左: pos / Z / TVT の分解(評価ゾーン帯)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    for ax in (ax0, ax1, ax2):
        ax.axvspan(ps_md, md.max(), color="#ffedd5", zorder=0)
        ax.axvline(ps_md, color="#cc7000", lw=1.0, ls="--")
        ax.grid(alpha=0.25)
    ax0.plot(md, pos, color=C_POS, lw=2.0)
    ax0.set_ylabel("pos = TVT+Z\n(構造・追う量)", color=C_POS)
    ax0.set_title(f"① {w['sid']}: 地質は TVT で索引、GR は pos−Z を読む", fontsize=12.5, fontweight="bold")
    ax1.plot(md, Z, color=C_Z, lw=1.6)
    ax1.set_ylabel("Z(ビット)\n= 既知", color=C_Z)
    ax2.plot(md, np.where(pres, gr, np.nan), color=C_GR, lw=0.7)
    ax2.set_ylabel("GR(観測)", color=C_GR)
    ax2.set_xlabel("MD [ft]")

    # 右上: typewell GR(TVT) 曲線 + 感度
    axt = fig.add_subplot(gs[0:2, 1])
    g = w["tw_grid"]; gg = w["tw_gr"]; sl = np.abs(w["tw_slope"])
    axt.plot(gg, g, color="#333333", lw=1.4)
    axt.invert_yaxis()
    axt.set_xlabel("typewell GR"); axt.set_ylabel("TVT [ft](地質の縦座標)")
    axt.set_title("地質テンプレート GR_tw(TVT)\n(TVT で索引)", fontsize=11)
    axt.grid(alpha=0.25)

    # 右下: 連鎖律の式(テキスト)
    axe = fig.add_subplot(gs[2, 1])
    axe.axis("off")
    txt = ("forward model:\n"
           "  GR_h(MD) = GR_tw( TVT )\n"
           "           = GR_tw( pos − Z )\n\n"
           "chain rule:\n"
           "  ΔGR = GR_tw'(TVT) · ΔTVT\n"
           "      = GR_tw'(TVT) · (Δpos − ΔZ)")
    axe.text(0.0, 0.97, txt, fontsize=11.0, family="monospace", va="top",
             bbox=dict(boxstyle="round", fc="#f7f7f7", ec="#999"))
    axe.text(0.0, 0.30, "Z は既知 ⇒ GR の変化は Δpos でなく\nΔTVT = Δpos − ΔZ に応答する",
             fontsize=10.8, va="top", color="#7a2a2a")

    fig.suptitle("GR↔pos を見るための土台: 地質は TVT で索引され、GR は『pos − 既知Z』を読む",
                 fontsize=13, y=0.99)
    p = os.path.join(OUT, "fig1_setup.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig1] -> {p}")


# ════════════════════════════════════════════════════════════════════════
# Fig 2 — 評価ゾーンの regime: Δpos ≈ ΔZ, ΔTVT は小さな残差
# ════════════════════════════════════════════════════════════════════════
def fig2_regime(wells):
    P8 = D.pool(wells, PRIMARY_W, eval_only=True)
    dpos, dz, dtvt = P8["dpos"], P8["dz"], P8["dtvt"]
    r_posz = _corr(dpos, dz)

    # スケール別の |Δ| 中央値
    rows = []
    for W in SCALES:
        P = D.pool(wells, W, eval_only=True, keys=("dpos", "dz", "dtvt"))
        rows.append(dict(W=W,
                         dpos=np.median(np.abs(P["dpos"])),
                         dz=np.median(np.abs(P["dz"])),
                         dtvt=np.median(np.abs(P["dtvt"])),
                         corr_posz=_corr(P["dpos"], P["dz"])))
    dfm = pd.DataFrame(rows)
    dfm.to_csv(os.path.join(OUT, "metrics_regime.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    # 左: Δpos vs ΔZ hexbin
    q = np.percentile(np.abs(np.concatenate([dpos, dz])), 99)
    keep = (np.abs(dpos) < q) & (np.abs(dz) < q)
    hb = ax[0].hexbin(dz[keep], dpos[keep], gridsize=70, cmap="magma", norm=LogNorm(), mincnt=1)
    lim = q
    ax[0].plot([-lim, lim], [-lim, lim], "w--", lw=1.2, label="Δpos = ΔZ(層に完全追従)")
    ax[0].set_xlabel(f"ΔZ(既知, 窓{PRIMARY_W}ft)[ft]")
    ax[0].set_ylabel(f"Δpos(構造)[ft]")
    ax[0].set_title(f"評価ゾーン: ビットは dip を追う → Δpos ≈ ΔZ\n相関 r={r_posz:+.2f}",
                    fontsize=12)
    ax[0].legend(loc="upper left", fontsize=9)
    fig.colorbar(hb, ax=ax[0], label="点数(log)")

    # 右: |Δ| 中央値 vs スケール
    ax[1].plot(dfm["W"], dfm["dpos"], "o-", color=C_POS, label="|Δpos|(構造)")
    ax[1].plot(dfm["W"], dfm["dz"], "s-", color=C_Z, label="|ΔZ|(既知)")
    ax[1].plot(dfm["W"], dfm["dtvt"], "^-", color=C_TVT, label="|ΔTVT|=|Δpos−ΔZ|(GRが見る残差)")
    ax[1].set_xscale("log"); ax[1].set_xlabel("窓 W [ft](log)")
    ax[1].set_ylabel("|Δ| の中央値 [ft]")
    ax[1].set_title("ΔTVT(GR が応答する量)は Δpos・ΔZ より\nずっと小さい残差 → GR 変化は dip にほぼ盲目",
                    fontsize=12)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

    fig.suptitle("評価ゾーンの regime: 坑井は層に沿い Δpos≈ΔZ。GR が見るのは小さな残差 ΔTVT=Δpos−ΔZ だけ",
                 fontsize=12.5, y=1.00)
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_regime.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig2] corr(dpos,dz)={r_posz:+.3f} -> {p}")
    return r_posz


# ════════════════════════════════════════════════════════════════════════
# Fig 3 — 決定的検定: 観測 ΔGR は Δpos でなく ΔTVT=Δpos−ΔZ に応答する
# ════════════════════════════════════════════════════════════════════════
def fig3_predictor_test(wells):
    P = D.pool(wells, PRIMARY_W, eval_only=True)
    dgr = P["dgr"]; dpos = P["dpos"]; dz = P["dz"]; dtvt = P["dtvt"]; sl = P["slope_true"]
    preds = {
        "GR'·ΔTVT\n(exp050連鎖律)": sl * dtvt,
        "GR'·(Δpos−ΔZ)\n(=同上)": sl * (dpos - dz),
        "GR'·Δpos\n(ΔZを落とす)": sl * dpos,
        "−GR'·ΔZ\n(既知Z掃引)": -sl * dz,
        "生 Δpos": dpos,
        "生 ΔTVT": dtvt,
    }
    corrs = {k: _corr(dgr, v) for k, v in preds.items()}
    pd.DataFrame([{"predictor": k.replace("\n", " "), "corr_with_dGR": v}
                 for k, v in corrs.items()]).to_csv(
        os.path.join(OUT, "metrics_predictors.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    # 左: バー
    names = list(corrs.keys()); vals = [corrs[k] for k in names]
    cols = [C_TVT, C_TVT, C_PRED, C_Z, "#999", "#999"]
    bars = ax[0].barh(range(len(names)), vals, color=cols, alpha=0.85)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=9.5)
    ax[0].invert_yaxis()
    ax[0].axvline(0, color="k", lw=0.8)
    for b, v in zip(bars, vals):
        ax[0].text(v + (0.003 if v >= 0 else -0.003), b.get_y() + b.get_height() / 2,
                   f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=9.5)
    ax[0].set_xlabel("観測 ΔGR との相関")
    ax[0].set_title("ΔGR は ΔTVT=Δpos−ΔZ に応答(0.13)。\nΔZ を落とすと 1/4 に(0.03)=Δpos単体では効かない",
                    fontsize=11.5)

    # 右: hexbin 観測ΔGR vs GR'·(Δpos−ΔZ) + 条件付き平均
    x = sl * (dpos - dz); y = dgr
    mm = np.isfinite(x) & np.isfinite(y)
    x, y = x[mm], y[mm]
    qx = np.percentile(np.abs(x), 99); qy = np.percentile(np.abs(y), 99)
    keep = (np.abs(x) < qx) & (np.abs(y) < qy)
    hb = ax[1].hexbin(x[keep], y[keep], gridsize=70, cmap="viridis", norm=LogNorm(), mincnt=1)
    xe = np.unique(np.quantile(x[keep], np.linspace(0.02, 0.98, 19)))
    bc, bm = [], []
    for lo, hi in zip(xe[:-1], xe[1:]):
        s = (x >= lo) & (x < hi)
        if s.sum() > 200:
            bc.append(0.5 * (lo + hi)); bm.append(np.mean(y[s]))
    ax[1].plot(bc, bm, "o-", color=C_PRED, lw=2, ms=4, label="ビン条件付き平均")
    ax[1].axhline(0, color="k", lw=0.5); ax[1].axvline(0, color="k", lw=0.5)
    ax[1].set_xlabel("予測 ΔGR = GR'(TVT)·(Δpos−ΔZ)")
    ax[1].set_ylabel(f"観測 ΔGR(窓{PRIMARY_W}ft)")
    ax[1].set_title(f"r = {corrs[list(corrs.keys())[1]]:+.3f}: pos は『ΔZ を引いた後』で\nだけ GR と繋がる(=GR↔TVTと同一情報)",
                    fontsize=11.5)
    ax[1].legend(fontsize=9, loc="upper left")
    fig.colorbar(hb, ax=ax[1], label="点数(log)")

    fig.suptitle("決定的検定: GR の『変化』は Δpos でなく ΔTVT=Δpos−ΔZ に応答する(既知 ΔZ を必ず使う)",
                 fontsize=12.5, y=1.00)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_predictor_test.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig3] corr(dGR, GR'*dTVT)={corrs[names[0]]:+.3f}  GR'*dpos={corrs[names[2]]:+.3f} -> {p}")
    return corrs


# ════════════════════════════════════════════════════════════════════════
# Fig 4 — oracle vs operational: 連鎖律は『今いる位置を知る時』だけ(循環)
# ════════════════════════════════════════════════════════════════════════
def fig4_oracle_vs_operational(wells):
    rows = []
    for W in SCALES:
        P = D.pool(wells, W, eval_only=True)
        dgr = P["dgr"]; dtvt = P["dtvt"]
        c_true = _corr(dgr, P["slope_true"] * dtvt)
        c_pers = _corr(dgr, P["slope_pers"] * dtvt)
        rows.append(dict(W=W, corr_true=c_true, corr_pers=c_pers))
    dfo = pd.DataFrame(rows)
    dfo.to_csv(os.path.join(OUT, "metrics_oracle_operational.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(dfo["W"], dfo["corr_true"], "o-", color=C_TVT, lw=2,
            label="oracle: 感度を真TVTで評価")
    ax.plot(dfo["W"], dfo["corr_pers"], "s-", color=C_PRED, lw=2,
            label="operational: 感度を persistence位置で評価")
    ax.axhline(0, color="k", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("窓 W [ft](log)")
    ax.set_ylabel("corr( GR'·ΔTVT , 観測ΔGR )")
    ax.set_title("連鎖律の弱い信号(真位置で0.1台)も、運用で使える\n"
                 "persistence位置で測ると≈0に崩壊(向きを読むには予測対象=今いるTVTが要る=循環)",
                 fontsize=11.5)
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "fig4_oracle_vs_operational.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig4] -> {p}\n{dfo.to_string(index=False)}")
    return dfo


# ════════════════════════════════════════════════════════════════════════
# Fig 5 — 本当の GR↔pos: 既知 Z 掃引による『level 登録(registration)』
# ════════════════════════════════════════════════════════════════════════
def _registration_landscape(wells, off_grid):
    """各井 評価ゾーン全体で pos オフセットを掃引した GR misfit。
    返り値: 正規化平均カーブ, floor(真オフセット misfit), dominance, argmin誤差。"""
    ci = int(np.argmin(np.abs(off_grid)))
    curves, floor, dom, argerr = [], [], [], []
    for w in wells:
        ev = w["ev"] & w["grpresent"]; idx = np.where(ev)[0]
        if len(idx) < 200:
            continue
        Z = w["Z"][idx]; pos = w["pos"][idx]; grobs = w["gr"][idx]
        tvt_base = pos - Z
        c = np.full(len(off_grid), np.nan)
        for k, d in enumerate(off_grid):
            gp = D.tw_gr_at(w, tvt_base + d)
            m = np.isfinite(gp)
            if m.sum() < 100:
                continue
            c[k] = np.sqrt(np.mean((gp[m] - grobs[m]) ** 2))
        if not np.isfinite(c[ci]):
            continue
        truem = c[ci]
        mask = np.abs(off_grid - off_grid[ci]) > 8
        decoy = np.nanmin(c[mask]) if np.isfinite(c[mask]).any() else np.nan
        curves.append(c); floor.append(truem)
        dom.append(decoy / truem if truem > 0 else np.nan)
        argerr.append(off_grid[np.nanargmin(c)] - off_grid[ci])
    curves = np.array(curves)
    norm = np.nanmean(curves - np.nanmin(curves, axis=1, keepdims=True), axis=0)
    return dict(curve=norm, floor=np.array(floor), dom=np.array(dom),
                argerr=np.array(argerr), ci=ci)


def fig5_registration(wells):
    off = np.arange(-120, 120.5, 1.0)
    R = _registration_landscape(wells, off)
    floor = np.nanmedian(R["floor"]); dom = np.nanmedian(R["dom"])
    within2 = np.mean(np.abs(R["argerr"]) <= 2); within8 = np.mean(np.abs(R["argerr"]) <= 8)
    pd.DataFrame([{"floor_GR_median": floor, "dominance_median": dom,
                   "argmin_within_2ft": within2, "argmin_within_8ft": within8}]).to_csv(
        os.path.join(OUT, "metrics_registration.csv"), index=False)

    # 例井: 既知 Z 掃引が観測 GR を再現する様子
    ex = None
    for w in wells:
        if w["sid"] == "230eaaa3":
            ex = w; break
    if ex is None:
        ex = wells[0]
    ev = ex["ev"] & ex["grpresent"]; idx = np.where(ev)[0]
    mde = ex["md"][idx]; Ze = ex["Z"][idx]; pose = ex["pos"][idx]; gro = ex["gr"][idx]
    gpred = D.tw_gr_at(ex, pose - Ze)

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.24)

    # (a) 例井: 観測 GR vs 既知Z掃引で作る予測 GR
    axa = fig.add_subplot(gs[0, :])
    axa.plot(mde, gro, color=C_GR, lw=0.9, label="観測 GR_h")
    axa.plot(mde, gpred, color=C_PRED, lw=1.2, alpha=0.85,
             label="GR_tw(pos_true − 既知Z)(構造を真値に置いた予測)")
    axa.set_xlabel("MD [ft]"); axa.set_ylabel("GR")
    rr = _corr(gro, gpred)
    axa.set_title(f"{ex['sid']}: 既知 Z が typewell を掃引 → 観測 GR を再現(r={rr:+.2f})。"
                  f" 構造 pos を正しく置くと GR が合う = registration",
                  fontsize=11.5)
    axa.legend(fontsize=9, loc="upper right")
    axa.grid(alpha=0.25)

    # (b) オフセット掃引 misfit landscape(773井 正規化平均)
    axb = fig.add_subplot(gs[1, 0])
    axb.plot(off, R["curve"], color=C_POS, lw=2)
    axb.axvline(0, color="k", ls="--", lw=1, label="真オフセット")
    axb.set_xlabel("pos オフセット誤差 [ft]")
    axb.set_ylabel("GR misfit の上昇 [GR]")
    axb.set_title(f"773井平均の misfit landscape\nfloor={floor:.1f}GR, dominance(decoy/true)={dom:.2f}(≈1=aliased)",
                  fontsize=11)
    axb.legend(fontsize=9); axb.grid(alpha=0.25)

    # (c) argmin オフセット回収のヒスト
    axc = fig.add_subplot(gs[1, 1])
    axc.hist(np.clip(R["argerr"], -30, 30), bins=41, color=C_POS, alpha=0.8)
    axc.axvline(0, color="k", ls="--", lw=1)
    axc.set_xlabel("GR最小点のオフセット誤差 [ft]")
    axc.set_ylabel("井数")
    axc.set_title(f"全評価ゾーン登録: 真オフセット±2ft 以内 {within2:.0%}\n"
                  f"(既知Z+真dip 前提の oracle。floor/dominance が aliasing 壁)",
                  fontsize=11)
    axc.grid(alpha=0.25)

    fig.suptitle("本当の GR↔pos は『変化』でなく『level 登録』: 既知 Z が typewell を掃引し、観測 GR が pos の絶対位置を拘束する",
                 fontsize=12.5, y=1.00)
    p = os.path.join(OUT, "fig5_registration.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig5] floor={floor:.2f} dom={dom:.3f} within2ft={within2:.2%} -> {p}")
    return floor, dom, within2


# ════════════════════════════════════════════════════════════════════════
# Fig 6 — per-step は盲目 / cumulative は offset も dip も拘束(identifiability)
# ════════════════════════════════════════════════════════════════════════
def fig6_identifiability(wells):
    OFFP = np.linspace(-20, 20, 41)
    DIPEND = np.linspace(-20, 20, 41)
    DIPRATE = 0.01            # dip-grip 検定で与える一定 dip 率 [ft/ft]
    SEG_L = [50, 100, 200, 400, 800, 1600]   # セグメント長 [ft]
    mo, md_ = [], []
    dip_rise = {L: [] for L in SEG_L}        # 各セグメント長での dip 摂動 misfit 上昇
    for w in wells:
        ev = w["ev"] & w["grpresent"]; idx = np.where(ev)[0]
        if len(idx) < 60:
            continue
        mdv = w["md"][idx]; Z = w["Z"][idx]; pos = w["pos"][idx]; gro = w["gr"][idx]
        span = mdv.max() - mdv.min()
        if span < 30:
            continue
        mdc = mdv - mdv.mean()
        tvt_base = pos - Z
        gb = D.tw_gr_at(w, tvt_base); ok = np.isfinite(gb)
        if ok.sum() < 50:
            continue
        # (a) 全評価ゾーンでの offset / dip 摂動カーブ
        co = [np.sqrt(np.mean((D.tw_gr_at(w, tvt_base + d)[ok] - gro[ok]) ** 2)) for d in OFFP]
        cd = [np.sqrt(np.mean((D.tw_gr_at(w, tvt_base + (e / (span / 2.0)) * mdc)[ok] - gro[ok]) ** 2))
              for e in DIPEND]
        mo.append(np.array(co)); md_.append(np.array(cd))
        # (b) dip-grip vs セグメント長: 一定 dip率 DIPRATE を与えた時の misfit 上昇
        n = len(idx)
        for L in SEG_L:
            wlen = int(L)
            if n <= wlen + 2:
                continue
            # セグメント中心で dip 摂動(中心は不動、端で ±DIPRATE*L/2)
            starts = range(0, n - wlen, max(1, wlen // 2))
            rises = []
            for s0 in starts:
                sl = slice(s0, s0 + wlen)
                oks = ok[sl]
                if oks.sum() < 30:
                    continue
                mloc = mdv[sl] - mdv[sl].mean()
                base = np.sqrt(np.mean((gb[sl][oks] - gro[sl][oks]) ** 2))
                pert = D.tw_gr_at(w, (tvt_base[sl] + DIPRATE * mloc))[oks]
                pm = np.sqrt(np.mean((pert - gro[sl][oks]) ** 2))
                rises.append(pm - base)
            if rises:
                dip_rise[L].append(np.mean(rises))
    mo = np.array(mo); md_ = np.array(md_)
    no = np.nanmean(mo - mo.min(axis=1, keepdims=True), axis=0)
    nd = np.nanmean(md_ - md_.min(axis=1, keepdims=True), axis=0)
    dip_curve = [np.nanmean(dip_rise[L]) if dip_rise[L] else np.nan for L in SEG_L]

    # per-step (W=8) の連鎖律相関(参照: 微分は盲目)
    P8 = D.pool(wells, 8, eval_only=True)
    c_step_pos = _corr(P8["dgr"], P8["slope_true"] * P8["dpos"])
    pd.DataFrame({"seg_L_ft": SEG_L, "dip_misfit_rise_GR": dip_curve}).to_csv(
        os.path.join(OUT, "metrics_dipgrip.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].plot(OFFP, no, "o-", color=C_POS, ms=3, label="pos オフセットを動かす")
    ax[0].plot(DIPEND, nd, "s-", color=C_PRED, ms=3, label="pos dip(端変位)を動かす")
    ax[0].set_xlabel("真値からの摂動 [ft]")
    ax[0].set_ylabel("GR misfit の上昇 [GR]")
    ax[0].set_title("cumulative(評価ゾーン全体)では GR は\noffset も dip も鋭く拘束する", fontsize=11.5)
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

    # 右: dip-grip はセグメント長とともに育つ(=cumulative)
    ax[1].plot(SEG_L, dip_curve, "o-", color=C_PRED, lw=2)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("セグメント長 L [ft](log)")
    ax[1].set_ylabel(f"一定dip率 {DIPRATE}ft/ft での GR misfit 上昇 [GR]")
    ax[1].set_title(f"dip への拘束は『長い区間を積み上げて』初めて生まれる\n"
                    f"(per-step ΔGR↔GR'·Δpos の相関は {c_step_pos:+.3f} ≒ 盲目)",
                    fontsize=11.5)
    ax[1].grid(alpha=0.3, which="both")
    ax[1].axhline(0, color="k", lw=0.6)

    fig.suptitle("identifiability: GR は per-step では dip に盲目。offset も dip も『区間全体の登録』でだけ拘束(dip は創発)",
                 fontsize=12, y=1.00)
    fig.tight_layout()
    p = os.path.join(OUT, "fig6_identifiability.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    np.savez(os.path.join(OUT, "ident_curves.npz"), OFFP=OFFP, DIPEND=DIPEND, no=no, nd=nd,
             seg_L=SEG_L, dip_curve=dip_curve)
    print(f"  [fig6] c_step_pos={c_step_pos:+.3f}  dip_rise(L)={[round(float(x),2) for x in dip_curve]} -> {p}")


# ════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None)
    args = ap.parse_args()

    print("=== exp101: GR↔pos 解析 ===")
    wells = D.load_all(args.nwells)
    if not wells:
        print("no wells"); return

    print("[fig1] setup …");               fig1_setup(wells)
    print("[fig2] 評価ゾーン regime …");     r_posz = fig2_regime(wells)
    print("[fig3] 決定的予測子検定 …");      corrs = fig3_predictor_test(wells)
    print("[fig4] oracle vs operational …"); dfo = fig4_oracle_vs_operational(wells)
    print("[fig5] level registration …");   floor, dom, w2 = fig5_registration(wells)
    print("[fig6] identifiability …");       fig6_identifiability(wells)

    names = list(corrs.keys())
    pd.DataFrame([{
        "n_wells": len(wells),
        "corr_dpos_dz": r_posz,
        "corr_dGR_GRslope_dTVT": corrs[names[0]],
        "corr_dGR_GRslope_dpos": corrs[names[2]],
        "corr_dGR_GRslope_dposMINUSdz": corrs[names[1]],
        "reg_floor_GR": floor, "reg_dominance": dom, "reg_within2ft": w2,
    }]).to_csv(os.path.join(OUT, "metrics_summary.csv"), index=False)
    print("done -> metrics_summary.csv")


if __name__ == "__main__":
    main()
