"""
exp050 — GR の「変化(勾配・変化率)」が地層移動(TVT・空間構造)にどう関わるかの可視化。

背景(ユーザー提案):
  GR の *値* には「GR=X が地質=X につながるとは限らない」エイリアス問題がある
  (同じ GR 値が複数の TVT に対応する=非単調・非識別)。
  一方で GR の *勾配・変化率* は地層の移動に関係があるはず。

中心となる物理(連鎖律):
  もし地層が横方向に均質で、その井の typewell(垂直参照井)の GR(TVT) が
  その場のロックを代表するなら、水平坑井に沿った GR は

        GR_h(MD) = GR_tw( TVT_h(MD) )

  となる。これを MD で微分すると **連鎖律**:

        dGR_h/dMD = GR_tw'(TVT_h) * dTVT_h/dMD
        ─────────   ───────────   ─────────
        観測できる    typewell の   地層移動(=予測したい量)
        GR の変化     局所感度

  ⇒ 「GR の変化」は地層移動 (dTVT/dMD) と、typewell の局所勾配 GR_tw'(TVT) を
    介してつながる。GR の *値* は TVT を一意に決めない(エイリアス)が、
    GR の *変化* は移動の符号・大きさを(感度が高い所では)語る。

本スクリプトはこの関係を train 773 井(TVT 真値が全行ある)で実測し、6 枚の図で
多角的に可視化する。出力は EXP/exp050/fig*.png と metrics_*.csv。

使い方:  python3 EXP/exp050/visualize_gr_change.py [--nwells N] [--scale W]
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  (日本語フォント)
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(ROOT, "input", "train")
OUT_DIR = HERE

FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

PRIMARY_W = 8          # 主スケール: GR/TVT 変化を測る窓幅 [ft]
TW_SMOOTH = 7          # typewell GR の平滑化 [0.5ft 単位] ≒ 3.5ft
TW_STEP = 0.5          # typewell を再標本化する TVT 刻み [ft]


# ════════════════════════════════════════════════════════════════════════
# データ読み込み
# ════════════════════════════════════════════════════════════════════════
def _smooth(x, w):
    """端点を保つ移動平均(w は奇数推奨)。"""
    if w <= 1:
        return np.asarray(x, float)
    s = pd.Series(np.asarray(x, float))
    return s.rolling(w, center=True, min_periods=1).mean().values


def load_well(sid):
    """1 井を読み込み、可視化に必要な配列をまとめて返す。"""
    hp = os.path.join(DATA_DIR, f"{sid}__horizontal_well.csv")
    tp = os.path.join(DATA_DIR, f"{sid}__typewell.csv")
    if not (os.path.exists(hp) and os.path.exists(tp)):
        return None
    h = pd.read_csv(hp)
    t = pd.read_csv(tp)
    if h["GR"].notna().sum() < 300:
        return None

    # ── typewell: 一様 TVT グリッドに再標本化 → GR(TVT) と勾配 GR'(TVT) ──
    td = t.dropna(subset=["TVT", "GR"]).drop_duplicates("TVT").sort_values("TVT")
    if len(td) < 30:
        return None
    tvt_t = td["TVT"].values
    gr_t = td["GR"].values
    grid = np.arange(tvt_t.min(), tvt_t.max(), TW_STEP)
    gr_grid = np.interp(grid, tvt_t, gr_t)
    gr_grid_s = _smooth(gr_grid, TW_SMOOTH)
    slope_grid = np.gradient(gr_grid_s, grid)        # dGR/dTVT (typewell 感度)
    # 検出解析用: 過平滑で予測応答 P を潰さないよう「ほぼ生」の typewell も保持
    gr_grid_raw = gr_grid                            # 平滑なし(P=GR差用)
    slope_grid_light = np.gradient(_smooth(gr_grid, 3), grid)  # 軽平滑(1.5ft)の感度

    # typewell 上の地層トップ(Geology ラベルの初出 TVT)
    tops = {}
    if "Geology" in t.columns:
        g = t.dropna(subset=["TVT"]).copy()
        for f in FORMATIONS:
            rows = g[g["Geology"].astype(str).str.strip() == f]
            if len(rows):
                tops[f] = float(rows["TVT"].iloc[0])

    # ── 水平坑井 ──
    md = h["MD"].values.astype(float)
    X = h["X"].values.astype(float)
    Y = h["Y"].values.astype(float)
    Z = h["Z"].values.astype(float)
    tvt = h["TVT"].values.astype(float)
    gr_raw = h["GR"].values.astype(float)
    grpresent = np.isfinite(gr_raw)
    # GR の欠損を MD 方向に内挿(可視化用; 窓端の生存判定は grpresent で行う)
    gr = pd.Series(gr_raw).interpolate(limit_direction="both").values
    tvt_input = h["TVT_input"].values.astype(float) if "TVT_input" in h.columns else np.full_like(md, np.nan)
    ps_mask = np.isfinite(tvt_input)                 # PS まで(既知ゾーン)
    forms = {f: h[f].values.astype(float) for f in FORMATIONS if f in h.columns}

    return dict(
        sid=sid, md=md, X=X, Y=Y, Z=Z, tvt=tvt, gr=gr, grpresent=grpresent,
        ps_mask=ps_mask, forms=forms,
        tw_grid=grid, tw_gr=gr_grid_s, tw_slope=slope_grid, tw_tops=tops,
        tw_gr_raw=gr_grid_raw, tw_slope_light=slope_grid_light,
        tw_tvt_min=float(grid.min()), tw_tvt_max=float(grid.max()),
    )


def tw_slope_at(well, tvt_query):
    """typewell 感度 GR'(TVT) を任意 TVT で内挿(範囲外は NaN)。"""
    g = well["tw_grid"]
    s = np.interp(tvt_query, g, well["tw_slope"], left=np.nan, right=np.nan)
    out = np.where((tvt_query < well["tw_tvt_min"]) | (tvt_query > well["tw_tvt_max"]), np.nan, s)
    return out


def load_all(nwells=None):
    sids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))
    if nwells:
        sids = sids[:nwells]
    wells = []
    for i, sid in enumerate(sids):
        w = load_well(sid)
        if w is not None:
            wells.append(w)
        if (i + 1) % 100 == 0:
            print(f"  loaded {i+1}/{len(sids)} ({len(wells)} usable)")
    print(f"loaded {len(wells)} usable wells")
    return wells


# ════════════════════════════════════════════════════════════════════════
# 窓スケール W で各井の (ΔGR, ΔTVT, typewell感度) を作る
# ════════════════════════════════════════════════════════════════════════
def windowed(well, W):
    """MD 方向に W ft 離れた 2 点の差分を取る。
    返り値: dGR(観測), dTVT(地層移動,真値), slope(中点での typewell 感度),
            tvt_mid, well 内インデックスのうち両端 GR 実在のもののみ。"""
    md = well["md"]; gr = well["gr"]; tvt = well["tvt"]; pres = well["grpresent"]
    n = len(md)
    if n <= W:
        return None
    # MD は 1ft 刻み連続 ⇒ index シフト = W ft シフト
    dgr = gr[W:] - gr[:-W]
    dtvt = tvt[W:] - tvt[:-W]
    tvt_mid = 0.5 * (tvt[W:] + tvt[:-W])
    slope = tw_slope_at(well, tvt_mid)
    ok = pres[W:] & pres[:-W] & np.isfinite(slope)
    return dict(dgr=dgr[ok], dtvt=dtvt[ok], slope=slope[ok], tvt_mid=tvt_mid[ok])


def pool(wells, W):
    parts = [windowed(w, W) for w in wells]
    parts = [p for p in parts if p is not None and len(p["dgr"]) > 0]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("dgr", "dtvt", "slope", "tvt_mid")}


# ════════════════════════════════════════════════════════════════════════
# Fig 1 — 「値」は地質を決めない(エイリアス) / 「変化」は地層移動を語る
# ════════════════════════════════════════════════════════════════════════
def fig1_value_vs_change(wells, W):
    # 左: GR値 vs TVT(井内で中心化) … 一意でない=エイリアス
    gv, tv = [], []
    for w in wells:
        m = w["grpresent"]
        g = w["gr"][m]; t = w["tvt"][m]
        if len(g) < 50:
            continue
        gv.append((g - g.mean()) / (g.std() + 1e-9))
        tv.append(t - np.median(t))            # 井内で TVT を中心化
    gv = np.concatenate(gv); tv = np.concatenate(tv)
    m1 = np.abs(tv) < 80
    corr_val = np.corrcoef(gv[m1], tv[m1])[0, 1]

    # 右: 連鎖律 — 観測 ΔGR vs 予測 ΔGR (= GR'(TVT)·ΔTVT)
    #   地層移動 ΔTVT を typewell の関係を通すと、観測される GR 変化を説明できる。
    P = pool(wells, W)
    x = P["slope"] * P["dtvt"]                  # 予測 ΔGR = GR'(TVT) * ΔTVT(地層移動由来)
    y = P["dgr"]                                # 観測 ΔGR
    mm = np.isfinite(x) & np.isfinite(y)
    x, y = x[mm], y[mm]
    corr_chg = np.corrcoef(x, y)[0, 1]          # 相関は全点(clip 無し)で正直に
    qx = np.percentile(np.abs(x), 99); qy = np.percentile(np.abs(y), 99)
    keep = (np.abs(x) < qx) & (np.abs(y) < qy)  # hexbin 表示のみ外れ値を除外

    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
    hb0 = ax[0].hexbin(gv[m1], tv[m1], gridsize=70, cmap="magma", norm=LogNorm(), mincnt=1)
    ax[0].set_xlabel("GR の値(井内で標準化)")
    ax[0].set_ylabel("地質位置 TVT(井内で中心化)[ft]")
    ax[0].set_title(f"① GR の『値』↔ 地質位置\n相関 r = {corr_val:+.3f}  → ほぼ無関係(エイリアス)",
                    fontsize=12)
    ax[0].axhline(0, color="w", lw=0.6, alpha=0.4)
    fig.colorbar(hb0, ax=ax[0], label="点数(log)")

    hb1 = ax[1].hexbin(x[keep], y[keep], gridsize=70, cmap="viridis", norm=LogNorm(), mincnt=1)
    ax[1].set_xlabel("予測 ΔGR = GR'(TVT) · ΔTVT  (地層移動由来)")
    ax[1].set_ylabel(f"観測 ΔGR(窓 {W}ft)")
    ax[1].set_title(f"② GR の『変化』↔ 地層移動(連鎖律)\n相関 r = {corr_chg:+.3f}  → 移動が GR 変化を説明する",
                    fontsize=12)
    ax[1].axhline(0, color="k", lw=0.6, alpha=0.4)
    ax[1].axvline(0, color="k", lw=0.6, alpha=0.4)
    # 条件付き平均(x をビン分割し各ビンの観測ΔGR平均)で「煙のような散布の中の傾き」を可視化
    xe = np.quantile(x[keep], np.linspace(0.01, 0.99, 21))
    xe = np.unique(xe)
    bc, bm = [], []
    for lo, hi in zip(xe[:-1], xe[1:]):
        s = (x >= lo) & (x < hi)
        if s.sum() > 100:
            bc.append(0.5 * (lo + hi)); bm.append(np.mean(y[s]))
    ax[1].plot(bc, bm, "o-", color="red", lw=2.0, ms=4, label="ビン条件付き平均(観測ΔGR)")
    lim = max(abs(xe[0]), abs(xe[-1]))
    ax[1].plot([-lim, lim], [-lim, lim], "w--", lw=1.0, alpha=0.6, label="y=x(完全成立)")
    ax[1].legend(loc="upper left", fontsize=9)
    fig.colorbar(hb1, ax=ax[1], label="点数(log)")

    fig.suptitle("GR は『値』では地質を一意に決めない(エイリアス)が、『変化』は typewell 感度を介して地層移動を語る",
                 fontsize=13, y=1.00)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "fig1_value_vs_change.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig1] r(値,TVT)={corr_val:+.3f}  r(連鎖律量,ΔTVT)={corr_chg:+.3f}  -> {p}")
    return corr_val, corr_chg


# ════════════════════════════════════════════════════════════════════════
# Fig 2 — 連鎖律の局所成立: 観測 ΔGR vs 予測 ΔGR (= GR'·ΔTVT)
# ════════════════════════════════════════════════════════════════════════
def pick_example_wells(wells, k=6, W=PRIMARY_W):
    """GR 被覆が広く、地層移動も連鎖律量も豊かな井を選ぶ。"""
    scored = []
    for w in wells:
        p = windowed(w, W)
        if p is None or len(p["dgr"]) < 400:
            continue
        # 連鎖律の予測力(井内相関)× 移動の豊かさ で採点
        pred = p["slope"] * p["dtvt"]
        m = np.isfinite(pred)
        if m.sum() < 300:
            continue
        c = np.corrcoef(p["dgr"][m], pred[m])[0, 1]
        movement = np.std(p["dtvt"])
        scored.append((c * np.tanh(movement), w, c))
    scored.sort(key=lambda z: -z[0])
    return [(w, c) for _, w, c in scored[:k]]


def fig2_chainrule_examples(wells, W):
    picks = pick_example_wells(wells, k=6, W=W)
    fig, axes = plt.subplots(3, 2, figsize=(15, 11))
    for ax, (w, _) in zip(axes.ravel(), picks):
        # 生信号から窓差分を全長で作り直し、MD 軸付きで描く
        md = w["md"]
        gr = w["gr"]; tvt = w["tvt"]; pres = w["grpresent"]
        dgr = gr[W:] - gr[:-W]
        dtvt = tvt[W:] - tvt[:-W]
        slope = tw_slope_at(w, 0.5 * (tvt[W:] + tvt[:-W]))
        pred = slope * dtvt
        mdmid = 0.5 * (md[W:] + md[:-W])
        valid = pres[W:] & pres[:-W] & np.isfinite(pred)
        # PS 以降(評価ゾーン)に絞ると話が直接的
        ps_after = ~w["ps_mask"]
        valid = valid & ps_after[W:]
        if valid.sum() < 50:
            valid = pres[W:] & pres[:-W] & np.isfinite(pred)
        xx = mdmid[valid]
        c = np.corrcoef(dgr[valid], pred[valid])[0, 1]
        # 振幅が大きく異なる(観測 >> 予測=横方向不均質ノイズ分)ので、
        # 形(co-movement)を比べるため井内で標準化して重ねる
        def _z(a):
            a = _smooth(a, 9)
            return (a - a.mean()) / (a.std() + 1e-9)
        ax.plot(xx, _z(dgr[valid]), color="#1f77b4", lw=1.1, alpha=0.85, label="観測 ΔGR(標準化)")
        ax.plot(xx, _z(pred[valid]), color="#d62728", lw=1.5,
                label="予測 ΔGR = GR'(TVT)·ΔTVT(標準化)")
        ax.axhline(0, color="k", lw=0.5, alpha=0.3)
        ax.set_title(f"{w['sid']}   井内相関 r={c:+.2f}", fontsize=10)
        ax.set_xlabel("MD [ft]"); ax.set_ylabel("ΔGR(標準化)")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"連鎖律の局所成立: 観測 GR 変化は『typewell感度 × 地層移動』で再構成できる"
                 f"(振幅を標準化し形を比較, 窓 {W}ft)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    p = os.path.join(OUT_DIR, "fig2_chainrule_examples.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig2] -> {p}")


# ════════════════════════════════════════════════════════════════════════
# Fig 3 — typewell は「多値の物差し」: 感度(=|GR'|)が移動の見え方を決める
# ════════════════════════════════════════════════════════════════════════
def fig3_typewell_sensitivity(wells):
    # 感度のレンジが広い典型井を 3 つ選ぶ
    cand = sorted(wells, key=lambda w: -np.nanstd(w["tw_slope"]))[:40]
    picks = cand[:3]
    fig, axes = plt.subplots(3, 1, figsize=(13, 12))
    colors = plt.cm.tab10.colors
    for ax, w in zip(axes, picks):
        g = w["tw_grid"]; gr = w["tw_gr"]; sl = np.abs(w["tw_slope"])
        ax.plot(g, gr, color="#333333", lw=1.4, label="typewell GR(TVT)")
        ax.set_xlabel("TVT [ft]"); ax.set_ylabel("GR")
        # 感度を背景に塗る(|GR'| 大=移動が見える / 小=見えない=エイリアス)
        thr = np.nanpercentile(sl, 35)
        ax2 = ax.twinx()
        ax2.fill_between(g, 0, sl, color="#1f77b4", alpha=0.18, step="mid",
                         label="|GR'(TVT)| 感度")
        ax2.set_ylabel("|GR'(TVT)|  (感度)", color="#1f77b4")
        ax2.tick_params(axis="y", labelcolor="#1f77b4")
        # blind zone(感度低 = 移動が GR に出ない)を強調
        blind = sl < thr
        ax.fill_between(g, gr.min(), gr.max(), where=blind, color="red", alpha=0.07,
                        step="mid")
        # 地層トップを縦線で
        for i, (f, tt) in enumerate(w["tw_tops"].items()):
            if w["tw_tvt_min"] <= tt <= w["tw_tvt_max"]:
                ax.axvline(tt, color=colors[i % 10], ls="--", lw=1.0, alpha=0.8)
                ax.text(tt, gr.max(), f, rotation=90, va="top", ha="right",
                        fontsize=8, color=colors[i % 10])
        frac_blind = float(np.mean(blind))
        ax.set_title(f"{w['sid']}   赤帯=ブラインドゾーン(|GR'|小 → 移動が GR に現れない)"
                     f"  全体の {frac_blind:.0%}", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("typewell は『多値の物差し』: GR が急峻な所では地層移動が GR 変化に現れ、平坦な所では見えない(=エイリアスの正体)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    p = os.path.join(OUT_DIR, "fig3_typewell_sensitivity.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig3] -> {p}")


# ════════════════════════════════════════════════════════════════════════
# Fig 4 — 移動の「向き」をどれだけ当てられるか(感度ゲート)
# ════════════════════════════════════════════════════════════════════════
def fig4_directional_recovery(wells, W):
    P = pool(wells, W)
    slope, dgr, dtvt = P["slope"], P["dgr"], P["dtvt"]
    m = np.isfinite(slope) & np.isfinite(dgr) & np.isfinite(dtvt)
    slope, dgr, dtvt = slope[m], dgr[m], dtvt[m]
    # 観測から推定する移動の向き = sign(ΔGR / GR') = sign(ΔGR · GR')
    pred_dir = np.sign(dgr * slope)
    true_dir = np.sign(dtvt)
    # 「動いていない」点は向きが無意味 → 微小移動は除外して評価
    absmove = np.abs(dtvt)
    abss = np.abs(slope)

    # Panel A: 方向一致率 vs typewell 感度ビン
    nb = 12
    edges = np.quantile(abss, np.linspace(0, 1, nb + 1))
    edges = np.unique(edges)
    centers, acc_all, acc_move, ns = [], [], [], []
    move_thr = np.quantile(absmove, 0.6)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (abss >= lo) & (abss < hi)
        if sel.sum() < 200:
            continue
        centers.append(0.5 * (lo + hi))
        acc_all.append(np.mean(pred_dir[sel] == true_dir[sel]))
        selm = sel & (absmove >= move_thr)
        acc_move.append(np.mean(pred_dir[selm] == true_dir[selm]) if selm.sum() > 50 else np.nan)
        ns.append(int(sel.sum()))

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].plot(centers, acc_all, "o-", color="#1f77b4", label="全点")
    ax[0].plot(centers, acc_move, "s-", color="#d62728",
               label=f"有意な移動のみ(|ΔTVT| >= {move_thr:.2f}ft)")
    ax[0].axhline(0.5, color="k", ls=":", lw=1, label="コインフリップ(0.5)")
    ax[0].set_xlabel("typewell 感度 |GR'(TVT)|  (GR/ft)")
    ax[0].set_ylabel("地層移動の『向き』正答率")
    ax[0].set_title("感度が高いほど移動の向きを当てられる\n(GR変化に移動が現れる)", fontsize=11)
    ax[0].set_ylim(0.45, 0.85)
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

    # Panel B: 移動の大きさビンごとの正答率(感度上位三分位に限定)
    steep = abss >= np.quantile(abss, 0.66)
    nb2 = 10
    me = np.quantile(absmove[steep], np.linspace(0.0, 0.98, nb2 + 1))
    me = np.unique(me)
    mc, macc = [], []
    for lo, hi in zip(me[:-1], me[1:]):
        sel = steep & (absmove >= lo) & (absmove < hi)
        if sel.sum() < 200:
            continue
        mc.append(0.5 * (lo + hi))
        macc.append(np.mean(pred_dir[sel] == true_dir[sel]))
    ax[1].plot(mc, macc, "o-", color="#2ca02c")
    ax[1].axhline(0.5, color="k", ls=":", lw=1, label="コインフリップ")
    ax[1].set_xlabel(f"地層移動の大きさ |ΔTVT|(窓{W}ft)[ft]")
    ax[1].set_ylabel("向き正答率(感度上位1/3に限定)")
    ax[1].set_title("移動が大きいほど(=本物の地層移動ほど)\nGR変化で向きが読める", fontsize=11)
    ax[1].set_ylim(0.45, 0.95)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

    overall = np.mean(pred_dir == true_dir)
    steep_move = steep & (absmove >= move_thr)
    sm_acc = np.mean(pred_dir[steep_move] == true_dir[steep_move])
    fig.suptitle(f"GR『変化』から地層移動の向きを推定: 全点 {overall:.1%} / 感度高×移動大 {sm_acc:.1%}(コイン 50%)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(OUT_DIR, "fig4_directional_recovery.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig4] overall_dir_acc={overall:.3f}  steep&move={sm_acc:.3f}  -> {p}")
    return overall, sm_acc


# ════════════════════════════════════════════════════════════════════════
# Fig 5 — 地層移動(空間)と GR 変化: 層序カラム + 坑井 TVT + GR
# ════════════════════════════════════════════════════════════════════════
def _formation_crossings(w):
    """坑井ビット高度 Z が 6 地層サーフェス(同じ subsea 高度系)を跨ぐ index。"""
    Z = w["Z"]
    arrs = [w["forms"][f] for f in FORMATIONS if f in w["forms"]]
    if len(arrs) < 2:
        return np.array([], int), np.zeros(len(Z), int)
    tops = np.array(arrs)                     # (nf, n) subsea 高度(負・上ほど大)
    # ビットより上にあるトップの数 = 層序インデックス(深いほど大)
    idx = (Z[None, :] < tops).sum(0)
    cross = np.where(np.diff(idx) != 0)[0]
    return cross, idx


def fig5_formation_movement(wells, W):
    # 地層列が揃い、評価ゾーンに GR があり、地層境界を最も多く跨ぐ井を選ぶ
    best = None
    for w in wells:
        if len(w["forms"]) < 4:
            continue
        after = ~w["ps_mask"]
        if (w["grpresent"] & after).sum() < 300:
            continue
        cross, _ = _formation_crossings(w)
        ncross = int(np.sum(after[cross])) if len(cross) else 0
        if best is None or ncross > best[0]:
            best = (ncross, w)
    if best is None:
        print("  [fig5] no suitable well")
        return
    w = best[1]
    md = w["md"]; Z = w["Z"]; gr = w["gr"]; pres = w["grpresent"]
    after = ~w["ps_mask"]
    ps_md = md[w["ps_mask"]].max() if w["ps_mask"].any() else md[0]

    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1.2, 1.2]})

    # (a) 層序カラム(subsea 高度系): 6 地層サーフェス + ビット高度 Z 軌跡
    ax0 = axes[0]
    colors = plt.cm.tab10.colors
    form_arrs = [(f, w["forms"][f], colors[i % 10])
                 for i, f in enumerate(FORMATIONS) if f in w["forms"]]
    for f, arr, c in form_arrs:
        ax0.plot(md, arr, color=c, lw=1.5, label=f)
    for k in range(len(form_arrs) - 1):
        _, a0, c0 = form_arrs[k]; _, a1, _ = form_arrs[k + 1]
        ax0.fill_between(md, a0, a1, color=c0, alpha=0.12)
    ax0.plot(md, Z, color="k", lw=2.0, label="坑井ビット高度 Z")
    ax0.axvline(ps_md, color="green", ls="--", lw=1.2)
    # 評価ゾーン(横引き)の層序帯に y を絞る(縦区間の急降下で潰れるのを防ぐ)
    sel = after & np.isfinite(Z)
    if sel.sum() > 10:
        lo = min(Z[sel].min(), min(a[sel].min() for _, a, _ in form_arrs))
        hi = max(Z[sel].max(), max(a[sel].max() for _, a, _ in form_arrs))
        pad = 0.08 * (hi - lo + 1)
        ax0.set_ylim(lo - pad, hi + pad)
    ax0.text(ps_md, ax0.get_ylim()[1], " PS(予測開始)", color="green", va="top", fontsize=9)
    ax0.set_ylabel("subsea 高度 [ft](上=浅)")
    ax0.set_title(f"{w['sid']}: 地層サーフェスの空間移動(ディップ)と坑井が跨ぐ層序", fontsize=11)
    ax0.legend(ncol=4, fontsize=8, loc="lower left")

    cross, _ = _formation_crossings(w)
    cross_after = [c for c in cross if after[c]]

    # (b) GR 生値(境界クロスを縦線で)
    ax1 = axes[1]
    ax1.plot(md, np.where(pres, gr, np.nan), color="#7f4fbf", lw=0.9)
    for c in cross_after:
        ax1.axvline(md[c], color="red", ls="-", lw=0.7, alpha=0.45)
    ax1.set_ylabel("GR"); ax1.set_title("GR(生値)— 赤=地層境界クロス", fontsize=10)

    # (c) |ΔGR| 変化活性度(境界クロスと重ねる)
    ax2 = axes[2]
    dgr = np.full(len(md), np.nan)
    vmask = np.zeros(len(md), bool); vmask[W:] = pres[W:] & pres[:-W]
    dgr[W:] = np.abs(gr[W:] - gr[:-W]); dgr[~vmask] = np.nan
    ax2.plot(md, dgr, color="#1f77b4", lw=0.9)
    for c in cross_after:
        ax2.axvline(md[c], color="red", ls="-", lw=0.7, alpha=0.45)
    ax2.plot([], [], color="red", lw=0.7, label="地層境界クロス")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.set_ylabel(f"|ΔGR| (窓{W}ft)"); ax2.set_xlabel("MD [ft]")
    ax2.set_title("GR の変化活性度(境界クロス付近で増える傾向)", fontsize=10)

    fig.suptitle("地層は空間的に移動(ディップ)し、坑井がその層序境界を跨ぐほど GR が大きく変化する",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    p = os.path.join(OUT_DIR, "fig5_formation_movement.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig5] well={w['sid']} crossings(eval)={len(cross_after)} -> {p}")


# ════════════════════════════════════════════════════════════════════════
# Fig 6 — スケール依存: どのスケールで GR 変化が移動を語るか
# ════════════════════════════════════════════════════════════════════════
def fig6_scale_dependence(wells):
    scales = [3, 5, 8, 12, 20, 30, 50, 80, 120]
    corr_chain, dir_steep, dir_steepmove = [], [], []
    for W in scales:
        P = pool(wells, W)
        slope, dgr, dtvt = P["slope"], P["dgr"], P["dtvt"]
        m = np.isfinite(slope) & np.isfinite(dgr) & np.isfinite(dtvt)
        slope, dgr, dtvt = slope[m], dgr[m], dtvt[m]
        # fig1 と同じ前向き連鎖律: 予測ΔGR(=GR'·ΔTVT) と 観測ΔGR の相関(全点)
        pred_dgr = slope * dtvt
        corr_chain.append(np.corrcoef(pred_dgr, dgr)[0, 1])
        abss = np.abs(slope); absmove = np.abs(dtvt)
        steep = abss >= np.quantile(abss, 0.66)
        pred_dir = np.sign(dgr * slope); true_dir = np.sign(dtvt)
        dir_steep.append(np.mean(pred_dir[steep] == true_dir[steep]))
        mt = np.quantile(absmove, 0.8)
        sm = steep & (absmove >= mt)
        dir_steepmove.append(np.mean(pred_dir[sm] == true_dir[sm]))
        print(f"    W={W:4d}ft  corr_chain={corr_chain[-1]:+.3f}  "
              f"dir(steep)={dir_steep[-1]:.3f}  dir(steep&move)={dir_steepmove[-1]:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].plot(scales, corr_chain, "o-", color="#1f77b4")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("変化を測るスケール W [ft](log)")
    ax[0].set_ylabel("相関 r( 予測ΔGR=GR'·ΔTVT , 観測ΔGR )")
    ax[0].set_title("連鎖律の相関は小スケールほど強い\n(短距離の GR 変化が移動に直結)", fontsize=11)
    ax[0].grid(alpha=0.3)
    for xx, yy in zip(scales, corr_chain):
        ax[0].annotate(f"{yy:.2f}", (xx, yy), fontsize=7, ha="center", va="bottom")

    ax[1].plot(scales, dir_steep, "o-", color="#1f77b4", label="感度上位1/3・全移動")
    ax[1].plot(scales, dir_steepmove, "s-", color="#d62728", label="感度上位1/3・移動上位1/5")
    ax[1].axhline(0.5, color="k", ls=":", lw=1, label="コインフリップ")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("変化を測るスケール W [ft](log)")
    ax[1].set_ylabel("地層移動の向き正答率")
    ax[1].set_title("向きの正答率: 大移動は短スケール、滑らかなディップは長スケール", fontsize=11)
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=9)

    fig.suptitle("『GR 変化 ↔ 地層移動』の関係はスケール依存 — 短距離は鋭い移動、長距離は緩いディップを捉える",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(OUT_DIR, "fig6_scale_dependence.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame({"W_ft": scales, "corr_chain": corr_chain,
                  "dir_steep": dir_steep, "dir_steep_move": dir_steepmove}
                 ).to_csv(os.path.join(OUT_DIR, "metrics_scale.csv"), index=False)
    print(f"  [fig6] -> {p}")


# ════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None, help="使用井数(既定=全773)")
    ap.add_argument("--scale", type=int, default=PRIMARY_W, help="主スケール W [ft]")
    args = ap.parse_args()
    W = args.scale

    print(f"=== exp050: GR変化↔地層移動 可視化 (W={W}ft) ===")
    wells = load_all(args.nwells)
    if not wells:
        print("no wells"); return

    print("[fig1] 値 vs 変化 …")
    rv, rc = fig1_value_vs_change(wells, W)
    print("[fig2] 連鎖律の例 …")
    fig2_chainrule_examples(wells, W)
    print("[fig3] typewell 感度 …")
    fig3_typewell_sensitivity(wells)
    print("[fig4] 向きの回収 …")
    da, ds = fig4_directional_recovery(wells, W)
    print("[fig5] 地層移動と GR 変化 …")
    fig5_formation_movement(wells, W)
    print("[fig6] スケール依存 …")
    fig6_scale_dependence(wells)

    pd.DataFrame([{
        "n_wells": len(wells), "primary_W_ft": W,
        "corr_value_TVT": rv, "corr_chainrule_dTVT": rc,
        "dir_acc_overall": da, "dir_acc_steep_move": ds,
    }]).to_csv(os.path.join(OUT_DIR, "metrics_summary.csv"), index=False)
    print("done. metrics_summary.csv 出力")


if __name__ == "__main__":
    main()
