"""
exp050 追補4 — GR 波形の「平滑化の度合い」と特徴量強度の関係。

背景(ユーザー提案):
  exp050 で「GR は *値* より *変化(変化率)* の方が地層移動の情報を持つ」ことが分かった。
  しかし GR は **ギザギザの波形**(高周波ノイズ=測定ノイズ + 横方向不均質)で、その上に
  地層移動由来の信号が乗っている。したがって「変化」を取り出す前に **どれだけ平滑化するか**
  が特徴量の強さを左右するはず。平滑化が弱いとノイズだらけ、強すぎると本物の変化まで潰す。
  → 平滑化スケール σ を掃引し、特徴量としての強さがどう変わるか(スイートスポットはあるか)
    を全 773 井で定量する。

中心となる分解(連鎖律, exp050 §1):
      ΔGR(観測) = [ 地層移動由来の信号 ] + [ 横方向不均質 + 測定ノイズ ]
  平滑化は MD 方向のローパスフィルタ。ノイズが信号より高周波なら、平滑化で
  SNR(信号/ノイズ床)が上がる ── ただし信号帯域を超えて平滑化すると本物の変化も潰れる。

測る「特徴量強度」(σ の関数):
  1. SNR 分解(評価ゾーン): ノイズ床 floor=移動≈0 の median|ΔGR| と
     信号 peak=大移動 の median|ΔGR| → コントラスト (peak-floor)/floor, SNR=peak/floor。
     ★平滑化で床が信号より速く落ちれば=スイートスポットが存在。
  2. WHEN 検出 AUC(評価ゾーン・運用honest): |ΔGR|(観測のみ・leak-free)で大移動 |ΔTVT|
     上位10%を検出する ROC-AUC。これがモデル特徴としての実効強度。
  3. 連鎖律相関(全点・物理diagnostic): corr(観測 ΔGR_平滑, 予測 ΔGR_tw=フルカーブ)。
  さらに σ × 差分窓 W の 2D(平滑化と差分窓は両方ローパス→冗長か相補か)、
  スペクトル/コヒーレンスで「ノイズ帯 vs 信号帯」を特定し最適カットオフ=σ を物理的に裏付け。

欠損対応: GR は井により ~半分欠損 → 平滑化は **正規化畳み込み**
  (gauss(GR·mask)/gauss(mask))で欠損を無視した加重ガウシアン。差分は GR 実在の両端のみ。

使い方:  python3 EXP/exp050/smoothing_sweep.py [--nwells N]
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
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch, csd
from scipy.stats import rankdata

import visualize_gr_change as V  # 同フォルダのローダ

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 掃引する平滑化スケール σ [ft](MD は 1ft 刻み → σ[ft]=σ[サンプル])。σ=0 は生(平滑なし)。
SIGMAS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0]
ALL_W = [4, 8, 16, 32, 64]          # 差分窓 [ft]
EVENT_Q = 0.90                       # 「大移動」= 評価ゾーン |ΔTVT| 上位 10%
NO_MOVE_FT = 0.02                    # 「移動≈0」のしきい(ノイズ床用)[ft]


# ════════════════════════════════════════════════════════════════════════
# 平滑化(正規化畳み込み: 欠損を無視した加重ガウシアン)
# ════════════════════════════════════════════════════════════════════════
def smooth_masked(well, sigma):
    """present 点のみで GR(MD) をガウシアン平滑(σ[ft]=σ[サンプル])。
    返り値は present 点で有限な平滑 GR(欠損点は補間平滑値が入るが差分では使わない)。"""
    gr = well["gr"]               # present 点では生 GR と一致(loader が内挿済)
    pres = well["grpresent"]
    if sigma <= 0:
        return np.where(pres, gr, np.nan)
    g0 = np.where(pres, gr, 0.0)
    m = pres.astype(float)
    num = gaussian_filter1d(g0, sigma, mode="nearest")
    den = gaussian_filter1d(m, sigma, mode="nearest")
    return num / np.where(den > 1e-6, den, np.nan)


# ════════════════════════════════════════════════════════════════════════
# 差分窓 W ごとのキャッシュ(σ 非依存の量: 真移動 dtvt・予測 pint・有効マスク)
# ════════════════════════════════════════════════════════════════════════
def build_W_cache(wells, W):
    """各井について (dtvt, pint=フルカーブ予測ΔGR_tw, ok_all, ok_eval, tvt_mid) を返す。
    dgr は σ 依存なので別途。マスクは σ 非依存(present 点で平滑値は有限)。"""
    cache = []
    for w in wells:
        tvt = w["tvt"]; pres = w["grpresent"]; after = ~w["ps_mask"]
        n = len(tvt)
        if n <= W:
            cache.append(None); continue
        dtvt = tvt[W:] - tvt[:-W]
        g = w["tw_grid"]; gg = w["tw_gr_raw"]      # 生 typewell(予測 ΔGR_tw 用)
        pint = (np.interp(tvt[W:], g, gg, left=np.nan, right=np.nan)
                - np.interp(tvt[:-W], g, gg, left=np.nan, right=np.nan))
        pres_pair = pres[W:] & pres[:-W]
        after_pair = after[W:] & after[:-W]
        ok_all = pres_pair & np.isfinite(pint) & np.isfinite(dtvt)
        ok_eval = ok_all & after_pair
        cache.append(dict(dtvt=dtvt, pint=pint, ok_all=ok_all, ok_eval=ok_eval))
    return cache


def gather(wells, sm_list, cache, W, region):
    """σ で平滑済 sm_list を使い、region('all'|'eval') の (dgr, dtvt, pint) をプール。"""
    key = "ok_all" if region == "all" else "ok_eval"
    DG, DT, PI = [], [], []
    for w, sm, c in zip(wells, sm_list, cache):
        if c is None:
            continue
        ok = c[key]
        if not ok.any():
            continue
        dgr = sm[W:] - sm[:-W]
        ok2 = ok & np.isfinite(dgr)
        DG.append(dgr[ok2]); DT.append(c["dtvt"][ok2]); PI.append(c["pint"][ok2])
    return (np.concatenate(DG), np.concatenate(DT), np.concatenate(PI))


def fast_auc(score, label):
    """Mann-Whitney AUC(タイ平均ランク)。label: bool。"""
    npos = int(label.sum()); nneg = int(len(label) - npos)
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


# ════════════════════════════════════════════════════════════════════════
# 主計算: σ × W で各指標を作る
# ════════════════════════════════════════════════════════════════════════
def sweep(wells):
    print("差分窓キャッシュ構築 …")
    WC = {W: build_W_cache(wells, W) for W in ALL_W}

    # 各 W の event しきい(σ 非依存。σ=0 の eval プールで決める)
    sm0 = [smooth_masked(w, 0.0) for w in wells]
    event_thr = {}
    for W in ALL_W:
        _, dt, _ = gather(wells, sm0, WC[W], W, "eval")
        event_thr[W] = np.quantile(np.abs(dt), EVENT_Q)
    print("  event しきい:", {W: round(event_thr[W], 3) for W in ALL_W})

    rows = []
    for sigma in SIGMAS:
        sm = [smooth_masked(w, sigma) for w in wells]
        for W in ALL_W:
            # --- 全点(物理): 連鎖律相関 ---
            dg_a, dt_a, pi_a = gather(wells, sm, WC[W], W, "all")
            r_chain = np.corrcoef(dg_a, pi_a)[0, 1]
            # --- 評価ゾーン(運用): SNR & AUC ---
            dg_e, dt_e, pi_e = gather(wells, sm, WC[W], W, "eval")
            absdg = np.abs(dg_e); absdt = np.abs(dt_e)
            event = absdt >= event_thr[W]
            auc = fast_auc(absdg, event)
            floor = np.median(absdg[absdt < NO_MOVE_FT])
            peak = np.median(absdg[event])
            snr = peak / floor if floor > 0 else np.nan
            contrast = (peak - floor) / floor if floor > 0 else np.nan
            rows.append(dict(sigma=sigma, W=W, r_chain=r_chain, auc=auc,
                             floor=floor, peak=peak, snr=snr, contrast=contrast,
                             n_all=len(dg_a), n_eval=len(dg_e)))
            print(f"  σ={sigma:5.1f}ft W={W:3d}  r_chain={r_chain:+.3f}  "
                  f"AUC={auc:.3f}  floor={floor:5.2f} peak={peak:5.2f} SNR={snr:4.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "metrics_smoothing.csv"), index=False)
    return df, sm0, WC


# ════════════════════════════════════════════════════════════════════════
# Fig15 — SNR 分解 vs 平滑化(なぜ平滑化が効きうるか)
# ════════════════════════════════════════════════════════════════════════
def fig15_snr(df):
    Ws = [8, 32]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    cmap = {8: "#1f77b4", 32: "#d62728"}

    ax = axes[0]
    for W in Ws:
        d = df[df.W == W].sort_values("sigma")
        ax.plot(d.sigma, d.floor, "o--", color=cmap[W], ms=4, alpha=0.7,
                label=f"ノイズ床(移動≈0) W={W}")
        ax.plot(d.sigma, d.peak, "s-", color=cmap[W], ms=4,
                label=f"信号(大移動) W={W}")
    ax.set_xlabel("平滑化スケール σ [ft]"); ax.set_ylabel("median |ΔGR|")
    ax.set_title("(a) 平滑化でノイズ床も信号も下がる\n床が信号より速く落ちれば SNR↑", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    for W in Ws:
        d = df[df.W == W].sort_values("sigma")
        ax.plot(d.sigma, d.snr, "o-", color=cmap[W], ms=5, label=f"W={W}ft")
        smax = d.loc[d.snr.idxmax()]
        ax.scatter([smax.sigma], [smax.snr], s=120, facecolors="none",
                   edgecolors=cmap[W], lw=2, zorder=5)
    ax.set_xlabel("平滑化スケール σ [ft]")
    ax.set_ylabel("SNR = 信号(大移動) / ノイズ床")
    ax.set_title("(b) SNR の平滑化依存(○=最大)\nスイートスポットがあるか", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[2]
    for W in Ws:
        d = df[df.W == W].sort_values("sigma")
        ax.plot(d.sigma, d.contrast, "o-", color=cmap[W], ms=5, label=f"W={W}ft")
    ax.set_xlabel("平滑化スケール σ [ft]")
    ax.set_ylabel("コントラスト (信号−床)/床")
    ax.set_title("(c) 移動が床をどれだけ持ち上げるか\n(=識別余地)", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    fig.suptitle("GR 平滑化と SNR — ノイズ床 vs 信号: 平滑化が床を信号より速く落とせばスイートスポットが生まれる(評価ゾーン, 全773井)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(OUT_DIR, "fig15_snr_vs_smoothing.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig15] -> {p}")


# ════════════════════════════════════════════════════════════════════════
# Fig16 — 特徴量強度(検出AUC・連鎖律相関) vs 平滑化(主結果)
# ════════════════════════════════════════════════════════════════════════
def fig16_strength(df, wells, sm0, WC):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # (a) WHEN 検出 AUC vs σ(運用 honest, 複数 W)
    ax = axes[0]
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(ALL_W)))
    for W, c in zip(ALL_W, cols):
        d = df[df.W == W].sort_values("sigma")
        ax.plot(d.sigma, d.auc, "o-", color=c, ms=4, label=f"W={W}ft")
        smax = d.loc[d.auc.idxmax()]
        ax.scatter([smax.sigma], [smax.auc], s=110, facecolors="none",
                   edgecolors=c, lw=2, zorder=5)
    ax.axhline(0.5, color="k", ls=":", lw=1, label="ランダム 0.50")
    ax.set_xlabel("平滑化スケール σ [ft]")
    ax.set_ylabel("WHEN 検出 AUC(|ΔGR| で大移動を検出)")
    ax.set_title("(a) 運用honest 特徴量強度: 検出 AUC\n○=各 W の最適 σ", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) 連鎖律相関 vs σ(物理 diagnostic, W=8/32)+ 値相関の参照線(平滑化で不変)
    ax = axes[1]
    for W, c in [(8, "#1f77b4"), (32, "#d62728")]:
        d = df[df.W == W].sort_values("sigma")
        ax.plot(d.sigma, d.r_chain, "o-", color=c, ms=4,
                label=f"連鎖律相関 r(ΔGR_平滑, ΔGR_tw) W={W}")
        smax = d.loc[d.r_chain.idxmax()]
        ax.scatter([smax.sigma], [smax.r_chain], s=110, facecolors="none",
                   edgecolors=c, lw=2, zorder=5)
    # 値アリアスは平滑化で直らない(参照): corr(平滑GR値, TVT) ≈ 0 のまま
    val_sig = [0.0, 4.0, 16.0, 48.0]
    vr = value_corr_vs_sigma(wells, val_sig)
    ax.plot(val_sig, vr, "x--", color="gray", ms=8, lw=1.2,
            label="参考: corr(平滑GR『値』, 地質位置)=エイリアス")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("平滑化スケール σ [ft]")
    ax.set_ylabel("相関")
    ax.set_title("(b) 物理diagnostic: 連鎖律相関\n『変化』は平滑化で改善 / 『値』は不変(エイリアス)", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("GR 平滑化の度合い ↔ 特徴量強度 — 検出 AUC(運用)と連鎖律相関(物理)の平滑化スイートスポット(全773井)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(OUT_DIR, "fig16_strength_vs_smoothing.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig16] -> {p}")


def value_corr_vs_sigma(wells, sigmas):
    """平滑化した GR『値』(井内標準化)と地質位置 TVT(井内中心化)の相関。"""
    out = []
    for sigma in sigmas:
        gv, tv = [], []
        for w in wells:
            pres = w["grpresent"]
            sm = smooth_masked(w, sigma)
            m = pres & np.isfinite(sm)
            if m.sum() < 50:
                continue
            g = sm[m]; t = w["tvt"][m]
            gv.append((g - g.mean()) / (g.std() + 1e-9))
            tv.append(t - np.median(t))
        gv = np.concatenate(gv); tv = np.concatenate(tv)
        mm = np.abs(tv) < 80
        out.append(np.corrcoef(gv[mm], tv[mm])[0, 1])
    return out


# ════════════════════════════════════════════════════════════════════════
# Fig17 — σ × W の 2D(平滑化と差分窓は冗長か相補か)
# ════════════════════════════════════════════════════════════════════════
def fig17_2d(df):
    sigs = sorted(df.sigma.unique())
    Ws = sorted(df.W.unique())
    AUC = np.full((len(sigs), len(Ws)), np.nan)
    RCH = np.full((len(sigs), len(Ws)), np.nan)
    for i, s in enumerate(sigs):
        for j, W in enumerate(Ws):
            r = df[(df.sigma == s) & (df.W == W)]
            if len(r):
                AUC[i, j] = r.auc.values[0]; RCH[i, j] = r.r_chain.values[0]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, M, title, cb in [
        (axes[0], AUC, "(a) WHEN 検出 AUC(運用honest)", "AUC"),
        (axes[1], RCH, "(b) 連鎖律相関 r(物理)", "r"),
    ]:
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="inferno")
        ax.set_xticks(range(len(Ws))); ax.set_xticklabels(Ws)
        ax.set_yticks(range(len(sigs))); ax.set_yticklabels([f"{s:.0f}" for s in sigs])
        ax.set_xlabel("差分窓 W [ft]"); ax.set_ylabel("平滑化 σ [ft]")
        ax.set_title(title, fontsize=11)
        # 各 W 列の最大セルに印(列ごとの最適 σ)
        for j in range(len(Ws)):
            col = M[:, j]
            if np.isfinite(col).any():
                i = int(np.nanargmax(col))
                ax.scatter([j], [i], s=90, facecolors="none", edgecolors="cyan", lw=2)
        for i in range(len(sigs)):
            for j in range(len(Ws)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                            fontsize=7, color="w")
        fig.colorbar(im, ax=ax, label=cb)
    fig.suptitle("平滑化 σ × 差分窓 W の 2D — 両方ローパス: 最適 σ は W とともに増える(シアン○=列最適)か、平滑化は窓で代替可能か",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(OUT_DIR, "fig17_sigma_window_2d.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig17] -> {p}")


# ════════════════════════════════════════════════════════════════════════
# Fig18 — スペクトル: GR の「ノイズ帯 vs 信号帯」と平滑化カットオフ
# ════════════════════════════════════════════════════════════════════════
def _longest_present_segment(pres):
    """最長の連続 present 区間 (start,end) を返す。"""
    idx = np.where(pres)[0]
    if len(idx) == 0:
        return None
    splits = np.where(np.diff(idx) > 1)[0]
    segs = np.split(idx, splits + 1)
    seg = max(segs, key=len)
    return seg[0], seg[-1] + 1


def fig18_spectrum(wells):
    """観測 GR と『移動由来 GR=GR_tw(TVT(MD))』のスペクトル/コヒーレンス。
    コヒーレンスは全井の相互スペクトルを累積して推定(井ごと推定は標本不足で 1 に張り付くため)。
    高コヒーレンス帯=信号帯、低い帯=ノイズ帯。ガウシアン平滑のカットオフを重ねる。"""
    fs = 1.0  # cycles/ft(MD 1ft 刻み)
    NPER = 128
    Sxx = Syy = None; Sxy = None; nseg = 0
    for w in wells:
        seg = _longest_present_segment(w["grpresent"])
        if seg is None:
            continue
        a, b = seg
        if b - a < NPER + 8:
            continue
        gr = w["gr"][a:b]
        tvt = w["tvt"][a:b]
        # 移動由来 GR(横不均質ゼロなら観測されるはずの GR)= GR_tw(TVT(MD))(真TVT, diagnostic)
        g = w["tw_grid"]; gg = w["tw_gr_raw"]
        pred = np.interp(tvt, g, gg)               # 範囲外は端値(大勢に影響なし)
        gr = gr - gr.mean(); pred = pred - pred.mean()
        if gr.std() < 1e-6 or pred.std() < 1e-6:
            continue
        f, pxx = welch(gr, fs=fs, nperseg=NPER)
        _, pyy = welch(pred, fs=fs, nperseg=NPER)
        _, pxy = csd(gr, pred, fs=fs, nperseg=NPER)   # 複素相互スペクトル
        if Sxx is None:
            Sxx = np.zeros_like(pxx); Syy = np.zeros_like(pyy); Sxy = np.zeros_like(pxy)
            fnat = f
        Sxx += pxx; Syy += pyy; Sxy += pxy; nseg += 1
    # 全井累積からの大標本コヒーレンス²(x,y は MD 同軸=位相整合 → 累積は建設的)
    coh2 = np.abs(Sxy) ** 2 / (Sxx * Syy + 1e-30)
    pos = fnat > 0
    wl = 1.0 / fnat[pos]                           # 波長 [ft]
    Pobs = Sxx[pos]; Psig = Syy[pos]; coh2 = coh2[pos]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    ax.loglog(wl, Pobs / Pobs.max(), "-", color="#1f77b4", lw=1.8, label="観測 GR(全成分)")
    ax.loglog(wl, Psig / Psig.max(), "-", color="#d62728", lw=1.8,
              label="移動由来 GR = GR_tw(TVT(MD))(信号)")
    ax.set_xlabel("波長 λ = 1/f [ft](右ほど長波長=滑らか)")
    ax.set_ylabel("正規化パワースペクトル")
    ax.set_title("(a) GR のスペクトル: 信号(移動由来)は長波長寄り\n観測は短波長(ギザギザ)まで分布", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    ax.semilogx(wl, coh2, "-", color="#6a3d9a", lw=2.0)
    # コヒーレンスが 0.5 を切る波長(信号帯/ノイズ帯の境界)を推定
    lam_half = np.nan
    order = np.argsort(wl)
    wls, cs = wl[order], coh2[order]
    below = np.where(cs < 0.5)[0]
    if len(below):
        lam_half = wls[below[-1]]
        ax.axvline(lam_half, color="k", ls="-", lw=1.0, alpha=0.5)
        ax.text(lam_half, 0.55, f"coh²=0.5\nλ≈{lam_half:.0f}ft", fontsize=8, ha="center")
    ax.set_xlabel("波長 λ = 1/f [ft]")
    ax.set_ylabel("コヒーレンス²(観測 GR ↔ 移動由来 GR)")
    ax.set_title("(b) どの波長で観測 GR が移動で説明されるか\n短波長=低コヒーレンス=ノイズ帯(平滑化すべき)", fontsize=11)
    ax.grid(alpha=0.3, which="both")
    # ガウシアン σ の半パワー波長 λ_c ≈ 2π σ / sqrt(2 ln2) ≈ 5.34 σ を縦線で
    for sigma, col in [(2, "#2ca02c"), (4, "#ff7f0e"), (8, "#e377c2"), (16, "#17becf")]:
        lam_c = 5.336 * sigma
        ax.axvline(lam_c, color=col, ls="--", lw=1.2, alpha=0.8)
        ax.text(lam_c, 0.05, f"σ={sigma}\n(λc≈{lam_c:.0f})", color=col,
                fontsize=7, ha="center", va="bottom")
    ax.set_ylim(0, 1.0)

    fig.suptitle(f"GR のスペクトル分解 — 信号(移動由来)は長波長・ノイズは短波長。"
                 f"平滑化はノイズ帯を削る低域通過(全井累積, n={nseg})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(OUT_DIR, "fig18_spectrum.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    pd.DataFrame({"wavelength_ft": wl, "freq_cpf": fnat[pos],
                  "psd_obs": Pobs / Pobs.max(), "psd_signal": Psig / Psig.max(),
                  "coherence2": coh2}).to_csv(
        os.path.join(OUT_DIR, "metrics_spectrum.csv"), index=False)
    print(f"  [fig18] n_seg={nseg}  coh2<0.5 at λ≈{lam_half:.0f}ft -> {p}")


# ════════════════════════════════════════════════════════════════════════
# Fig19 — 例井: 生 vs 平滑の GR 変化(ノイズ抑制の視覚確認)
# ════════════════════════════════════════════════════════════════════════
def fig19_examples(wells, W=16, sig_opt=6.0):
    # 評価ゾーンに GR があり、移動が豊富な井を選ぶ
    scored = []
    for w in wells:
        after = ~w["ps_mask"]; pres = w["grpresent"]
        m = after & pres
        if m.sum() < 400:
            continue
        tvt = w["tvt"]
        mv = np.nanstd(tvt[W:][after[W:]] - tvt[:-W][after[W:]]) if (after[W:]).sum() > 50 else 0
        scored.append((mv, w))
    scored.sort(key=lambda z: -z[0])
    picks = [w for _, w in scored[:3]]

    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=False)
    for ax, w in zip(axes, picks):
        md = w["md"]; pres = w["grpresent"]; after = ~w["ps_mask"]
        sm_raw = smooth_masked(w, 0.0)
        sm_opt = smooth_masked(w, sig_opt)
        dgr_raw = np.abs(sm_raw[W:] - sm_raw[:-W])
        dgr_opt = np.abs(sm_opt[W:] - sm_opt[:-W])
        dtvt = np.abs(w["tvt"][W:] - w["tvt"][:-W])
        mdm = 0.5 * (md[W:] + md[:-W])
        ok = pres[W:] & pres[:-W] & after[W:]
        ax.plot(mdm[ok], dgr_raw[ok], color="#bbbbbb", lw=0.8, label="生 |ΔGR|(σ=0)")
        ax.plot(mdm[ok], dgr_opt[ok], color="#1f77b4", lw=1.5, label=f"平滑 |ΔGR|(σ={sig_opt:.0f}ft)")
        ax2 = ax.twinx()
        ax2.plot(mdm[ok], dtvt[ok], color="#d62728", lw=1.3, alpha=0.8, label="真の地層移動 |ΔTVT|")
        ax2.set_ylabel("|ΔTVT| [ft]", color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")
        ax.set_title(f"{w['sid']}  評価ゾーン(窓 {W}ft)", fontsize=10)
        ax.set_xlabel("MD [ft]"); ax.set_ylabel("|ΔGR|")
        l1, la1 = ax.get_legend_handles_labels(); l2, la2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, la1 + la2, fontsize=8, loc="upper right")
    fig.suptitle(f"例井: 平滑化はギザギザの |ΔGR| ノイズを抑え、真の地層移動 |ΔTVT| に同調した山を残す(σ={sig_opt:.0f}ft)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(OUT_DIR, "fig19_examples.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"  [fig19] -> {p}")


# ════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None)
    args = ap.parse_args()
    print("=== exp050 追補4: GR 平滑化の度合い ↔ 特徴量強度 ===")
    wells = V.load_all(args.nwells)
    if not wells:
        print("no wells"); return

    df, sm0, WC = sweep(wells)
    print("[fig15] SNR 分解 …");      fig15_snr(df)
    print("[fig16] 特徴量強度 …");    fig16_strength(df, wells, sm0, WC)
    print("[fig17] σ×W 2D …");        fig17_2d(df)
    print("[fig18] スペクトル …");    fig18_spectrum(wells)
    print("[fig19] 例井 …");          fig19_examples(wells)

    # サマリ
    best_auc = df.loc[df.auc.idxmax()]
    best_rch = df.loc[df.r_chain.idxmax()]
    print("\n=== サマリ ===")
    print(f"検出 AUC 最大:    σ={best_auc.sigma}ft W={best_auc.W}ft  AUC={best_auc.auc:.3f}")
    print(f"連鎖律相関 最大:  σ={best_rch.sigma}ft W={best_rch.W}ft  r={best_rch.r_chain:.3f}")
    for W in ALL_W:
        d = df[df.W == W]
        b = d.loc[d.auc.idxmax()]
        raw = d[d.sigma == 0].auc.values[0]
        print(f"  W={W:3d}: 最適 σ={b.sigma:4.1f}ft  AUC {raw:.3f}(生)→{b.auc:.3f}  (Δ={b.auc-raw:+.3f})")


if __name__ == "__main__":
    main()
