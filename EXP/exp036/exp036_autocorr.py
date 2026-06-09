"""
exp036 — 「Wellbore を時系列として扱う意味はあるか?」: 残差の自己相関診断。

最強 baseline (lin2 = 0.62727·sel + 0.70731·uk) を引いた後の残差
    e_lin2(md) = target − lin2
を MD 方向(1ft 間隔)の系列とみなし、

  Part A: 系列構造 ── level ACF / 増分ACF / 分散比 VR(k)  (RW か、それ以上か)
  Part B: 地質条件で層別 ── seed_std / 外挿度 / gr_nan / typewell群
  Part C: reachability ── corr(e_lin2, MA_W(gr_mismatch)) を窓 W でスイープ
          (シーケンスで積分する固有の価値 = pointwise W=1 から伸びるか)

を計算する。リーク列(ANCC..BUDA)・真TVT は一切使わない(全て本番テスト合法)。

出力: exp036_wells.csv / exp036_report.txt / fig_*.png
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  日本語の文字化け防止(CLAUDE.md ルール)
import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FEAT = ROOT / "EXP" / "exp035" / "exp035_features.npz"
WSTAT = ROOT / "EXP" / "exp019" / "cache_well_stats.csv"

LIN2_A, LIN2_B = 0.62727, 0.70731

LEVEL_LAGS = [1, 5, 10, 25, 50, 100]
INC_LAGS = [1, 2, 5]
VR_KS = [2, 5, 10, 25, 50, 100, 200]
MA_WS = [1, 5, 15, 25, 50, 100, 200]   # W=1 == pointwise
MIN_N = 50          # 指標を計算する最小評価ゾーン長
REP = []            # report buffer


def log(s=""):
    print(s, flush=True)
    REP.append(s)


def centered_ma(x, w):
    """中心移動平均(端は窓を縮める)。bi-directional GRU の acausal 性に対応。"""
    if w <= 1:
        return x.copy()
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    half = w // 2
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    return (c[hi] - c[lo]) / (hi - lo)


def safe_corr(a, b):
    if len(a) < 8:
        return np.nan
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-9 or sb < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def main():
    d = np.load(FEAT, allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64)
    uk = d["uk_delta"].astype(np.float64)
    target = d["target"].astype(np.float64)
    gr_mm = d["gr_mismatch"].astype(np.float64)
    gr_miss = d["gr_missing"].astype(np.float64)
    dz = d["dz_dmd"].astype(np.float64)
    well = d["well"].astype(str)
    group = d["group"].astype(int)
    M = len(target)

    lin2 = LIN2_A * sel + LIN2_B * uk
    e = target - lin2            # ★ シーケンスモデルが学ぶべき残差
    e_uk = target - uk           # gr_mismatch は UK 予測で作られているので参照用

    # checksums (= 公式 773 pooled CV)
    def pooled(x):
        return float(np.sqrt(np.mean(x ** 2)))
    log("=== checksums (pooled ΔTVT RMSE) ===")
    log(f"  flat persistence  = {pooled(target):.4f}   (exp001 = 15.9099)")
    log(f"  selector-PF       = {pooled(target - sel):.4f}   (exp034 = 10.586)")
    log(f"  offset-UK         = {pooled(e_uk):.4f}   (exp034 = 10.641)")
    log(f"  lin2 (stack)      = {pooled(e):.4f}   (exp034 = 8.568)  ← 残差の基準")
    log("")

    # canonical contiguous blocks
    order = list(dict.fromkeys(well.tolist()))
    starts = {}
    pos = 0
    bounds = []
    for wid in order:
        sz = 0
        j = pos
        while j < M and well[j] == wid:
            sz += 1
            j += 1
        bounds.append((wid, pos, pos + sz))
        pos += sz
    assert pos == M

    # ---- pooled accumulators (Part A & C) ----
    # increment ACF (per-well demeaned increments)
    inc_num = {k: 0.0 for k in INC_LAGS}
    inc_den = 0.0
    # variance ratio
    vr_sumk = {k: 0.0 for k in VR_KS}
    vr_cntk = {k: 0 for k in VR_KS}
    vr_sum1 = 0.0
    vr_cnt1 = 0
    # level ACF (pooled, demeaned per well)
    lev_num = {k: 0.0 for k in LEVEL_LAGS}
    lev_den = 0.0
    # MA-corr pooled (sign-aligned: accumulate via per-well; pooled reported as median of per-well)

    rows = []
    for wid, a, b in bounds:
        ew = e[a:b]
        n = len(ew)
        gmm = gr_mm[a:b]
        gmiss = gr_miss[a:b]
        dzw = dz[a:b]
        euw = e_uk[a:b]
        rec = {"wid": wid, "group": int(group[a]), "n": n,
               "rmse_e_well": float(np.sqrt(np.mean(ew ** 2))),
               "std_e": float(np.std(ew))}

        if n >= MIN_N:
            dd = np.diff(ew)
            ddc = dd - dd.mean()           # 井内 demean (net drift 除去)
            den = float(np.sum(ddc[:-1] ** 2)) if len(ddc) > 1 else 0.0
            # increment ACF (pooled accumulate; per-well lag1 stored)
            for k in INC_LAGS:
                if len(ddc) > k:
                    inc_num[k] += float(np.sum(ddc[:-k] * ddc[k:]))
            inc_den += float(np.sum(ddc ** 2))
            rec["rho1_inc"] = (float(np.sum(ddc[:-1] * ddc[1:])) /
                               (np.sum(ddc ** 2) + 1e-12))
            # variance ratio
            var1 = float(np.mean(dd ** 2))
            vr_sum1 += float(np.sum(dd ** 2)); vr_cnt1 += len(dd)
            for k in VR_KS:
                if n > k:
                    diff_k = ew[k:] - ew[:-k]
                    vr_sumk[k] += float(np.sum(diff_k ** 2))
                    vr_cntk[k] += len(diff_k)
                    if k == 100:
                        rec["VR100"] = (np.mean(diff_k ** 2) / (100 * var1 + 1e-12))
            # level ACF (demeaned)
            ec = ew - ew.mean()
            lden = float(np.sum(ec ** 2))
            lev_den += lden
            for k in LEVEL_LAGS:
                if n > k:
                    lev_num[k] += float(np.sum(ec[:-k] * ec[k:]))
            rec["acf_e_lag25"] = (float(np.sum(ec[:-25] * ec[25:])) / (lden + 1e-12)
                                  if n > 25 else np.nan)

        # ---- Part C: reachability corr(e, MA_W(gr_mismatch)) ----
        # all points
        for w in MA_WS:
            ma = centered_ma(gmm, w)
            rec[f"corr_e_W{w}"] = safe_corr(ew, ma)
            rec[f"corr_euk_W{w}"] = safe_corr(euw, ma)
        # observed-GR-only clean version (mask interpolated)
        obs = gmiss < 0.5
        if obs.sum() >= 30:
            for w in MA_WS:
                ma = centered_ma(gmm, w)   # MA over full series, sampled at obs
                rec[f"corr_e_obs_W{w}"] = safe_corr(ew[obs], ma[obs])
        # observed dip vs residual increment
        rec["corr_de_dz"] = safe_corr(np.diff(ew), dzw[1:]) if n >= MIN_N else np.nan
        rows.append(rec)

    df = pd.DataFrame(rows)
    ws = pd.read_csv(WSTAT).rename(columns={"wid": "wid"})
    df = df.merge(ws[["wid", "seed_std_max", "nbr_dist_meanK", "gr_nan_frac",
                      "knn_known_rmse", "true_drift_max", "typewell_group"]],
                  on="wid", how="left")

    # =========================================================
    # Part A — pooled 系列構造
    # =========================================================
    log("=== Part A — 残差 e_lin2 の系列構造 (pooled, 773井) ===")
    log("  [level ACF]  (井内demean; 非定常RWなので参考値. RW→lag大でも緩やかに残る)")
    for k in LEVEL_LAGS:
        log(f"    lag{k:>4}ft : {lev_num[k]/ (lev_den+1e-12):+.3f}")
    log("  [increment ACF]  (井内demean増分; ★RW→≈0, ≠0なら短距離で読めるwiggle)")
    for k in INC_LAGS:
        log(f"    lag{k:>3}ft : {inc_num[k]/(inc_den+1e-12):+.4f}")
    log("  [variance ratio VR(k) = Var(e[t+k]-e[t]) / (k·Var(Δe))]")
    log("    (=1 RW / >1 トレンド・momentum / <1 平均回帰)")
    var1_pool = vr_sum1 / max(vr_cnt1, 1)
    vr_prof = {}
    for k in VR_KS:
        vr = (vr_sumk[k] / max(vr_cntk[k], 1)) / (k * var1_pool + 1e-12)
        vr_prof[k] = vr
        log(f"    k={k:>4}ft : VR={vr:.3f}")
    log("")

    # =========================================================
    # Part C — pooled reachability (per-well corr の中央値 / |.|)
    # =========================================================
    log("=== Part C — reachability: corr(e_lin2, MA_W(gr_mismatch)) ===")
    log("  W=1 は pointwise。W で |corr| が伸びれば『系列で積分する』固有の価値。")
    log("  (per-well corr の中央値、および |corr| の中央値・>0.1 割合)")
    log(f"  {'W(ft)':>6} | {'median(corr)':>13} | {'median|corr|':>12} | {'%|corr|>.1':>10} | {'med|corr| obs-only':>18}")
    for w in MA_WS:
        c = df[f"corr_e_W{w}"].dropna().values
        cobs_col = f"corr_e_obs_W{w}"
        cobs = df[cobs_col].dropna().values if cobs_col in df else np.array([])
        med = np.median(c)
        amed = np.median(np.abs(c))
        frac = float(np.mean(np.abs(c) > 0.1))
        aobs = np.median(np.abs(cobs)) if len(cobs) else np.nan
        log(f"  {w:>6} | {med:>+13.3f} | {amed:>12.3f} | {frac:>10.1%} | {aobs:>18.3f}")
    # 参照: e_uk (gr_mismatch が UK で作られているので最も整合するはず)
    log("  [参照] corr(e_UK, MA_W(gr_mismatch)) median|corr| (gr_mismatch の素の届き方):")
    log("    " + "  ".join(f"W{w}={np.median(np.abs(df[f'corr_euk_W{w}'].dropna().values)):.3f}"
                           for w in MA_WS))
    log(f"  corr(Δe, dz_dmd) median|.| = {np.median(np.abs(df['corr_de_dz'].dropna().values)):.3f}")
    log("")

    # =========================================================
    # Part B — 地質条件で層別
    # =========================================================
    log("=== Part B — 地質条件で層別 ===")

    def best_W_corr(row):
        vals = [(w, row.get(f"corr_e_W{w}", np.nan)) for w in MA_WS]
        vals = [(w, v) for w, v in vals if np.isfinite(v)]
        if not vals:
            return np.nan, np.nan
        w, v = max(vals, key=lambda t: abs(t[1]))
        return abs(v), w
    bw = df.apply(best_W_corr, axis=1, result_type="expand")
    df["best_absc"] = bw[0]
    df["best_W"] = bw[1]
    df["gain_seq"] = df["best_absc"] - df["corr_e_W1"].abs()   # 系列で稼ぐ corr 上昇

    def strat(col, qcuts=(0.25, 0.5, 0.75), labels=("Q1", "Q2", "Q3", "Q4")):
        sub = df.dropna(subset=[col, "best_absc"]).copy()
        qs = sub[col].quantile(list(qcuts)).values
        def bin_(v):
            return labels[int(np.searchsorted(qs, v, side="right"))]
        sub["_b"] = sub[col].apply(bin_)
        log(f"  [by {col}]  (分位; n / VR100 / |corr|@pointwise / |corr|@bestW / Δseq / rmse_e)")
        for lb in labels:
            g = sub[sub["_b"] == lb]
            if len(g) == 0:
                continue
            log(f"    {lb}({col}∈[{g[col].min():.3g},{g[col].max():.3g}]) "
                f"n={len(g):>3} VR100={g['VR100'].median():.2f} "
                f"pw={g['corr_e_W1'].abs().median():.3f} "
                f"best={g['best_absc'].median():.3f} "
                f"Δseq={g['gain_seq'].median():+.3f} "
                f"rmse={g['rmse_e_well'].median():.2f}")
        log("")

    for c in ["seed_std_max", "nbr_dist_meanK", "gr_nan_frac", "knn_known_rmse", "true_drift_max"]:
        strat(c)

    # typewell群サイズ別(大群=情報多い vs 小群)
    gsz = df.groupby("typewell_group")["wid"].transform("count")
    df["grp_size"] = gsz
    strat("grp_size")

    # =========================================================
    # 符号スクランブル: gr_mismatch は各井で当てるが符号が井毎に反転?
    # =========================================================
    log("=== 符号スクランブル検査 (signed corr vs |corr|) ===")
    cW = df["corr_e_W25"].dropna().values
    log(f"  corr(e, MA25(gr_mm)): signed median={np.median(cW):+.3f}  |median|={np.median(np.abs(cW)):.3f}")
    log(f"    符号 +の井={np.mean(cW>0):.1%} / −の井={np.mean(cW<0):.1%}  "
        f"(signed≈0 かつ |.|大 → 井毎に符号反転 = 局所typewell-GR勾配の反転)")
    log("")

    # =========================================================
    # Part D — 実現可能 RMSE: 天井(per-well slope) と 床(grouped-CV linear)
    # =========================================================
    log("=== Part D — 残差をどれだけ削れるか (lin2 残差 8.568 基準) ===")
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold

    # 天井: 各井で best-W MA(gr_mm) を 1スロープ(+井内mean許可)で除去 = 過学習側上限
    e_ceil = e.copy()
    for wid, a, b in bounds:
        ew = e[a:b]; gmm = gr_mm[a:b]
        if b - a < MIN_N:
            continue
        bw = int(df.loc[df.wid == wid, "best_W"].values[0]) if (df.wid == wid).any() else 25
        ma = centered_ma(gmm, max(bw, 1))
        ma = ma - ma.mean(); ev2 = ew - ew.mean()
        denom = float(np.sum(ma * ma))
        a_hat = float(np.sum(ma * ev2) / denom) if denom > 1e-9 else 0.0
        e_ceil[a:b] = ew - a_hat * ma          # 揺らぎ成分のみ除去(levelは残す=fair)
    log(f"  [天井] per-well best-W slope (in-sample, 揺らぎのみ) : {pooled(e_ceil):.4f}  "
        f"(Δ {pooled(e_ceil)-pooled(e):+.3f})")

    # 床: grouped 5-fold linear ridge。pointwise vs +sequence(窓/累積)
    def cummean(x):
        c = np.cumsum(x); return c / np.arange(1, len(x) + 1)
    ma25 = np.zeros(M); ma100 = np.zeros(M); cmm = np.zeros(M); gz_ma25 = np.zeros(M)
    for wid, a, b in bounds:
        ma25[a:b] = centered_ma(gr_mm[a:b], 25)
        ma100[a:b] = centered_ma(gr_mm[a:b], 100)
        cmm[a:b] = cummean(gr_mm[a:b])
        gz_ma25[a:b] = centered_ma(d["gr_z"][a:b].astype(np.float64), 25)
    Xpw = np.column_stack([gr_mm, d["gr_z"].astype(np.float64), d["dgr"].astype(np.float64), dz]).astype(np.float32)
    Xseq = np.column_stack([gr_mm, d["gr_z"].astype(np.float64), d["dgr"].astype(np.float64), dz,
                            ma25, ma100, cmm, gz_ma25]).astype(np.float32)
    gkf = GroupKFold(n_splits=5)
    grp_arr = group
    CAP = 8.0

    def cv_resid(X):
        pred = np.zeros(M)
        for tr, te in gkf.split(X, e, grp_arr):
            sc = StandardScaler().fit(X[tr])
            rg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), e[tr])
            pred[te] = np.clip(rg.predict(sc.transform(X[te])), -CAP, CAP)
        return pooled(e - pred), pred
    r_pw, _ = cv_resid(Xpw)
    r_sq, _ = cv_resid(Xseq)
    log(f"  [床] grouped-5fold linear  pointwise : {r_pw:.4f}  (Δ {r_pw-pooled(e):+.3f})")
    log(f"  [床] grouped-5fold linear  +sequence : {r_sq:.4f}  (Δ {r_sq-pooled(e):+.3f}; "
        f"系列追加分 {r_sq-r_pw:+.3f})")
    log("  注: 線形床は符号反転を吸収できず過小評価。bi-GRU の天井は per-well |corr| 側(局所勾配を学べば届く)")
    log("")

    # =========================================================
    # 図
    # =========================================================
    # fig1: VR profile + increment ACF
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ks = list(vr_prof.keys())
    ax[0].axhline(1.0, color="gray", ls="--", lw=1, label="RW (=1)")
    ax[0].plot(ks, [vr_prof[k] for k in ks], "o-", color="C0")
    ax[0].set_xscale("log"); ax[0].set_xlabel("horizon k (ft)")
    ax[0].set_ylabel("variance ratio VR(k)")
    ax[0].set_title("Part A: VR profile (=1 → random walk)"); ax[0].legend()
    ax[1].axhline(0.0, color="gray", ls="--", lw=1)
    ax[1].bar([str(k) for k in INC_LAGS], [inc_num[k]/(inc_den+1e-12) for k in INC_LAGS], color="C1")
    ax[1].set_xlabel("increment lag (ft)"); ax[1].set_ylabel("ACF of Δe")
    ax[1].set_title("Part A: increment ACF (≈0 → RW)")
    fig.tight_layout(); fig.savefig(HERE / "fig_A_structure.png", dpi=110); plt.close(fig)

    # fig2: MA-corr sweep (median|corr| vs W) all vs obs-only, + e_uk reference
    fig, ax = plt.subplots(figsize=(7, 4.5))
    yall = [np.median(np.abs(df[f"corr_e_W{w}"].dropna().values)) for w in MA_WS]
    yobs = [np.median(np.abs(df[f"corr_e_obs_W{w}"].dropna().values))
            if f"corr_e_obs_W{w}" in df else np.nan for w in MA_WS]
    yuk = [np.median(np.abs(df[f"corr_euk_W{w}"].dropna().values)) for w in MA_WS]
    ax.plot(MA_WS, yall, "o-", label="|corr(e_lin2, MA(gr_mm))|")
    ax.plot(MA_WS, yobs, "s--", label="同, GR観測点のみ")
    ax.plot(MA_WS, yuk, "^:", color="gray", label="参照: |corr(e_UK, MA(gr_mm))|")
    ax.set_xscale("log"); ax.set_xlabel("MA window W (ft)  [W=1 = pointwise]")
    ax.set_ylabel("median per-well |corr|")
    ax.set_title("Part C: reachability — 系列積分で相関は伸びるか")
    ax.legend(); fig.tight_layout()
    fig.savefig(HERE / "fig_C_reachability.png", dpi=110); plt.close(fig)

    # fig3: best |corr| 分布 + seed_std 散布
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(df["best_absc"].dropna(), bins=40, color="C2")
    ax[0].axvline(df["best_absc"].median(), color="k", ls="--",
                  label=f"median={df['best_absc'].median():.3f}")
    ax[0].set_xlabel("per-well best |corr(e, MA(gr_mm))|"); ax[0].set_ylabel("# wells")
    ax[0].set_title("Part C: reachability の井別分布"); ax[0].legend()
    s = df.dropna(subset=["seed_std_max", "best_absc"])
    ax[1].scatter(s["seed_std_max"], s["best_absc"], s=8, alpha=0.4)
    ax[1].set_xlabel("seed_std_max (PF困難度)"); ax[1].set_ylabel("best |corr|")
    ax[1].set_title("Part B: 困難度 vs reachability")
    fig.tight_layout(); fig.savefig(HERE / "fig_B_strat.png", dpi=110); plt.close(fig)

    # save
    df.to_csv(HERE / "exp036_wells.csv", index=False)
    (HERE / "exp036_report.txt").write_text("\n".join(REP))
    log(f"[saved] exp036_wells.csv ({len(df)} wells), exp036_report.txt, fig_*.png")

    # ---- 要約判定 ----
    log("\n=== 要約 ===")
    pw = df["corr_e_W1"].abs().median()
    best = df["best_absc"].median()
    log(f"  残差 e_lin2 RMSE = {pooled(e):.3f} (flat 15.91 / uk 10.64 / 残差基準)")
    log(f"  VR(100)={vr_prof[100]:.2f}, increment-ACF(lag1)={inc_num[1]/(inc_den+1e-12):+.3f}")
    log(f"  reachability: pointwise median|corr|={pw:.3f} → bestW median|corr|={best:.3f} "
        f"(系列で +{best-pw:+.3f})")
    log(f"  系列で corr が伸びた井の割合(Δseq>0.02)= {(df['gain_seq']>0.02).mean():.1%}")


if __name__ == "__main__":
    main()
