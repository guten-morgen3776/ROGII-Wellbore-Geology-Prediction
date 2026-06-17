"""
exp073: 水平井 GR と 垂直参照井(typewell) GR のマッチング残差の定量化

問い:
  「正解の TVT が分かっている」状態で、各 HW 点の測定 GR は、その真 TVT における
  typewell の GR とどの程度ずれているのか。
  - ズレが小さい => GR から TVT を当てる手がかりが信頼でき、GRマッチングの上限は高い。
  - ズレが大きい => 上限は低い。

定義する残差:
  r_i = GR_hw(i) - GR_tw( TVT_true(i) )
  ここで GR_tw(.) は typewell の (TVT, GR) を TVT について線形補間したもの。
  TW の TVT レンジ外の点は除外(端の張り付き補間を避ける)。

複数の粒度で定量化:
  (A) 点単位(最も細かい)。zone別: all / input(build section) / eval(lateral)
  (B) 縦方向スムージング窓 s ∈ {1,3,5,11,21,51,whole} ft … 粒度=縦分解能
  (C) per-well の level offset を除去 => 「校正/レベルずれ」と「形状ずれ」に分解
  (D) build section での GR_hw vs GR_tw(TVT) の相関(log character の一致度)
  (E) シフト・マッチング模擬: 真TVTを伏せて GR で TVT を推定したときの誤差(ft)。
      => 残差を競技指標(ft RMSE)の「上限」に翻訳。persistence(15.9ft)と比較。

出力: 数値(JSON + コンソール)、図(.png)。
"""
import os, glob, json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")

PERSISTENCE_CV = 15.91  # exp001 flat persistence pooled CV (ft) — 比較基準

BLOCK_FT = [1, 5, 10, 25, 50, 100, 250]  # 空間集約スケール(ft)。粒度=この長さで平均
SHIFT_GRID = np.arange(-40.0, 40.01, 1.0)  # マッチング模擬のTVTシフト候補(ft)


def well_ids():
    paths = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
    return [os.path.basename(p).split("__")[0] for p in paths]


def load_well(w):
    h = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    t = pd.read_csv(os.path.join(TRAIN, f"{w}__typewell.csv"))
    t = t.dropna(subset=["TVT", "GR"]).sort_values("TVT").reset_index(drop=True)
    # 重複TVTを潰す(線形補間の単調性確保)
    t = t.groupby("TVT", as_index=False)["GR"].mean()
    return h, t


def tw_interp(t, tvt, smooth_ft=1):
    """typewell GR を TVT について補間。smooth_ft>1 なら TW を移動平均してから補間。
    TW レンジ外は NaN。"""
    gtw = t["GR"].values.astype(float)
    ttw = t["TVT"].values.astype(float)
    if smooth_ft and smooth_ft > 1:
        step = np.median(np.diff(ttw)) if len(ttw) > 1 else 0.5
        win = max(1, int(round(smooth_ft / max(step, 1e-9))))
        if win > 1:
            k = np.ones(win) / win
            gtw = np.convolve(gtw, k, mode="same")
    out = np.interp(tvt, ttw, gtw, left=np.nan, right=np.nan)
    # np.interp は範囲外を left/right にしてくれる(NaN指定)
    return out


def moving_avg(x, win):
    """NaN を無視する移動平均(欠損があっても近傍の有効値で平均)。"""
    x = x.astype(float)
    if win <= 1:
        return x
    mask = np.isfinite(x).astype(float)
    xf = np.where(np.isfinite(x), x, 0.0)
    k = np.ones(win)
    num = np.convolve(xf, k, mode="same")
    den = np.convolve(mask, k, mode="same")
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    return out


def analyze_well(w):
    h, t = load_well(w)
    if len(t) < 5:
        return None
    md = h["MD"].values.astype(float)
    gr_hw = h["GR"].values.astype(float)
    tvt = h["TVT"].values.astype(float)
    is_eval = h["TVT_input"].isna().values
    md_step = np.median(np.diff(md)) if len(md) > 1 else 1.0

    res = {"well": w, "n": int(len(h)), "n_eval": int(is_eval.sum())}
    # HW GR 欠損率(GRが無ければそもそもマッチング不可)
    res["gr_nan_frac_eval"] = float(np.isnan(gr_hw[is_eval]).mean()) if is_eval.any() else np.nan
    res["gr_nan_frac_all"] = float(np.isnan(gr_hw).mean())

    # --- (A) 点単位の生残差 ---
    gr_tw_at_true = tw_interp(t, tvt, smooth_ft=1)
    r = gr_hw - gr_tw_at_true  # 残差
    valid = np.isfinite(r)
    res["cov_all"] = float(np.mean(valid))
    res["cov_eval"] = float(np.mean(valid[is_eval])) if is_eval.any() else np.nan

    for zone, mask in [("all", valid), ("input", valid & ~is_eval), ("eval", valid & is_eval)]:
        rr = r[mask]
        gg = gr_hw[mask]
        if len(rr) < 5:
            for k in ["bias", "std", "rmse", "mae", "p90abs", "grstd", "normstd"]:
                res[f"{zone}_{k}"] = np.nan
            continue
        res[f"{zone}_bias"] = float(np.mean(rr))
        res[f"{zone}_std"] = float(np.std(rr))
        res[f"{zone}_rmse"] = float(np.sqrt(np.mean(rr ** 2)))
        res[f"{zone}_mae"] = float(np.mean(np.abs(rr)))
        res[f"{zone}_p90abs"] = float(np.percentile(np.abs(rr), 90))
        res[f"{zone}_grstd"] = float(np.std(gg))
        res[f"{zone}_normstd"] = float(np.std(rr) / (np.std(gg) + 1e-9))

    # --- (B) 空間集約スケール L ごとの eval 残差 std ---
    # eval点の残差 r_i を MD方向に長さ L ft のブロックで平均し、その block-mean のばらつき(std)。
    # L が大きいほど高周波ノイズが平均され、最終的に level offset に収束。
    # 「TVTを区間Lの単位で当てるなら、GRはどこまで残差を残すか」=予測粒度ごとの上限。
    m = valid & is_eval
    if m.sum() >= 5:
        md_e = md[m]
        r_e = r[m]
        for L in BLOCK_FT:
            if L <= 1:
                res[f"eval_blkstd_L{L}"] = float(np.std(r_e))
                continue
            blk = np.floor((md_e - md_e.min()) / L).astype(int)
            means = pd.Series(r_e).groupby(blk).mean().values
            res[f"eval_blkstd_L{L}"] = float(np.std(means)) if len(means) >= 2 else np.nan
        res["eval_level_offset"] = float(np.mean(r_e))  # HW平均 - TW(真TVT)平均 = L→∞極限
    else:
        for L in BLOCK_FT:
            res[f"eval_blkstd_L{L}"] = np.nan
        res["eval_level_offset"] = np.nan

    # --- (C) level offset 除去後(eval) ---
    m = valid & is_eval
    if m.sum() >= 5:
        rr = r[m]
        res["eval_std_demean"] = float(np.std(rr - rr.mean()))  # = eval_std だが明示
        res["eval_within_std"] = float(np.std(rr - rr.mean()))
    else:
        res["eval_std_demean"] = np.nan
        res["eval_within_std"] = np.nan

    # --- (D) build section の相関(log character 一致) ---
    m = valid & ~is_eval
    if m.sum() >= 20 and np.std(tvt[m]) > 2.0:
        a = gr_hw[m]
        b = gr_tw_at_true[m]
        res["input_corr"] = float(np.corrcoef(a, b)[0, 1])
        res["input_tvt_span"] = float(tvt[m].max() - tvt[m].min())
    else:
        res["input_corr"] = np.nan
        res["input_tvt_span"] = np.nan

    # --- (E) シフト・マッチング模擬: eval zone で GR から TVT を推定 ---
    # 真TVT を δ ずらした参照 GR と HW GR の(オフセット許容)SSE を最小化する δ* を探す。
    # δ*=推定TVT - 真TVT の誤差(ft)。各δでの最適オフセットを許容=校正差にロバスト。
    m = valid & is_eval
    if m.sum() >= 20:
        tv = tvt[m]
        # 軽い平滑(横ノイズ低減: 5ft 窓)してマッチ
        win_hw = max(1, int(round(5.0 / max(md_step, 1e-9))))
        a_s = moving_avg(gr_hw, win_hw)[m]
        sse = np.full(len(SHIFT_GRID), np.nan)
        for j, d in enumerate(SHIFT_GRID):
            b = tw_interp(t, tv + d, smooth_ft=5)
            ok = np.isfinite(b) & np.isfinite(a_s)
            if ok.sum() < 0.8 * len(b):
                continue
            a_c = a_s[ok] - np.mean(a_s[ok])  # 各δで最適オフセット許容(校正差にロバスト)
            b_c = b[ok] - np.mean(b[ok])
            sse[j] = np.mean((a_c - b_c) ** 2)
        if np.isfinite(sse).any():
            j = int(np.nanargmin(sse))
            res["match_dhat"] = float(SHIFT_GRID[j])           # 推定TVT誤差(ft, 符号付)
            res["match_abs_dhat"] = float(abs(SHIFT_GRID[j]))
            # persistence事前分布を模擬: 探索を|δ|<=15ftに制限(現実の予測はこの窓内)
            win_mask = np.abs(SHIFT_GRID) <= 15.0
            sse_w = np.where(win_mask, sse, np.nan)
            if np.isfinite(sse_w).any():
                res["match_dhat_win"] = float(SHIFT_GRID[int(np.nanargmin(sse_w))])
            else:
                res["match_dhat_win"] = np.nan
            # 真δ=0 と δ* のSSE比でマッチの鋭さを測る
            sse0 = sse[np.argmin(np.abs(SHIFT_GRID))]
            res["match_sse_at0"] = float(sse0)
            res["match_sse_min"] = float(sse[j])
            res["match_sharpness"] = float(sse0 / (sse[j] + 1e-9))  # 1=フラット(localできず)
        else:
            res["match_dhat"] = np.nan
            res["match_abs_dhat"] = np.nan
            res["match_sharpness"] = np.nan
            res["match_dhat_win"] = np.nan
    else:
        res["match_dhat"] = np.nan
        res["match_abs_dhat"] = np.nan
        res["match_sharpness"] = np.nan
        res["match_dhat_win"] = np.nan

    # eval zone での TW 局所勾配 |dGR/dTVT|(局在化能力の指標)
    m = valid & is_eval
    if m.sum() >= 5:
        tlo, thi = np.nanmin(tvt[m]), np.nanmax(tvt[m])
        tt = np.linspace(tlo, thi, 50)
        gg = tw_interp(t, tt, smooth_ft=5)
        ok = np.isfinite(gg)
        if ok.sum() >= 5:
            grad = np.gradient(gg[ok], tt[ok])
            res["tw_grad_eval"] = float(np.median(np.abs(grad)))  # API/ft
        else:
            res["tw_grad_eval"] = np.nan
    else:
        res["tw_grad_eval"] = np.nan

    # GR残差 -> TVT 局在化(ft) への翻訳: σ_TVT ≈ σ_GR / |dGR/dTVT|
    g = res.get("tw_grad_eval", np.nan)
    if np.isfinite(g) and g > 1e-6 and np.isfinite(res.get("eval_std", np.nan)):
        res["loc_point_ft"] = float(res["eval_std"] / g)             # 点単位の局在化
        res["loc_level_ft"] = float(abs(res.get("eval_level_offset", np.nan)) / g)  # レベルの局在化
    else:
        res["loc_point_ft"] = np.nan
        res["loc_level_ft"] = np.nan

    # 点ごとの残差(プール集計用)を返す
    pe = r[valid & is_eval]
    pi = r[valid & ~is_eval]
    return res, pe, pi


def main():
    ws = well_ids()
    print(f"n wells = {len(ws)}")
    rows = []
    pooled_eval = []
    pooled_input = []
    for i, w in enumerate(ws):
        try:
            out = analyze_well(w)
        except Exception as e:
            print(f"  ! {w}: {e}")
            continue
        if out is None:
            continue
        res, pe, pi = out
        rows.append(res)
        pooled_eval.append(pe)
        pooled_input.append(pi)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(ws)} done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "per_well_stats.csv"), index=False)

    pooled_eval = np.concatenate(pooled_eval)
    pooled_input = np.concatenate(pooled_input)

    def pooled_stats(x):
        return dict(
            n=int(len(x)),
            bias=float(np.mean(x)),
            std=float(np.std(x)),
            rmse=float(np.sqrt(np.mean(x ** 2))),
            mae=float(np.mean(np.abs(x))),
            p50abs=float(np.percentile(np.abs(x), 50)),
            p90abs=float(np.percentile(np.abs(x), 90)),
        )

    summary = {
        "n_wells": int(len(df)),
        "pooled_eval": pooled_stats(pooled_eval),
        "pooled_input": pooled_stats(pooled_input),
        "coverage": {
            "eval_in_tw_mean": float(df["cov_eval"].mean()),
            "all_in_tw_mean": float(df["cov_all"].mean()),
        },
        "gr_missing": {
            "eval_nan_frac_median": float(df["gr_nan_frac_eval"].median()),
            "eval_nan_frac_mean": float(df["gr_nan_frac_eval"].mean()),
            "wells_gt50pct_eval_nan": float((df["gr_nan_frac_eval"] > 0.5).mean()),
        },
        "block_scale_eval_std": {},   # 空間集約スケールごと(per-well中央値で集約)
        "per_well_eval_std": {
            "median": float(df["eval_std"].median()),
            "mean": float(df["eval_std"].mean()),
            "p10": float(df["eval_std"].quantile(0.10)),
            "p90": float(df["eval_std"].quantile(0.90)),
        },
        "eval_level_offset": {
            "median_abs": float(df["eval_level_offset"].abs().median()),
            "std_across_wells": float(df["eval_level_offset"].std()),
            "p90_abs": float(df["eval_level_offset"].abs().quantile(0.90)),
        },
        "eval_normstd_median": float(df["eval_normstd"].median()),
        "input_corr_median": float(df["input_corr"].median()),
        "matching": {
            "abs_dhat_rmse_ft": float(np.sqrt(np.mean(df["match_dhat"].dropna() ** 2))),
            "abs_dhat_median_ft": float(df["match_abs_dhat"].median()),
            "abs_dhat_p90_ft": float(df["match_abs_dhat"].quantile(0.90)),
            "frac_within_3ft": float((df["match_abs_dhat"] <= 3).mean()),
            "frac_within_5ft": float((df["match_abs_dhat"] <= 5).mean()),
            "frac_within_10ft": float((df["match_abs_dhat"] <= 10).mean()),
            "sharpness_median": float(df["match_sharpness"].median()),
            "win15_rmse_ft": float(np.sqrt(np.mean(df["match_dhat_win"].dropna() ** 2))),
            "win15_median_ft": float(df["match_dhat_win"].abs().median()),
            "win15_frac_within_3ft": float((df["match_dhat_win"].abs() <= 3).mean()),
            "persistence_cv": PERSISTENCE_CV,
        },
        "tw_grad_eval_median_api_per_ft": float(df["tw_grad_eval"].median()),
        "localization_ft": {
            "point_level_median": float(df["loc_point_ft"].median()),
            "level_match_median": float(df["loc_level_ft"].median()),
            "level_match_p90": float(df["loc_level_ft"].quantile(0.90)),
        },
    }
    for L in BLOCK_FT:
        col = f"eval_blkstd_L{L}"
        summary["block_scale_eval_std"][f"L{L}ft"] = float(df[col].median())
    summary["block_scale_eval_std"]["whole(level_offset_absmed)"] = float(
        df["eval_level_offset"].abs().median()
    )

    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---- コンソール出力 ----
    print("\n" + "=" * 70)
    print("GR マッチング残差 r = GR_hw - GR_tw(TVT_true)  の定量化")
    print("=" * 70)
    gm = summary["gr_missing"]
    print(f"\n[0] HW GR 欠損(GR無→マッチ不可): eval中央値={gm['eval_nan_frac_median']*100:.0f}%  "
          f"平均={gm['eval_nan_frac_mean']*100:.0f}%  eval50%超欠損のwell={gm['wells_gt50pct_eval_nan']*100:.0f}%")
    pe, pi = summary["pooled_eval"], summary["pooled_input"]
    print(f"\n[A] 点単位プール残差 (n_eval={pe['n']:,}, n_input={pi['n']:,})")
    print(f"  eval (lateral) : bias={pe['bias']:+.2f}  std={pe['std']:.2f}  rmse={pe['rmse']:.2f}  "
          f"mae={pe['mae']:.2f}  |r|p50={pe['p50abs']:.2f} p90={pe['p90abs']:.2f}  [API]")
    print(f"  input (build)  : bias={pi['bias']:+.2f}  std={pi['std']:.2f}  rmse={pi['rmse']:.2f}  "
          f"mae={pi['mae']:.2f}  |r|p50={pi['p50abs']:.2f} p90={pi['p90abs']:.2f}  [API]")
    print(f"  eval 残差std / GR_hw std (中央値) = {summary['eval_normstd_median']:.2f}  "
          f"(1に近いほどGRはTVTをほぼ説明できていない)")

    print(f"\n[B] 空間集約スケール L ごとの eval 残差 std (block-mean の std, per-well中央値, API)")
    for k, v in summary["block_scale_eval_std"].items():
        print(f"  {k:<28}: {v:.2f}")

    print(f"\n[C] level offset (HW平均 - TW(真TVT)平均, eval)")
    lo = summary["eval_level_offset"]
    print(f"  |offset| 中央値={lo['median_abs']:.2f}  well間std={lo['std_across_wells']:.2f}  "
          f"|offset|p90={lo['p90_abs']:.2f}  [API]")

    print(f"\n[D] build section の GR_hw vs GR_tw(TVT) 相関 中央値 = "
          f"{summary['input_corr_median']:.3f}")

    print(f"\n[E] シフト・マッチング模擬(真TVTを伏せGRで推定したTVT誤差)")
    mt = summary["matching"]
    print(f"  |dhat| RMSE = {mt['abs_dhat_rmse_ft']:.2f} ft   中央値={mt['abs_dhat_median_ft']:.2f} ft   "
          f"p90={mt['abs_dhat_p90_ft']:.2f} ft")
    print(f"  3ft以内={mt['frac_within_3ft']*100:.0f}%  5ft以内={mt['frac_within_5ft']*100:.0f}%  "
          f"10ft以内={mt['frac_within_10ft']*100:.0f}%")
    print(f"  [persistence事前分布 |δ|<=15ft 制約] RMSE={mt['win15_rmse_ft']:.2f}ft  "
          f"中央値={mt['win15_median_ft']:.2f}ft  3ft以内={mt['win15_frac_within_3ft']*100:.0f}%")
    print(f"  マッチ鋭さ(SSE@0 / SSE@min)中央値={mt['sharpness_median']:.2f} (1=フラット=局在化不可)")
    print(f"  TW eval局所勾配 中央値={summary['tw_grad_eval_median_api_per_ft']:.2f} API/ft")
    loc = summary["localization_ft"]
    print(f"\n[F] GR残差→TVT局在化 σ_TVT≈σ_GR/|dGR/dTVT| (ft, per-well中央値)")
    print(f"  点単位 = {loc['point_level_median']:.2f} ft   レベル(well平均) = {loc['level_match_median']:.2f} ft "
          f"(p90={loc['level_match_p90']:.2f})")
    print(f"  >>> 参考: persistence(横引き) pooled CV = {PERSISTENCE_CV} ft")
    print("=" * 70)

    make_plots(df, pooled_eval, pooled_input, summary)
    print("\nsaved: summary.json, per_well_stats.csv, figs")


def make_plots(df, pooled_eval, pooled_input, summary):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    # 1) 点単位残差ヒスト
    ax = axes[0, 0]
    ax.hist(np.clip(pooled_eval, -100, 100), bins=120, alpha=0.6, label="eval(lateral)", density=True, color="tab:red")
    ax.hist(np.clip(pooled_input, -100, 100), bins=120, alpha=0.5, label="input(build)", density=True, color="tab:blue")
    ax.set_title("(A) 点単位 GR 残差 r = GR_hw - GR_tw(真TVT)")
    ax.set_xlabel("残差 [API]"); ax.set_ylabel("密度"); ax.legend()
    ax.axvline(0, color="k", lw=0.7)

    # 2) 空間集約スケール vs eval残差std
    ax = axes[0, 1]
    xs = BLOCK_FT + [1000]
    ys = [summary["block_scale_eval_std"][f"L{L}ft"] for L in BLOCK_FT]
    ys.append(summary["block_scale_eval_std"]["whole(level_offset_absmed)"])
    grad = summary["tw_grad_eval_median_api_per_ft"]
    ax.plot(xs, ys, "o-", color="tab:purple", label="残差std [API]")
    ax.set_xscale("log")
    ax.set_title("(B) 空間集約スケール L vs eval残差std\n(粒度を粗く=長区間で平均すると残差はどこまで減るか)")
    ax.set_xlabel("集約スケール L [ft] (1000=well全体≈level offset)")
    ax.set_ylabel("block-mean 残差 std [API] (per-well中央値)")
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim()[0] / grad, ax.get_ylim()[1] / grad)
    ax2.set_ylabel(f"≈ TVT換算 [ft] (÷{grad:.2f} API/ft)")
    ax.grid(alpha=0.3); ax.legend()

    # 3) per-well eval残差std ヒスト
    ax = axes[0, 2]
    ax.hist(df["eval_std"].dropna(), bins=40, color="tab:red", alpha=0.7)
    ax.axvline(df["eval_std"].median(), color="k", ls="--", label=f"中央値={df['eval_std'].median():.1f}")
    ax.set_title("(A) per-well eval残差std 分布")
    ax.set_xlabel("eval 残差 std [API]"); ax.set_ylabel("well数"); ax.legend()

    # 4) level offset 分布
    ax = axes[1, 0]
    ax.hist(np.clip(df["eval_level_offset"].dropna(), -60, 60), bins=50, color="tab:green", alpha=0.7)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_title("(C) level offset (HW平均 - TW(真TVT)平均) [API]")
    ax.set_xlabel("offset [API]"); ax.set_ylabel("well数")

    # 5) マッチング推定TVT誤差 dhat 分布
    ax = axes[1, 1]
    dd = df["match_dhat"].dropna()
    ddw = df["match_dhat_win"].dropna()
    rmse = summary["matching"]["abs_dhat_rmse_ft"]
    rmsew = summary["matching"]["win15_rmse_ft"]
    ax.hist(dd, bins=np.arange(-41, 42, 2), color="tab:orange", alpha=0.6,
            label=f"GR単独 RMSE={rmse:.1f}ft")
    ax.hist(ddw, bins=np.arange(-41, 42, 2), color="tab:blue", alpha=0.5,
            label=f"+persist事前±15ft RMSE={rmsew:.1f}ft")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"(E) GRマッチング TVT推定誤差 dhat\n(persistence横引き={PERSISTENCE_CV}ft)")
    ax.set_xlabel("推定TVT - 真TVT [ft]"); ax.set_ylabel("well数"); ax.legend(fontsize=8)

    # 6) |dhat| 累積 vs 局所勾配色付け
    ax = axes[1, 2]
    ad = df["match_abs_dhat"].dropna().sort_values().values
    cum = np.arange(1, len(ad) + 1) / len(ad)
    ax.plot(ad, cum, color="tab:orange")
    for thr in [3, 5, 10]:
        f = (df["match_abs_dhat"] <= thr).mean()
        ax.axvline(thr, color="gray", ls=":", lw=0.8)
        ax.text(thr, 0.05, f"{thr}ft\n{f*100:.0f}%", fontsize=8, ha="center")
    ax.set_title("(E) |TVT推定誤差| 累積分布")
    ax.set_xlabel("|dhat| [ft]"); ax.set_ylabel("累積割合"); ax.set_xlim(0, 40)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(HERE, "fig_gr_match_deviation.png")
    plt.savefig(out, dpi=130)
    print(f"saved fig: {out}")


if __name__ == "__main__":
    main()
