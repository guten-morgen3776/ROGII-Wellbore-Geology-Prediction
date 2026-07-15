"""
exp228 — raw WARP(exp207 100ep 収束版, standalone honest OOF 11.3089)の
「どういう時に当たり / どういう時に大外し」を per-well で分析する。

素材(全て 773 井, wid 順一致・検証済):
  - EXP/exp207/oof_raw.npz … raw WARP の honest 5-fold OOF(wid, pred, true, n)
  - EXP/exp204/gr_features_cache.pkl … 純GR15ch特徴 + last_tvt + target_tvt + fold(井の素性)
  - EXP/exp201/blend_cache.npz … PF(base)の同 wid OOF(異手法比較用)

分析軸:
  A. per-well RMSE 分布とテール集中(worst 何%が SSE の何%か)
  B. 誤差のバイアス/バラつき分解(offset=井固有nugget vs shape=drift追従)
  C. 井の素性(非平坦度/ドリフト/長さ/断層/幾何/GR)との相関 → 当たり/外し regime
  D. flat persistence 比・PF 比(WARP がどこで価値を出しどこで壊すか)

  ../exp008/.venv/bin/python analyze_raw_warp.py
出力: metrics.json, wells.csv, および *.png(japanize)
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OOF = ROOT / "EXP" / "exp207" / "oof_raw.npz"
CACHE = ROOT / "EXP" / "exp204" / "gr_features_cache.pkl"
PFCACHE = ROOT / "EXP" / "exp201" / "blend_cache.npz"

CH = ["hgr", "gr_d1", "gr_d2", "gr_env", "gr_sm5", "gr_sm15", "gr_lstd",
      "z_rel", "dzdmd", "dxdmd", "dydmd", "md_since", "frac", "dxy", "azimuth"]
CI = {c: i for i, c in enumerate(CH)}
FAULT_STEP = 2.0   # |diff(TVT)| がこの ft/step を超えたら断層ステップ候補


def main():
    d = np.load(OOF, allow_pickle=True)
    wid = list(d["wid"]); pred_all = d["pred"].astype(np.float64); true_all = d["true"].astype(np.float64)
    n = d["n"].astype(int)
    wells = joblib.load(CACHE)
    assert [w["wid"] for w in wells] == wid, "wid order mismatch"
    pf = np.load(PFCACHE, allow_pickle=True)
    assert list(pf["wid"]) == wid
    pf_all = pf["base"].astype(np.float64); pf_true = pf["true"].astype(np.float64)
    assert np.allclose(pf_true, true_all, atol=1e-3), "true mismatch PF vs WARP"

    # per-well スライス境界
    edges = np.concatenate([[0], np.cumsum(n)])
    rows = []
    for i, w in enumerate(wells):
        s, e = edges[i], edges[i + 1]
        p = pred_all[s:e]; t = true_all[s:e]; pf_p = pf_all[s:e]
        last = float(w["last_tvt"]); nn = int(n[i])
        err = p - t                                   # WARP 残差
        # --- 誤差指標 ---
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))                    # 井固有 offset(nugget 的)
        shape_rmse = float(np.std(err))               # offset 除去後の shape 誤差
        flat_rmse = float(np.sqrt(np.mean((last - t) ** 2)))   # persistence
        pf_rmse = float(np.sqrt(np.mean((pf_p - t) ** 2)))
        # --- 井の素性(true TVT の動き) ---
        drift_end = float(abs(t[-1] - last))          # 終端での TVT 変位
        max_exc = float(np.max(np.abs(t - last)))     # 最大逸脱
        tvt_range = float(t.max() - t.min())
        tvt_std = float(t.std())
        dt = np.diff(t)
        tv = float(np.sum(np.abs(dt)))                # total variation
        net = float(abs(t[-1] - t[0]))
        wander = float(tv - net)                      # 往復成分(単調でない動き)
        n_fault = int(np.sum(np.abs(dt) > FAULT_STEP))
        max_step = float(np.max(np.abs(dt))) if len(dt) else 0.0
        # --- 幾何/GR 素性(eval zone の特徴)---
        feat = w["features"]
        dxy_max = float(feat[:, CI["dxy"]].max())
        md_ext = float(feat[:, CI["md_since"]].max())
        dip_abs = float(np.mean(np.abs(feat[:, CI["dzdmd"]])))     # |dZ/dMD| 平均(傾斜)
        zrel_rng = float(np.ptp(feat[:, CI["z_rel"]]))
        gr_std = float(feat[:, CI["hgr"]].std())
        gr_mean = float(feat[:, CI["hgr"]].mean())
        # --- 予測が flat をどれだけ動かしたか(WARP の warp 量)---
        warp_amt = float(np.sqrt(np.mean((p - last) ** 2)))       # 予測の flat からの逸脱
        rows.append(dict(
            wid=w["wid"], fold=int(w["fold"]), n=nn, sse=float(np.sum(err ** 2)),
            rmse=rmse, bias=bias, abs_bias=abs(bias), shape_rmse=shape_rmse,
            flat_rmse=flat_rmse, pf_rmse=pf_rmse,
            gain_vs_flat=flat_rmse - rmse, gain_vs_pf=pf_rmse - rmse,
            drift_end=drift_end, max_exc=max_exc, tvt_range=tvt_range, tvt_std=tvt_std,
            tv=tv, wander=wander, net=net, n_fault=n_fault, max_step=max_step,
            dxy_max=dxy_max, md_ext=md_ext, dip_abs=dip_abs, zrel_rng=zrel_rng,
            gr_std=gr_std, gr_mean=gr_mean, warp_amt=warp_amt,
            underwarp=warp_amt - max_exc,   # 予測が動くべき量に対し足りているか(負=under-warp)
        ))
    df = pd.DataFrame(rows)
    tot_sse = df["sse"].sum(); tot_n = df["n"].sum()
    pooled = float(np.sqrt(tot_sse / tot_n))

    # ===== A. テール集中 =====
    dfs = df.sort_values("sse", ascending=False).reset_index(drop=True)
    cum = dfs["sse"].cumsum() / tot_sse
    def sse_share(k): return float(cum.iloc[k - 1])
    tail = {f"worst{k}井": round(sse_share(k), 3) for k in (10, 20, 40, 77, 155)}

    # ===== B. バイアス/シェイプ分解 =====
    # per-well pooled: Σ bias²·n と Σ shape²·n の寄与
    bias_sse = float((df["bias"] ** 2 * df["n"]).sum())
    shape_sse = float((df["shape_rmse"] ** 2 * df["n"]).sum())
    frac_bias = bias_sse / tot_sse

    # ===== C. 相関(Spearman)=====
    covars = ["flat_rmse", "drift_end", "max_exc", "tvt_range", "tvt_std", "tv", "wander",
              "n_fault", "max_step", "n", "dxy_max", "md_ext", "dip_abs", "zrel_rng",
              "gr_std", "gr_mean", "warp_amt"]
    corr_rmse = {c: round(float(spearmanr(df[c], df["rmse"]).statistic), 3) for c in covars}
    corr_gain = {c: round(float(spearmanr(df[c], df["gain_vs_flat"]).statistic), 3) for c in covars}

    # ===== D. good/bad プロファイル(RMSE 分位で層別)=====
    q = df["rmse"].quantile([0.25, 0.5, 0.75, 0.9]).to_dict()
    def prof(sub):
        return {c: round(float(sub[c].median()), 2) for c in
                ["rmse", "flat_rmse", "pf_rmse", "bias", "abs_bias", "shape_rmse",
                 "drift_end", "max_exc", "tvt_std", "wander", "n_fault", "n", "dip_abs",
                 "gr_std", "gain_vs_flat", "gain_vs_pf"]}
    best = df[df["rmse"] <= df["rmse"].quantile(0.25)]
    worst = df[df["rmse"] >= df["rmse"].quantile(0.90)]
    good_profile = prof(best); bad_profile = prof(worst)

    frac_beat_flat = float((df["gain_vs_flat"] > 0).mean())
    frac_beat_pf = float((df["gain_vs_pf"] > 0).mean())
    # 断層井 vs 非断層井
    fa = df[df["n_fault"] > 0]; nofa = df[df["n_fault"] == 0]
    fault_cmp = dict(n_fault_wells=int(len(fa)),
                     rmse_fault=round(float(fa["rmse"].mean()), 2),
                     rmse_nofault=round(float(nofa["rmse"].mean()), 2),
                     sse_share_fault=round(float(fa["sse"].sum() / tot_sse), 3))

    metrics = dict(
        pooled_rmse=round(pooled, 4), flat_pooled=round(float(np.sqrt((df["flat_rmse"] ** 2 * df["n"]).sum() / tot_n)), 4),
        pf_pooled=round(float(np.sqrt((df["pf_rmse"] ** 2 * df["n"]).sum() / tot_n)), 4),
        tail_sse_share=tail, frac_bias_of_sse=round(frac_bias, 3),
        frac_wells_beat_flat=round(frac_beat_flat, 3), frac_wells_beat_pf=round(frac_beat_pf, 3),
        rmse_quantiles={k: round(float(v), 2) for k, v in q.items()},
        corr_with_rmse=corr_rmse, corr_with_gain_vs_flat=corr_gain,
        good_quartile_profile=good_profile, worst_decile_profile=bad_profile,
        fault=fault_cmp,
    )
    json.dump(metrics, open(HERE / "metrics.json", "w"), indent=2, ensure_ascii=False)
    df.to_csv(HERE / "wells.csv", index=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    make_plots(df, dfs, cum, metrics, corr_rmse, corr_gain)


def make_plots(df, dfs, cum, metrics, corr_rmse, corr_gain):
    # ---- 図1: テール集中 + 分布 ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].hist(df["rmse"], bins=60, color="#4C72B0", alpha=0.85)
    for qk, qv in metrics["rmse_quantiles"].items():
        ax[0].axvline(qv, ls="--", lw=0.8, color="gray")
    ax[0].axvline(metrics["pooled_rmse"], color="crimson", lw=2, label=f'pooled {metrics["pooled_rmse"]}')
    ax[0].set(xlabel="per-well RMSE (ft)", ylabel="井数", title="raw WARP per-well RMSE 分布")
    ax[0].legend()
    ax[1].plot(np.arange(1, len(cum) + 1), cum.values * 100, color="#C44E52")
    ax[1].axhline(50, ls=":", color="gray"); ax[1].axhline(80, ls=":", color="gray")
    ax[1].set(xlabel="worst 井数(SSE 降順)", ylabel="累積 SSE 比 (%)",
              title="テール集中: worst何井がSSEの何%か")
    ax[1].set_xlim(0, 773)
    plt.tight_layout(); plt.savefig(HERE / "fig1_distribution_tail.png", dpi=120); plt.close()

    # ---- 図2: 主要ドライバとの散布 ----
    drivers = [("flat_rmse", "flat persistence RMSE=非平坦度(ft)"),
               ("max_exc", "最大TVT逸脱 |true-anchor|(ft)"),
               ("n", "評価ゾーン長(点)"),
               ("max_step", "最大 |ΔTVT| /step(断層強度, ft)"),
               ("dip_abs", "平均 |dZ/dMD|(傾斜)"),
               ("wander", "wander=往復成分(ft)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for a, (c, lab) in zip(axes.ravel(), drivers):
        a.scatter(df[c], df["rmse"], s=9, alpha=0.4, color="#4C72B0")
        rho = spearmanr(df[c], df["rmse"]).statistic
        a.set(xlabel=lab, ylabel="per-well RMSE (ft)", title=f"ρ(Spearman)={rho:+.2f}")
    fig.suptitle("raw WARP: per-well RMSE を上げる素性", fontsize=14)
    plt.tight_layout(); plt.savefig(HERE / "fig2_error_drivers.png", dpi=120); plt.close()

    # ---- 図3: バイアス(offset)vs シェイプ、および shrink(warp量 vs 逸脱量)----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].scatter(df["abs_bias"], df["shape_rmse"], s=10, alpha=0.4, color="#55A868")
    lim = max(df["abs_bias"].max(), df["shape_rmse"].max())
    ax[0].plot([0, lim], [0, lim], "k--", lw=0.8)
    ax[0].set(xlabel="|per-well offset(bias)| (ft)", ylabel="shape RMSE (ft)",
              title=f"誤差分解: offsetが SSE の {metrics['frac_bias_of_sse']*100:.0f}%")
    # shrink: 予測 warp 量 vs 真の逸脱量
    ax[1].scatter(df["max_exc"], df["warp_amt"], s=10, alpha=0.4, color="#8172B3")
    lim2 = max(df["max_exc"].max(), df["warp_amt"].max())
    ax[1].plot([0, lim2], [0, lim2], "k--", lw=0.8, label="y=x(過不足なし)")
    ax[1].set(xlabel="真の最大逸脱(ft)", ylabel="予測の flat からの逸脱量(ft)",
              title="WARP は動くべき量を動かせているか(下=under-warp)")
    ax[1].legend()
    # gain vs flat を非平坦度でビン集計
    bins = pd.cut(df["flat_rmse"], [0, 4, 8, 12, 18, 100])
    g = df.groupby(bins, observed=True)["gain_vs_flat"].agg(["mean", "count"])
    ax[2].bar([str(x) for x in g.index], g["mean"], color="#C44E52", alpha=0.85)
    ax[2].axhline(0, color="k", lw=0.8)
    for x, (m, cnt) in enumerate(zip(g["mean"], g["count"])):
        ax[2].text(x, m, f"n={cnt}", ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
    ax[2].set(xlabel="非平坦度 flat_rmse 帯 (ft)", ylabel="flat比 改善(ft, +=WARP勝)",
              title="WARP が flat を上回るのは非平坦井")
    plt.setp(ax[2].get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout(); plt.savefig(HERE / "fig3_bias_shrink_gain.png", dpi=120); plt.close()

    # ---- 図4: 相関バー(RMSE と gain_vs_flat)----
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ks = list(corr_rmse.keys())
    ax[0].barh(ks, [corr_rmse[k] for k in ks], color="#4C72B0")
    ax[0].axvline(0, color="k", lw=0.8); ax[0].set(title="ρ(素性, per-well RMSE)", xlabel="Spearman ρ")
    ax[1].barh(ks, [corr_gain[k] for k in ks], color="#55A868")
    ax[1].axvline(0, color="k", lw=0.8); ax[1].set(title="ρ(素性, flat比改善) +=WARPが得意", xlabel="Spearman ρ")
    plt.tight_layout(); plt.savefig(HERE / "fig4_correlations.png", dpi=120); plt.close()
    print("[exp228] plots ->", HERE)


if __name__ == "__main__":
    main()
