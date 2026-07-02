"""
exp171 — 解析結果の可視化(japanize-matplotlib)。
  fig_exp171_distribution.png  難易度分布 + SSE集中(Lorenz)+ 帯境界
  fig_exp171_archetype.png     帯 × 外し方アーキタイプ(井数/SSE寄与)
  fig_exp171_episodes.png      逸脱 onset 距離 / 回復率 / トリガ構成(帯別)
  fig_exp171_mechanism.png     GR-alias 診断 |res_pred| vs |res_true| / GR平坦 / seed発散
  fig_exp171_exemplars.png     帯代表井の step 軌跡(true/pred/persist + seed帯 + err/GR残差)
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

_HERE = os.path.dirname(os.path.abspath(__file__))
BAND_ORDER = ["A_locked", "B_good", "C_moderate", "D_poor", "E_bad", "F_catastrophic"]
BAND_COL = dict(zip(BAND_ORDER, ["#2c7fb8", "#41b6c4", "#7fcdbb", "#fecc5c", "#fd8d3c", "#e31a1c"]))
ARCHE_COL = {
    "locked": "#2c7fb8", "level_offset": "#8856a7", "dip_drift": "#c994c7",
    "gr_alias": "#e31a1c", "gr_impotent": "#fd8d3c", "fault_step": "#756bb1",
    "seed_divergence": "#31a354", "mixed": "#969696",
}


def load():
    df = pd.read_parquet(os.path.join(_HERE, "traces_steps.parquet"))
    wa = pd.read_csv(os.path.join(_HERE, "wells_analysis.csv"))
    ep = pd.read_csv(os.path.join(_HERE, "episodes.csv"))
    bs = json.load(open(os.path.join(_HERE, "band_stats.json")))
    picks = json.load(open(os.path.join(_HERE, "narrative", "picks.json")))
    meta = pd.read_csv(os.path.join(_HERE, "wells_meta.csv"))
    return df, wa, ep, bs, picks, dict(zip(meta["wid"], meta["wix"]))


def fig_distribution(wa, bs):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    r = wa["rmse"].values
    ax[0].hist(np.clip(r, 0, 40), bins=80, color="#4477aa", alpha=0.85)
    for _, lo, hi in [("A", 2, 0), ("B", 4, 0), ("C", 7, 0), ("D", 12, 0), ("E", 25, 0)]:
        ax[0].axvline(lo, color="k", ls="--", lw=0.7, alpha=0.5)
    ax[0].axvline(bs["pooled_rmse"], color="red", lw=1.5, label=f"pooled {bs['pooled_rmse']:.2f}")
    ax[0].set_xlabel("per-well RMSE (ft)"); ax[0].set_ylabel("井数")
    ax[0].set_title("難易度分布(773井の per-well RMSE)"); ax[0].legend()
    # Lorenz: SSE 集中
    sse = (wa["rmse"] ** 2 * wa["n"]).values
    order = np.argsort(-sse)
    cum = np.cumsum(sse[order]) / sse.sum()
    x = np.arange(1, len(cum) + 1) / len(cum) * 100
    ax[1].plot(x, cum * 100, color="#cc3311", lw=2)
    ax[1].plot([0, 100], [0, 100], "k--", lw=0.8, alpha=0.5)
    for k in [5, 10, 20]:
        idx = int(len(cum) * k / 100) - 1
        ax[1].annotate(f"上位{k}%井={cum[idx]*100:.0f}%SSE",
                       (k, cum[idx] * 100), fontsize=8,
                       xytext=(k + 6, cum[idx] * 100 - 6),
                       arrowprops=dict(arrowstyle="->", lw=0.6))
    ax[1].set_xlabel("井(誤差大きい順) %"); ax[1].set_ylabel("累積 SSE %")
    ax[1].set_title("SSE の集中(重テール)")
    fig.tight_layout(); fig.savefig(os.path.join(_HERE, "fig_exp171_distribution.png"), dpi=110)
    plt.close(fig)


def fig_archetype(wa, bs):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    bands = [b for b in BAND_ORDER if b in set(wa["band"])]
    arches = ["locked", "dip_drift", "gr_impotent", "gr_alias",
              "level_offset", "seed_divergence", "fault_step", "mixed"]
    # (1) 井数 stacked
    bottom = np.zeros(len(bands))
    for a in arches:
        vals = [int(((wa["band"] == b) & (wa["archetype"] == a)).sum()) for b in bands]
        ax[0].bar(bands, vals, bottom=bottom, color=ARCHE_COL[a], label=a)
        bottom += vals
    ax[0].set_ylabel("井数"); ax[0].set_title("帯 × 支配アーキタイプ(井数)")
    ax[0].tick_params(axis="x", rotation=30)
    ax[0].legend(fontsize=7, ncol=2)
    # (2) SSE 寄与 by band
    shares = [bs["band_stats"].get(b, {}).get("sse_share", 0) * 100 for b in bands]
    ax[1].bar(bands, shares, color=[BAND_COL[b] for b in bands])
    for i, s in enumerate(shares):
        ax[1].text(i, s + 0.5, f"{s:.0f}%", ha="center", fontsize=9)
    ax[1].set_ylabel("SSE 寄与 %"); ax[1].set_title("帯ごとの SSE 寄与")
    ax[1].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(os.path.join(_HERE, "fig_exp171_archetype.png"), dpi=110)
    plt.close(fig)


def fig_episodes(ep, wa, bs):
    epb = ep.merge(wa[["wid", "band"]], on="wid", how="left")
    bands = [b for b in BAND_ORDER if b in set(epb["band"].dropna())]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    # onset 距離分布
    for b in bands:
        d = epb.loc[epb["band"] == b, "dist_start"].values
        if len(d):
            ax[0].hist(np.clip(d, 0, 8000), bins=40, histtype="step", lw=1.6,
                       color=BAND_COL[b], label=b)
    ax[0].set_xlabel("逸脱 onset の PS距離 (ft)"); ax[0].set_ylabel("episode数")
    ax[0].set_title("いつ外し始めるか"); ax[0].legend(fontsize=7)
    # 回復率
    rec = [epb.loc[epb["band"] == b, "recovered"].mean() * 100 for b in bands]
    end = [epb.loc[epb["band"] == b, "ran_to_end"].mean() * 100 for b in bands]
    xx = np.arange(len(bands))
    ax[1].bar(xx - 0.2, rec, 0.4, label="回復(lockに戻る)", color="#33a02c")
    ax[1].bar(xx + 0.2, end, 0.4, label="末尾まで逸脱継続", color="#e31a1c")
    ax[1].set_xticks(xx); ax[1].set_xticklabels(bands, rotation=30, fontsize=8)
    ax[1].set_ylabel("%"); ax[1].set_title("外した後: 回復 vs そのまま"); ax[1].legend(fontsize=8)
    # トリガ構成(alias=GR共犯 / drift=GR無力 / seed発散 / 断層)
    trigs = ["trig_alias", "trig_drift", "trig_seed", "trig_fault"]
    tlab = ["GR-alias(共犯)", "drift(GR無力)", "seed発散", "断層"]
    tcol = ["#e31a1c", "#fd8d3c", "#31a354", "#756bb1"]
    bottom = np.zeros(len(bands))
    for t, lab, c in zip(trigs, tlab, tcol):
        vals = [epb.loc[epb["band"] == b, t].mean() * 100 for b in bands]
        ax[2].bar(bands, vals, bottom=bottom, color=c, label=lab)
        bottom += vals
    ax[2].set_ylabel("トリガ該当 %(重複可)"); ax[2].set_title("onset トリガ構成")
    ax[2].tick_params(axis="x", rotation=30); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(_HERE, "fig_exp171_episodes.png"), dpi=110)
    plt.close(fig)


def fig_mechanism(df):
    lost = df[np.abs(df["err"]) > 5.0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    # (1) alias: |res_pred| vs |res_true|(lost step)
    x = np.abs(lost["gr_res_true"].values); y = np.abs(lost["gr_res_pred"].values)
    m = np.isfinite(x) & np.isfinite(y)
    ax[0].hist2d(np.clip(x[m], 0, 60), np.clip(y[m], 0, 60), bins=80,
                 cmap="magma", norm=matplotlib.colors.LogNorm())
    ax[0].plot([0, 60], [0, 60], "w--", lw=1)
    below = float((y[m] < x[m]).mean()) * 100
    ax[0].set_xlabel("|GR残差 @真TVT| (API)"); ax[0].set_ylabel("|GR残差 @予測TVT| (API)")
    ax[0].set_title(f"GR-alias診断: 予測が真よりGRに合う割合 {below:.0f}%\n(y<x=誤マッチ, lost step)")
    # (2) GR平坦 vs |err|
    s = df.sample(min(200000, len(df)), random_state=0)
    gcorr = np.corrcoef(s["grad_true"].values, np.abs(s["err"].values))[0, 1]
    ax[1].hist2d(np.clip(s["grad_true"].values, 0, 25), np.clip(np.abs(s["err"].values), 0, 40),
                 bins=80, cmap="viridis", norm=matplotlib.colors.LogNorm())
    ax[1].set_xlabel("|dGR/dTVT| @真 (API/ft)  低=平坦"); ax[1].set_ylabel("|err| (ft)")
    ax[1].set_title(f"GR局所平坦は誤差を説明しない(corr={gcorr:.2f})")
    # (3) seed発散 vs |err|
    ax[2].hist2d(np.clip(s["seed_std_u"].values, 0, 40), np.clip(np.abs(s["err"].values), 0, 40),
                 bins=80, cmap="cividis", norm=matplotlib.colors.LogNorm())
    ax[2].set_xlabel("seed_std(アンサンブル不一致) ft"); ax[2].set_ylabel("|err| (ft)")
    ax[2].set_title("seed発散と誤差(自信の較正)")
    fig.tight_layout(); fig.savefig(os.path.join(_HERE, "fig_exp171_mechanism.png"), dpi=110)
    plt.close(fig)


def fig_exemplars(df, wa, picks, w2x):
    bands = [b for b in BAND_ORDER if b in picks]
    fig, axes = plt.subplots(len(bands), 2, figsize=(14, 2.5 * len(bands)), squeeze=False)
    for r, b in enumerate(bands):
        wid = picks[b][0]
        g = df[df["wix"] == w2x[wid]].sort_values("i")
        row = wa[wa["wid"] == wid].iloc[0]
        d = g["dist_ps"].values
        ax0 = axes[r][0]
        ax0.fill_between(d, g["p10"], g["p90"], color="#bbbbbb", alpha=0.5, label="seed p10-90")
        ax0.plot(d, g["true"], color="k", lw=1.4, label="true TVT")
        ax0.plot(d, g["pred"], color="#cc3311", lw=1.1, label="PF pred")
        ax0.axhline(row["rmse"] * 0 + g["true"].iloc[0], color="#3388bb", ls=":", lw=0.8)
        ax0.set_ylabel("TVT (ft)")
        ax0.set_title(f"{b}  {wid}  rmse={row['rmse']:.1f}  arch={row['archetype']}", fontsize=9)
        if r == 0:
            ax0.legend(fontsize=7, loc="best")
        ax1 = axes[r][1]
        ax1.plot(d, g["err"], color="#cc3311", lw=1.0, label="err=pred-true")
        ax1.axhline(0, color="k", lw=0.6)
        ax1.axhline(5, color="gray", ls="--", lw=0.6); ax1.axhline(-5, color="gray", ls="--", lw=0.6)
        ax1b = ax1.twinx()
        ax1b.plot(d, g["seed_std_u"], color="#31a354", lw=0.7, alpha=0.8, label="seed_std")
        ax1b.set_ylabel("seed_std", color="#31a354", fontsize=8)
        ax1.set_ylabel("err (ft)")
        if r == 0:
            ax1.legend(fontsize=7, loc="upper left")
        if r == len(bands) - 1:
            ax0.set_xlabel("PS距離 (ft)"); ax1.set_xlabel("PS距離 (ft)")
    fig.suptitle("帯代表井の step 軌跡(左: TVT追従 / 右: err と seed発散)", y=1.005)
    fig.tight_layout(); fig.savefig(os.path.join(_HERE, "fig_exp171_exemplars.png"), dpi=110,
                                    bbox_inches="tight")
    plt.close(fig)


def main():
    df, wa, ep, bs, picks, w2x = load()
    fig_distribution(wa, bs)
    fig_archetype(wa, bs)
    if len(ep):
        fig_episodes(ep, wa, bs)
    fig_mechanism(df)
    fig_exemplars(df, wa, picks, w2x)
    print("figs written.")


if __name__ == "__main__":
    main()
