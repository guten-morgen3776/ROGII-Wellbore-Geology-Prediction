"""
exp096 — well_metrics.csv からユーザ仮説を検証(コア統計+図)。

仮説: PFが大きく狂う = (機序1: GR前提崩壊 gr_match_oracle大) または (機序2: 事前漂流 pos_extrap_rmse大)。

出力: 図(fig1..fig5), results.json(workflow検証用), 標準出力に要約。
実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp096/analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from scipy import stats

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP" / "exp096"

GR_BAD = "gr_match_oracle"     # 機序1の主指標
PRIOR_BAD = "pos_extrap_rmse"  # 機序2の主指標
OUTCOME = "pf_rmse"

PREDICTORS = ["gr_match_oracle", "gs", "gr_nan_frac_ev",
              "pos_extrap_rmse", "dip_mismatch", "pos_lin_resid", "pos_range_eval",
              "eval_md_len", "n_eval", "frac_seed_div", "persist_rmse"]


def z(s):
    return (s - s.mean()) / s.std(ddof=0)


def main():
    df = pd.read_csv(OUT / "well_metrics.csv")
    n = len(df)
    res = {"n_wells": n}

    # ---- 相関(Spearman主, Pearson併記)
    print(f"=== n={n} wells. 相関 vs {OUTCOME} (Spearman ρ / Pearson r) ===")
    corr = {}
    for p in PREDICTORS:
        rho = stats.spearmanr(df[p], df[OUTCOME]).statistic
        r = stats.pearsonr(df[p], df[OUTCOME]).statistic
        rho2 = stats.spearmanr(df[p], df["pf_minus_pers"]).statistic
        corr[p] = dict(spearman_pf=float(rho), pearson_pf=float(r), spearman_pfmp=float(rho2))
        print(f"  {p:16s}  ρ(pf)={rho:+.3f}  r(pf)={r:+.3f}  ρ(pf−pers)={rho2:+.3f}")
    res["correlations"] = corr

    # ---- 多変量回帰(標準化): pf_rmse ~ GR_bad + prior_bad + eval_len
    X = np.column_stack([z(df[GR_BAD]), z(df[PRIOR_BAD]), z(df["eval_md_len"]), np.ones(n)])
    y = z(df[OUTCOME]).values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
    # 偏相関(他を制御)
    def partial(a, b, ctrl):
        ra = df[a].values - np.polyval(np.polyfit(df[ctrl].values, df[a].values, 1), df[ctrl].values)
        rb = df[b].values - np.polyval(np.polyfit(df[ctrl].values, df[b].values, 1), df[ctrl].values)
        return float(stats.spearmanr(ra, rb).statistic)
    print("\n=== 標準化重回帰  pf_rmse ~ GR_bad + prior_bad + eval_len ===")
    print(f"  β(GR_bad)={beta[0]:+.3f}  β(prior_bad)={beta[1]:+.3f}  β(eval_len)={beta[2]:+.3f}  R²={r2:.3f}")
    res["regression"] = dict(beta_gr=float(beta[0]), beta_prior=float(beta[1]),
                             beta_evallen=float(beta[2]), r2=float(r2))
    res["partial"] = dict(
        gr_ctrl_evallen=partial(GR_BAD, OUTCOME, "eval_md_len"),
        prior_ctrl_evallen=partial(PRIOR_BAD, OUTCOME, "eval_md_len"),
        gr_vs_prior=float(stats.spearmanr(df[GR_BAD], df[PRIOR_BAD]).statistic),
    )
    print(f"  partial ρ(GR|eval_len)={res['partial']['gr_ctrl_evallen']:+.3f}  "
          f"partial ρ(prior|eval_len)={res['partial']['prior_ctrl_evallen']:+.3f}  "
          f"ρ(GR,prior)={res['partial']['gr_vs_prior']:+.3f}(機序の共線性)")

    # ---- 四象限(中央値split)
    gm, pm = df[GR_BAD].median(), df[PRIOR_BAD].median()
    df["gr_bad"] = df[GR_BAD] > gm
    df["pr_bad"] = df[PRIOR_BAD] > pm
    print("\n=== 四象限(GR_bad × prior_bad, 中央値split): median pf_rmse / N / %(pf>pers) ===")
    quad = {}
    for gb in [False, True]:
        for pb in [False, True]:
            sub = df[(df.gr_bad == gb) & (df.pr_bad == pb)]
            key = f"GR{'bad' if gb else 'ok'}_PR{'bad' if pb else 'ok'}"
            quad[key] = dict(n=len(sub), median_pf=float(sub.pf_rmse.median()),
                             mean_pf=float(sub.pf_rmse.mean()),
                             pct_worse=float((sub.pf_minus_pers > 0).mean()))
            print(f"  {key:18s} N={len(sub):3d}  median_pf={sub.pf_rmse.median():6.2f}  "
                  f"mean_pf={sub.pf_rmse.mean():6.2f}  %pf>pers={100*(sub.pf_minus_pers>0).mean():4.0f}%")
    res["quadrants"] = quad

    # ---- 最悪20井の内訳
    p70_gr, p70_pr = df[GR_BAD].quantile(0.70), df[PRIOR_BAD].quantile(0.70)
    worst = df.nlargest(20, "pf_rmse").copy()
    worst["gr_flag"] = worst[GR_BAD] > p70_gr
    worst["pr_flag"] = worst[PRIOR_BAD] > p70_pr
    worst["div_flag"] = worst["frac_seed_div"] > 0.10
    def cat(r):
        f = []
        if r.gr_flag: f.append("GR")
        if r.pr_flag: f.append("prior")
        if r.div_flag: f.append("div")
        return "+".join(f) if f else "none(未説明)"
    worst["mechanism"] = worst.apply(cat, axis=1)
    print("\n=== 最悪20井(pf_rmse降順)の機序内訳(70%ile超でflag) ===")
    print(worst[["wid", "pf_rmse", "persist_rmse", GR_BAD, PRIOR_BAD, "frac_seed_div", "mechanism"]].round(2).to_string(index=False))
    res["worst20_mechanism_counts"] = worst["mechanism"].value_counts().to_dict()
    explained = worst[(worst.gr_flag) | (worst.pr_flag)]
    res["worst20_explained_by_gr_or_prior"] = int(len(explained))

    # ---- 「両方good でも失敗」チェック(完全性критик)
    good = df[(df[GR_BAD] < df[GR_BAD].quantile(0.33)) & (df[PRIOR_BAD] < df[PRIOR_BAD].quantile(0.33))]
    print(f"\n=== 両指標とも下位33%(GR良&事前良)の {len(good)}井: pf_rmse分布 ===")
    print(f"  median={good.pf_rmse.median():.2f}  p90={good.pf_rmse.quantile(0.9):.2f}  "
          f"max={good.pf_rmse.max():.2f}  %(pf>pers)={100*(good.pf_minus_pers>0).mean():.0f}%  "
          f"発散%(frac_div>.1)={100*(good.frac_seed_div>0.1).mean():.0f}%")
    res["both_good"] = dict(n=len(good), median_pf=float(good.pf_rmse.median()),
                            p90=float(good.pf_rmse.quantile(0.9)), max=float(good.pf_rmse.max()),
                            pct_worse=float((good.pf_minus_pers > 0).mean()),
                            pct_div=float((good.frac_seed_div > 0.1).mean()))

    # ============ 図 ============
    # fig1: 2D散布 GR_bad × prior_bad, color=pf_rmse(log)
    fig, ax = plt.subplots(figsize=(8.6, 7))
    sc = ax.scatter(df[GR_BAD], df[PRIOR_BAD], c=np.log10(df.pf_rmse.clip(lower=1)),
                    cmap="viridis", s=22, alpha=0.8)
    ax.axvline(gm, color="gray", ls="--", lw=1); ax.axhline(pm, color="gray", ls="--", lw=1)
    cb = plt.colorbar(sc); cb.set_label("log10 pf_rmse")
    ax.set_xlabel(f"機序1: GR前提の崩れ  {GR_BAD} [API]")
    ax.set_ylabel(f"機序2: 事前の漂流  {PRIOR_BAD} [ft]")
    ax.set_title("① PF誤差 vs 2機序(右上ほど両方悪い→大失敗のはず)", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "fig1_two_mechanisms_scatter.png", dpi=140); plt.close(fig)

    # fig2: 四象限 bar
    fig, ax = plt.subplots(figsize=(8, 5.2))
    keys = ["GRok_PRok", "GRbad_PRok", "GRok_PRbad", "GRbad_PRbad"]
    meds = [quad[k]["median_pf"] for k in keys]
    ns = [quad[k]["n"] for k in keys]
    bars = ax.bar(range(4), meds, color=["#4caf50", "#ff9800", "#2196f3", "#c0504d"], alpha=0.9)
    for i, (b, m, nn) in enumerate(zip(bars, meds, ns)):
        ax.text(b.get_x() + b.get_width() / 2, m, f"{m:.1f}\n(N={nn})", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(["両OK", "GRのみ悪", "事前のみ悪", "両方悪"])
    ax.set_ylabel("median pf_rmse [ft]")
    ax.set_title("② 四象限の PF誤差(中央値)", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "fig2_quadrant_bars.png", dpi=140); plt.close(fig)

    # fig3: small multiples
    sp = ["gr_match_oracle", "gs", "pos_extrap_rmse", "dip_mismatch", "pos_lin_resid", "eval_md_len"]
    fig, axs = plt.subplots(2, 3, figsize=(14, 8))
    for axx, p in zip(axs.ravel(), sp):
        axx.scatter(df[p], df.pf_rmse, s=12, alpha=0.5)
        rho = stats.spearmanr(df[p], df.pf_rmse).statistic
        axx.set_title(f"{p}\nSpearman ρ={rho:+.2f}", fontsize=10)
        axx.set_ylabel("pf_rmse"); axx.set_yscale("log"); axx.grid(alpha=0.2)
    fig.suptitle("③ pf_rmse vs 各指標(縦log)", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "fig3_scatter_grid.png", dpi=140); plt.close(fig)

    # fig4: worst20 内訳
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = {"GR": "#ff9800", "prior": "#2196f3", "GR+prior": "#9c27b0", "div": "#795548"}
    cc = [colors.get(m.split("+")[0] if "+" not in m or m == "GR+prior" else m, "#999")
          if m != "none(未説明)" else "#000" for m in worst.mechanism]
    cc = ["#c0504d" if "GR" in m and "prior" in m else "#ff9800" if "GR" in m
          else "#2196f3" if "prior" in m else "#795548" if "div" in m else "#000" for m in worst.mechanism]
    ax.bar(range(len(worst)), worst.pf_rmse, color=cc, alpha=0.9)
    ax.set_xticks(range(len(worst))); ax.set_xticklabels(worst.wid, rotation=90, fontsize=7)
    ax.set_ylabel("pf_rmse [ft]")
    ax.set_title("④ 最悪20井(色=機序: 橙GR / 青prior / 赤GR+prior / 茶div / 黒未説明)", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "fig4_worst20.png", dpi=140); plt.close(fig)

    with open(OUT / "results.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\nsaved figs + results.json")


if __name__ == "__main__":
    main()
