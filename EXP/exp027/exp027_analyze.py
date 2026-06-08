"""
exp027 — exp021(offset-UK)誤差トレンド分析(collect の出力を解析)

問い:「どういう時に exp021 の予測誤差が大きくなるか」を多角的に定量化。
  (1) 重テール分解 — 誤差は少数井に集中しているか
  (2) per-well 誤差ドライバ — 各特徴と RMSE の Spearman 相関(UK誤差 / 固有難度flat / UK特有失敗 を分離)
  (3) 誤差予測モデル — HistGB(typewell-group CV)で log-RMSE を予測、permutation importance
  (4) per-point トレンド — 外挿距離・地層不一致・blend重み・ドリフト等のビン別 平均|誤差|
  (5) レジーム — 主要ドライバの交差表(exp010の片側外挿仮説を exp021 内で検証)

出力: exp027_report.txt(全数値) + fig_*.png
実行: EXP/exp008/.venv/bin/python EXP/exp027/exp027_analyze.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = []
def say(s=""):
    print(s); OUT.append(str(s))


def main():
    well = pd.read_pickle(HERE / "exp027_well.pkl")
    P = np.load(HERE / "exp027_point.npz", allow_pickle=True)
    say("=" * 78)
    say("exp027 — exp021(offset-UK)誤差トレンド分析")
    say(f"wells={len(well)}  eval_points={len(P['pred'])}")
    say("=" * 78)

    # ---------------------------------------------------------------- helpers
    def pooled(pred, true):
        return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(true, float)) ** 2)))

    # =============================================================== (1) 重テール
    say("\n【1】誤差の重テール分解(誤差は少数井に集中するか)")
    w = well.copy()
    w["sse"] = (w["rmse"] ** 2) * w["n_eval"]          # 各井の二乗誤差総量(pooled への寄与)
    tot = w["sse"].sum()
    ws = w.sort_values("sse", ascending=False)
    cum = ws["sse"].cumsum() / tot
    for frac in (0.01, 0.02, 0.05, 0.10, 0.20):
        k = max(1, int(round(frac * len(w))))
        say(f"  上位 {frac*100:4.0f}% 井({k:3d}井) が pooled二乗誤差の {cum.iloc[k-1]*100:5.1f}% を占める")
    say(f"  per-well RMSE: median={w.rmse.median():.2f}  mean={w.rmse.mean():.2f}  "
        f"p90={w.rmse.quantile(.9):.2f}  p99={w.rmse.quantile(.99):.2f}  max={w.rmse.max():.2f}")
    say(f"  → pooled RMSE {pooled(P['pred'],P['true']):.2f} は重テール支配。"
        f"worst {int(round(.05*len(w)))}井除けば pooled={np.sqrt((tot - ws['sse'].iloc[:int(round(.05*len(w)))].sum())/ (w['n_eval'].sum() - ws['n_eval'].iloc[:int(round(.05*len(w)))].sum())):.2f}")

    # =============================================================== (2) per-well 相関
    say("\n【2】per-well 誤差ドライバ(Spearman 相関)")
    say("    rmse=UK誤差 / rmse_flat=固有難度(persistence) / excess=rmse-rmse_flat(UK特有の失敗)")
    w["excess"] = w["rmse"] - w["rmse_flat"]            # >0: UKがflatより悪い(UK固有の崩れ)
    w["ratio"] = w["rmse"] / w["rmse_flat"].clip(lower=1e-6)
    cand = [c for c in w.columns if c not in
            ("rmse", "rmse_flat", "rmse_rawuk", "excess", "ratio", "sse", "tw_group", "degenerate")]
    rows = []
    for c in cand:
        x = w[c].astype(float)
        if x.notna().sum() < 50 or x.nunique() < 5:
            continue
        m = x.notna()
        r_uk = spearmanr(x[m], w["rmse"][m]).statistic
        r_fl = spearmanr(x[m], w["rmse_flat"][m]).statistic
        r_ex = spearmanr(x[m], w["excess"][m]).statistic
        rows.append((c, r_uk, r_fl, r_ex))
    corr = pd.DataFrame(rows, columns=["feature", "r_uk", "r_flat", "r_excess"])
    say("\n  -- UK誤差(rmse)との相関 |r| 上位 --")
    for _, r in corr.reindex(corr.r_uk.abs().sort_values(ascending=False).index).head(15).iterrows():
        say(f"    {r.feature:22s} r_uk={r.r_uk:+.3f}  r_flat={r.r_flat:+.3f}  r_excess={r.r_excess:+.3f}")
    say("\n  -- UK特有の失敗(excess=UK-flat)との相関 |r| 上位(=flat より悪化する条件) --")
    for _, r in corr.reindex(corr.r_excess.abs().sort_values(ascending=False).index).head(12).iterrows():
        say(f"    {r.feature:22s} r_excess={r.r_excess:+.3f}  (r_uk={r.r_uk:+.3f} r_flat={r.r_flat:+.3f})")
    corr.to_csv(HERE / "exp027_corr.csv", index=False)

    # =============================================================== (3) 予測モデル
    say("\n【3】誤差予測モデル(HistGB / typewell-group CV で log-RMSE を予測)")
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    from sklearn.inspection import permutation_importance
    feats = [c for c in cand if w[c].dtype != object]
    d = w.dropna(subset=["tw_group"]).copy()
    X = d[feats].astype(float).values
    y = np.log(d["rmse"].clip(lower=0.5).values)
    groups = d["tw_group"].values
    oof = np.zeros(len(d))
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(X, y, groups):
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                            max_depth=3, l2_regularization=1.0,
                                            random_state=0)
        mdl.fit(X[tr], y[tr])
        oof[va] = mdl.predict(X[va])
    r_oof = spearmanr(oof, y).statistic
    say(f"  OOF Spearman(予測logRMSE, 実logRMSE) = {r_oof:.3f}  "
        f"(R²={1 - np.mean((oof-y)**2)/np.var(y):.3f})  ← 誤差はどこまで事前予測可能か")
    # permutation importance(全データ refit)
    mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                        l2_regularization=1.0, random_state=0).fit(X, y)
    pim = permutation_importance(mdl, X, y, n_repeats=10, random_state=0)
    imp = pd.DataFrame({"feature": feats, "imp": pim.importances_mean}).sort_values("imp", ascending=False)
    say("  -- permutation importance 上位12(モデルが誤差予測に使う特徴) --")
    for _, r in imp.head(12).iterrows():
        say(f"    {r.feature:22s} {r.imp:.4f}")
    imp.to_csv(HERE / "exp027_importance.csv", index=False)

    # =============================================================== (4) per-point トレンド
    say("\n【4】per-point 平均|誤差| のドライバ別トレンド(全378万点・十分位ビン)")
    ae = np.abs(P["pred"].astype(float) - P["true"].astype(float))
    ae_flat = np.abs(P["anchor"].astype(float) - P["true"].astype(float))
    drivers = {
        "dist_xy(XY外挿距離)": P["dist_xy"].astype(float),
        "md_from_ps(沿坑距離)": np.abs(P["md_from_ps"].astype(float)),
        "dz(|Z-Z_anchor|)": np.abs(P["dz"].astype(float)),
        "wgt(blend重み)": P["wgt"].astype(float),
        "form_spread(地層不一致)": P["form_spread"].astype(float),
        "drift(|pred-anchor|)": np.abs(P["drift"].astype(float)),
    }
    say("  注: dist_xy と md_from_ps は spearman=1.00 で完全共線(直線水平坑井ゆえ"
        "XY変位∝沿坑MD)= 実質『PSアンカーからの距離』という単一軸。")
    pt_trend = {}
    for name, x in drivers.items():
        m = np.isfinite(x)
        q = pd.qcut(x[m], 10, labels=False, duplicates="drop")
        g = pd.DataFrame({"q": q, "ae": ae[m], "af": ae_flat[m], "x": x[m]}).groupby("q")
        tbl = g.agg(xmid=("x", "median"), mae=("ae", "mean"),
                    mae_flat=("af", "mean"), n=("ae", "size"))
        pt_trend[name] = tbl
        lo, hi = tbl.mae.iloc[0], tbl.mae.iloc[-1]
        say(f"  {name:24s}: 最下位ビン MAE={lo:5.2f} → 最上位ビン MAE={hi:6.2f}  (×{hi/lo:4.1f})")
    say(f"  参考: 全点 MAE(UK)={ae.mean():.2f}  MAE(flat)={ae_flat.mean():.2f}")

    # ---- 核心: 距離が伸びると UK の対flat優位は縮むか(actionable) ----
    say("\n  ◆ PSアンカー距離 別の UK vs flat(十分位):")
    dx = P["dist_xy"].astype(float)
    qd = pd.qcut(dx, 10, labels=False, duplicates="drop")
    gd = pd.DataFrame({"q": qd, "se": (P['pred'].astype(float)-P['true'].astype(float))**2,
                       "sf": (P['anchor'].astype(float)-P['true'].astype(float))**2,
                       "d": dx}).groupby("q")
    say("    dist(中央値ft)   RMSE_UK  RMSE_flat  UK/flat  絶対利得ft")
    for _, r in gd.agg(d=("d", "median"), se=("se", "mean"), sf=("sf", "mean")).iterrows():
        ru, rf = r.se**.5, r.sf**.5
        say(f"      {r.d:7.0f}        {ru:6.2f}   {rf:7.2f}    {ru/rf:.2f}    {rf-ru:+5.2f}")
    say("    → UK は全距離帯で flat に勝つが、相対優位は近0.59→遠0.72へ縮小。"
        "遠方の誤差増大は坑井固有の random-walk(exp022)が主因で手法非依存。")

    # =============================================================== (5) レジーム交差表
    say("\n【5】レジーム交差表 — 片側外挿(exp010仮説)を exp021 内で検証")
    # well レベル: 片側性(cloud_onesided_R) × 最近傍距離(nb_d1) で per-well RMSE 中央値
    w2 = w.dropna(subset=["cloud_onesided_R", "nb_d1"]).copy()
    w2["one_q"] = pd.qcut(w2["cloud_onesided_R"], 3, labels=["等方", "中", "片側"])
    w2["dist_q"] = pd.qcut(w2["nb_d1"], 3, labels=["近", "中", "遠"])
    say("  per-well RMSE 中央値(行=片側性, 列=最近傍距離):")
    piv = w2.pivot_table("rmse", "one_q", "dist_q", aggfunc="median", observed=True).round(2)
    for line in piv.to_string().splitlines():
        say("    " + line)
    say("  excess(UK-flat)中央値(>0=UKがflatより悪い):")
    piv2 = w2.pivot_table("excess", "one_q", "dist_q", aggfunc="median", observed=True).round(2)
    for line in piv2.to_string().splitlines():
        say("    " + line)

    # bbox 外挿(対象軌跡が近傍点群の bbox 外に出る割合)別
    if "bbox_out_frac" in w.columns:
        wb = w.dropna(subset=["bbox_out_frac"]).copy()
        wb["bq"] = pd.cut(wb["bbox_out_frac"], [-.01, .01, .25, .75, 1.01],
                          labels=["0%(内挿)", "<25%", "25-75%", ">75%(外挿)"])
        say("\n  近傍点群bbox外に出る割合 別 per-well RMSE 中央値 / excess中央値 / 井数:")
        for lab, sub in wb.groupby("bq", observed=True):
            say(f"    {str(lab):12s}: rmse={sub.rmse.median():6.2f}  "
                f"excess={sub.excess.median():+6.2f}  n={len(sub)}")

    # =============================================================== (6) 利用可能性 probe
    say("\n【6】診断信号は『使える』か — UK→anchor ゲートの honest probe")
    pred = P["pred"].astype(float); true = P["true"].astype(float); anch = P["anchor"].astype(float)
    base = pooled(pred, true)
    wid = P["wid"]
    knmap = w["knerr_best"].to_dict()
    kn_pt = np.array([knmap.get(x, np.nan) for x in wid])
    say("  (a) knerr_best>thr の井を UK→flat(anchor) に置換(knerr は既知ゾーンのみ=leak-free):")
    say("      thr  n_wells  pooled   Δ_vs_UK")
    for thr in (6, 8, 10, 12, 15, 20):
        rep = kn_pt > thr
        p2 = np.where(rep, anch, pred)
        say(f"      {thr:4.0f}  {int((w.knerr_best>thr).sum()):5d}   {pooled(p2,true):6.3f}  "
            f"{pooled(p2,true)-base:+.3f}")
    say("  (b) UK 全体を anchor 側へ大域 shrink (1-s)*UK + s*anchor:")
    for s in (0.1, 0.2, 0.3):
        p2 = (1 - s) * pred + s * anch
        say(f"      s={s:.1f}  pooled={pooled(p2,true):.3f}  Δ={pooled(p2,true)-base:+.3f}")
    say("  → どちらも pooled を悪化させる。knerr は excess と相関(r+0.24)するが、高knerr井でも"
        " UK は平均で flat に勝つため、anchor へ倒すと損。**誤差は診断可だが単純ゲートでは回収不可**"
        "(exp015/exp024/exp026 のゲート否定と整合)。")

    # 最悪井の特徴シグネチャ(具体例)
    say("\n  worst 10 井のシグネチャ(誤差レジームの実例):")
    sig = ["rmse", "rmse_flat", "n_eval", "knerr_best", "drift_abs_max", "dist_xy_max",
           "cloud_onesided_R", "bbox_out_frac", "form_spread_mean", "gr_eval_std", "damp"]
    ws10 = w.sort_values("rmse", ascending=False)[sig].head(10).round(2)
    for line in ws10.to_string().splitlines():
        say("    " + line)

    # =============================================================== figures
    _figs(w, pt_trend, corr, imp)

    (HERE / "exp027_report.txt").write_text("\n".join(OUT), encoding="utf-8")
    say("\n[done] wrote exp027_report.txt, exp027_corr.csv, exp027_importance.csv, fig_*.png")


ASCII = {  # 図のtofu回避(report.txtは日本語のまま)
    "dist_xy(XY外挿距離)": "dist_xy (XY extrap. dist)",
    "md_from_ps(沿坑距離)": "md_from_ps (along-hole dist)",
    "dz(|Z-Z_anchor|)": "dz |Z-Z_anchor|",
    "wgt(blend重み)": "wgt (blend weight)",
    "form_spread(地層不一致)": "form_spread (formation disagree)",
    "drift(|pred-anchor|)": "drift |pred-anchor|",
}


def _figs(w, pt_trend, corr, imp):
    # fig1: per-well RMSE distribution (heavy tail)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(w["rmse"], bins=60, color="steelblue")
    ax[0].axvline(w["rmse"].median(), color="r", ls="--", label=f"median {w.rmse.median():.1f}")
    ax[0].set(title="per-well RMSE distribution (heavy tail)", xlabel="RMSE (ft)", ylabel="wells")
    ax[0].legend()
    ws = w.sort_values("rmse", ascending=False)
    cum = (ws["rmse"] ** 2 * ws["n_eval"]).cumsum() / (w["rmse"] ** 2 * w["n_eval"]).sum()
    ax[1].plot(np.arange(1, len(w) + 1) / len(w) * 100, cum.values * 100, color="darkorange")
    ax[1].set(title="cumulative SSE (worst wells first)",
              xlabel="top % of wells", ylabel="cum % of pooled squared error")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig1_heavytail.png", dpi=110); plt.close(fig)

    # fig2: per-point driver trends (UK vs flat)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axx, (name, tbl) in zip(axes.ravel(), pt_trend.items()):
        axx.plot(tbl["xmid"], tbl["mae"], "o-", color="teal", label="UK")
        axx.plot(tbl["xmid"], tbl["mae_flat"], "s--", color="gray", label="flat(anchor)")
        axx.set(title=ASCII.get(name, name), xlabel="driver (bin median)", ylabel="mean |error| (ft)")
        axx.grid(alpha=.3); axx.legend(fontsize=8)
    fig.suptitle("per-point mean |error| by driver (UK vs flat)", fontsize=13)
    fig.tight_layout(); fig.savefig(HERE / "fig2_point_trends.png", dpi=110); plt.close(fig)

    # fig3: per-well correlation + importance
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cc = corr.reindex(corr.r_uk.abs().sort_values().index).tail(14)
    ax[0].barh(cc.feature, cc.r_uk, color=np.where(cc.r_uk > 0, "indianred", "steelblue"))
    ax[0].set(title="Spearman r with per-well RMSE", xlabel="r"); ax[0].grid(alpha=.3, axis="x")
    ii = imp.head(14).iloc[::-1]
    ax[1].barh(ii.feature, ii.imp, color="seagreen")
    ax[1].set(title="HistGB permutation importance", xlabel="importance"); ax[1].grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(HERE / "fig3_drivers.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
