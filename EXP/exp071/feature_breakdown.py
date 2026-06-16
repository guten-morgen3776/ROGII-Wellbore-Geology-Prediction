"""
exp071 — 195特徴の内訳解説のための実データ分析(特徴量探索)。

出力:
  - feature_table.csv : 全195特徴 × [family, nan_rate, std, |corr_target|, perm_importance]
  - fig_family_importance.png : family 別の permutation importance 合計
  - fig_top_features.png      : 個別 permutation importance Top30
  - fig_family_redundancy.png : family 内平均 |corr|(冗長度)
  - 標準出力: family 別カウント・重要度・冗長度サマリ

★注意: permutation importance は「どの特徴に HGB が依存するか」の*方向性ランキング*であり honest CV スコアではない
  (CLAUDE.md の subsample 楽観の戒めはスコア用; importance ランキングは subsample で頑健)。
  fit は train fold(tw-fold≠0)から最大 FIT_N 行サブサンプル, importance は test fold(==0)から EVAL_N 行。
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
import combiner as C
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
FIT_N, EVAL_N = 800_000, 150_000


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---- 6地層トップ ----
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def family_of(c):
    """特徴名 → family 分類(命名規則ベース)。"""
    if c in ("pf_ancc", "pf_ancc_std", "pf_ancc_delta", "pf_z", "pf_z_delta", "pf_vs_z"):
        return "PF(粒子フィルタ)"
    if c.startswith("beam_"):
        return "beam(ビームサーチ)"
    if c.startswith("sc") and (c[2:3].isdigit() or c.startswith("sc_")):
        return "sc(スキャン相関器)"
    if c == "hyb_d":
        return "hybrid"
    if c in ("sig_std", "sig_mean_d"):
        return "signal"
    for f in FORMS:
        if c.endswith("_" + f) and not c.startswith("frm_rmse"):
            return "地層別TVTフィット(6層×8変種)"
    if c.startswith("frm_rmse_"):
        return "地層フィットRMSE"
    if c in ("form_mean_d", "form_std_d", "form_rng_d"):
        return "地層集約"
    if c in ("spatial_ancc_d", "spatial_knn_dist"):
        return "spatial(近傍空間)"
    if c.startswith("dense") or c.startswith("tvt_dense"):
        return "dense(近傍密度モデル)"
    if c in ("pf_vs_spatial", "pf_vs_dense", "spatial_vs_dense", "beam_vs_spatial", "sc_vs_beam"):
        return "手法間不一致(consistency)"
    if c in ("cal_a", "cal_b", "pfx_rmse"):
        return "calibration"
    if c in ("known_len", "eval_len"):
        return "長さ"
    if c.startswith("slp_"):
        return "傾き(slope)"
    if c in ("ktvt_range", "ktvt_std"):
        return "既知TVT統計"
    if c in ("md_since", "frac", "frac2", "sqrt_frac"):
        return "評価ゾーン内位置"
    if c in ("z", "dx", "dy", "dz", "dxy", "dzdmd", "dxdmd", "dydmd"):
        return "幾何(現在点)"
    if c in ("gr", "gr_d1", "gr_d2", "gr_env", "gr_nrg", "gr_vs_tw_anc", "gr_vs_slp_all"):
        return "GR(現在点)"
    if c.startswith("tda"):
        return "td: TVT距離プロファイル(全体)"
    if c.startswith("tdbc"):
        return "td: TVT距離プロファイル(beam)"
    if c.startswith("tdsc"):
        return "td: TVT距離プロファイル(scan)"
    if c.startswith("tdpf"):
        return "td: TVT距離プロファイル(PF)"
    if c in ("tw_range", "tw_gr_mean"):
        return "typewell"
    if c.startswith("grm") or c.startswith("grs"):
        return "GR移動窓統計(mean/std)"
    if c.startswith("glag") or c.startswith("glead"):
        return "GRラグ/リード"
    return "その他"


def main():
    import pyarrow.parquet as pq
    log("loading parquet ...")
    df = pq.read_table(PARQUET).to_pandas()
    feats = [c for c in df.columns if c not in ("well", "id", "target")]
    log(f"rows={len(df):,} feats={len(feats)}")
    assert len(feats) == 195

    fam = pd.Series({c: family_of(c) for c in feats})
    # 全特徴が分類されたか
    unc = [c for c in feats if fam[c] == "その他"]
    log(f"family 分類: {fam.nunique()} families, 未分類={len(unc)} {unc[:10]}")

    # ---- tw-fold(combiner と同一)を well 単位で付与 ----
    st = C.build_stats()
    grp = pd.read_csv(C.GRP)[["wid", "typewell_group"]]
    st = st.merge(grp, left_on="well", right_on="wid", how="left")
    group_map = dict(zip(st.well, st.typewell_group.fillna(-1).astype(int)))
    fmap_tw = C.make_folds(st, group_map, "tw")
    folds = df["well"].map(fmap_tw).to_numpy()

    y = df["target"].to_numpy(np.float64)
    # ---- per-feature 統計(全行) ----
    nan_rate = df[feats].isna().mean()
    stds = df[feats].std()
    # |corr with target|(全行, NaN は除外しペア相関)
    log("computing univariate |corr| with target ...")
    corr_t = {}
    yv = y
    for c in feats:
        x = df[c].to_numpy(np.float64)
        m = np.isfinite(x) & np.isfinite(yv)
        if m.sum() > 1000 and np.std(x[m]) > 1e-9:
            corr_t[c] = abs(np.corrcoef(x[m], yv[m])[0, 1])
        else:
            corr_t[c] = 0.0
    corr_t = pd.Series(corr_t)

    # ---- HGB fit(train fold≠0 サブサンプル)→ permutation importance(test fold==0) ----
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    rng = np.random.default_rng(0)
    tr_idx = np.where(folds != 0)[0]; te_idx = np.where(folds == 0)[0]
    fit_idx = rng.choice(tr_idx, min(FIT_N, len(tr_idx)), replace=False)
    eval_idx = rng.choice(te_idx, min(EVAL_N, len(te_idx)), replace=False)
    log(f"fit on {len(fit_idx):,} (fold≠0)  perm-importance on {len(eval_idx):,} (fold==0)")
    X = df[feats]
    m = HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
                                      l2_regularization=10.0, max_bins=255, max_iter=400, random_state=0)
    t0 = time.time()
    m.fit(X.iloc[fit_idx], y[fit_idx])
    log(f"HGB fit done ({time.time()-t0:.0f}s). holdout RMSE={np.sqrt(np.mean((m.predict(X.iloc[eval_idx])-y[eval_idx])**2)):.3f}")
    pi = permutation_importance(m, X.iloc[eval_idx], y[eval_idx], n_repeats=5, random_state=0, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feats)
    log(f"permutation importance done ({time.time()-t0:.0f}s)")

    # ---- テーブル ----
    tab = pd.DataFrame({"family": fam, "nan_rate": nan_rate, "std": stds,
                        "abs_corr_target": corr_t, "perm_importance": imp})
    tab = tab.sort_values("perm_importance", ascending=False)
    tab.to_csv(os.path.join(HERE, "feature_table.csv"))
    log(f"saved feature_table.csv")

    # ---- family 集約 ----
    fam_imp = tab.groupby("family")["perm_importance"].sum().sort_values(ascending=False)
    fam_cnt = fam.value_counts()
    fam_corr = tab.groupby("family")["abs_corr_target"].mean()
    print("\n=== family 別: 特徴数 / perm_importance合計 / 平均|corr_target| ===")
    for f in fam_imp.index:
        print(f"  {f:34} n={fam_cnt.get(f,0):3d}  imp={fam_imp[f]:8.4f}  |corr_t|avg={fam_corr.get(f,0):.3f}")

    print("\n=== 個別 Top20(perm_importance) ===")
    for c in tab.index[:20]:
        print(f"  {c:18} [{tab.loc[c,'family']:30}] imp={tab.loc[c,'perm_importance']:7.4f} "
              f"|corr_t|={tab.loc[c,'abs_corr_target']:.3f} nan={tab.loc[c,'nan_rate']:.2f}")

    # ---- 冗長性: family 内平均 |corr| ----
    log("computing within-family redundancy (|corr| on 100k subsample) ...")
    sub = rng.choice(len(df), min(100_000, len(df)), replace=False)
    red = {}
    for f in fam_cnt.index:
        cols = [c for c in feats if fam[c] == f]
        if len(cols) < 2:
            red[f] = np.nan; continue
        cm = df[cols].iloc[sub].corr().abs().to_numpy()
        iu = np.triu_indices(len(cols), 1)
        red[f] = np.nanmean(cm[iu])
    red = pd.Series(red)

    # ---- 図1: family importance ----
    fig, ax = plt.subplots(figsize=(11, 7))
    fi = fam_imp[fam_imp > 0].sort_values()
    ax.barh(range(len(fi)), fi.values, color="#3182bd")
    ax.set_yticks(range(len(fi))); ax.set_yticklabels([f"{i}  (n={fam_cnt.get(i,0)})" for i in fi.index], fontsize=9)
    ax.set_xlabel("permutation importance 合計 (MSE 増加)")
    ax.set_title("exp071: 195特徴の family 別 HGB permutation importance 合計\n"
                 "(td=TVT距離プロファイル, 地層別TVTフィット が支配)", fontsize=12)
    ax.grid(alpha=0.3, axis="x"); fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_family_importance.png"), dpi=130); plt.close(fig)

    # ---- 図2: top30 個別 ----
    fig, ax = plt.subplots(figsize=(9, 9))
    top = tab.head(30).iloc[::-1]
    palette = {fm: plt.cm.tab20(i % 20) for i, fm in enumerate(fam_cnt.index)}
    ax.barh(range(len(top)), top["perm_importance"].values,
            color=[palette[f] for f in top["family"]])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{c}" for c in top.index], fontsize=8)
    ax.set_xlabel("permutation importance"); ax.set_title("exp071: 個別特徴 importance Top30", fontsize=12)
    ax.grid(alpha=0.3, axis="x"); fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_top_features.png"), dpi=130); plt.close(fig)

    # ---- 図3: family 冗長度 ----
    fig, ax = plt.subplots(figsize=(11, 7))
    rr = red.dropna().sort_values()
    ax.barh(range(len(rr)), rr.values, color="#e6550d")
    ax.set_yticks(range(len(rr))); ax.set_yticklabels([f"{i} (n={fam_cnt.get(i,0)})" for i in rr.index], fontsize=9)
    ax.set_xlabel("family 内 平均 |corr|(1に近い=冗長)")
    ax.set_title("exp071: family 内冗長度(同一family内の特徴がどれだけ重複情報か)", fontsize=12)
    ax.axvline(0.9, color="k", ls="--", lw=1, label="0.9(高冗長)"); ax.legend()
    ax.grid(alpha=0.3, axis="x"); fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_family_redundancy.png"), dpi=130); plt.close(fig)

    print("\n=== family 内冗長度(平均|corr|, 降順) ===")
    for f in red.dropna().sort_values(ascending=False).index:
        print(f"  {f:34} n={fam_cnt.get(f,0):3d}  mean|corr|={red[f]:.3f}")
    log("saved figs: fig_family_importance / fig_top_features / fig_family_redundancy")


if __name__ == "__main__":
    main()
