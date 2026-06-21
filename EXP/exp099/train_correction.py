"""
exp099 Stage A — step単位の学習済み補正(ML readout)を honest GroupKFold で評価。

入力:
  EXP/exp099/pf_step_features.parquet  (PF診断特徴, extract_features.py)
  EXP/exp075/exp075_train_top50.parquet (幾何/GR特徴 + target=ΔTVT)
  EXP/exp075/oof_combined_top30.npz d_sub1 (exp075 honest OOF ΔTVT)

[well, step] で結合(両者 ev 順)。target=ΔTVT(=true_tvt-last_tvt)を HGB で回帰、
pred_tvt=last_tvt+pred_dtvt の pooled RMSE で評価。同一HGB/同一foldで特徴集合だけ変えてアブレーション:
  M0 幾何+GR(exp075相当) / M1 M0+PF診断 / M2 PF診断のみ / M3 d_sub1+PF診断
多様性: best readout × d_sub1 ブレンドの pooled RMSE 曲線。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp099/train_correction.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
N_FOLDS = 5

PF_FEATS = ["seed_spread", "prior_d", "pf_ens_d", "pf_mean_d", "gr_shift_mean",
            "particle_std_mean", "neff_mean", "loglik_mean", "resamp_frac",
            "gr_resid_ens", "gr_sens_ens"]


def load():
    pfx = pd.read_parquet(ROOT / "EXP/exp099/pf_step_features.parquet")
    pfx["step"] = pfx.groupby("well", sort=False).cumcount()
    g = pq.read_table(ROOT / "EXP/exp075/exp075_train_top50.parquet").to_pandas()
    g["d_sub1"] = np.load(ROOT / "EXP/exp075/oof_combined_top30.npz")["d_sub1"]
    g["step"] = g.groupby("well", sort=False).cumcount()
    df = g.merge(pfx, on=["well", "step"], how="inner", suffixes=("", "_pf"))
    # alignment cross-check
    chk = np.abs((df["last_known_tvt"] + df["target"]) - df["true_tvt"])
    print(f"[ALIGN] merged rows={len(df)} wells={df['well'].nunique()} "
          f"max|(last+target)-true_tvt|={np.nanmax(chk):.5f} (≈0なら整合)")
    df = df[df["true_tvt"].notna()].reset_index(drop=True)
    # PF preds を ΔTVT(アンカー相対)に
    df["pf_ens_d"] = df["pf_ens_pred"] - df["last_tvt"]
    df["pf_mean_d"] = df["pf_pred_mean"] - df["last_tvt"]
    df["prior_d"] = df["prior_pred_mean"] - df["last_tvt"]
    return df


def hgb():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=0)


def oof(df, feats, target="target"):
    X = df[feats].values.astype(np.float32)
    y = df[target].values.astype(np.float64)
    groups = df["well"].values
    pred = np.zeros(len(df))
    gkf = GroupKFold(n_splits=N_FOLDS)
    for tr, va in gkf.split(X, y, groups):
        m = hgb().fit(X[tr], y[tr])
        pred[va] = m.predict(X[va])
    return pred


def pooled_tvt(df, dtvt_pred):
    e = (df["last_tvt"].values + dtvt_pred) - df["true_tvt"].values
    return float(np.sqrt(np.mean(e ** 2)))


def main():
    df = load()
    geo_feats = [c for c in pq.read_schema(ROOT / "EXP/exp075/exp075_train_top50.parquet").names
                 if c not in ("well", "id", "target", "last_known_tvt")]
    print(f"geo/GR feats (exp075) = {len(geo_feats)}; PF feats = {len(PF_FEATS)}")

    flat = pooled_tvt(df, np.zeros(len(df)))
    pf_ens = pooled_tvt(df, df["pf_ens_d"].values)
    hgb_exp075 = pooled_tvt(df, df["d_sub1"].values)
    print(f"\n[BASELINE pooled RMSE]  flat={flat:.4f}  pf_ens(正準PF)={pf_ens:.4f}  exp075 d_sub1={hgb_exp075:.4f}")

    models = {
        "M0 幾何+GR(exp075相当)": geo_feats,
        "M1 M0+PF診断": geo_feats + PF_FEATS,
        "M2 PF診断のみ": PF_FEATS,
        "M3 d_sub1+PF診断": ["d_sub1"] + PF_FEATS,
    }
    res = {}
    for name, feats in models.items():
        p = oof(df, feats)
        res[name] = (pooled_tvt(df, p), p)
        print(f"  {name:28s} -> pooled RMSE {res[name][0]:.4f}")

    # 多様性: best readout × d_sub1 ブレンド
    best_name = min(res, key=lambda k: res[k][0])
    best_p = res[best_name][1]
    ws = np.linspace(0, 1, 21)
    blend = [(w, pooled_tvt(df, w * best_p + (1 - w) * df["d_sub1"].values)) for w in ws]
    bw, brmse = min(blend, key=lambda t: t[1])
    print(f"\n[BLEND] best readout={best_name}; "
          f"argmin w(readout)={bw:.2f} pooled={brmse:.4f} (vs exp075 {hgb_exp075:.4f}, exp093 blend 8.26)")

    # 特徴重要度(M1, permutation, sample)
    feats1 = geo_feats + PF_FEATS
    samp = df.sample(min(150000, len(df)), random_state=0)
    Xs, ys = samp[feats1].values.astype(np.float32), samp["target"].values
    n = len(samp); cut = int(n * 0.8)
    m = hgb().fit(Xs[:cut], ys[:cut])
    pi = permutation_importance(m, Xs[cut:], ys[cut:], n_repeats=3, random_state=0, n_jobs=4)
    imp = pd.Series(pi.importances_mean, index=feats1).sort_values(ascending=False)
    print("\n[IMPORTANCE top15 (M1, permutation)]")
    print(imp.head(15).round(5).to_string())
    pf_rank = [i for i, f in enumerate(imp.index) if f in PF_FEATS]
    print(f"PF診断特徴の最高ランク={pf_rank[0] if pf_rank else 'NA'} / {len(feats1)} "
          f"(PF特徴の重要度合計={imp[PF_FEATS].sum():.5f} / 全{imp.sum():.5f})")

    # 図
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2))
    ax = axs[0]
    labels = ["flat", "正準PF\n(11.17)", "exp075\nd_sub1"] + list(res.keys())
    vals = [flat, pf_ens, hgb_exp075] + [res[k][0] for k in res]
    cols = ["#999", "#c0504d", "#2196f3"] + ["#4caf50" if "M1" in k or "M3" in k else "#9c27b0" for k in res]
    b = ax.bar(range(len(vals)), vals, color=cols, alpha=0.9)
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(hgb_exp075, color="#2196f3", ls="--", lw=1, alpha=0.6)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7.5, rotation=12)
    ax.set_ylabel("honest pooled RMSE [ft]"); ax.set_ylim(9.5, max(vals) + 0.6)
    ax.set_title("① step-level readout アブレーション\nM1>M0なら PF診断が幾何に signal を足す", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25, axis="y")

    ax = axs[1]
    ax.plot([w for w, _ in blend], [r for _, r in blend], "o-", color="#4caf50")
    ax.axhline(hgb_exp075, color="#2196f3", ls="--", label=f"exp075 d_sub1 {hgb_exp075:.3f}")
    ax.scatter([bw], [brmse], s=80, color="#c0504d", zorder=5, label=f"best w={bw:.2f} {brmse:.3f}")
    ax.set_xlabel("blend weight on readout"); ax.set_ylabel("pooled RMSE [ft]")
    ax.set_title("② 多様性: readout × exp075 ブレンド", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    ax = axs[2]
    top = imp.head(15)[::-1]
    cc = ["#c0504d" if f in PF_FEATS else "#999" for f in top.index]
    ax.barh(range(len(top)), top.values, color=cc)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, fontsize=7.5)
    ax.set_title("③ 特徴重要度 top15(赤=PF診断)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout(); fig.savefig(ROOT / "EXP/exp099/fig1_readout.png", dpi=130); plt.close(fig)
    print("\nsaved fig1_readout.png")


if __name__ == "__main__":
    main()
