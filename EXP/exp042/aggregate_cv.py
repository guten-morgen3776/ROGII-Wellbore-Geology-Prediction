"""
exp042 — CNN-SDF honest 773 CV 集計 & 分析  ★cnn_sdf_cv.py の後に実行

OUT_DIR にある oof_fold*.parquet(各 fold の per-1ft 評価行予測)を全部読み込み、
**全 fold 横断の pooled per-1ft RMSE = honest 773 CV** を計算する。fold が一部しか
無くても動く(coverage を報告)。

出力:
  - コンソール: pooled CNN RMSE / persistence RMSE / fold 別 / coverage / 既存手法との比較
  - OUT_DIR/cv_per_well.csv           : 井別 RMSE(CNN/persist/改善, typewell_group, n_eval)
  - OUT_DIR/cv_summary.md             : サマリ
  - OUT_DIR/fig_cv_*.png              : 分析図(井別RMSE分布 / 改善 / 外挿距離 / 評価長依存)
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

OUT_DIR = "/kaggle/working"   # ★cnn_sdf_cv.py と同じ場所に

# 文脈用: 既存手法の honest 773 CV(docs/all_exps.md より)
BASELINES = {
    "flat persistence (exp001)": 15.91,
    "PF single (exp033)": 11.08,
    "offset-UK K=4 (exp029)": 10.64,
    "cloud-plane (exp033)": 12.29,
    "stack lin2 (exp034)": 8.618,
}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    files = sorted(glob.glob(os.path.join(OUT_DIR, "oof_fold*.parquet")))
    if not files:
        raise FileNotFoundError(f"no oof_fold*.parquet in {OUT_DIR}. cnn_sdf_cv.py を先に実行。")
    print("OOF files:", [os.path.basename(f) for f in files])
    oof = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    # 同一 well が複数 fold に出ていないかチェック(GroupKFold なら起きないはず)
    dup = oof.groupby("well")["fold"].nunique()
    if (dup > 1).any():
        bad = dup[dup > 1].index.tolist()[:5]
        print(f"WARN: {int((dup>1).sum())} wells appear in >1 fold (e.g. {bad}) — グループ分割を確認")

    n_wells = oof.well.nunique()
    n_groups = oof.typewell_group.nunique() if "typewell_group" in oof else -1
    n_rows = len(oof)
    folds = sorted(oof.fold.unique())

    pooled_cnn = rmse(oof.pred_tvt, oof.true_tvt)
    pooled_per = rmse(oof.persist_tvt, oof.true_tvt)

    print("\n" + "=" * 64)
    print(f" CNN-SDF honest CV (per-1ft pooled)  —  folds present: {folds}")
    print("=" * 64)
    print(f"  wells covered     : {n_wells} / 773")
    print(f"  typewell groups   : {n_groups}")
    print(f"  eval rows pooled  : {n_rows:,}")
    print(f"  POOLED RMSE  CNN  : {pooled_cnn:.4f} ft")
    print(f"  POOLED RMSE persist: {pooled_per:.4f} ft  (Δ vs CNN = {pooled_cnn - pooled_per:+.3f})")
    if n_wells < 773:
        print(f"  ※ {773 - n_wells} 井未カバー(全 fold 完了で 773 になる)→ これは部分集計")

    # fold 別
    print("\n  per-fold pooled RMSE:")
    for f in folds:
        sub = oof[oof.fold == f]
        print(f"    fold {f}: CNN={rmse(sub.pred_tvt, sub.true_tvt):.3f}  "
              f"persist={rmse(sub.persist_tvt, sub.true_tvt):.3f}  "
              f"({sub.well.nunique()} wells, {len(sub):,} rows)")

    # 既存手法比較
    print("\n  既存手法(honest 773 CV)との比較:")
    print(f"    {'CNN-SDF (this)':28s} {pooled_cnn:7.3f} ft  [folds {folds}, {n_wells}/773 wells]")
    for k, v in BASELINES.items():
        print(f"    {k:28s} {v:7.3f} ft")

    # 井別
    per_well = oof.groupby(["well", "fold"]).apply(
        lambda d: pd.Series(dict(
            typewell_group=d.typewell_group.iloc[0] if "typewell_group" in d else -1,
            n_eval=len(d),
            cnn_rmse=rmse(d.pred_tvt, d.true_tvt),
            persist_rmse=rmse(d.persist_tvt, d.true_tvt),
        )), include_groups=False).reset_index()
    per_well["improvement"] = per_well.persist_rmse - per_well.cnn_rmse  # +なら CNN が良い
    per_well = per_well.sort_values("cnn_rmse", ascending=False)
    per_well.to_csv(os.path.join(OUT_DIR, "cv_per_well.csv"), index=False)
    print(f"\n  per-well RMSE → {os.path.join(OUT_DIR, 'cv_per_well.csv')}")
    print(f"  井別 CNN RMSE: median={per_well.cnn_rmse.median():.2f} "
          f"mean={per_well.cnn_rmse.mean():.2f} "
          f"worst5={per_well.cnn_rmse.head(5).round(1).tolist()}")
    print(f"  CNN が persistence に勝った井: {(per_well.improvement>0).sum()}/{len(per_well)} "
          f"({100*(per_well.improvement>0).mean():.0f}%)")

    _make_figures(oof, per_well, pooled_cnn, pooled_per, folds, n_wells)
    _write_summary(oof, per_well, pooled_cnn, pooled_per, folds, n_wells, n_groups, n_rows)
    print("\nDone.")


def _make_figures(oof, per_well, pooled_cnn, pooled_per, folds, n_wells):
    # 1) 井別 RMSE 分布: CNN vs persistence
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, max(per_well.persist_rmse.max(), per_well.cnn_rmse.max()) + 1, 40)
    ax.hist(per_well.persist_rmse, bins=bins, alpha=0.5, label=f"persistence (pooled {pooled_per:.2f})")
    ax.hist(per_well.cnn_rmse, bins=bins, alpha=0.5, label=f"CNN-SDF (pooled {pooled_cnn:.2f})")
    ax.axvline(per_well.cnn_rmse.median(), color="tab:orange", ls="--", lw=1)
    ax.set_xlabel("井別 評価ゾーン RMSE (ft)"); ax.set_ylabel("井数")
    ax.set_title(f"井別 RMSE 分布 (CNN-SDF vs persistence)  [{n_wells}/773 wells, folds {folds}]")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig_cv_perwell_hist.png"), dpi=120); plt.close(fig)

    # 2) 改善量(persist - CNN)分布
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(per_well.improvement, bins=40, color="tab:green", alpha=0.7)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("改善量 = persist_RMSE − CNN_RMSE (ft, +でCNN優位)"); ax.set_ylabel("井数")
    ax.set_title(f"CNN-SDF の対persistence改善 (勝率 {100*(per_well.improvement>0).mean():.0f}%)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig_cv_improvement.png"), dpi=120); plt.close(fig)

    # 3) 外挿距離(PS からの距離)別の誤差
    oof = oof.copy()
    oof["abs_err"] = (oof.pred_tvt - oof.true_tvt).abs()
    oof["per_err"] = (oof.persist_tvt - oof.true_tvt).abs()
    nb = 30
    qs = np.linspace(0, oof.eval_pos.quantile(0.99), nb)
    oof["bin"] = np.digitize(oof.eval_pos, qs)
    grp = oof.groupby("bin").agg(pos=("eval_pos", "mean"),
                                 cnn=("abs_err", lambda x: np.sqrt(np.mean(x**2))),
                                 per=("per_err", lambda x: np.sqrt(np.mean(x**2)))).dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(grp.pos, grp.cnn, label="CNN-SDF", color="tab:blue")
    ax.plot(grp.pos, grp.per, label="persistence", color="tab:gray", ls="--")
    ax.set_xlabel("PS からの距離(評価行 index ≒ ft)"); ax.set_ylabel("RMSE (ft)")
    ax.set_title("外挿距離 vs 誤差(地質ドリフトに追従できているか)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig_cv_extrap.png"), dpi=120); plt.close(fig)

    # 4) 評価長 vs 井別 RMSE
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(per_well.n_eval, per_well.cnn_rmse, s=10, alpha=0.5, label="CNN-SDF")
    ax.scatter(per_well.n_eval, per_well.persist_rmse, s=10, alpha=0.3, color="tab:gray", label="persist")
    ax.set_xlabel("評価ゾーン長(行数 ≒ ft)"); ax.set_ylabel("井別 RMSE (ft)")
    ax.set_title("評価ゾーン長 vs 井別 RMSE")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig_cv_evallen.png"), dpi=120); plt.close(fig)
    print("  figures → fig_cv_perwell_hist / improvement / extrap / evallen .png")


def _write_summary(oof, per_well, pooled_cnn, pooled_per, folds, n_wells, n_groups, n_rows):
    lines = [
        "# CNN-SDF honest 773 CV — サマリ",
        "",
        f"- folds present: {folds}  / wells covered: {n_wells}/773 / typewell groups: {n_groups}",
        f"- eval rows pooled: {n_rows:,}",
        "",
        f"## pooled per-1ft RMSE",
        f"- **CNN-SDF: {pooled_cnn:.4f} ft**",
        f"- persistence: {pooled_per:.4f} ft  (Δ = {pooled_cnn-pooled_per:+.3f})",
        "",
        "## 既存手法(honest 773 CV)",
    ]
    lines.append(f"- CNN-SDF (this): {pooled_cnn:.3f} ft")
    for k, v in BASELINES.items():
        lines.append(f"- {k}: {v:.3f} ft")
    lines += [
        "",
        "## 井別",
        f"- CNN RMSE median={per_well.cnn_rmse.median():.2f} mean={per_well.cnn_rmse.mean():.2f}",
        f"- CNN > persistence の井: {(per_well.improvement>0).sum()}/{len(per_well)} "
        f"({100*(per_well.improvement>0).mean():.0f}%)",
        f"- worst5 wells (cnn_rmse): {per_well.head(5)[['well','cnn_rmse']].values.tolist()}",
        "",
        "※ 全 fold 完了で n_wells=773 になれば公式 773 CV と直接比較可能。",
        "※ persistence pooled が 15.91(exp001)に近いほど集計が公式と整合(部分集計ではズレる)。",
    ]
    with open(os.path.join(OUT_DIR, "cv_summary.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"  summary → {os.path.join(OUT_DIR, 'cv_summary.md')}")


if __name__ == "__main__":
    main()
