"""
exp099 検証 — M1(9.41)の正体と価値を厳密に切り分ける。

1) 整合: exp075 parquet target == exp093 analysis_bundle target(同順)を確認。
2) 同一fold(exp093の fold 配列, well-grouped)で readout(M1) OOF を再計算 → 9.41再現か。
3) 切り分けアブレーション(同一fold):
   - M0(幾何) / M0+pf_ens_d(PF予測のみ) / M0+soft(PF軟診断のみ, 予測系除く) / M1(全部)
   = 利得は「PF予測=stacking arm」由来か「軟診断=適応補正」由来か。
4) 直交性(=意思決定の核心): 既存最良ブレンド(exp041 d41 × exp075 sub75, ~8.26)に
   readout を3本目として足すと 8.26 を破るか? 誤差相関と線形stackの限界寄与で判定。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp099/verify_orthogonality.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
PF_PRED = ["prior_d", "pf_ens_d", "pf_mean_d"]          # 予測系(stacking arm)
PF_SOFT = ["seed_spread", "gr_shift_mean", "particle_std_mean", "neff_mean",
           "loglik_mean", "resamp_frac", "gr_resid_ens", "gr_sens_ens"]  # 軟診断


def hgb():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)


def rmse(p, t): return float(np.sqrt(np.mean((p - t) ** 2)))


def oof_fold(X, y, fold):
    pred = np.zeros(len(y))
    for f in np.unique(fold):
        tr, va = fold != f, fold == f
        pred[va] = hgb().fit(X[tr], y[tr]).predict(X[va])
    return pred


def main():
    # canonical order = exp075 parquet
    g = pq.read_table(ROOT / "EXP/exp075/exp075_train_top50.parquet").to_pandas()
    g["step"] = g.groupby("well", sort=False).cumcount()
    geo = [c for c in g.columns if c not in ("well", "id", "target", "last_known_tvt", "step")]

    ab = np.load(ROOT / "EXP/exp093/analysis_bundle.npz", allow_pickle=True)
    print(f"[ALIGN] target(parquet) vs analysis_bundle: max|d|={np.max(np.abs(g['target'].values - ab['target'])):.6f}")
    fold = ab["fold"].astype(int)
    d41, sub75, sub59, sub93 = ab["d41"], ab["sub75"], ab["sub59"], ab["sub93"]
    # fold が well-grouped か
    wf = pd.DataFrame({"well": g["well"].values, "fold": fold}).groupby("well")["fold"].nunique()
    print(f"[FOLD] wells spanning >1 fold = {(wf > 1).sum()} (0なら well-grouped honest)")

    pfx = pd.read_parquet(ROOT / "EXP/exp099/pf_step_features.parquet")
    pfx["step"] = pfx.groupby("well", sort=False).cumcount()
    df = g.merge(pfx, on=["well", "step"], how="left", suffixes=("", "_pf"))
    assert len(df) == len(g)
    df["pf_ens_d"] = df["pf_ens_pred"] - df["last_tvt"]
    df["pf_mean_d"] = df["pf_pred_mean"] - df["last_tvt"]
    df["prior_d"] = df["prior_pred_mean"] - df["last_tvt"]
    chk = np.nanmax(np.abs((df["last_tvt"] + df["target"]) - df["true_tvt"]))
    print(f"[ALIGN] (last_tvt+target)-true_tvt max|d|={chk:.5f}")

    y = df["target"].values.astype(np.float64)
    t = y  # pooled RMSE on TVT == RMSE on ΔTVT (anchor共通)
    print(f"\n[BASE] flat={rmse(0*t,t):.4f} d41={rmse(d41,t):.4f} sub75={rmse(sub75,t):.4f} "
          f"sub59={rmse(sub59,t):.4f} sub93(exp093 blend)={rmse(sub93,t):.4f}")

    # --- 切り分けアブレーション(同一fold)
    sets = {"M0 幾何": geo, "M0+pf_ens_d": geo + ["pf_ens_d"],
            "M0+soft(軟診断のみ)": geo + PF_SOFT, "M1 幾何+PF全部": geo + PF_PRED + PF_SOFT}
    readout = {}
    for name, feats in sets.items():
        X = df[feats].values.astype(np.float32)
        p = oof_fold(X, y, fold)
        readout[name] = p
        print(f"  {name:22s} -> {rmse(p,t):.4f}")
    rM1 = readout["M1 幾何+PF全部"]
    np.savez(ROOT / "EXP/exp099/readout_oof.npz", d_readout=rM1,
             well=df["well"].values.astype("U8"), target=y)

    # --- 誤差相関
    def errc(a, b): return float(np.corrcoef(a - t, b - t)[0, 1])
    print(f"\n[誤差相関] readout↔d41={errc(rM1,d41):.3f}  readout↔sub75={errc(rM1,sub75):.3f}  "
          f"d41↔sub75={errc(d41,sub75):.3f}")

    # --- 直交性: 線形stack の限界寄与(weights を OOF全体でfit; 数paramなので過適合無視可)
    def stack(cols):
        A = np.column_stack(cols)
        w, *_ = np.linalg.lstsq(A, t, rcond=None)
        return rmse(A @ w, t), w
    r2, w2 = stack([d41, sub75])
    r2b, _ = stack([d41, sub75, sub59])
    r3, w3 = stack([d41, sub75, rM1])
    r4, w4 = stack([d41, sub75, sub59, rM1])
    print(f"\n[線形stack pooled RMSE]")
    print(f"  d41+sub75            = {r2:.4f}  (w={np.round(w2,3)})")
    print(f"  d41+sub75+sub59      = {r2b:.4f}")
    print(f"  d41+sub75+readout    = {r3:.4f}  (w={np.round(w3,3)})  ← readoutの限界寄与")
    print(f"  d41+sub75+sub59+read = {r4:.4f}  (w={np.round(w4,3)})")
    print(f"\n  exp093 2-arm 既知 ~8.26。readout追加で {r2:.4f}->{r3:.4f} (Δ={r3-r2:+.4f})")


if __name__ == "__main__":
    main()
