"""
exp099 — 「軟診断は~null」を artifact でないか確認 + ユーザの本来の機序(gating)を直接検定。

ユーザ仮説: seed_spread/尤度/分散 などは「PFがいつ外しているか」を教える → MLがPF予測を退避できる。
これを直接見る:
  1) 各PF軟特徴の健全性(NaN率/分散/レンジ) — 退化していたら null は artifact。
  2) gating信号: 各軟特徴 と |PF誤差|(=|pf_ens_d - target|)の相関。
     高ければ「PFが外す時を予知」できる=機序は実在(弱くても)。
  3) gating の上限: |PF誤差| を 軟特徴のみ から HGB 回帰(honest fold) → R²。
     これが reliability gating の情報量上限。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
SOFT = ["seed_spread", "gr_shift_mean", "particle_std_mean", "neff_mean",
        "loglik_mean", "resamp_frac", "gr_resid_ens", "gr_sens_ens"]

g = pq.read_table(ROOT / "EXP/exp075/exp075_train_top50.parquet",
                  columns=["well", "target"]).to_pandas()
g["step"] = g.groupby("well", sort=False).cumcount()
ab = np.load(ROOT / "EXP/exp093/analysis_bundle.npz", allow_pickle=True)
fold = ab["fold"].astype(int)
pfx = pd.read_parquet(ROOT / "EXP/exp099/pf_step_features.parquet")
pfx["step"] = pfx.groupby("well", sort=False).cumcount()
df = g.merge(pfx, on=["well", "step"], how="left")
df["pf_ens_d"] = df["pf_ens_pred"] - df["last_tvt"]
y = df["target"].values
pf_err = np.abs(df["pf_ens_d"].values - y)

print("=== 1) 軟特徴の健全性 ===")
print(df[SOFT].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
print("NaN率:", {c: round(float(df[c].isna().mean()), 4) for c in SOFT})

print("\n=== 2) gating信号: corr(軟特徴, |PF誤差|) ===")
for c in SOFT:
    v = df[c].values
    m = np.isfinite(v) & np.isfinite(pf_err)
    print(f"  {c:20s} r={np.corrcoef(v[m], pf_err[m])[0,1]:+.3f}")

print("\n=== 3) gating上限: |PF誤差| ~ 軟特徴のみ HGB (honest fold) R² ===")
X = df[SOFT].values.astype(np.float32)
pred = np.zeros(len(y))
for f in np.unique(fold):
    tr, va = fold != f, fold == f
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                      early_stopping=True, random_state=0).fit(X[tr], pf_err[tr])
    pred[va] = m.predict(X[va])
ss_res = np.sum((pf_err - pred) ** 2); ss_tot = np.sum((pf_err - pf_err.mean()) ** 2)
print(f"  R²(|PF誤差| from 軟特徴) = {1 - ss_res/ss_tot:.4f}")
print(f"  (高い=PF失敗を予知できる/低い=軟診断は失敗を見分けられない)")
print(f"  参考: seed_spread 単体 corr={np.corrcoef(df['seed_spread'].values, pf_err)[0,1]:+.3f}")
