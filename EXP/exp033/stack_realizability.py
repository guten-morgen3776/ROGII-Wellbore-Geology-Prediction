"""
exp033 step3 — 「改善余地が realizable か」の決定的テスト。

oracle(results.md §4)は GR系を足すと床が下がると示すが、それは
「正解を知って best を選べた時」の話。GBDT が leak-free に realizable に
利得を出せるかは別問題([[rogii-exp028-rawuk-rootcause]]: 床は下がるが検出不能)。

→ 井単位 GroupKFold(5) の honest stack で:
   A) CORE        = PF + offset(cloud/dense/plane) + 幾何メタ
   B) CORE + GR   = A に GR系(beam/sc/dtw + 不一致メタ)を追加
   C) GR_ONLY     = GR系のみ(GR系の stack 天井)
を比べ、B−A の pooled OOF RMSE 差で「GR系に realizable な改善余地があるか」を定量化。
B≈A なら GR系は stack に乗らない=底上げは GR系からは来ない。

注: 井 GroupKFold。typewell 重複([[rogii-typewell-dedup]])による微小楽観は
offset の絶対値に効くが、A↔B の相対(GR系の寄与)には実質影響しない。
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error as RMSE
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
df = pd.read_pickle(HERE / "method_preds.pkl")
y = df["target"].to_numpy(np.float32)
g = df["well"].to_numpy()
FLAT = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))

def cols(*prefixes_or_names):
    out = []
    for p in prefixes_or_names:
        if p in df.columns:
            out.append(p)
        else:
            out += [c for c in df.columns if c == f"m__{p}"]
    return out

# CORE = PF + offset + 幾何/オフセットメタ(GR系は一切含めない)
CORE = (
    [f"m__{n}" for n in ["pf_ancc_delta", "pf_z_delta",
                         "cloud_comb_d", "cloud_f0_d", "cloud_f1_d", "cloud_f2_d",
                         "cloud_f3_d", "cloud_f4_d", "cloud_f5_d",
                         "tvt_dense_d", "tvt_densew_d", "tvt_dense50_d",
                         "form_mean_d", "tvtF_ANCC_d", "tvtF_BUDA_d"]
     if f"m__{n}" in df.columns]
    + [c for c in ["pf_ancc_std", "cloud_knn_dist", "spatial_knn_dist", "dense_dist",
                   "cloud_best_kn", "frm_rmse_ANCC", "dense_rmse",
                   "md_since", "dz", "dxy", "known_len", "eval_len",
                   "slp_all", "slp_50", "slp_z", "ktvt_std", "ktvt_range"]
       if c in df.columns]
)
# GR系 = beam/sc/dtw + 不一致・不確実性メタ
GR = (
    [f"m__{n}" for n in ["beam_cons_d", "beam_loose_d", "beam_vcons_d", "beam_sm5_d",
                         "beam_vloose_d", "beam_mid_d", "beam_stiff_d", "beam_mean_d", "beam_med_d",
                         "sc8_d", "sc15_d", "sc25_d", "sc_cons_d", "sc_ens_d", "hyb_d",
                         "dtw_ens_d", "dtw_stoch_mean_d", "dtw_r20_d", "dtw_r50_d",
                         "dtw_r100_d", "dtw_r200_d"]
     if f"m__{n}" in df.columns]
    + [c for c in ["dtw_stoch_std", "sig_std", "pfx_rmse", "cal_a", "cal_b"] if c in df.columns]
)

CONFIGS = {
    "A_CORE": CORE,
    "B_CORE+GR": CORE + GR,
    "C_GR_only": GR,
}

LGB = dict(boosting_type="gbdt", num_leaves=127, learning_rate=0.03,
           min_child_samples=40, subsample=0.7, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=0.1,
           objective="regression", verbose=-1, n_jobs=-1, max_bin=255)

gkf = GroupKFold(n_splits=5)
splits = list(gkf.split(df, y, groups=g))

def run(feats):
    X = df[feats]
    oof = np.zeros(len(df), np.float32)
    for tr, va in splits:
        m = lgb.LGBMRegressor(n_estimators=1200, **LGB)
        m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])],
              callbacks=[lgb.early_stopping(80, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_).astype(np.float32)
    return float(RMSE(y, oof)), oof

print(f"flat={FLAT:.4f}  |CORE|={len(CORE)}  |GR|={len(GR)}", flush=True)
res = {}
oofs = {}
for nm, feats in CONFIGS.items():
    t = time.time()
    r, oof = run(feats)
    res[nm] = r
    oofs[nm] = oof
    print(f"  {nm:14s} OOF pooled RMSE = {r:.4f}   ({len(feats)} feats, {time.time()-t:.0f}s)", flush=True)

print("\n=== realizability verdict ===")
print(f"  A CORE            = {res['A_CORE']:.4f}")
print(f"  B CORE+GR         = {res['B_CORE+GR']:.4f}   (Δ vs A = {res['B_CORE+GR']-res['A_CORE']:+.4f})")
print(f"  C GR only         = {res['C_GR_only']:.4f}   (vs flat {FLAT:.2f})")
print(f"  → GR系 realizable 寄与 = {res['A_CORE']-res['B_CORE+GR']:+.4f} ft")

pd.DataFrame([{"config": k, "oof_rmse": v} for k, v in res.items()]).to_csv(
    HERE / "stack_realizability.csv", index=False)
np.savez_compressed(HERE / "stack_oofs.npz", **oofs, target=y, well=g.astype(str))
print(f"\n[saved] stack_realizability.csv, stack_oofs.npz")
