"""
exp033 step1 — exp008/features.pkl(3.5GB, 773井フル・leak-free)から各 base 予測子の
予測 delta (= pred - last_known_tvt) と、強み/弱み分析用メタ列だけを抽出して
軽量 parquet に落とす。以降の分析は parquet を読む(3.5GB を二度読まない)。

base 予測子は「ラベルを使わないアルゴリズム的予測器」なので、各列は
そのまま leak-free な per-row 予測(GBDT スタックは一切通していない)。
  - GR系(beam/dtw/sc/pf): 自井の既知GR + typewell のみ参照 → 構造的に leak なし
  - offset系(tvtF/dense/cloud): self_wid を除外した LOO → leak なし
    (注: typewell 重複井 [[rogii-typewell-dedup]] による微小リーク余地は offset系のみ。
     GR系は無関係。本分析の主眼は GR系なので影響軽微、README に明記。)

target = TVT - last_known_tvt(= ΔTVT)。各 _d 列も同基準 → pooled RMSE が公式773CVと一致。
sanity: flat persistence(delta=0)の pooled が exp001 の 15.9099 と一致するかを検算。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FEAT = HERE.parent / "exp008" / "features.pkl"
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

print(f"[load] {FEAT} ({FEAT.stat().st_size/1e9:.2f} GB) ...", flush=True)
df = pd.read_pickle(FEAT)
print(f"  rows={len(df)} cols={df.shape[1]} wells={df['well'].nunique()}", flush=True)

y = df["target"].to_numpy(np.float64)
lkt = df["last_known_tvt"].to_numpy(np.float64)
flat = float(np.sqrt(np.mean(y ** 2)))
print(f"  flat persistence pooled RMSE = {flat:.4f}  (exp001 期待値 15.9099)", flush=True)

# --- 各 base 予測子の予測 delta を集める ---
out = pd.DataFrame({
    "well": df["well"].values,
    "target": y.astype(np.float32),
    "last_known_tvt": lkt.astype(np.float32),
})

# (a) すでに delta で入っている列
delta_cols = [
    # PF(既深掘り)
    "pf_ancc_delta", "pf_z_delta",
    # beam(GR系・要発掘)
    "beam_cons_d", "beam_loose_d", "beam_vcons_d", "beam_sm5_d",
    "beam_vloose_d", "beam_mid_d", "beam_stiff_d", "beam_mean_d", "beam_med_d",
    # sc 自己参照NCC(GR系・要発掘)
    "sc8_d", "sc15_d", "sc25_d", "sc_cons_d", "sc_ens_d", "hyb_d",
    # dtw(GR系・要発掘)
    "dtw_ens_d", "dtw_stoch_mean_d", "dtw_r20_d", "dtw_r50_d", "dtw_r100_d", "dtw_r200_d",
    # offset 平面 / dense / cloud(offset・既深掘り)
    "form_mean_d", "tvt_dense_d", "tvt_densew_d", "tvt_dense50_d",
    "cloud_comb_d", "cloud_f0_d", "cloud_f1_d", "cloud_f2_d", "cloud_f3_d", "cloud_f4_d", "cloud_f5_d",
]
for c in delta_cols:
    if c in df.columns:
        out[f"m__{c}"] = df[c].to_numpy(np.float32)
    else:
        print(f"  [warn] missing delta col {c}", flush=True)

# (b) tvtF_* は絶対TVT → delta 化
for fn in FORMATIONS:
    col = f"tvtF_{fn}"
    if col in df.columns:
        out[f"m__tvtF_{fn}_d"] = (df[col].to_numpy(np.float64) - lkt).astype(np.float32)
# WLS / late バイアス版の主要地層(ANCC)も
for col in ["tvtFw_ANCC", "tvtF50_ANCC"]:
    if col in df.columns:
        out[f"m__{col}_d"] = (df[col].to_numpy(np.float64) - lkt).astype(np.float32)

# (c) beam_ref(NB が内部参照に使う (cons+sm5)/2)を再構成
if "beam_cons_d" in df.columns and "beam_sm5_d" in df.columns:
    out["m__beam_ref_d"] = ((df["beam_cons_d"].to_numpy(np.float64)
                             + df["beam_sm5_d"].to_numpy(np.float64)) / 2.0).astype(np.float32)

# (d) flat baseline
out["m__flat"] = np.float32(0.0)

# --- 強み/弱み分析用メタ列(回帰条件・不確実性・不一致) ---
meta_cols = [
    "cloud_knn_dist",   # offset 近傍井距離(空間密度の代理, 大=縁/疎)
    "spatial_knn_dist", # FormationPlaneKNN の最近傍距離
    "dense_dist",       # DenseANCC 最近傍点距離
    "cloud_best_kn",    # cloud 平面の既知ゾーン最良fit誤差
    "pfx_rmse",         # 既知ゾーンの GR vs typewell マッチ誤差(GR系の効きやすさ代理)
    "frm_rmse_ANCC",    # offset 平面の既知ゾーンfit誤差(ANCC)
    "dense_rmse",       # dense の既知ゾーンfit誤差
    "known_len",        # 既知ゾーン長(self参照sc の効きやすさ)
    "eval_len",         # 評価ゾーン長
    "md_since",         # PS点からの MD 距離(外挿距離, per-row)
    "dxy",              # アンカーからの水平距離(per-row)
    "dz",               # アンカーからの深度変化(per-row)
    "pf_ancc_std",      # PF 不確実性
    "dtw_stoch_std",    # DTW 確率版 不確実性
    "sig_std",          # 全予測子の不一致(disagreement)
    "slp_all", "slp_50", "slp_z",  # 既知ゾーン傾き
    "ktvt_std", "ktvt_range",      # 既知ゾーン TVT 変動
    "cal_a", "cal_b",              # GR アフィン校正
]
for c in meta_cols:
    if c in df.columns:
        out[c] = df[c].to_numpy(np.float32)
    else:
        print(f"  [warn] missing meta col {c}", flush=True)

# typewell グループ(重複井のグルーピング用; あれば)
if "tw_range" in df.columns:
    out["tw_range"] = df["tw_range"].to_numpy(np.float32)

method_cols = [c for c in out.columns if c.startswith("m__")]
print(f"\n[methods] {len(method_cols)} 手法を抽出:")
for c in method_cols:
    rmse = float(np.sqrt(np.mean((out[c].to_numpy(np.float64) - y) ** 2)))
    print(f"    {c[3:]:<22s} pooled RMSE = {rmse:7.4f}")

dst = HERE / "method_preds.pkl"
out.to_pickle(dst)
print(f"\n[saved] {dst} ({dst.stat().st_size/1e6:.1f} MB, {out.shape})", flush=True)
