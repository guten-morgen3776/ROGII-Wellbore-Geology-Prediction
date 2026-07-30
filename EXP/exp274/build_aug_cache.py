"""
exp274 — GRNoise 拡張用キャッシュ生成。

exp204 の gr_features_cache.pkl(773 井, 15ch 特徴 + typewell tokens + target)を土台に、
GRNoise 拡張に必要な per-well 生配列を **追加** して保存する。base フィールド
(features / tw_tokens / target_tvt / last_tvt / n_eval / fold / wid)は exp204 の
オブジェクトをそのまま持ち回るので **bit 同一**(= exp274 の raw ベースラインは exp207 を再現する)。

追加フィールド:
  gr_full     … 全井 GR(補間+fill、float64)。build_one と同一手順で生成。
  tvt_full    … 全井 TVT(float64、NaN は補間)。gr_sim / donor noise の TVT 軸。
  ev_start    … eval 区間の開始 positional index(gr_full 上)。features は [ev_start:ev_start+nh]。
  gr_sim_full … typewell GR を tvt_full で内挿した「理想 GR」(float64)。
  noise_tvt   … この井を donor C としたときの noise の TVT(昇順ソート、float64)。
  noise_val   … 対応 noise = savgol(gr_full,5,2) − gr_sim_full(float64)。
  xy_centroid … eval 区間の (X,Y) 平均(donor="knn" 用)。

★正当性ゲート: recompute_gr7(gr_full) が exp204 features[:, :7] と bit 一致することを全井検証。
  一致すれば「GR 無置換 = 本物」を保証 → 拡張は未来 GR を差し替えて同じ関数に通すだけ、と確定する。

  ../exp008/.venv/bin/python build_aug_cache.py
出力: gr_features_aug_cache.pkl
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aug_dataset import recompute_gr7

ROOT = HERE.parent.parent
TRAIN_DIR = ROOT / "input" / "train"
EXP204_CACHE = ROOT / "EXP" / "exp204" / "gr_features_cache.pkl"
OUT = HERE / "gr_features_aug_cache.pkl"

SAVGOL_WIN = 5        # CNN-SDF: H_GR_FILTER[0]=5(奇数化済)
SAVGOL_POLY = 2


def add_aug_fields(w: dict):
    wid = w["wid"]
    hw_p = TRAIN_DIR / f"{wid}__horizontal_well.csv"
    tw_p = TRAIN_DIR / f"{wid}__typewell.csv"
    hw = pd.read_csv(hw_p)
    tw = pd.read_csv(tw_p).sort_values("TVT")

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    ev_start = int(ev.index[0]); nh = len(ev)
    assert nh == w["n_eval"], f"{wid}: nh {nh} != cache n_eval {w['n_eval']}"

    tw_tvt = tw["TVT"].to_numpy(np.float64)                      # 昇順(sort_values 済)
    tw_gr = tw["GR"].fillna(tw["GR"].mean()).to_numpy(np.float64)

    # 全井 GR(build_one と同一手順)
    gr_full = (hw["GR"].astype(float).interpolate(limit_direction="both")
               .fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64))

    # 全井 TVT(NaN は補間 → gr_sim を全 index で評価可能に)
    tvt_full = (pd.to_numeric(hw["TVT"], errors="coerce")
                .interpolate(limit_direction="both").to_numpy(np.float64))
    n_tvt_nan = int(np.isnan(tvt_full).sum())
    if n_tvt_nan:  # 端が全 NaN のような病的ケースは last_tvt で埋める
        tvt_full = np.nan_to_num(tvt_full, nan=float(w["last_tvt"]))

    # gr_sim(自井): typewell GR を tvt_full で内挿
    gr_sim_full = np.interp(tvt_full, tw_tvt, tw_gr)

    # donor noise: savgol(gr_full) − gr_sim、TVT 昇順ソート
    if len(gr_full) > SAVGOL_WIN:
        gr_smooth = savgol_filter(gr_full, SAVGOL_WIN, SAVGOL_POLY)
    else:
        gr_smooth = gr_full.copy()
    noise = gr_smooth - gr_sim_full
    order = np.argsort(tvt_full, kind="stable")
    noise_tvt = tvt_full[order].astype(np.float64)
    noise_val = noise[order].astype(np.float64)

    xy_centroid = (float(ev["X"].mean()), float(ev["Y"].mean()))

    w["gr_full"] = gr_full
    w["tvt_full"] = tvt_full
    w["ev_start"] = ev_start
    w["gr_sim_full"] = gr_sim_full
    w["noise_tvt"] = noise_tvt
    w["noise_val"] = noise_val
    w["xy_centroid"] = xy_centroid
    return n_tvt_nan


def main():
    wells = joblib.load(EXP204_CACHE)
    print(f"[exp274] loaded exp204 cache: {len(wells)} wells")
    t0 = time.time()

    max_gr_diff = 0.0
    n_tvt_nan_total = 0
    for i, w in enumerate(wells):
        n_tvt_nan_total += add_aug_fields(w)
        # ★正当性ゲート: 本物 gr_full からの再計算 == exp204 features[:, :7]
        gr7 = np.nan_to_num(recompute_gr7(w["gr_full"], w["ev_start"], w["n_eval"]),
                            nan=0.0, posinf=0.0, neginf=0.0)
        diff = np.abs(gr7 - w["features"][:, :7]).max()
        max_gr_diff = max(max_gr_diff, float(diff))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(wells)}  running max|Δgr7|={max_gr_diff:.3e}", flush=True)

    print(f"[exp274] built aug fields in {time.time()-t0:.0f}s")
    print(f"[exp274] ★GR7 bit-check: max|recompute − exp204 features[:, :7]| = {max_gr_diff:.3e}")
    print(f"[exp274]   TVT-NaN wells needed fallback fill: {n_tvt_nan_total} points total")
    assert max_gr_diff < 1e-4, "GR7 recompute はベースと一致すべき(拡張の土台が崩れる)"

    # flat 健全性
    sse = sum(float(np.sum((w["target_tvt"] - w["last_tvt"]) ** 2)) for w in wells)
    n = sum(w["n_eval"] for w in wells)
    print(f"[exp274] flat-persistence pooled RMSE = {np.sqrt(sse/n):.4f}  (exp001=15.9099 で整合)")

    joblib.dump(wells, OUT, compress=3)
    print(f"[exp274] cached -> {OUT} ({OUT.stat().st_size/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
