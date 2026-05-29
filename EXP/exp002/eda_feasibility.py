"""
ROGII - Wellbore Geology Prediction
Stage 1 準備: GR相関のフィージビリティEDA (exp002)

全trainwellについて、Stage1(GR相関補正)の設計判断に必要な統計を集計する:
  - GR相関(既知ゾーン): 水平GR vs Typewell GR(TVT) の相関(無補正 / 線形キャリブ後)
  - 参照源カバレッジ: 評価ゾーンのTVTが「PS前に通ったTVT範囲(自己参照)」に
                      収まる割合 / Typewell TVT範囲に収まる割合
  - ドリフト: 評価ゾーンのTVTがPS点最終値からどれだけ動くか
  - GR NaN率
  - Typewell の TVT刻み

出力: 標準出力に分布サマリ + exp002/feasibility_stats.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --- 環境設定 (exp001と同方針) ---
IS_KAGGLE = Path("/kaggle").exists()
if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")  # TODO: 実データセット名に合わせる
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = Path(__file__).resolve().parents[2]
    INPUT = ROOT / "input"
    OUTPUT_DIR = Path(__file__).resolve().parent


def list_wells(split: str) -> list[str]:
    d = INPUT / split
    return sorted(p.name.split("__")[0] for p in d.glob("*__horizontal_well.csv"))


def linear_calib_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """x(水平GR) を y(Typewell GR) に線形フィットした後の相関を返す。
    線形変換は相関を変えないので raw 相関と同じ値になるが、フィット残差RMSEも返す。"""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20:
        return float("nan"), float("nan")
    xx, yy = x[m], y[m]
    corr = float(np.corrcoef(xx, yy)[0, 1])
    a, b = np.polyfit(xx, yy, 1)
    resid = yy - (a * xx + b)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return corr, rmse


def analyze(well: str) -> dict:
    hz = pd.read_csv(INPUT / "train" / f"{well}__horizontal_well.csv")
    tw = pd.read_csv(INPUT / "train" / f"{well}__typewell.csv")

    known = hz["TVT_input"].notna().to_numpy()
    eval_m = ~known
    n_eval = int(eval_m.sum())

    hz_tvt = hz["TVT"].to_numpy()
    hz_gr = hz["GR"].to_numpy()
    tw_tvt = tw["TVT"].to_numpy()
    tw_gr = tw["GR"].to_numpy()

    order = np.argsort(tw_tvt)
    tw_tvt_s, tw_gr_s = tw_tvt[order], tw_gr[order]

    # 既知ゾーンの GR相関(Typewell GR を 真のTVT で内挿)
    k_tvt, k_gr = hz_tvt[known], hz_gr[known]
    tw_gr_at_known = np.interp(k_tvt, tw_tvt_s, tw_gr_s)
    corr, calib_rmse = linear_calib_corr(k_gr, tw_gr_at_known)

    # ドリフト & カバレッジ
    last_known_tvt = k_tvt[-1] if k_tvt.size else np.nan
    e_tvt = hz_tvt[eval_m]
    drift = float(np.nanmax(np.abs(e_tvt - last_known_tvt))) if n_eval else np.nan
    known_lo, known_hi = (np.nanmin(k_tvt), np.nanmax(k_tvt)) if k_tvt.size else (np.nan, np.nan)
    tw_lo, tw_hi = float(tw_tvt.min()), float(tw_tvt.max())

    self_cov = float(np.mean((e_tvt >= known_lo) & (e_tvt <= known_hi))) if n_eval else np.nan
    tw_cov = float(np.mean((e_tvt >= tw_lo) & (e_tvt <= tw_hi))) if n_eval else np.nan

    return {
        "well": well,
        "n_eval": n_eval,
        "tw_step": float(np.median(np.diff(tw_tvt_s))),
        "gr_nan_frac": float(np.isnan(hz_gr).mean()),
        "gr_corr_known": corr,
        "calib_resid_rmse": calib_rmse,
        "eval_drift": drift,
        "self_ref_cov": self_cov,   # 評価TVTが PS前TVT範囲に入る割合
        "typewell_cov": tw_cov,     # 評価TVTが Typewell TVT範囲に入る割合
    }


def main() -> None:
    wells = list_wells("train")
    rows = [analyze(w) for w in wells]
    df = pd.DataFrame(rows)

    out = OUTPUT_DIR / "feasibility_stats.csv"
    df.to_csv(out, index=False)

    def q(col):
        s = df[col].dropna()
        return f"min={s.min():.3f} q25={s.quantile(.25):.3f} med={s.median():.3f} q75={s.quantile(.75):.3f} max={s.max():.3f}"

    print(f"wells={len(df)}  total_eval_pts={int(df['n_eval'].sum()):,}\n")
    print(f"GR相関(既知ゾーン)        : {q('gr_corr_known')}")
    print(f"  corr>=0.5 のwell割合     : {(df['gr_corr_known']>=0.5).mean():.1%}")
    print(f"  corr>=0.7 のwell割合     : {(df['gr_corr_known']>=0.7).mean():.1%}")
    print(f"キャリブ残差RMSE(GR単位)  : {q('calib_resid_rmse')}")
    print(f"GR NaN率                  : {q('gr_nan_frac')}")
    print(f"  NaN率>=0.3 のwell割合    : {(df['gr_nan_frac']>=0.3).mean():.1%}")
    print(f"評価ゾーンTVTドリフト(ft)  : {q('eval_drift')}")
    print(f"Typewell TVT刻み(ft)       : {q('tw_step')}")
    print(f"自己参照カバレッジ         : {q('self_ref_cov')}")
    print(f"  自己参照で100%カバーwell : {(df['self_ref_cov']>=0.999).mean():.1%}")
    print(f"Typewellカバレッジ         : {q('typewell_cov')}")
    print(f"  Typewellで100%カバーwell : {(df['typewell_cov']>=0.999).mean():.1%}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
