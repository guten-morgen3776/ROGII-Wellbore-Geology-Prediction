"""
ROGII - Wellbore Geology Prediction
Stage 0: Persistence ベースライン (exp001)

考え方
------
TVT(地質的縦位置)は評価ゾーン全体でほぼ一定に留まる(地層に沿って掘削するため)。
そこで「PS点(TVT_input が NaN になる先頭)直前の既知TVTを評価ゾーン全行に横引き」
するだけの最小ベースラインを作る。

このスクリプトは2つのモードを持つ:
  --mode cv      : train/ の各wellを実PS点で分割し、評価ゾーンの既知TVTで
                   ローカルRMSE(プール集計 = 公式指標と同じ集計)を測る。
  --mode submit  : test/ から submission.csv を生成する。

提出要件: ネット不要 / 数分で完了 / 出力名 submission.csv

使い方
------
  python EXP/exp001_persistence_baseline.py --mode cv
  python EXP/exp001_persistence_baseline.py --mode cv --limit 200 --smooth 1
  python EXP/exp001_persistence_baseline.py --mode submit
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 環境設定: ローカル / Kaggle でパスを明示的に分ける
#   IS_KAGGLE で判定し、INPUT(データ) と OUTPUT_DIR(submission出力先) を切り替える。
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()

if IS_KAGGLE:
    # --- Kaggle 環境 (パスは各自で設定する) -----------------------------------
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")  # TODO: 実際のデータセット名に合わせる
    OUTPUT_DIR = Path("/kaggle/working")
else:
    # --- ローカル環境 ---------------------------------------------------------
    # このファイルは EXP/exp00N/ 配下にある想定 -> parents[2] がプロジェクトルート
    ROOT = Path(__file__).resolve().parents[2]
    INPUT = ROOT / "input"
    OUTPUT_DIR = ROOT


def list_wells(split: str) -> list[str]:
    """split('train' or 'test') 内の well ハッシュ一覧。"""
    d = INPUT / split
    return sorted(p.name.split("__")[0] for p in d.glob("*__horizontal_well.csv"))


def predict_persistence(hw: pd.DataFrame, smooth: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    水平坑井データから (評価ゾーンの0始まり行index, 予測TVT) を返す。

    評価ゾーン = TVT_input が NaN の行。
    予測値     = PS点直前の既知TVT_input(smooth>1なら直近smooth点の中央値)を横引き。
    """
    tvt_input = hw["TVT_input"].to_numpy()
    eval_mask = np.isnan(tvt_input)

    known = tvt_input[~eval_mask]
    if known.size == 0:
        last_known = float(np.nanmedian(hw["TVT_input"].to_numpy()))
    elif smooth > 1:
        last_known = float(np.median(known[-smooth:]))
    else:
        last_known = float(known[-1])

    eval_idx = np.flatnonzero(eval_mask)  # 0始まり行index = submission の row_index
    preds = np.full(eval_idx.shape, last_known, dtype=float)
    return eval_idx, preds


def run_cv(limit: int | None, smooth: int) -> None:
    wells = list_wells("train")
    if limit:
        wells = wells[:limit]

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    per_well_rmse: list[float] = []

    for w in wells:
        hw = pd.read_csv(INPUT / "train" / f"{w}__horizontal_well.csv")
        eval_idx, preds = predict_persistence(hw, smooth=smooth)
        if eval_idx.size == 0:
            continue
        true = hw["TVT"].to_numpy()[eval_idx]
        ok = ~np.isnan(true)  # 念のため
        true, preds = true[ok], preds[ok]
        all_true.append(true)
        all_pred.append(preds)
        per_well_rmse.append(float(np.sqrt(np.mean((true - preds) ** 2))))

    yt = np.concatenate(all_true)
    yp = np.concatenate(all_pred)
    pooled = float(np.sqrt(np.mean((yt - yp) ** 2)))

    print(f"[CV] wells={len(per_well_rmse)}  eval_points={yt.size}  smooth={smooth}")
    print(f"[CV] pooled RMSE (公式集計と同じ) = {pooled:.4f}")
    print(f"[CV] per-well RMSE  mean={np.mean(per_well_rmse):.4f}  median={np.median(per_well_rmse):.4f}")


def run_submit(out: Path, smooth: int) -> None:
    wells = list_wells("test")
    ids: list[str] = []
    vals: list[float] = []

    for w in wells:
        hw = pd.read_csv(INPUT / "test" / f"{w}__horizontal_well.csv")
        eval_idx, preds = predict_persistence(hw, smooth=smooth)
        ids.extend(f"{w}_{i}" for i in eval_idx)
        vals.extend(preds.tolist())

    sub = pd.DataFrame({"id": ids, "tvt": vals})

    # sample_submission の id 順・件数に厳密一致させる(安全のため)
    sample_path = INPUT / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        sub = sample[["id"]].merge(sub, on="id", how="left")
        missing = int(sub["tvt"].isna().sum())
        if missing:
            print(f"[WARN] {missing} 件の id が予測に存在せず欠損 -> 0 で補完")
            sub["tvt"] = sub["tvt"].fillna(0.0)

    sub.to_csv(out, index=False)
    print(f"[SUBMIT] wrote {out}  rows={len(sub)}")
    print(sub.head().to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 persistence baseline")
    ap.add_argument("--mode", choices=["cv", "submit"], default="cv")
    ap.add_argument("--limit", type=int, default=None, help="CVで使うwell数の上限(動作確認用)")
    ap.add_argument("--smooth", type=int, default=1, help="直近k点の中央値で横引き(1=直前値そのまま)")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    args = ap.parse_args()

    if args.mode == "cv":
        run_cv(args.limit, args.smooth)
    else:
        run_submit(args.out, args.smooth)


if __name__ == "__main__":
    main()
