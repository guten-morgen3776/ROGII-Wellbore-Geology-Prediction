"""
ROGII - Wellbore Geology Prediction
Stage 1: GR相関補正 (exp002)

考え方
------
persistence(横引き)に「地層ドリフト」を上乗せする。Typewell GR(TVT) を参照波形とし、
キャリブレーションした水平GRの「窓」を、現在TVT付近のTypewell GR にスライド+傾き探索で
合わせ込み、評価ゾーンのTVT経路を逐次推定する(局所相関トラッカー)。

設計(exp002 EDAより)
  - 参照源は Typewell(100%カバー)。水平GRは既知ゾーンで線形キャリブして同スケール化。
  - GR相関が低い / NaN過多 / キャリブ不調 のwellは persistence にフォールバック。
  - 補正量に上限(cap)をかけ、persistence(pooled CV 15.91)からの悪化を防ぐ。

モード
  --mode cv      : train でローカルpooled RMSE と persistence比の改善well数を測る。
  --mode submit  : test から submission.csv を生成。

使い方
  python EXP/exp002/gr_correlation.py --mode cv --limit 30
  python EXP/exp002/gr_correlation.py --mode cv
  python EXP/exp002/gr_correlation.py --mode submit
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --- 環境設定 (exp001/exp002 EDAと同方針) ---
IS_KAGGLE = Path("/kaggle").exists()
if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")  # TODO: 実データセット名
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = Path(__file__).resolve().parents[2]
    INPUT = ROOT / "input"
    OUTPUT_DIR = Path(__file__).resolve().parent


@dataclass
class Params:
    rate_max: float = 0.05      # dTVT/dMD の最大(全体ドリフト率, ft/ft)
    n_rate: int = 201           # ドリフト率探索の格子数(0を含む)
    grid_ft: float = 0.5        # Typewell内挿グリッドの刻み(ft)
    corr_min: float = 0.5       # これ未満の既知GR相関は persistence フォールバック
    cap_ft: float = 120.0       # last_known からの補正量上限(ft)


def list_wells(split: str) -> list[str]:
    d = INPUT / split
    return sorted(p.name.split("__")[0] for p in d.glob("*__horizontal_well.csv"))


def _persistence(tvt_input: np.ndarray, eval_idx: np.ndarray) -> tuple[float, np.ndarray]:
    known = tvt_input[~np.isnan(tvt_input)]
    last = float(known[-1]) if known.size else float(np.nanmedian(tvt_input))
    return last, np.full(eval_idx.shape, last, dtype=float)


def predict_well(hw: pd.DataFrame, tw: pd.DataFrame, p: Params) -> tuple[np.ndarray, np.ndarray, str]:
    """(eval_idx, pred_tvt, mode) を返す。mode は 'gr' か 'persist'。"""
    md = hw["MD"].to_numpy(dtype=float)
    gr = hw["GR"].to_numpy(dtype=float)
    tvt_in = hw["TVT_input"].to_numpy(dtype=float)
    eval_mask = np.isnan(tvt_in)
    eval_idx = np.flatnonzero(eval_mask)
    last_known, persist_pred = _persistence(tvt_in, eval_idx)
    if eval_idx.size == 0:
        return eval_idx, persist_pred, "persist"

    # --- Typewell 参照: TVT昇順で並べ、密グリッドに内挿 ---
    tw_tvt = tw["TVT"].to_numpy(dtype=float)
    tw_gr = tw["GR"].to_numpy(dtype=float)
    o = np.argsort(tw_tvt)
    tw_tvt, tw_gr = tw_tvt[o], tw_gr[o]
    ok = np.isfinite(tw_tvt) & np.isfinite(tw_gr)
    tw_tvt, tw_gr = tw_tvt[ok], tw_gr[ok]
    if tw_tvt.size < 10:
        return eval_idx, persist_pred, "persist"
    grid = np.arange(tw_tvt.min(), tw_tvt.max(), p.grid_ft)
    tw_on_grid = np.interp(grid, tw_tvt, tw_gr)

    def TW(t):  # TVT(配列) -> Typewell GR
        return np.interp(t, grid, tw_on_grid)

    # --- キャリブレーション: 既知ゾーンで Typewell_GR ≈ a*hzGR + b ---
    known_mask = ~eval_mask
    k_tvt = tvt_in[known_mask]
    k_gr = gr[known_mask]
    tw_at_known = TW(k_tvt)
    m = np.isfinite(k_gr) & np.isfinite(tw_at_known)
    if m.sum() < 20 or np.corrcoef(k_gr[m], tw_at_known[m])[0, 1] < p.corr_min:
        return eval_idx, persist_pred, "persist"
    a, b = np.polyfit(k_gr[m], tw_at_known[m], 1)
    gr_cal = a * gr + b  # キャリブ済み水平GR

    # --- 自由度1: 全体の線形ドリフト率のみ探索(最も頑健) ---
    # TVT(md) = last_known + rate*(md - md0)。全評価点を同時に説明する rate を選ぶ。
    e_md = md[eval_idx]
    e_gr = gr_cal[eval_idx]
    md0 = e_md[0]
    valid = np.isfinite(e_gr)
    if valid.sum() < 20:
        return eval_idx, persist_pred, "persist"
    dmd = (e_md - md0)[valid]
    g = e_gr[valid]

    rates = np.linspace(-p.rate_max, p.rate_max, p.n_rate)  # ft/ft (0を含む=persistence)
    paths = last_known + rates[:, None] * dmd[None, :]       # (n_rate, n_valid)
    pred = TW(paths.ravel()).reshape(paths.shape)
    cost = np.mean((pred - g[None, :]) ** 2, axis=1)
    rate = float(rates[np.argmin(cost)])

    pred_tvt = last_known + rate * (e_md - md0)
    pred_tvt = np.clip(pred_tvt, last_known - p.cap_ft, last_known + p.cap_ft)
    return eval_idx, pred_tvt, "gr"


def _load(split: str, well: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    hw = pd.read_csv(INPUT / split / f"{well}__horizontal_well.csv")
    tw = pd.read_csv(INPUT / split / f"{well}__typewell.csv")
    return hw, tw


def run_cv(limit: int | None, p: Params) -> None:
    wells = list_wells("train")
    if limit:
        wells = wells[:limit]

    sq_gr, sq_pers = [], []     # 全点の二乗誤差(pooled用)
    win = lose = nmode_gr = 0
    for w in wells:
        hw, tw = _load("train", w)
        eval_idx, pred, mode = predict_well(hw, tw, p)
        if eval_idx.size == 0:
            continue
        true = hw["TVT"].to_numpy(dtype=float)[eval_idx]
        _, pers = _persistence(hw["TVT_input"].to_numpy(dtype=float), eval_idx)
        ok = np.isfinite(true)
        eg = (pred[ok] - true[ok]) ** 2
        ep = (pers[ok] - true[ok]) ** 2
        sq_gr.append(eg); sq_pers.append(ep)
        if mode == "gr":
            nmode_gr += 1
        rg, rp = np.sqrt(eg.mean()), np.sqrt(ep.mean())
        win += rg < rp - 1e-9
        lose += rg > rp + 1e-9

    yg = np.concatenate(sq_gr); yp = np.concatenate(sq_pers)
    print(f"[CV] wells={len(sq_gr)} (gr適用={nmode_gr}, persist={len(sq_gr)-nmode_gr})  pts={yg.size:,}")
    print(f"[CV] pooled RMSE  GR補正={np.sqrt(yg.mean()):.4f}   persistence={np.sqrt(yp.mean()):.4f}")
    print(f"[CV] per-well 改善={win}  悪化={lose}")


def run_submit(out: Path, p: Params) -> None:
    ids, vals = [], []
    for w in list_wells("test"):
        hw, tw = _load("test", w)
        eval_idx, pred, _ = predict_well(hw, tw, p)
        ids.extend(f"{w}_{i}" for i in eval_idx)
        vals.extend(pred.tolist())
    sub = pd.DataFrame({"id": ids, "tvt": vals})
    sample = INPUT / "sample_submission.csv"
    if sample.exists():
        s = pd.read_csv(sample)
        sub = s[["id"]].merge(sub, on="id", how="left")
        miss = int(sub["tvt"].isna().sum())
        if miss:
            print(f"[WARN] {miss} 件欠損 -> 0補完")
            sub["tvt"] = sub["tvt"].fillna(0.0)
    sub.to_csv(out, index=False)
    print(f"[SUBMIT] wrote {out}  rows={len(sub)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 GR correlation")
    ap.add_argument("--mode", choices=["cv", "submit"], default="cv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    args = ap.parse_args()
    p = Params()
    if args.mode == "cv":
        run_cv(args.limit, p)
    else:
        run_submit(args.out, p)


if __name__ == "__main__":
    main()
