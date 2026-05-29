"""
comp_postproc.py
================
公開NBの後処理「ランプ × 縮小alpha」を exp003 GRマッチ予測に適用して保守化し、
flat(15.91) を超えられるかを ★坑井単位の OOF(GroupKFold)★ で検証する。

後処理:
  delta    = preds_exp003 - anchor            (anchor = PS点直前の非NaN TVT_input)
  md_since = MD_eval - MD_PS                   (MD_PS = アンカー行の MD)
  delta_pp = alpha * delta * (1 - exp(-md_since / tau))
  pred_pp  = anchor + delta_pp

  alpha<1 で「GRマッチのドリフトを縮小」、ランプ(1-exp)で「PS近傍では弱く・遠方で効かせる」。

リーク回避:
  - exp003 自体がリークなし(対象坑井自身の評価ゾーン TVT・地層トップ列を使わない)。
  - alpha/tau は ★GroupKFold(well 単位)★ で、評価する坑井が属さない fold(=train側)で決定し、
    その坑井(=valid側)に適用する。全坑井が一度 valid 側になる OOF で最終 pooled を算出。
  - 比較基準 flat は全773で 15.91(=raw anchor 横引き)。

出力: 標準出力に最適 alpha/tau・OOF pooled(flat / exp003生 / 後処理後)・per-well 中央値。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
INPUT = ROOT / "input"
sys.path.insert(0, str(ROOT / "EXP" / "exp003"))
from exp003_gr_matching import predict_gr_matching  # noqa: E402


# -----------------------------------------------------------------------------
# 1) 全坑井で exp003 の生予測を集める(坑井ごとの配列: anchor / md_since / delta / true)
# -----------------------------------------------------------------------------
def collect_wells() -> list[dict]:
    wells = sorted(
        p.name.split("__")[0]
        for p in (INPUT / "train").glob("*__horizontal_well.csv")
    )
    out: list[dict] = []
    for k, w in enumerate(wells):
        hw = pd.read_csv(INPUT / "train" / f"{w}__horizontal_well.csv")
        tw = pd.read_csv(INPUT / "train" / f"{w}__typewell.csv")
        eval_idx, preds = predict_gr_matching(hw, tw)
        if eval_idx.size == 0:
            continue

        md = hw["MD"].to_numpy(dtype=float)
        ti = hw["TVT_input"].to_numpy(dtype=float)
        true_all = hw["TVT"].to_numpy(dtype=float)

        nonnan = np.flatnonzero(~np.isnan(ti))
        if len(nonnan) == 0:
            continue
        anchor_idx = nonnan[-1]
        anchor = ti[anchor_idx]
        md_ps = md[anchor_idx]

        true = true_all[eval_idx]
        md_since = md[eval_idx] - md_ps
        delta = preds - anchor

        ok = np.isfinite(true) & np.isfinite(preds) & np.isfinite(delta) & np.isfinite(md_since)
        if ok.sum() == 0:
            continue
        out.append(
            dict(
                well=w,
                anchor=anchor,
                true=true[ok],
                delta=delta[ok],
                md_since=md_since[ok],
                # flat 残差 = true - anchor (= -(raw flat 予測誤差の符号反転))
                flat_resid=true[ok] - anchor,
                # exp003 生残差
                raw_resid=true[ok] - preds[ok],
            )
        )
        if (k + 1) % 100 == 0:
            print(f"  ...collected {k + 1} wells", flush=True)
    return out


# -----------------------------------------------------------------------------
# 2) 後処理を適用したときの「ポイント別二乗誤差」を返すヘルパ
# -----------------------------------------------------------------------------
def well_sq_errors(rec: dict, alpha: float, tau: float) -> np.ndarray:
    ramp = 1.0 - np.exp(-rec["md_since"] / tau)
    delta_pp = alpha * rec["delta"] * ramp
    # pred_pp = anchor + delta_pp ; true - pred_pp = flat_resid - delta_pp
    err = rec["flat_resid"] - delta_pp
    return err * err


def pooled_rmse_from_sq(sq_list: list[np.ndarray]) -> float:
    allsq = np.concatenate(sq_list)
    return float(np.sqrt(np.mean(allsq)))


# -----------------------------------------------------------------------------
# 3) グリッド最適化(train fold で alpha/tau を選ぶ -> pooled SSE 最小)
# -----------------------------------------------------------------------------
ALPHAS = np.round(np.arange(0.30, 1.0001, 0.05), 4)            # [0.3,1.0]
TAUS = np.array([5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500], dtype=float)


def best_alpha_tau(recs: list[dict]) -> tuple[float, float, float]:
    """与えた坑井集合(train fold)で pooled RMSE 最小の (alpha, tau) を返す。"""
    best = (None, None, np.inf)
    for a in ALPHAS:
        for t in TAUS:
            sq = [well_sq_errors(r, a, t) for r in recs]
            rmse = pooled_rmse_from_sq(sq)
            if rmse < best[2]:
                best = (float(a), float(t), rmse)
    return best


# -----------------------------------------------------------------------------
# 4) GroupKFold(well単位)で OOF。各 fold の valid 坑井に train fold の最適パラを適用。
# -----------------------------------------------------------------------------
def run(n_splits: int = 5, seed: int = 42) -> None:
    print("[1/3] collecting exp003 raw predictions over all wells ...", flush=True)
    recs = collect_wells()
    n = len(recs)
    print(f"      usable wells = {n}", flush=True)

    # --- 基準: flat / exp003生 の全773 pooled ---
    flat_sq = [r["flat_resid"] ** 2 for r in recs]
    raw_sq = [r["raw_resid"] ** 2 for r in recs]
    pooled_flat = pooled_rmse_from_sq(flat_sq)
    pooled_raw = pooled_rmse_from_sq(raw_sq)
    print(f"[ref] pooled flat (anchor横引き)   = {pooled_flat:.4f}")
    print(f"[ref] pooled exp003 raw            = {pooled_raw:.4f}")

    # --- 全体最適(参考: in-sample の上限) ---
    a_all, t_all, rmse_all = best_alpha_tau(recs)
    print(f"[ref] in-sample best: alpha={a_all} tau={t_all} -> pooled {rmse_all:.4f}", flush=True)

    # --- GroupKFold(well単位 OOF) ---
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    fold_of = np.empty(n, dtype=int)
    for i, idx in enumerate(order):
        fold_of[idx] = i % n_splits

    oof_sq: list[np.ndarray] = []
    per_well_rmse: list[float] = []
    per_well_flat_rmse: list[float] = []
    chosen = []
    print("[2/3] GroupKFold OOF ...", flush=True)
    for f in range(n_splits):
        tr = [recs[i] for i in range(n) if fold_of[i] != f]
        va = [recs[i] for i in range(n) if fold_of[i] == f]
        a, t, tr_rmse = best_alpha_tau(tr)
        chosen.append((a, t))
        for r in va:
            sq = well_sq_errors(r, a, t)
            oof_sq.append(sq)
            per_well_rmse.append(float(np.sqrt(np.mean(sq))))
            per_well_flat_rmse.append(float(np.sqrt(np.mean(r["flat_resid"] ** 2))))
        print(f"  fold {f}: train best alpha={a} tau={t} (train pooled {tr_rmse:.4f}); "
              f"valid wells={len(va)}", flush=True)

    pooled_oof = pooled_rmse_from_sq(oof_sq)
    pw = np.array(per_well_rmse)
    pwf = np.array(per_well_flat_rmse)
    win = float(np.mean(pw < pwf)) * 100

    print("[3/3] RESULTS", flush=True)
    print(f"  fold-chosen (alpha,tau) = {chosen}")
    # 最頻 / 平均で代表値
    a_med = float(np.median([c[0] for c in chosen]))
    t_med = float(np.median([c[1] for c in chosen]))
    print(f"  representative alpha={a_med}  tau={t_med}")
    print("  ----- pooled RMSE (全773 pooled, 1配列連結) -----")
    print(f"    flat persistence       = {pooled_flat:.4f}")
    print(f"    exp003 raw             = {pooled_raw:.4f}")
    print(f"    exp003 + postproc OOF  = {pooled_oof:.4f}")
    print(f"    改善(vs flat)          = {pooled_flat - pooled_oof:+.4f} ft "
          f"({(1 - pooled_oof / pooled_flat) * 100:+.2f}%)")
    print(f"    改善(vs exp003 raw)    = {pooled_raw - pooled_oof:+.4f} ft")
    print(f"  per-well RMSE median: postproc={np.median(pw):.4f}  flat={np.median(pwf):.4f}")
    print(f"  postproc が flat に勝った坑井 = {win:.1f}%")
    print(f"  beats_flat = {pooled_oof < pooled_flat}")

    # サマリ機械可読
    print("\n@@RESULT@@ "
          f"n_wells={n} pooled_flat={pooled_flat:.4f} pooled_raw={pooled_raw:.4f} "
          f"pooled_oof={pooled_oof:.4f} per_well_median={np.median(pw):.4f} "
          f"alpha={a_med} tau={t_med} insample_alpha={a_all} insample_tau={t_all} "
          f"insample_pooled={rmse_all:.4f} beats_flat={pooled_oof < pooled_flat}")


if __name__ == "__main__":
    run()
