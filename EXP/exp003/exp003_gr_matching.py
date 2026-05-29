"""
ROGII - Wellbore Geology Prediction
Stage 1: GR log-correlation matching (exp003)

考え方
------
水平坑井の GR(MD) は、ある地質位置 TVT において Typewell の GR(TVT) プロファイルに
似る。そこで評価ゾーンを MD 順に進めながら、アンカー TVT(=PS点直前の既知 TVT_input)を
起点に、各点で候補 TVT(アンカー周辺バンド)を探索し、
  (a) GR 値の一致      : |template_GR(TVT_cand) - 平滑化した水平GR| / sigma
  (b) 窓の形の一致(相互相関): 1 - NCC(局所MD窓の水平GR, TVT_cand+slope*(MD-MD0) で
                            再サンプルした Typewell GR)
  (c) 連続性ペナルティ  : CONT * |TVT_cand - 直前TVT|
を cost = (1-A)*(a) + A*(b) + (c) で重み付けし、最小の TVT を採用する。
決めた制御点を全評価 MD に線形補間して TVT を逆算する(アンカーで左端を固定)。

flat persistence(exp001, PS点TVT横引き)に対し「評価ゾーンで GR から読める地質ドリフト」を
上乗せして pooled RMSE を下げることを狙う。学習なし・決定的(MLではない検層相関手法)。

実装は EXP/_gr_demo/demo_xcorr.py を独立監査(リークなし・confidence high)した上で
exp001 と同じ2モード形式に移植したもの。ハイパラは50坑井サンプルでのグリッド最良値。

このスクリプトは2つのモードを持つ:
  --mode cv      : train/ の各wellを実PS点で分割し、評価ゾーンの既知TVTで
                   ローカルRMSE(プール集計 = 公式指標と同じ集計)を測る。
  --mode submit  : test/ から submission.csv を生成する。

提出要件: ネット不要 / 出力名 submission.csv

使い方
------
  python EXP/exp003/exp003_gr_matching.py --mode cv
  python EXP/exp003/exp003_gr_matching.py --mode cv --limit 50
  python EXP/exp003/exp003_gr_matching.py --mode submit

リーク防止(厳守)
----------------
  - 使用する特徴: 水平坑井 MD, GR(PS前後すべて), TVT_input は非NaN接頭部のみ
    (=アンカー TVT = 最後の非NaN TVT_input)。Typewell の TVT, GR。
  - 一切使わない: 評価ゾーンの TVT、地層トップ列(ANCC..BUDA)、TVT 列(CVのスコア計算のみ)。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# 環境設定: ローカル / Kaggle でパスを明示的に分ける
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()

if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")  # TODO: 実データセット名に合わせる
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = Path(__file__).resolve().parents[2]  # EXP/exp003/ -> プロジェクトルート
    INPUT = ROOT / "input"
    OUTPUT_DIR = ROOT

# ---- ハイパーパラメータ (50坑井サンプルでのグリッド最良; demo_xcorr.py と同一) ----
TEMPLATE_STEP = 0.5     # ft, Typewell GR(TVT) 再サンプルグリッド
SMOOTH = 25             # samples(=ft), 水平GRの移動平均平滑化
WIN_MD = 80             # ft, 形(NCC)項に使う局所MD窓長
BAND = 8.0              # ft, ランニング推定値±の TVT 探索バンド
TVT_STEP = 0.5          # ft, 候補TVT間隔
DECIM = 5               # 評価点を N 個ごとに解き、残りは線形補間
CONT = 0.15             # 連続性ペナルティ重み(ft移動あたりコスト)
A_SHAPE = 0.2           # 窓NCC(形)項のブレンド重み [0,1]
SLOPE_CLAMP = 0.05      # 窓サンプリングに使う局所 TVT/MD 勾配のクランプ
MIN_VALID_FRAC = 0.25   # 窓内の元・有限GR割合がこれ未満なら形項を無効化


def list_wells(split: str) -> list[str]:
    """split('train' or 'test') 内の well ハッシュ一覧。"""
    d = INPUT / split
    return sorted(p.name.split("__")[0] for p in d.glob("*__horizontal_well.csv"))


def build_template(tw: pd.DataFrame):
    """Typewell -> 0.5ft 等間隔グリッド上の GR(TVT)。返り値 (tvt_grid, gr)。"""
    t = tw[["TVT", "GR"]].dropna(subset=["TVT"]).sort_values("TVT")
    tvt = t["TVT"].values.astype(float)
    gr = t["GR"].values.astype(float)
    uniq, idx = np.unique(tvt, return_index=True)
    tvt, gr = uniq, gr[idx]
    finite = np.isfinite(gr)
    if finite.sum() < 2:
        return None
    gr = np.interp(tvt, tvt[finite], gr[finite])  # テンプレGRの欠損を補間
    grid = np.arange(tvt.min(), tvt.max(), TEMPLATE_STEP)
    return grid, np.interp(grid, tvt, gr)


def predict_gr_matching(hw: pd.DataFrame, tw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    水平坑井 + Typewell から (評価ゾーンの0始まり行index, 予測TVT) を返す。
    評価ゾーン = TVT_input が NaN の行。テンプレ/GR が無い場合はアンカー横引きにフォールバック。
    """
    md = hw["MD"].values.astype(float)
    gr_raw = hw["GR"].values.astype(float)
    ti = hw["TVT_input"].values.astype(float)
    n = len(hw)

    eval_mask = np.isnan(ti)
    eval_idx = np.flatnonzero(eval_mask)  # 0始まり行index = submission の row_index
    pred_full = np.full(n, np.nan)

    nonnan = np.flatnonzero(~np.isnan(ti))
    if len(nonnan) == 0 or len(eval_idx) == 0:
        return eval_idx, pred_full[eval_idx]
    anchor_idx = nonnan[-1]
    anchor_tvt = ti[anchor_idx]

    tmpl = build_template(tw)
    if tmpl is None:
        pred_full[eval_mask] = anchor_tvt
        return eval_idx, pred_full[eval_idx]
    g_tvt, g_gr = tmpl
    g_lo, g_hi = g_tvt[0], g_tvt[-1]

    finite = np.isfinite(gr_raw)
    if finite.sum() < 2:
        pred_full[eval_mask] = anchor_tvt
        return eval_idx, pred_full[eval_idx]
    grf = np.interp(md, md[finite], gr_raw[finite])               # MD補間したGR
    grs = np.convolve(grf, np.ones(SMOOTH) / SMOOTH, mode="same")  # 平滑化GR
    sigma = float(np.std(gr_raw[finite])) or 1.0
    valid = finite.astype(float)

    march = eval_idx[np.argsort(md[eval_idx])]  # MDはほぼ単調だが念のため

    cand = np.arange(-BAND, BAND + TVT_STEP, TVT_STEP)
    wh = WIN_MD // 2

    run_tvt = anchor_tvt
    prev_tvt = anchor_tvt
    prev_md = md[anchor_idx]
    cm, ct = [], []

    for j, i in enumerate(march):
        if j % DECIM != 0 and j != len(march) - 1:
            continue
        ctvt = run_tvt + cand
        ok = (ctvt >= g_lo) & (ctvt <= g_hi)
        if not ok.any():
            cm.append(md[i]); ct.append(run_tvt); continue
        c2 = ctvt[ok]

        # (a) 値項
        tg0 = np.interp(c2, g_tvt, g_gr)
        vcost = np.abs(tg0 - grs[i]) / sigma

        # (b) 窓の形(相互相関)項
        if A_SHAPE > 0:
            lo = max(0, i - wh); hi = min(n, i + wh + 1)
            if valid[lo:hi].mean() < MIN_VALID_FRAC:
                scost = np.zeros_like(c2)
            else:
                rel = md[lo:hi] - md[i]
                wg = grf[lo:hi]
                wg0 = wg - wg.mean()
                nw = np.linalg.norm(wg0)
                if nw < 1e-9:
                    scost = np.zeros_like(c2)
                else:
                    dm = md[i] - prev_md
                    slope = (run_tvt - prev_tvt) / dm if abs(dm) > 1e-6 else 0.0
                    slope = float(np.clip(slope, -SLOPE_CLAMP, SLOPE_CLAMP))
                    samp = c2[:, None] + rel[None, :] * slope
                    samp = np.clip(samp, g_lo, g_hi)
                    tg = np.interp(samp, g_tvt, g_gr)
                    tg = tg - tg.mean(axis=1, keepdims=True)
                    nt = np.linalg.norm(tg, axis=1)
                    ncc = (tg @ wg0) / (nt * nw + 1e-12)
                    scost = 1.0 - ncc
        else:
            scost = 0.0

        cost = (1 - A_SHAPE) * vcost + A_SHAPE * scost + CONT * np.abs(c2 - run_tvt)
        new_tvt = c2[int(np.argmin(cost))]

        prev_tvt, prev_md = run_tvt, md[i]
        run_tvt = new_tvt
        cm.append(md[i]); ct.append(new_tvt)

    cm = np.array(cm); ct = np.array(ct)
    am = md[anchor_idx]
    if len(cm) == 0 or cm[0] > am:
        cm = np.concatenate([[am], cm]); ct = np.concatenate([[anchor_tvt], ct])
    pred_full[eval_mask] = np.interp(md[eval_mask], cm, ct)
    return eval_idx, pred_full[eval_idx]


def _flat_preds(hw: pd.DataFrame, eval_idx: np.ndarray) -> np.ndarray:
    """比較用: PS点直前の TVT_input をそのまま横引き(exp001相当)。"""
    ti = hw["TVT_input"].values.astype(float)
    nonnan = np.flatnonzero(~np.isnan(ti))
    anchor = ti[nonnan[-1]] if len(nonnan) else float(np.nanmedian(ti))
    return np.full(eval_idx.shape, anchor, dtype=float)


def run_cv(limit: int | None) -> None:
    wells = list_wells("train")
    if limit:
        wells = wells[:limit]

    all_true, all_pred, all_flat = [], [], []
    per_well, per_well_flat = [], []
    n_used = 0

    for w in wells:
        hw = pd.read_csv(INPUT / "train" / f"{w}__horizontal_well.csv")
        tw = pd.read_csv(INPUT / "train" / f"{w}__typewell.csv")
        eval_idx, preds = predict_gr_matching(hw, tw)
        if eval_idx.size == 0:
            continue
        true = hw["TVT"].to_numpy(dtype=float)[eval_idx]
        flat = _flat_preds(hw, eval_idx)
        ok = np.isfinite(true) & np.isfinite(preds)
        if ok.sum() == 0:
            continue
        n_used += 1
        true, preds, flat = true[ok], preds[ok], flat[ok]
        all_true.append(true); all_pred.append(preds); all_flat.append(flat)
        per_well.append(float(np.sqrt(np.mean((true - preds) ** 2))))
        per_well_flat.append(float(np.sqrt(np.mean((true - flat) ** 2))))

    yt = np.concatenate(all_true)
    yp = np.concatenate(all_pred)
    yf = np.concatenate(all_flat)
    pooled = float(np.sqrt(np.mean((yt - yp) ** 2)))
    pooled_flat = float(np.sqrt(np.mean((yt - yf) ** 2)))

    win = float(np.mean(np.array(per_well) < np.array(per_well_flat))) * 100

    print(f"[CV] wells={n_used}  eval_points={yt.size}")
    print(f"[CV] pooled RMSE (公式集計と同じ)")
    print(f"       GR matching (exp003) = {pooled:.4f}")
    print(f"       flat persistence(exp001) = {pooled_flat:.4f}")
    print(f"       改善 = {pooled_flat - pooled:+.4f} ft ({(1 - pooled / pooled_flat) * 100:+.2f}%)")
    print(f"[CV] per-well RMSE  GR: mean={np.mean(per_well):.4f} median={np.median(per_well):.4f}"
          f"  | flat: mean={np.mean(per_well_flat):.4f} median={np.median(per_well_flat):.4f}")
    print(f"[CV] GR matching が flat に勝った坑井 = {win:.1f}%")


def run_submit(out: Path) -> None:
    wells = list_wells("test")
    ids: list[str] = []
    vals: list[float] = []

    for w in wells:
        hw = pd.read_csv(INPUT / "test" / f"{w}__horizontal_well.csv")
        tw = pd.read_csv(INPUT / "test" / f"{w}__typewell.csv")
        eval_idx, preds = predict_gr_matching(hw, tw)
        # フォールバック: 念のため NaN 予測はアンカー横引きで埋める
        flat = _flat_preds(hw, eval_idx)
        preds = np.where(np.isfinite(preds), preds, flat)
        ids.extend(f"{w}_{i}" for i in eval_idx)
        vals.extend(preds.tolist())

    sub = pd.DataFrame({"id": ids, "tvt": vals})

    sample_path = INPUT / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        sub = sample[["id"]].merge(sub, on="id", how="left")
        missing = int(sub["tvt"].isna().sum())
        if missing:
            print(f"[WARN] {missing} 件の id が予測に存在せず -> 0 で補完")
            sub["tvt"] = sub["tvt"].fillna(0.0)

    sub.to_csv(out, index=False)
    print(f"[SUBMIT] wrote {out}  rows={len(sub)}")
    print(sub.head().to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 GR log-correlation matching")
    ap.add_argument("--mode", choices=["cv", "submit"], default="cv")
    ap.add_argument("--limit", type=int, default=None, help="CVで使うwell数の上限(動作確認用)")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    args = ap.parse_args()

    if args.mode == "cv":
        run_cv(args.limit)
    else:
        run_submit(args.out)


if __name__ == "__main__":
    main()
