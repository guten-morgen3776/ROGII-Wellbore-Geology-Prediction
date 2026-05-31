"""
ROGII - Wellbore Geology Prediction
exp004: オフセット井 空間構造による TVT 予測ベースライン

考え方(公開NB `9-251-...dwt-based.ipynb` の FormationPlaneKNN を参考)
--------------------------------------------------------------------
評価ゾーンでも X, Y, Z は既知で、隠れているのは TVT だけ。物理関係:

    TVT = -Z + form_f(X,Y) + b_f
          └既知┘  └近傍他坑井の地層トップから平面補間┘  └既知ゾーンで校正┘

ここで form_f(X,Y) は地層 f の構造トップ深度(Z系, 負), b_f は坑井内でほぼ定数
(坑井内 std ~0.007ft, 既知ゾーンと評価ゾーンで diff < 0.01ft → 厳密成立)。
近傍 K 坑井(=オフセット井)の (X,Y,地層深度) に距離重み付き1次平面を当て、
対象坑井の評価ゾーン軌跡 (X,Y) で地層面を復元 → 既知 Z と足すだけで、flat persistence
が取り逃す「評価ゾーンの構造ドリフト」を ML 無しで復元する。

リーク制御
----------
  - 参照点群(オフセット reference)は **train 坑井のみ** から作る
    (test 坑井には地層列 ANCC..BUDA が存在しない)。
  - 対象坑井自身は必ず近傍集合から除外(CV では self を ref index から drop。
    submit では test の wid が train ref に無いので自動的に除外)。
  - バイアス b_f の校正(アンカー)は既知ゾーンの TVT_input のみを使用。
  - 評価ゾーン TVT は **CV のスコアリング専用**(特徴には一切使わない)。

2つのモード(exp001 と同じ運用)
  --mode cv      : train/ の各坑井を実 PS 点で分割し、評価ゾーンの既知 TVT に対する
                   pooled RMSE(公式集計と同じ)を測る。flat persistence と比較。
  --mode submit  : test/ から submission.csv を生成する(行 index は元ファイル順を厳守)。

使い方
  python EXP/exp004/exp004_offset_spatial.py --mode cv
  python EXP/exp004/exp004_offset_spatial.py --mode cv --limit 100
  python EXP/exp004/exp004_offset_spatial.py --mode submit
"""
from __future__ import annotations

import argparse
import glob
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# =============================================================================
# 環境設定: ローカル / Kaggle でパスを明示的に分ける(exp001 と同じ流儀)
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()

if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")  # TODO: 実データセット名
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = Path(__file__).resolve().parents[2]  # EXP/exp004/ -> プロジェクトルート
    INPUT = ROOT / "input"
    OUTPUT_DIR = ROOT

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# -----------------------------------------------------------------------------
# ハイパーパラメータ(全773坑井 pooled RMSE, K と L を**分離して**スイープ — sweep_kl.py)
#   K単独(L=40000固定): K=1 13.99 / 2 12.50 / 3 12.29 / 4 12.33 / 5 12.49 / 6 12.69 / 10 13.20
#       -> 単調ではなく U字。pooled 最小は K=3。K≤2 は平面退化(1坑井の点群は方位に沿い
#          ほぼ一直線 → X,Y 直交方向の勾配が不定)で急悪化。
#   L単独(K=3固定): L<8000 は flat へ戻し過ぎて悪化、L≳16000 で plateau(評価ゾーンの
#       外挿距離が L より十分短く、ブレンドが実質 off になる)。floor は L=30000〜70000。
#   採用: K=3, L=40000 -> pooled 12.29 / pwmed 8.31 / wins 602(flat 15.910)。
#   旧 comp_spatial の表(K=4/L=40000=12.33)は K と L を同時に動かしており K単独の効果が
#   交絡していた。本実装は K=3 を正式採用(競技指標 pooled の真の最小; K=4 比 −0.04, 僅差)。
# 頑健性: per-well damp(既知フィット悪→flat寄り) + drift cap(±100ft) が担保。
# -----------------------------------------------------------------------------
K = 3              # 近傍オフセット井の数(pooled 最小; U字の底)
BLEND_L = 40000.0  # 長距離外挿で flat へ戻すブレンド長(ft; ≳16000 で plateau)
STEP = 25          # 各坑井の点群ダウンサンプル間隔(行)
DRIFT_CAP = 100.0  # アンカーからの |予測ドリフト| の上限(ft, 安全弁)
MIN_NB_PTS = 10    # 1地層の平面フィットに必要な最小点数


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# オフセット reference(train 坑井のみから構築)
# =============================================================================
def build_reference(files):
    """各坑井の median X,Y と、ダウンサンプルした地層点群を返す。

    files は **必ず train の horizontal_well.csv**(地層列 ANCC..BUDA を持つもの)。
    """
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]
        n = len(ds)
        cX.append(ds.X.values)
        cY.append(ds.Y.values)
        cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {
        "X": np.concatenate(cX),
        "Y": np.concatenate(cY),
        "W": np.concatenate(cW),
    }
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


# =============================================================================
# 1坑井の予測
# =============================================================================
def predict_well(df, w, ref, cloud, k=K, blend_l=BLEND_L):
    """対象坑井 1本について (pred_full, anchor, kn_mask) を返す。使えない場合 None。

    df は X,Y,Z,TVT_input を持つフレーム(行を間引いたり並べ替えたりしないこと)。
    pred_full は df の全行に対応する予測 TVT。
    k       : 近傍オフセット井の数(既定 K)。
    blend_l : flat へ戻すブレンド長 ft(既定 BLEND_L)。
    """
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None

    Xe = df.X.values
    Ye = df.Y.values
    Ze = df.Z.values
    TVTin = df.TVT_input.values

    aidx = np.where(kn)[0][-1]            # PS アンカー = 最後の既知 TVT_input
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    # K 最近傍のオフセット井(self は ref index から除外)
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    nX = cloud["X"][mask]
    nY = cloud["Y"][mask]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    # 距離重み: 対象坑井の足跡に近いオフセット点ほど重視
    pw = np.exp(-np.hypot(nX - tx, nY - ty) / (np.hypot(nX - tx, nY - ty).std() + 1e-9))

    preds = []
    knerr = []
    for c in FORMS:
        fv = cloud[c][mask]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        A = np.c_[nX[m], nY[m], np.ones(m.sum())]
        sw = np.sqrt(pw[m])
        # 重み付き最小二乗で 1次平面 depth ~ aX + bY + c
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], fv[m] * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
        base = -Ze + form_all
        p = anchor + base - base[aidx]          # PS でアンカー → ドリフトを予測
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))     # 既知ゾーンでの形状フィット品質

    if not preds:
        return np.full(len(df), anchor), anchor, kn

    preds = np.array(preds)
    knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0)                     # 既知フィットが良い地層を重視
    wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)

    # アンカーからの予測ドリフトを cap
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift

    # 外挿距離で flat へブレンド + 既知フィットが悪ければ damp
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))  # 悪フィット -> flat を信頼
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


# =============================================================================
# CV: train を実 PS 点で分割し、評価ゾーン TVT への pooled RMSE
# =============================================================================
def run_cv(limit=None, verbose=True, k=K, blend_l=BLEND_L):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    if verbose:
        print(f"[CV] reference を {len(files)} 坑井から構築中 (K={k}, L={blend_l:g}) ...")
    ref, cloud = build_reference(files)

    pp, pt, fp = [], [], []           # pooled 用: 空間pred / true / flat
    perwell, flatwell = [], []
    nwells = 0
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        out = predict_well(df, w, ref, cloud, k=k, blend_l=blend_l)
        if out is None:
            continue
        pred, anchor, kn = out
        ev = ~kn
        true = df.TVT.values[ev]
        sp = pred[ev]
        fl = np.full(ev.sum(), anchor)
        pp.append(sp)
        pt.append(true)
        fp.append(fl)
        perwell.append(rmse(sp, true))
        flatwell.append(rmse(fl, true))
        nwells += 1

    pp = np.concatenate(pp)
    pt = np.concatenate(pt)
    fp = np.concatenate(fp)
    perwell = np.array(perwell)
    flatwell = np.array(flatwell)

    pooled = rmse(pp, pt)
    pooled_flat = rmse(fp, pt)
    res = {
        "n_wells": nwells,
        "eval_points": int(pt.size),
        "pooled_rmse": pooled,
        "pooled_rmse_flat": pooled_flat,
        "delta_vs_flat_pct": 100.0 * (pooled - pooled_flat) / pooled_flat,
        "per_well_median": float(np.median(perwell)),
        "per_well_median_flat": float(np.median(flatwell)),
        "wins_vs_flat": int(np.sum(perwell < flatwell)),
    }
    if verbose:
        print(f"[CV] wells={res['n_wells']}  eval_points={res['eval_points']}")
        print(f"[CV] pooled RMSE (offset-spatial) = {res['pooled_rmse']:.4f}")
        print(f"[CV] pooled RMSE (flat baseline)  = {res['pooled_rmse_flat']:.4f}"
              f"   ({res['delta_vs_flat_pct']:+.2f}%)")
        print(f"[CV] per-well median  spatial={res['per_well_median']:.4f}"
              f"  flat={res['per_well_median_flat']:.4f}")
        print(f"[CV] wins vs flat = {res['wins_vs_flat']}/{res['n_wells']}")
    return res


# =============================================================================
# Submit: test から submission.csv を生成(reference は train から)
# =============================================================================
def run_submit(out: Path, verbose=True):
    train_files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    test_files = sorted(glob.glob(str(INPUT / "test" / "*__horizontal_well.csv")))
    if verbose:
        print(f"[SUBMIT] reference を train {len(train_files)} 坑井から構築中 ...")
    ref, cloud = build_reference(train_files)

    ids, vals = [], []
    for f in test_files:
        w = os.path.basename(f).split("__")[0]
        # 行 index は submission id に直結するので **絶対に drop/並べ替えしない**
        df = pd.read_csv(f)
        eval_mask = df.TVT_input.isna().values
        eval_idx = np.flatnonzero(eval_mask)
        if eval_idx.size == 0:
            continue
        out_pred = predict_well(df, w, ref, cloud)
        if out_pred is None:
            # 念のため(評価ゾーン無し等) -> このwellはスキップ(sample 側で補完)
            continue
        pred, anchor, kn = out_pred
        p = pred[eval_idx]
        p = np.where(np.isfinite(p), p, anchor)   # NaN(座標欠損等)は flat で補完
        ids.extend(f"{w}_{i}" for i in eval_idx)
        vals.extend(p.tolist())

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


def main():
    ap = argparse.ArgumentParser(description="exp004 offset-well spatial baseline")
    ap.add_argument("--mode", choices=["cv", "submit"], default="cv")
    ap.add_argument("--limit", type=int, default=None, help="CVで使う坑井数の上限(動作確認用)")
    ap.add_argument("--K", type=int, default=K, help="近傍オフセット井の数")
    ap.add_argument("--blend-l", type=float, default=BLEND_L, help="flatへ戻すブレンド長(ft)")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    args = ap.parse_args()

    if args.mode == "cv":
        run_cv(limit=args.limit, k=args.K, blend_l=args.blend_l)
    else:
        run_submit(args.out)


if __name__ == "__main__":
    main()
