"""exp260 共通: パス / fold map / 4ft リサンプル / 特徴組み立ての契約。

設計は writeups/control_first_geosteering.md の GRU 節に対応:
  2層 bidirectional GRU, 4-ft spacing, target = TVT - anchor(隠れ尾全体)
  入力4系統 = (A) GR系 / (B) 幾何+合法look-ahead / (C) PF事後 / (D) HMM事後

★fold は exp140/recovered_fold.npy (WARP 系列family) を使う。
  リポジトリには互換 fold map が3系統あり相互一致率 ~0.24(=偶然) なので、
  exp204/207/229/253(WARP) と直接比較できる (b) 系統に固定する。
"""
import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP160 = os.path.join(ROOT, "EXP", "exp160")
EXP223 = os.path.join(ROOT, "EXP", "exp223")
EXP140 = os.path.join(ROOT, "EXP", "exp140")
for p in (EXP160, EXP223, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

STRIDE = 4          # 4-ft spacing (MD は 1ft 刻み)
FLAT_REF = 15.9099  # 集計正しさの検算アンカー (exp001 / CLAUDE.md 鉄則)


# ------------------------------------------------------------------ fold map
def load_fold_map():
    """exp140 recovered_fold を {wid: fold} で返す。サイズ [169,89,212,149,154] を assert。"""
    import joblib
    cache = joblib.load(os.path.join(EXP140, "features_cache.pkl"))
    wids = [d["wid"] for d in cache]
    fold = np.load(os.path.join(EXP140, "recovered_fold.npy"))
    assert len(wids) == len(fold), f"fold/wid 長さ不一致 {len(wids)} vs {len(fold)}"
    got = list(np.bincount(fold))
    assert got == [169, 89, 212, 149, 154], f"fold map が変わった: {got}"
    return {w: int(f) for w, f in zip(wids, fold)}


def persist_fold_map(fmap, path=None):
    """初回に fold_map.json を書き、以降は一致を assert する(既存 exp が誰も永続化していない)。"""
    path = path or os.path.join(HERE, "fold_map.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        assert old == {k: int(v) for k, v in fmap.items()}, "fold_map.json と不一致"
    else:
        with open(path, "w") as f:
            json.dump({k: int(v) for k, v in fmap.items()}, f, indent=0, sort_keys=True)
    return path


# ------------------------------------------------------------- 1ft 特徴 → 4ft
def savgol(x, win, poly=2, deriv=0, delta=1.0):
    """端を反射で埋めた savgol。X/Y/Z は 0.01ft 量子化なので素の差分はノイズ(memory 参照)。"""
    from scipy.signal import savgol_filter
    n = len(x)
    if n < 5:
        return np.zeros(n) if deriv else np.asarray(x, float).copy()
    win = int(min(win if win % 2 == 1 else win + 1, n if n % 2 == 1 else n - 1))
    win = max(win, poly + 2 if (poly + 2) % 2 == 1 else poly + 3)
    if win > n:
        return np.zeros(n) if deriv else np.asarray(x, float).copy()
    return savgol_filter(np.asarray(x, float), win, poly, deriv=deriv, delta=delta, mode="interp")


def roll_std(x, win):
    s = pd.Series(x, dtype=float)
    return s.rolling(win, center=True, min_periods=1).std().fillna(0.0).to_numpy()


def fwd_mean(x, span):
    """合法な look-ahead: 位置 i から先 span 行の平均(隠れゾーンでも X/Y/Z/GR は既知)。"""
    x = np.asarray(x, float)
    n = len(x)
    c = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(x))])
    cnt = np.concatenate([[0.0], np.cumsum(~np.isnan(x))])
    hi = np.minimum(np.arange(n) + span, n)
    lo = np.arange(n)
    num = c[hi] - c[lo]
    den = np.maximum(cnt[hi] - cnt[lo], 1.0)
    return num / den


def fwd_std(x, span):
    m1 = fwd_mean(x, span)
    m2 = fwd_mean(np.asarray(x, float) ** 2, span)
    return np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))


def decimate(arr, stride=STRIDE):
    """eval ゾーン行を stride 間引き。1ft の rolling/savgol を先に計算してから間引く。"""
    return np.asarray(arr)[::stride]


def upsample_to_1ft(pred_4ft, n_eval, stride=STRIDE):
    """4ft 予測を 1ft eval 行へ線形補間で戻す(採点は 1ft プール RMSE)。"""
    idx4 = np.arange(0, n_eval, stride)
    assert len(idx4) == len(pred_4ft), f"{len(idx4)} vs {len(pred_4ft)}"
    return np.interp(np.arange(n_eval), idx4, np.asarray(pred_4ft, float))


# ------------------------------------------------------------------- 集計検算
def pooled_rmse(wells, preds):
    """wells: [{wid,target_tvt,n_eval,...}], preds: {wid: 1ft TVT 予測}。公式CVと同集計。"""
    sse = 0.0
    n = 0
    for w in wells:
        p = preds[w["wid"]]
        t = w["target_tvt"]
        assert len(p) == len(t), f"{w['wid']}: {len(p)} vs {len(t)}"
        sse += float(np.sum((t - p) ** 2))
        n += len(t)
    return float(np.sqrt(sse / n))


def assert_flat_anchor(wells, tol=1e-3, full_n=700):
    """flat persistence が 15.9099 に一致するかで集計ハーネスの正しさを担保(CLAUDE.md 鉄則)。

    ★773 フルのときだけ強制する。スモーク用の部分集合では一致しないのが正常なので
      print に留める(部分集合の値で採否を判断してはならない — CLAUDE.md 鉄則)。
    """
    flat = pooled_rmse(wells, {w["wid"]: np.full(len(w["target_tvt"]), w["last_tvt"]) for w in wells})
    if len(wells) < full_n:
        print(f"[gate] subset flat persistence = {flat:.4f} (n={len(wells)}) "
              f"— フル773でのみ {FLAT_REF} と一致する。この値でスコア判断はしないこと")
        return flat
    ok = abs(flat - FLAT_REF) < tol
    print(f"[gate] flat persistence = {flat:.4f} (ref {FLAT_REF})  {'OK' if ok else '*** MISMATCH ***'}")
    assert ok, f"集計バグ: flat={flat}"
    return flat
