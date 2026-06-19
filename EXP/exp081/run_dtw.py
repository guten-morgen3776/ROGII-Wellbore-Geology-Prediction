"""
exp081 — DTW(単調アライン)+Sakoe-Chibaバンド+重いスムージング でGR紐マッチ (honest 773フル)
==============================================================================================

ユーザ提案(exp078/080の改良, 三本柱):
  ①ノイズ頑健性: GRを重くスムージング(低周波=大構造のみ)してから比較。★生GRでなくsmooth後にかける。
  ②全体整合性: DTW(単調アライン)。一つの山でなく複数山谷の関係で候補を絞る。
  ③物理制約: DTWの Sakoe-Chiba バンド = TVTの可動域を地質的範囲に制限。
  機構: PS点を最初のアンカーとし、紐(TVT-GR曲線)をGR固定でTVT方向にだけスライド、
        全スライドパターンの中でズレ最小を探す。

exp078(点ごと自由Viterbi)/exp080(形状NCC)との違い:
  - 重いガウシアン平滑を t_gr/h_gr 両方に(σ_ft掃引) ← ①
  - 単調DTW(上/下ドリフト, GRコスト最小の向きを選択=honest) + 自由banded比較 ← ②
  - PS中心の大域バンド |TVT-last_known|<=B (honest, truth中心でない) + 傾き上限 ← ③

honest 773フル pooled RMSE。persistence併測=健全性。exp078 raw最良15.81と比較。
loader は exp080(h_z含むtorch非依存複製)を再利用。
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp080"))
import run_shape_match as B  # load_ctx, 定数(T,H,H_H,H_F,T_GRID_STEP,H_S,INPUT)

T, H, H_H, H_F = B.T, B.H, B.H_H, B.H_F
STEP = B.T_GRID_STEP   # 0.5 ft/row
COLFT = B.H_S          # 12 ft/col
INPUT = B.INPUT
OUT = Path(__file__).resolve().parent
BIG = 1e12


def smooth(sig, sigma_ft, step_ft):
    s = sigma_ft / step_ft
    if s < 0.5:
        return sig.astype(float)
    return gaussian_filter1d(sig.astype(float), s, mode="nearest")


def dp_match(ctx, sigma_ft, band_ft, slope_ft, mode):
    """重いsmooth後のGRで、PS中心バンド+傾き上限のDPアライン。
    mode: 'free'(上下自由Viterbi) / 'down'(単調下降) / 'up'(単調上昇)。
    予測 future TVT (nf,) を返す。"""
    t_gr = smooth(ctx["t_gr"], sigma_ft, STEP)
    h_gr = smooth(ctx["h_gr"], sigma_ft, COLFT)
    tvt = ctx["t_tvt"].astype(float)
    last = ctx["last_known"]
    tvalid = ctx["t_mask"].astype(bool)
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 0:
        return None, 0, BIG

    # 大域バンド(Sakoe-Chiba): |TVT-last|<=band の型井行のみ許可
    inband = tvalid & (np.abs(tvt - last) <= band_ft)
    if inband.sum() < 3:
        return None, 0, BIG

    # 局所コスト c[j(row), k(future col)] = (h_gr[col] - t_gr[row])^2 (各列でwell内レベル許容のため列ごと中心化はせず,
    # 代わりに型井・水平とも全体平均を引いて校正差を除去)
    hg = h_gr[H_H:H_H + nf]
    hg = hg - np.mean(hg)
    tg = t_gr - np.mean(t_gr[inband])
    cost = (tg[:, None] - hg[None, :]) ** 2          # (T, nf)
    cost[~inband, :] = BIG

    smax = max(1, int(round(slope_ft / STEP)))       # 1列あたり許容行移動(傾き上限)
    rows = np.arange(T)
    # アンカー: 列0 は last_known 近傍から開始(バンド内, +開始コストは傾き経由で自然)
    D = cost[:, 0] + 1e-3 * np.abs(tvt - last)
    back = np.empty((nf, T), np.int32); back[0] = rows
    for c in range(1, nf):
        prevD = D
        # 遷移: j(c) は j(c-1) から ±smax(free) / +0..smax(down) / -smax..0(up)
        # 各 i について min over allowed prev の prevD
        # 速度のため、min-plusを単純ループでなくシフト最小で近似(L∞バンド内の単純min)
        if mode == "free":
            lo, hi = -smax, smax
        elif mode == "down":      # TVTは行増=深い方向のみ(単調)
            lo, hi = 0, smax
        else:                     # up
            lo, hi = -smax, 0
        # windowed min of prevD over [i+lo, i+hi]
        best = np.full(T, BIG); arg = np.arange(T)
        for d in range(lo, hi + 1):
            shifted = np.full(T, BIG)
            if d >= 0:
                shifted[d:] = prevD[:T - d] if d > 0 else prevD
                src = np.arange(T) - d
            else:
                shifted[:T + d] = prevD[-d:]
                src = np.arange(T) - d
            upd = shifted < best
            best[upd] = shifted[upd]; arg[upd] = src[upd]
        D = cost[:, c] + best
        back[c] = arg
    end = int(np.argmin(D))
    total = float(D[end])
    path = np.empty(nf, np.int32); path[-1] = end
    for c in range(nf - 1, 0, -1):
        path[c - 1] = back[c, path[c]]
    return tvt[path], nf, total


def dtw_best(ctx, sigma_ft, band_ft, slope_ft):
    """単調DTW: down/up 両方アラインしGRコスト最小の向きを選ぶ(honest=GRが決める)。"""
    best = None; bn = 0; bc = BIG
    for mode in ("down", "up"):
        pf, nf, tot = dp_match(ctx, sigma_ft, band_ft, slope_ft, mode)
        if pf is not None and tot < bc:
            best, bn, bc = pf, nf, tot
    return best, bn


def eval_pred(pred_fut, nf, ctx):
    cols = ctx["eval_col"]
    pred = np.full(len(cols), ctx["last_known"], np.float64)
    inside = (cols >= 0) & (cols < nf)
    pred[inside] = pred_fut[cols[inside]]
    return pred, ctx["eval_true"]


# configs: (name, sigma_ft, band_ft, slope_ft, kind)  kind: 'dtw'(単調min) / 'free'
CONFIGS = [
    ("dtw  s20 B15 sl1.0", 20.0, 15.0, 1.0, "dtw"),
    ("dtw  s40 B15 sl1.0", 40.0, 15.0, 1.0, "dtw"),
    ("dtw  s40 B20 sl0.5", 40.0, 20.0, 0.5, "dtw"),
    ("dtw  s60 B20 sl1.0", 60.0, 20.0, 1.0, "dtw"),
    ("dtw  s40 B10 sl0.5", 40.0, 10.0, 0.5, "dtw"),
    ("free s40 B15 sl1.0", 40.0, 15.0, 1.0, "free"),
    ("free s40 B20 sl2.0", 40.0, 20.0, 2.0, "free"),
    ("dtw  s80 B25 sl1.0", 80.0, 25.0, 1.0, "dtw"),
]


def work(case):
    ctx = B.load_ctx(case, INPUT / "train")
    if ctx is None:
        return None
    cols = ctx["eval_col"]
    out = {"__pers__": (np.full(len(cols), ctx["last_known"]), ctx["eval_true"])}
    for name, sig, bnd, slp, kind in CONFIGS:
        if kind == "dtw":
            pf, nf = dtw_best(ctx, sig, bnd, slp)
        else:
            pf, nf, _ = dp_match(ctx, sig, bnd, slp, "free")
        if pf is not None:
            out[name] = eval_pred(pf, nf, ctx)
    return out


def pooled(pairs):
    p = np.concatenate([a for a, _ in pairs]); t = np.concatenate([b for _, b in pairs])
    ok = ~np.isnan(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2)))


def main():
    cases = sorted(p.name.split("__")[0] for p in (INPUT / "train").glob("*__horizontal_well.csv"))
    print(f"wells={len(cases)} configs={len(CONFIGS)}")
    t0 = time.time()
    with Pool(9) as pool:
        results = [r for r in pool.map(work, cases) if r]
    print(f"computed {len(results)} wells in {time.time()-t0:.1f}s")
    agg = {}
    for r in results:
        for k, pair in r.items():
            agg.setdefault(k, []).append(pair)
    pers = pooled(agg["__pers__"])
    print(f"\n[SANITY] persistence pooled = {pers:.4f} (公式15.9099)")
    rows = sorted(((n, pooled(agg[n])) for n, *_ in CONFIGS if n in agg), key=lambda x: x[1])
    print(f"\n{'config':22} {'pooled':>10} {'Δ vs pers':>10}")
    print("-" * 46)
    for n, r in rows:
        print(f"{n:22} {r:10.4f} {r-pers:+10.4f}")
    best = rows[0]
    print(f"\n>>> BEST {best[0]} = {best[1]:.4f}  Δ={best[1]-pers:+.4f}")
    print(">>> 比較: persistence 15.91 / exp078点ごと 15.81 / exp080形状 18.30 / 目標 ~11")
    (OUT / "summary.json").write_text(json.dumps(
        dict(persistence=pers, best=best[0], best_rmse=best[1],
             table=[dict(config=n, rmse=r) for n, r in rows]), indent=2))
    print(f"-> {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
