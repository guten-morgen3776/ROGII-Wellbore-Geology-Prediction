"""
exp082 — 形状ベースDTW (Derivative DTW, 値でなく"形"でマッチ) honest 773フル
=============================================================================

ユーザ指摘: exp081は結局「値の差 (t_gr-h_gr)^2」=数値を見ていた。人間は数値でなく"形"を見る。
→ 局所コストを「値」でなく「正規化した微分(=形, 振幅/オフセット不変)」にする = Derivative DTW(DDTW)。

実装(ユーザ三本柱 + 形状コスト):
  ①ノイズ頑健: 重いガウシアン平滑 → その微分(=大構造の傾き)。
  ②全体整合: 単調DTW(down/up GRコスト最小を選択=honest) + 大域整合DP。
  ③物理制約: Sakoe-Chibaバンド |TVT-last_known|<=B(PS中心,honest) + 傾き上限。
  ★局所コスト = 形状: z正規化した微分の差 / z正規化した値の差 / 微分の符号一致 を比較。

honest 773フル pooled RMSE。persistence併測=健全性。exp081(値DTW最良17.40)と比較。
loader は exp080(torch非依存複製)再利用。
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp080"))
import run_shape_match as B

T, H, H_H, H_F = B.T, B.H, B.H_H, B.H_F
STEP = B.T_GRID_STEP   # 0.5 ft/row
COLFT = B.H_S          # 12 ft/col
INPUT = B.INPUT
OUT = Path(__file__).resolve().parent
BIG = 1e12


def smooth(sig, sigma_ft, step_ft):
    s = sigma_ft / step_ft
    return gaussian_filter1d(sig.astype(float), s, mode="nearest") if s >= 0.5 else sig.astype(float)


def znorm(x, mask):
    v = x[mask]
    mu, sd = v.mean(), v.std() + 1e-9
    return (x - mu) / sd


def shape_cost(ctx, sigma_ft, band_ft, rep):
    """形状コスト場 (T, nf)。rep: 'ddtw'(z微分) / 'znorm'(z値) / 'sign'(微分符号) / 'ddtw+z'。
    無効/バンド外 行は BIG。"""
    tvt = ctx["t_tvt"].astype(float); last = ctx["last_known"]
    tvalid = ctx["t_mask"].astype(bool)
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 0:
        return None, 0, None
    inband = tvalid & (np.abs(tvt - last) <= band_ft)
    if inband.sum() < 3:
        return None, 0, None

    tg = smooth(ctx["t_gr"], sigma_ft, STEP)
    hg = smooth(ctx["h_gr"], sigma_ft, COLFT)[H_H:H_H + nf]
    # 微分(形): TVT軸/MD軸それぞれ。物理ft単位で割って傾きに(その後z正規化で振幅も消す)
    dt = np.gradient(tg) / STEP
    dh = np.gradient(hg) / COLFT
    hcols = np.ones(nf, bool)
    dt_z = znorm(dt, inband); dh_z = znorm(dh, hcols)
    tg_z = znorm(tg, inband); hg_z = znorm(hg, hcols)

    if rep == "ddtw":
        cost = (dt_z[:, None] - dh_z[None, :]) ** 2
    elif rep == "znorm":
        cost = (tg_z[:, None] - hg_z[None, :]) ** 2
    elif rep == "sign":
        st = np.sign(dt); sh = np.sign(dh)
        cost = (st[:, None] != sh[None, :]).astype(float)        # 符号不一致=1(形=上下パターン一致)
    else:  # ddtw+z : 形(微分)主 + 値補助
        cost = (dt_z[:, None] - dh_z[None, :]) ** 2 + 0.3 * (tg_z[:, None] - hg_z[None, :]) ** 2
    cost[~inband, :] = BIG
    return cost, nf, tvt


def dp_dir(cost, tvt, last, slope_ft, mode):
    """banded DP(傾き上限). mode: free/down/up. 予測TVT(nf,)と総コスト。"""
    nf = cost.shape[1]
    smax = max(1, int(round(slope_ft / STEP)))
    D = cost[:, 0] + 1e-3 * np.abs(tvt - last)
    back = np.empty((nf, T), np.int32); back[0] = np.arange(T)
    lo, hi = (-smax, smax) if mode == "free" else ((0, smax) if mode == "down" else (-smax, 0))
    for c in range(1, nf):
        prevD = D
        best = np.full(T, BIG); arg = np.arange(T)
        for d in range(lo, hi + 1):
            shifted = np.full(T, BIG)
            if d >= 0:
                shifted[d:] = prevD[:T - d] if d > 0 else prevD
            else:
                shifted[:T + d] = prevD[-d:]
            src = np.arange(T) - d
            upd = shifted < best
            best[upd] = shifted[upd]; arg[upd] = src[upd]
        D = cost[:, c] + best
        back[c] = arg
    end = int(np.argmin(D)); total = float(D[end])
    path = np.empty(nf, np.int32); path[-1] = end
    for c in range(nf - 1, 0, -1):
        path[c - 1] = back[c, path[c]]
    return tvt[path], total


def dtw_best(ctx, sigma_ft, band_ft, slope_ft, rep):
    cost, nf, tvt = shape_cost(ctx, sigma_ft, band_ft, rep)
    if cost is None:
        return None, 0
    best = None; bc = BIG
    for mode in ("down", "up"):
        pf, tot = dp_dir(cost, tvt, ctx["last_known"], slope_ft, mode)
        if tot < bc:
            best, bc = pf, tot
    return best, nf


def eval_pred(pred_fut, nf, ctx):
    cols = ctx["eval_col"]
    pred = np.full(len(cols), ctx["last_known"], np.float64)
    inside = (cols >= 0) & (cols < nf)
    pred[inside] = pred_fut[cols[inside]]
    return pred, ctx["eval_true"]


# (name, sigma_ft, band_ft, slope_ft, rep)
CONFIGS = [
    ("ddtw  s40 B15 sl1", 40, 15, 1.0, "ddtw"),
    ("ddtw  s20 B15 sl1", 20, 15, 1.0, "ddtw"),
    ("ddtw  s40 B10 sl0.5", 40, 10, 0.5, "ddtw"),
    ("ddtw  s60 B20 sl1", 60, 20, 1.0, "ddtw"),
    ("znorm s40 B15 sl1", 40, 15, 1.0, "znorm"),
    ("znorm s40 B10 sl0.5", 40, 10, 0.5, "znorm"),
    ("sign  s40 B15 sl1", 40, 15, 1.0, "sign"),
    ("ddtw+z s40 B15 sl1", 40, 15, 1.0, "ddtw+z"),
    ("ddtw  s40 B25 sl1.5", 40, 25, 1.5, "ddtw"),
]


def work(case):
    ctx = B.load_ctx(case, INPUT / "train")
    if ctx is None:
        return None
    cols = ctx["eval_col"]
    out = {"__pers__": (np.full(len(cols), ctx["last_known"]), ctx["eval_true"])}
    for name, sig, bnd, slp, rep in CONFIGS:
        pf, nf = dtw_best(ctx, sig, bnd, slp, rep)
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
    print(">>> persistence 15.91 / exp081値DTW 17.40 / exp078点ごと 15.81 / 目標 ~11")
    (OUT / "summary.json").write_text(json.dumps(
        dict(persistence=pers, best=best[0], best_rmse=best[1],
             table=[dict(config=n, rmse=r) for n, r in rows]), indent=2))
    print(f"-> {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
