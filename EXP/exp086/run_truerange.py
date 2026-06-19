"""
exp086 — 「真のTVT値域(min〜max)」を与えた時のDTW推論 honest 773フル + 可視化
=============================================================================

ユーザ指摘(正鵠): exp083の"oracle"は真levelとして「平均(中心)」しか与えず、warpを±8ftに制限していた。
→ within wander(≈9ft)が±8を超える井で予測が頭打ち=平坦≒persistenceに張り付く(=私の実装欠陥)。
正しくは「真のTVT値域[min,max]をバンドとして与え、その範囲をGR形状(DDTW)で埋める」べき。

本実験: per-well band = [true_min, true_max](+margin), slope緩め, でDDTW。値域を埋められるか。
比較:
  - pers(15.91) / within床9.04(真平均でflat=値域を知っても平均しか出さない場合)
  - oracle_mean±8 (exp083, 11.20)
  - oracle_range (本実験: 真値域バンド)
可視化: ±8 vs 真値域 で赤が広がるか overlay。

loader/DDTW部品は exp083(run_level_dtw)再利用。
"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp083"))
import run_level_dtw as R

H_H = R.H_H
OUT = Path(__file__).resolve().parent
SIGMA = R.SIGMA


def dp_center_band(dt_z, dh_z, tvt, tvalid, lo, hi, slope_ft):
    """band = [lo,hi]ft(=真値域) 内で DDTW warp。pred(nf,)を返す。"""
    nf = len(dh_z)
    inband = tvalid & (tvt >= lo) & (tvt <= hi)
    if inband.sum() < 3:
        return None
    cost = (dt_z[:, None] - dh_z[None, :]) ** 2
    cost[~inband, :] = R.BIG
    smax = max(1, int(round(slope_ft / R.STEP)))
    mid = 0.5 * (lo + hi)
    best = None; bc = R.BIG
    for mode in ("down", "up"):
        loo, hii = (0, smax) if mode == "down" else (-smax, 0)
        D = cost[:, 0] + 1e-3 * np.abs(tvt - mid)
        back = np.empty((nf, R.T), np.int32); back[0] = np.arange(R.T)
        for c in range(1, nf):
            prevD = D; bv = np.full(R.T, R.BIG); arg = np.arange(R.T)
            for d in range(loo, hii + 1):
                sh = np.full(R.T, R.BIG)
                if d >= 0:
                    sh[d:] = prevD[:R.T - d] if d > 0 else prevD
                else:
                    sh[:R.T + d] = prevD[-d:]
                src = np.arange(R.T) - d; u = sh < bv
                bv[u] = sh[u]; arg[u] = src[u]
            D = cost[:, c] + bv; back[c] = arg
        end = int(np.argmin(D)); tot = float(D[end])
        if tot < bc:
            path = np.empty(nf, np.int32); path[-1] = end
            for cc in range(nf - 1, 0, -1):
                path[cc - 1] = back[cc, path[cc]]
            best, bc = tvt[path], tot
    return best


def one(case, want_plot=False):
    ctx = R.B.load_ctx(case, R.INPUT / "train")
    if ctx is None:
        return None
    pr = R.prep(ctx, SIGMA)
    if pr is None:
        return None
    dt_z, dh_z, tvt, nf, tvalid = pr
    last = ctx["last_known"]; cols = ctx["eval_col"]; et = ctx["eval_true"]
    ok = ~np.isnan(et)
    if ok.sum() < 1:
        return None
    tmin, tmax = float(np.nanmin(et)), float(np.nanmax(et))
    mean = float(np.nanmean(et))

    def topred(pf):
        p = np.full(len(cols), last, float); ins = (cols >= 0) & (cols < nf)
        if pf is not None:
            p[ins] = pf[cols[ins]]
        return p

    def rm(p):
        return float(np.sqrt(np.mean((p[ok] - et[ok]) ** 2)))

    # 1) mean±8 (exp083 oracle 再現)
    pf8, _ = R.dp_band(dt_z, dh_z, tvt, tvalid, mean, 8.0, 0.5)
    p8 = topred(pf8)
    # 2) 真値域バンド [min-2, max+2], slope緩め(=値域を埋められる)
    pfR = dp_center_band(dt_z, dh_z, tvt, tvalid, tmin - 2, tmax + 2, 3.0)
    pR = topred(pfR)
    # within床(真平均でflat)
    pmean = np.full(len(cols), mean)

    out = dict(case=case, n=int(ok.sum()),
               rmse_mean8=rm(p8), rmse_range=rm(pR), rmse_meanflat=rm(pmean),
               persr=rm(np.full(len(cols), last)),
               span=tmax - tmin,
               pred8_span=float(np.ptp(p8[ok])), predR_span=float(np.ptp(pR[ok])))
    if want_plot:
        out.update(et=et, p8=p8, pR=pR, last=last, mean=mean, tmin=tmin, tmax=tmax)
    return out


def main():
    cases = sorted(p.name.split("__")[0] for p in (R.INPUT / "train").glob("*__horizontal_well.csv"))
    with Pool(9) as pool:
        res = [r for r in pool.map(one, cases) if r]
    res = [r for r in res if r["n"] >= 1]

    def pool_rmse(key):
        # n重み付きpooled(各井rmse^2 * n)
        num = sum(r[key] ** 2 * r["n"] for r in res); den = sum(r["n"] for r in res)
        return (num / den) ** 0.5
    print(f"computed {len(res)} wells")
    print(f"\n[SANITY] persistence       = {pool_rmse('persr'):.4f} (公式15.9099)")
    print(f"[within床] 真平均でflat       = {pool_rmse('rmse_meanflat'):.4f}  (値域を知っても平均しか出さない場合)")
    print(f"[exp083] mean±8 oracle       = {pool_rmse('rmse_mean8'):.4f}")
    print(f"[exp086] 真値域バンド+DDTW    = {pool_rmse('rmse_range'):.4f}  ← 値域を与えてGR形状で埋める")
    # 予測の値域がどれだけ広がったか
    s8 = np.array([r["pred8_span"] for r in res]); sR = np.array([r["predR_span"] for r in res])
    sp = np.array([r["span"] for r in res])
    print(f"\n[値域(span)] 真: median {np.median(sp):.1f}ft / mean±8予測: median {np.median(s8):.1f}ft / 真値域予測: median {np.median(sR):.1f}ft")
    print(f"  = ±8版は予測値域が頭打ち、真値域版で広がるか確認")

    # ===== 可視化 =====
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    try: import japanize_matplotlib
    except Exception: pass
    # 真spanが大きい井(=±8で頭打ちしてた井)を選ぶと差が見える
    res.sort(key=lambda r: -r["span"])
    big = [r for r in res if r["n"] >= 200][:6]
    plotted = [one(r["case"], want_plot=True) for r in big]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for k, r in enumerate(plotted):
        ax = axes[k // 3][k % 3]
        x = np.arange(len(r["et"]))
        ax.plot(x, r["et"], color="green", lw=1.3, label="真TVT")
        ax.plot(x, r["p8"], color="orange", lw=1.0, label=f"mean±8 (RMSE{r['rmse_mean8']:.1f})")
        ax.plot(x, r["pR"], color="red", lw=1.0, label=f"真値域+DDTW (RMSE{r['rmse_range']:.1f})")
        ax.axhline(r["last"], color="gray", ls="--", lw=0.8, label="persistence")
        ax.axhspan(r["tmin"], r["tmax"], color="green", alpha=0.07)
        ax.set_title(f"{r['case']} 真span={r['tmax']-r['tmin']:.0f}ft", fontsize=9)
        ax.set_xlabel("eval index(MD順)", fontsize=8); ax.set_ylabel("TVT", fontsize=8)
        ax.tick_params(labelsize=7)
        if k == 0: ax.legend(fontsize=7)
    fig.suptitle("exp086 真のTVT値域を与えた時のDTW — mean±8(橙,頭打ち) vs 真値域+DDTW(赤,値域を埋める) vs 真TVT(緑)\n"
                 "緑帯=真の値域。赤が緑帯を埋めるか、埋めても真TVTの順序に合うかを見る", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig_truerange.png", dpi=120)
    print(f"-> {OUT/'fig_truerange.png'}")


if __name__ == "__main__":
    main()
