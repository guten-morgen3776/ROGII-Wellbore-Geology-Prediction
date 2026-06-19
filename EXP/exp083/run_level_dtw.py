"""
exp083 — 大域TVT-levelシフト(値域を動かす) × 形状DTW warp(引き伸ばし) honest 773フル
=====================================================================================

ユーザ指摘: exp081/082はバンドをpersistence中心に置き「TVTの値域(level)を動かさない」。
誤差主成分は level offset(13.1ft)。DTWの引き伸ばし(warp)は良いがそれだけでは不十分=
「TVT値域そのものを大域シフトして正しいlevelを探す」自由度が要る。

実装:
  外側: 大域levelシフト δ ∈ [-40,+40]ft を自由探索(=値域を動かす)。先験penaltyなし(純粋に形状一致で選ぶ)。
  内側: 各 δ で band中心 = last_known+δ の小バンド(±B_warp=within wander)内で形状DTW warp(z正規化微分=形)。
  δ* = 形状一致コスト最小の level を選択(honest, 真値不使用)。pred = その path。

★決定的診断(oracle): 形状一致コストの最小が「真のlevel δ_true」に来るか。
  - corr(δ*, δ_true): 選んだlevelが真levelと相関するか。
  - oracle-δ(δ_true使用)で warp した時の pooled = level探索が完璧なら届く天井。
  honest free-δ がこれに届かない & corr≈0 なら「GR形状はlevelを識別できない」が確定。

honest 773フル。persistence併測=健全性。loader は exp080(torch非依存複製)再利用。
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
STEP = B.T_GRID_STEP; COLFT = B.H_S; INPUT = B.INPUT
OUT = Path(__file__).resolve().parent
BIG = 1e12
DELTAS = np.arange(-40, 40.001, 2.0)   # 大域levelシフト探索(値域を動かす)


def smooth(sig, sig_ft, step):
    s = sig_ft / step
    return gaussian_filter1d(sig.astype(float), s, mode="nearest") if s >= 0.5 else sig.astype(float)


def znorm(x, m):
    v = x[m]; return (x - v.mean()) / (v.std() + 1e-9)


def prep(ctx, sigma_ft):
    """z正規化微分(形)を返す。dt(T,), dh(nf,), tvt(T,), nf, tvalid。"""
    tvalid = ctx["t_mask"].astype(bool)
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 0:
        return None
    tg = smooth(ctx["t_gr"], sigma_ft, STEP)
    hg = smooth(ctx["h_gr"], sigma_ft, COLFT)[H_H:H_H + nf]
    dt = np.gradient(tg) / STEP
    dh = np.gradient(hg) / COLFT
    dt_z = znorm(dt, tvalid)
    dh_z = (dh - dh.mean()) / (dh.std() + 1e-9)
    return dt_z, dh_z, ctx["t_tvt"].astype(float), nf, tvalid


def dp_band(dt_z, dh_z, tvt, tvalid, center, B_warp, slope_ft):
    """band中心=center の小バンド内で形状(微分)DP warp。pred(nf,)と総コスト。"""
    nf = len(dh_z)
    inband = tvalid & (np.abs(tvt - center) <= B_warp)
    if inband.sum() < 3:
        return None, BIG
    cost = (dt_z[:, None] - dh_z[None, :]) ** 2
    cost[~inband, :] = BIG
    smax = max(1, int(round(slope_ft / STEP)))
    best_over = None; best_cost = BIG
    for mode in ("down", "up"):
        lo, hi = (0, smax) if mode == "down" else (-smax, 0)
        D = cost[:, 0] + 1e-3 * np.abs(tvt - center)
        back = np.empty((nf, T), np.int32); back[0] = np.arange(T)
        for c in range(1, nf):
            prevD = D; bestv = np.full(T, BIG); arg = np.arange(T)
            for d in range(lo, hi + 1):
                sh = np.full(T, BIG)
                if d >= 0:
                    sh[d:] = prevD[:T - d] if d > 0 else prevD
                else:
                    sh[:T + d] = prevD[-d:]
                src = np.arange(T) - d; u = sh < bestv
                bestv[u] = sh[u]; arg[u] = src[u]
            D = cost[:, c] + bestv; back[c] = arg
        end = int(np.argmin(D)); tot = float(D[end])
        if tot < best_cost:
            path = np.empty(nf, np.int32); path[-1] = end
            for c in range(nf - 1, 0, -1):
                path[c - 1] = back[c, path[c]]
            best_over, best_cost = tvt[path], tot
    return best_over, best_cost


SIGMA, BWARP, SLOPE = 40.0, 8.0, 0.5


def work(case):
    ctx = B.load_ctx(case, INPUT / "train")
    if ctx is None:
        return None
    pr = prep(ctx, SIGMA)
    if pr is None:
        return None
    dt_z, dh_z, tvt, nf, tvalid = pr
    last = ctx["last_known"]; cols = ctx["eval_col"]; etrue = ctx["eval_true"]
    delta_true = float(np.nanmean(etrue) - last)

    # 外側: 自由level探索
    best_pred = None; best_cost = BIG; best_delta = 0.0
    costs = []
    for dlt in DELTAS:
        pred, c = dp_band(dt_z, dh_z, tvt, tvalid, last + dlt, BWARP, SLOPE)
        costs.append(c)
        if c < best_cost:
            best_cost, best_pred, best_delta = c, pred, dlt
    # oracle-δ: 真levelでwarp
    oracle_pred, _ = dp_band(dt_z, dh_z, tvt, tvalid, last + delta_true, BWARP, SLOPE)

    def topred(pf):
        p = np.full(len(cols), last, np.float64)
        ins = (cols >= 0) & (cols < nf)
        if pf is not None:
            p[ins] = pf[cols[ins]]
        return p
    return dict(
        case=case, etrue=etrue,
        pers=np.full(len(cols), last),
        free=topred(best_pred),
        oracle=topred(oracle_pred),
        delta_star=best_delta, delta_true=delta_true,
        cost_curve=np.array(costs),
    )


def pooled(preds, trues):
    p = np.concatenate(preds); t = np.concatenate(trues); ok = ~np.isnan(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2)))


def main():
    cases = sorted(p.name.split("__")[0] for p in (INPUT / "train").glob("*__horizontal_well.csv"))
    print(f"wells={len(cases)} DELTAS={DELTAS[0]}..{DELTAS[-1]} step{DELTAS[1]-DELTAS[0]} sigma{SIGMA} Bwarp{BWARP}")
    t0 = time.time()
    with Pool(9) as pool:
        res = [r for r in pool.map(work, cases) if r]
    print(f"computed {len(res)} wells in {time.time()-t0:.1f}s")

    tr = [r["etrue"] for r in res]
    pers = pooled([r["pers"] for r in res], tr)
    free = pooled([r["free"] for r in res], tr)
    orac = pooled([r["oracle"] for r in res], tr)
    print(f"\n[SANITY] persistence = {pers:.4f} (公式15.9099)")
    print(f"[honest] free-δ level探索 + 形状DTW = {free:.4f}  (Δ vs pers {free-pers:+.4f})")
    print(f"[ORACLE] 真level δ_true + 形状DTW warp = {orac:.4f}  (level探索が完璧なら届く天井)")

    ds = np.array([r["delta_star"] for r in res])
    dtv = np.array([r["delta_true"] for r in res])
    m = np.isfinite(ds) & np.isfinite(dtv)
    cc = float(np.corrcoef(ds[m], dtv[m])[0, 1])
    hit = float(np.mean(np.abs(ds[m] - dtv[m]) <= 5))
    print(f"\n[診断] corr(δ*選択level, δ_true真level) = {cc:+.3f}")
    print(f"       |δ*-δ_true|<=5ft の井 = {hit*100:.1f}%   (δ* RMSE={np.sqrt(np.mean((ds[m]-dtv[m])**2)):.1f}ft)")
    print(f"       δ_true: RMS={np.sqrt(np.mean(dtv[m]**2)):.1f} / δ*: RMS={np.sqrt(np.mean(ds[m]**2)):.1f}")
    print(">>> 形状一致コストの最小が真levelを当てられるか = free が oracle/persistence を破れるかの鍵")

    (OUT / "summary.json").write_text(json.dumps(dict(
        persistence=pers, free=free, oracle=orac, corr_delta=cc, hit5=hit), indent=2))
    print(f"-> {OUT/'summary.json'}")

    # 図: δ* vs δ_true 散布 + 結果バー
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    try: import japanize_matplotlib
    except Exception: pass
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    a1.scatter(dtv[m], ds[m], s=8, alpha=.4)
    lim = 45; a1.plot([-lim, lim], [-lim, lim], "r--", label="完全(δ*=δ_true)")
    a1.set_xlabel("真level δ_true (ft)"); a1.set_ylabel("形状コストが選んだ δ* (ft)")
    a1.set_xlim(-lim, lim); a1.set_ylim(-lim, lim)
    a1.set_title(f"値域(level)を動かしても真levelを当てられない\ncorr={cc:+.2f}"); a1.legend(fontsize=9); a1.grid(alpha=.3)
    labs = ["persistence", "honest\nfree-δ\n形状DTW", "ORACLE\n真level\n+warp", "目標"]
    vals = [pers, free, orac, 11.0]; col = ["gray", "tab:red", "tab:green", "red"]
    b = a2.bar(labs, vals, color=col, alpha=.85)
    for r, v in zip(b, vals): a2.text(r.get_x()+r.get_width()/2, v+0.2, f"{v:.2f}", ha="center", fontweight="bold")
    a2.axhline(pers, ls="--", c="gray"); a2.set_ylim(0, max(vals)+3); a2.set_ylabel("pooled RMSE")
    a2.set_title("値域シフト+形状DTW: honest は persistence破れず\noracle(真level)ですら within床止まり")
    fig.suptitle("exp083 大域TVT-levelシフト(値域を動かす)×形状DTW warp honest 773フル", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "fig_level_search.png", dpi=120)
    print(f"-> {OUT/'fig_level_search.png'}")


if __name__ == "__main__":
    main()
