"""
exp084 — saliency(顕著性)重み付けマッチ: 全点平等でなく目立つマーカーだけでlevelを決める honest 773フル
=========================================================================================================

ユーザ指摘: DTWは全点を平等に扱う。人間は目立つもの(distinctiveなマーカー)しか見ない。平等に扱うな。
→ saliency(顕著性)で重み付け。退屈な(level方向にエイリアスする単一地層GR)点を無視し、
  際立つマーカーだけが level/warp を決める。

核心の問い(exp083の決定打を受けて): exp083は「全点平等」でlevel識別 corr=0.02(無相関)→自由level探索が悪化。
  saliency重みにすれば真levelを識別できるか? = corr(δ*,δ_true) が 0.02 から有意に上がるか。

実装(exp083の free-level探索 × 形状DTW warp に saliency重みを追加):
  saliency w_h(k) = |bandpass(GR)| = |smooth(GR,σ) − smooth(GR,σ_broad)| (broad trendからの突出=際立つマーカー)。
  - soft: 各列の形状コストを w_h で重み付け(退屈な列≈0寄与)。
  - hard: 上位 top%% の顕著列のみ使用(残りは無視)。
  level δ ∈[-40,40] 自由探索 → saliency重みコスト最小の level。oracle診断(真level)+corr(δ*,δ_true)。

honest 773フル。persistence併測。loader/部品は exp083/exp080 再利用。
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
DELTAS = np.arange(-40, 40.001, 2.0)
SIGMA, SIG_BROAD, BWARP, SLOPE = 40.0, 250.0, 8.0, 0.5


def smooth(sig, sig_ft, step):
    s = sig_ft / step
    return gaussian_filter1d(sig.astype(float), s, mode="nearest") if s >= 0.5 else sig.astype(float)


def znorm(x, m):
    v = x[m]; return (x - v.mean()) / (v.std() + 1e-9)


def prep(ctx):
    tvalid = ctx["t_mask"].astype(bool)
    nf = int(ctx["h_mask"][H_H:].sum())
    if nf <= 0:
        return None
    tg = smooth(ctx["t_gr"], SIGMA, STEP)
    hg_full = smooth(ctx["h_gr"], SIGMA, COLFT)
    hg = hg_full[H_H:H_H + nf]
    dt = np.gradient(tg) / STEP
    dh = np.gradient(hg) / COLFT
    dt_z = znorm(dt, tvalid)
    dh_z = (dh - dh.mean()) / (dh.std() + 1e-9)
    # saliency: bandpass magnitude(broad trendからの突出)
    broad = smooth(ctx["h_gr"], SIG_BROAD, COLFT)[H_H:H_H + nf]
    sal = np.abs(hg - broad)
    sal = sal / (sal.max() + 1e-9)
    return dt_z, dh_z, ctx["t_tvt"].astype(float), nf, tvalid, sal


def dp_w(dt_z, dh_z, tvt, tvalid, center, w, slope_ft):
    """saliency重み w(列) 付き banded形状DP。重みコスト総和(=正規化前)と pred を返す。"""
    nf = len(dh_z)
    inband = tvalid & (np.abs(tvt - center) <= BWARP)
    if inband.sum() < 3:
        return None, BIG
    cost = (dt_z[:, None] - dh_z[None, :]) ** 2 * w[None, :]   # 列ごと saliency 重み
    cost[~inband, :] = BIG
    smax = max(1, int(round(slope_ft / STEP)))
    best = None; bc = BIG
    for mode in ("down", "up"):
        lo, hi = (0, smax) if mode == "down" else (-smax, 0)
        D = cost[:, 0] + 1e-3 * np.abs(tvt - center)
        back = np.empty((nf, T), np.int32); back[0] = np.arange(T)
        for c in range(1, nf):
            prevD = D; bv = np.full(T, BIG); arg = np.arange(T)
            for d in range(lo, hi + 1):
                sh = np.full(T, BIG)
                if d >= 0:
                    sh[d:] = prevD[:T - d] if d > 0 else prevD
                else:
                    sh[:T + d] = prevD[-d:]
                src = np.arange(T) - d; u = sh < bv
                bv[u] = sh[u]; arg[u] = src[u]
            D = cost[:, c] + bv; back[c] = arg
        end = int(np.argmin(D)); tot = float(D[end])
        if tot < bc:
            path = np.empty(nf, np.int32); path[-1] = end
            for c in range(nf - 1, 0, -1):
                path[c - 1] = back[c, path[c]]
            best, bc = tvt[path], tot
    return best, bc


def make_weight(sal, mode):
    if mode == "equal":
        return np.ones_like(sal)
    if mode == "soft":
        return sal + 0.05               # 顕著性比例(退屈な列≈0)
    if mode == "hard30":
        thr = np.percentile(sal, 70); return (sal >= thr).astype(float) + 1e-6
    if mode == "hard15":
        thr = np.percentile(sal, 85); return (sal >= thr).astype(float) + 1e-6
    return np.ones_like(sal)


MODES = ["equal", "soft", "hard30", "hard15"]


def work(case):
    ctx = B.load_ctx(case, INPUT / "train")
    if ctx is None:
        return None
    pr = prep(ctx)
    if pr is None:
        return None
    dt_z, dh_z, tvt, nf, tvalid, sal = pr
    last = ctx["last_known"]; cols = ctx["eval_col"]; etrue = ctx["eval_true"]
    delta_true = float(np.nanmean(etrue) - last)

    def topred(pf):
        p = np.full(len(cols), last, np.float64)
        ins = (cols >= 0) & (cols < nf)
        if pf is not None:
            p[ins] = pf[cols[ins]]
        return p

    out = dict(case=case, etrue=etrue, pers=np.full(len(cols), last), delta_true=delta_true)
    for mode in MODES:
        w = make_weight(sal, mode)
        bp = None; bcst = BIG; bdl = 0.0
        for dlt in DELTAS:
            pf, c = dp_w(dt_z, dh_z, tvt, tvalid, last + dlt, w, SLOPE)
            # 重み総和で正規化(level間で公平比較)
            cn = c / (np.sum(w) + 1e-9)
            if cn < bcst:
                bcst, bp, bdl = cn, pf, dlt
        out[f"free_{mode}"] = topred(bp)
        out[f"dstar_{mode}"] = bdl
    # oracle(真level, equal warp)
    op, _ = dp_w(dt_z, dh_z, tvt, tvalid, last + delta_true, np.ones_like(sal), SLOPE)
    out["oracle"] = topred(op)
    return out


def pooled(preds, trues):
    p = np.concatenate(preds); t = np.concatenate(trues); ok = ~np.isnan(t)
    return float(np.sqrt(np.mean((p[ok] - t[ok]) ** 2)))


def main():
    cases = sorted(p.name.split("__")[0] for p in (INPUT / "train").glob("*__horizontal_well.csv"))
    print(f"wells={len(cases)} modes={MODES} sigma{SIGMA} broad{SIG_BROAD}")
    t0 = time.time()
    with Pool(9) as pool:
        res = [r for r in pool.map(work, cases) if r]
    print(f"computed {len(res)} wells in {time.time()-t0:.1f}s")
    tr = [r["etrue"] for r in res]
    pers = pooled([r["pers"] for r in res], tr)
    orac = pooled([r["oracle"] for r in res], tr)
    dtv = np.array([r["delta_true"] for r in res])
    print(f"\n[SANITY] persistence = {pers:.4f} (公式15.9099)")
    print(f"[ORACLE] 真level+warp = {orac:.4f}\n")
    print(f"{'mode':8} {'honest pooled':>14} {'Δ vs pers':>10} {'corr(δ*,δtrue)':>16} {'|δ*-δt|<=5':>11}")
    print("-" * 64)
    summ = {"persistence": pers, "oracle": orac, "modes": {}}
    for mode in MODES:
        free = pooled([r[f"free_{mode}"] for r in res], tr)
        ds = np.array([r[f"dstar_{mode}"] for r in res])
        m = np.isfinite(ds) & np.isfinite(dtv)
        cc = float(np.corrcoef(ds[m], dtv[m])[0, 1])
        hit = float(np.mean(np.abs(ds[m] - dtv[m]) <= 5))
        print(f"{mode:8} {free:14.4f} {free-pers:+10.4f} {cc:+16.3f} {hit*100:10.1f}%")
        summ["modes"][mode] = dict(pooled=free, corr=cc, hit5=hit)
    print("\n>>> saliency重みで corr(δ*,δtrue) が equal(≈0.02)から有意に上がるか = ユーザ仮説の検証")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"-> {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
