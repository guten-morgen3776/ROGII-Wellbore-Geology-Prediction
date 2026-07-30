#!/usr/bin/env python3
"""exp279 STEP2 — 当たった2軸(winsor 集約 / 滑らか再較正)の深掘り。

STEP1 の結果: winsor±6ft→w265×c = 6.6625(大域c −0.042)/ 2次再較正 = 6.6687(−0.036)。
winsor は難易度プロファイルも質的に良い(Q1 悪化半減 +0.20、Q2-Q5 全て改善)。

深掘り(全て honest 5-fold, fit は train fold 内):
  S1 τ sweep(2..20ft)— 内点最適の特定。τ→∞ で大域c 6.7049 に戻るはず(検算)
  S2 適応 winsor(median ± κ·spread_row)— 固定 τ vs 行ごとの散らばり比例
  S3 中心の選択 — median vs 加重ブレンド b を中心にクリップ
  S4 組み合わせ — winsor→2次再較正 / winsor→重み再fit / winsor→c(3×3)
  S5 c 無し版と c=1.05 版 — LB リスク(Q1 悪化)を抑えた保守メニュー
  S6 機序 — アーム別クリップ率(どのアームが切られているか)、井別 Δ(誰が救われたか)
  S7 有意性 — 最良 vs 大域c / vs exp265 の井単位ペア bootstrap
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import itertools

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ART = HERE / "artifacts"
ANCH = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
W265 = np.array([0.40, 0.15, 0.05, 0.40])
SEED, NBOOT = 20260724, 10000


def simplex_grid(k, step):
    m = int(round(1 / step))
    pts = [c for c in itertools.product(range(m + 1), repeat=k - 1) if sum(c) <= m]
    return np.array([list(c) + [m - sum(c)] for c in pts], np.float64) / m


GRID4 = simplex_grid(4, 0.02)


def convex_min_mse(M, a):
    q = np.einsum("mi,ij,mj->m", GRID4, M, GRID4) - 2 * GRID4 @ a
    w = GRID4[q.argmin()]; best, bq = w, q.min()
    r = minimize(lambda x: x @ M @ x - 2 * a @ x, w, jac=lambda x: 2 * (M @ x - a),
                 method="SLSQP", bounds=[(0, 1)] * 4,
                 constraints={"type": "eq", "fun": lambda x: x.sum() - 1})
    if r.success and r.fun < bq:
        best = r.x / r.x.sum()
    return best


def main():
    tab = pd.read_csv(REPO / "EXP/exp277/artifacts/well_table.csv")
    well, y, _ = load_arms()
    N, W = len(y), len(tab)
    cnt = tab["n_eval"].to_numpy(np.int64)
    codes = np.repeat(np.arange(W), cnt)
    rf = tab["fold"].to_numpy(int)[codes]
    P = np.vstack([np.load(ANCH / f"{a}_oof.npy").astype(np.float64) for a in ARMS])
    b = W265 @ P
    med = np.median(P, 0)
    spread = P.std(0)
    qw5 = pd.qcut(tab["or_persist_rmse"], 5, labels=False).to_numpy()
    assert abs(rmse(b, y) - 6.8087) < 2e-3

    out = {}
    res: dict[str, np.ndarray] = {}      # name -> per-well sse

    def honest(name, fit):
        ph = np.empty(N); metas = []
        for f in range(5):
            tr, te = rf != f, rf == f
            pred, meta = fit(tr)
            ph[te] = pred(te)
            metas.append(meta)
        sse_w = np.bincount(codes, weights=(ph - y) ** 2, minlength=W)
        res[name] = sse_w
        cv = float(np.sqrt(sse_w.sum() / N))
        out.setdefault("cv", {})[name] = cv
        out.setdefault("meta", {})[name] = metas
        return cv

    def fit_c(v, tr):
        return float(v[tr] @ y[tr] / (v[tr] @ v[tr]))

    def wins(tau):
        return W265 @ np.clip(P, med - tau, med + tau)

    print("=" * 96)
    print("exp279 STEP2 — winsor / 再較正の深掘り")
    print("=" * 96)
    cv_c = honest("大域c(基準)", lambda tr: ((lambda te, c=fit_c(b, tr): c * b[te]), {"c": fit_c(b, tr)}))
    cv_265 = honest("exp265(基準)", lambda tr: ((lambda te: b[te]), {}))
    print(f"基準: exp265 {cv_265:.4f} / 大域c {cv_c:.4f}\n")

    # ---------------------------------------------------------------- S1 τ sweep
    print("--- S1: τ sweep(winsor±τ → w265 × c)---")
    print(f"  {'τ (ft)':<8}{'honest CV':>10}{'vs 大域c':>10}")
    taus = [2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 30, 50]
    for tau in taus:
        v = wins(tau)
        cv = honest(f"winsor±{tau} ×c", lambda tr, v=v: ((lambda te, c=fit_c(v, tr): c * v[te]),
                                                        {"c": round(fit_c(v, tr), 4)}))
        print(f"  {tau:<8}{cv:10.4f}{cv-cv_c:+10.4f}")

    # ---------------------------------------------------------------- S2 適応 winsor
    print("\n--- S2: 適応 winsor(median ± κ·spread)× c ---")
    print(f"  {'κ':<8}{'honest CV':>10}{'vs 大域c':>10}")
    for kap in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
        v = W265 @ np.clip(P, med - kap * spread, med + kap * spread)
        cv = honest(f"winsor κ·spread κ={kap} ×c",
                    lambda tr, v=v: ((lambda te, c=fit_c(v, tr): c * v[te]), {"c": round(fit_c(v, tr), 4)}))
        print(f"  {kap:<8}{cv:10.4f}{cv-cv_c:+10.4f}")

    # ---------------------------------------------------------------- S3 中心の選択
    print("\n--- S3: クリップ中心 = 加重ブレンド b(vs median)---")
    print(f"  {'τ (ft)':<8}{'honest CV':>10}{'vs 大域c':>10}")
    for tau in (4, 6, 8, 10, 12):
        v = W265 @ np.clip(P, b - tau, b + tau)
        cv = honest(f"winsor中心=b ±{tau} ×c",
                    lambda tr, v=v: ((lambda te, c=fit_c(v, tr): c * v[te]), {"c": round(fit_c(v, tr), 4)}))
        print(f"  {tau:<8}{cv:10.4f}{cv-cv_c:+10.4f}")

    # best τ so far
    tau_star = min((t for t in taus), key=lambda t: out["cv"][f"winsor±{t} ×c"])
    v_star = wins(tau_star)
    cv_star = out["cv"][f"winsor±{tau_star} ×c"]
    print(f"\n★τ* = {tau_star}ft(CV {cv_star:.4f})")

    # ---------------------------------------------------------------- S4 組み合わせ
    print("\n--- S4: 組み合わせ ---")
    b2s = v_star * np.abs(v_star)
    def fit_wq(tr):
        X = np.vstack([v_star[tr], b2s[tr]])
        coef = np.linalg.solve(X @ X.T, X @ y[tr])
        return (lambda te: coef[0] * v_star[te] + coef[1] * b2s[te]), \
               {"c1": round(coef[0], 4), "c2": round(coef[1], 6)}
    cv = honest(f"winsor±{tau_star} → 2次再較正", fit_wq)
    print(f"  winsor±{tau_star} → 2次(c1·v+c2·v|v|)          {cv:8.4f}  {cv-cv_c:+8.4f}")

    Pc = np.clip(P, med - tau_star, med + tau_star)
    def fit_wrefit(tr):
        M4 = Pc[:, tr] @ Pc[:, tr].T; a4 = Pc[:, tr] @ y[tr]
        w = convex_min_mse(M4, a4)
        vv = w @ Pc; c = fit_c(vv, tr)
        return (lambda te: c * vv[te]), {"w": np.round(w, 3).tolist(), "c": round(c, 4)}
    cv = honest(f"winsor±{tau_star} → 凸重み再fit ×c", fit_wrefit)
    print(f"  winsor±{tau_star} → 凸重み再fit ×c              {cv:8.4f}  {cv-cv_c:+8.4f}")
    print(f"    fold0 w: {out['meta'][f'winsor±{tau_star} → 凸重み再fit ×c'][0]['w']}")

    absv = np.abs(v_star)
    def fit_w3x3(tr):
        eb = np.quantile(absv[tr], [1 / 3, 2 / 3]); es = np.quantile(spread[tr], [1 / 3, 2 / 3])
        gid = 3 * np.digitize(absv, eb) + np.digitize(spread, es)
        cs = {g: (fit_c(v_star, tr & (gid == g)) if (tr & (gid == g)).sum() > 5000 else fit_c(v_star, tr))
              for g in range(9)}
        return (lambda te: np.array([cs[g] for g in gid[te]]) * v_star[te]), {}
    cv = honest(f"winsor±{tau_star} → c(3×3)", fit_w3x3)
    print(f"  winsor±{tau_star} → c(|v|×spread 3×3)         {cv:8.4f}  {cv-cv_c:+8.4f}")

    # 2次 → さらに 3次項?(過剰の確認)
    b3s = v_star ** 3
    def fit_wq3(tr):
        X = np.vstack([v_star[tr], b2s[tr], b3s[tr]])
        coef = np.linalg.solve(X @ X.T + 1e-6 * np.eye(3), X @ y[tr])
        return (lambda te: coef @ np.vstack([v_star[te], b2s[te], b3s[te]])), \
               {"coef": np.round(coef, 6).tolist()}
    cv = honest(f"winsor±{tau_star} → 3次再較正", fit_wq3)
    print(f"  winsor±{tau_star} → 3次(+c3·v³)               {cv:8.4f}  {cv-cv_c:+8.4f}")

    # ---------------------------------------------------------------- S5 保守メニュー
    print("\n--- S5: 保守メニュー(c を抑える)---")
    for cval, nm in [(None, "c無し(=1)"), (1.05, "c=1.05 固定")]:
        if cval is None:
            cv = honest(f"winsor±{tau_star}(c=1)", lambda tr: ((lambda te: v_star[te]), {}))
        else:
            cv = honest(f"winsor±{tau_star} ×{cval}",
                        lambda tr, cval=cval: ((lambda te: cval * v_star[te]), {}))
        print(f"  winsor±{tau_star} {nm:<14} {cv:8.4f}  vs exp265 {cv-cv_265:+8.4f}  vs 大域c {cv-cv_c:+8.4f}")

    # ---------------------------------------------------------------- S6 機序
    print("\n--- S6: 機序 ---")
    clip_lo = P < (med - tau_star); clip_hi = P > (med + tau_star)
    clipped = clip_lo | clip_hi
    print(f"  クリップ率(τ*={tau_star}ft): " +
          "  ".join(f"{LBL[a]}={clipped[i].mean()*100:.1f}%" for i, a in enumerate(ARMS)))
    print("  難易度5分位別クリップ率(全アーム計):")
    for q in range(5):
        m = (qw5[codes] == q)
        print(f"    Q{q+1}: " + "  ".join(f"{LBL[a]}={clipped[i][m].mean()*100:4.1f}%"
                                          for i, a in enumerate(ARMS)))
    # 井別 Δ(winsor×c vs 大域c): 最大の勝ち/負け
    key_w = f"winsor±{tau_star} ×c"
    dsse = res[key_w] - res["大域c(基準)"]
    order = np.argsort(dsse)
    print(f"\n  winsor×c が大域c に最も勝った井 / 負けた井(ΔRMSE換算):")
    print(f"    {'wid':<10}{'Δsse':>12}{'井RMSE c':>10}{'井RMSE w':>10}{'best_arm':>10}{'難易度':>8}")
    for i in list(order[:5]) + list(order[-5:]):
        r_c = np.sqrt(res["大域c(基準)"][i] / cnt[i]); r_w = np.sqrt(res[key_w][i] / cnt[i])
        print(f"    {tab.wid[i]:<10}{dsse[i]:12.0f}{r_c:10.2f}{r_w:10.2f}"
              f"{tab.best_arm[i]:>10}{tab.or_persist_rmse[i]:8.1f}")

    # ---------------------------------------------------------------- S7 有意性 + プロファイル
    print("\n--- S7: 有意性(井単位ペア bootstrap)と難易度プロファイル ---")
    rng = np.random.default_rng(SEED)
    def boot(a, bnm):
        d = np.empty(NBOOT)
        for i in range(NBOOT):
            p = rng.integers(0, W, W); n = cnt[p].sum()
            d[i] = np.sqrt(res[a][p].sum() / n) - np.sqrt(res[bnm][p].sum() / n)
        return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d < 0).mean())]
    cands = [key_w, f"winsor±{tau_star} → 2次再較正", f"winsor±{tau_star}(c=1)"]
    for cand in cands:
        for base in ["大域c(基準)", "exp265(基準)"]:
            lo, hi, pi = boot(cand, base)
            print(f"  {cand:<28} vs {base:<12} Δ={np.sqrt(res[cand].sum()/N)-np.sqrt(res[base].sum()/N):+.4f} "
                  f"95%CI[{lo:+.4f},{hi:+.4f}] P(改善)={pi:.3f}")
    print(f"\n  難易度5分位(vs exp265):")
    print(f"  {'手法':<34}" + "".join(f"{'Q'+str(q+1):>8}" for q in range(5)))
    prof = {}
    for k in ["大域c(基準)"] + cands:
        cells = []
        for q in range(5):
            mq = qw5 == q; nn = cnt[mq].sum()
            cells.append(float(np.sqrt(res[k][mq].sum() / nn) - np.sqrt(res["exp265(基準)"][mq].sum() / nn)))
        prof[k] = cells
        print(f"  {k:<34}" + "".join(f"{c:+8.3f}" for c in cells))

    out["tau_star"] = tau_star
    out["boot"] = {c: {bs: boot(c, bs) for bs in ["大域c(基準)", "exp265(基準)"]} for c in cands}
    out["quintile_vs_exp265"] = prof
    out["clip_rate"] = {LBL[a]: float(clipped[i].mean()) for i, a in enumerate(ARMS)}
    json.dump(out, open(ART / "winsor_sweep.json", "w"), indent=1, default=float, ensure_ascii=False)
    np.savez_compressed(ART / "sse_winsor.npz", **{k.replace(":", "").replace(" ", "_")[:60]: v
                                                   for k, v in res.items()})
    print(f"\n[save] {ART/'winsor_sweep.json'} / sse_winsor.npz")


if __name__ == "__main__":
    main()
