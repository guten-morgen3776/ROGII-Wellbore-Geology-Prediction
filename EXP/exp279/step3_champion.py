#!/usr/bin/env python3
"""exp279 STEP3 — チャンピオン確定と過学習 probe。

STEP2 の結果: winsor±12→3次 6.5860 / 適応winsor κ=1.25 6.6282 / winsor±12→2次 6.6084。
残る問い:
  P1 多項式の次数を上げ続けると honest はどうなるか(上がり続ける=テール追い過学習の疑い)
  P2 適応 winsor(κ·spread)× 多項式 の組み合わせは固定 τ を超えるか
  P3 チャンピオンの fold 係数は安定か / どの井を壊すか(最大悪化井)
  P4 有意性(vs exp265 / vs 大域c)と難易度プロファイル
  P5 deploy 用の全773 fit 係数(提出NB に移植する値)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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

    res, meta_out = {}, {}

    def honest(name, fit):
        ph = np.empty(N); metas = []
        for f in range(5):
            tr, te = rf != f, rf == f
            pred, meta = fit(tr)
            ph[te] = pred(te); metas.append(meta)
        s = np.bincount(codes, weights=(ph - y) ** 2, minlength=W)
        res[name] = s; meta_out[name] = metas
        return float(np.sqrt(s.sum() / N))

    def fit_c(v, tr):
        return float(v[tr] @ y[tr] / (v[tr] @ v[tr]))

    def poly_feats(v, deg):
        """奇関数基底: v, v|v|, v³, v³|v|, v⁵ …(deg=次数の数)。スケール正規化つき。"""
        base = [v, v * np.abs(v), v ** 3, (v ** 3) * np.abs(v), v ** 5]
        scal = [1.0, 1e-2, 1e-4, 1e-6, 1e-8]
        return np.vstack([f * s for f, s in zip(base[:deg], scal[:deg])])

    def fit_poly(v, deg):
        F = poly_feats(v, deg)
        def fit(tr):
            A = F[:, tr] @ F[:, tr].T; rhs = F[:, tr] @ y[tr]
            coef = np.linalg.solve(A + 1e-9 * np.trace(A) / deg * np.eye(deg), rhs)
            return (lambda te: coef @ F[:, te]), {"coef": np.round(coef, 4).tolist()}
        return fit

    print("=" * 96)
    print("exp279 STEP3 — チャンピオン確定と過学習 probe")
    print("=" * 96)
    cv_c = honest("大域c(基準)", lambda tr: ((lambda te, c=fit_c(b, tr): c * b[te]), {"c": round(fit_c(b, tr), 4)}))
    cv_265 = honest("exp265(基準)", lambda tr: ((lambda te: b[te]), {}))

    # ---------------------------------------------------------------- P1 次数 probe
    print("\n--- P1: 多項式次数 probe(winsor±12 の上)---")
    v12 = W265 @ np.clip(P, med - 12, med + 12)
    print(f"  {'基底数':<8}{'honest CV':>10}{'vs 大域c':>10}   fold0 coef")
    for deg in (1, 2, 3, 4, 5):
        cv = honest(f"w12 poly{deg}", fit_poly(v12, deg))
        print(f"  {deg:<8}{cv:10.4f}{cv-cv_c:+10.4f}   {meta_out[f'w12 poly{deg}'][0]['coef']}")

    # ---------------------------------------------------------------- P2 適応 × 多項式
    print("\n--- P2: 適応 winsor × 多項式 ---")
    print(f"  {'variant':<26}{'honest CV':>10}{'vs 大域c':>10}")
    best_name, best_cv = "w12 poly3", res and float(np.sqrt(res["w12 poly3"].sum() / N))
    for kap in (1.0, 1.25, 1.5):
        vk = W265 @ np.clip(P, med - kap * spread, med + kap * spread)
        for deg in (2, 3):
            nm = f"κ={kap} poly{deg}"
            cv = honest(nm, fit_poly(vk, deg))
            print(f"  {nm:<26}{cv:10.4f}{cv-cv_c:+10.4f}")
            if cv < best_cv:
                best_name, best_cv = nm, cv
    # ハイブリッド: クリップ幅 = max(τ_min, κ·spread)(スプレッド0でも最低幅を確保)
    for tau_min, kap in [(6, 1.0), (8, 1.0), (6, 1.25)]:
        wd = np.maximum(tau_min, kap * spread)
        vk = W265 @ np.clip(P, med - wd, med + wd)
        for deg in (3,):
            nm = f"max({tau_min},{kap}·spread) poly{deg}"
            cv = honest(nm, fit_poly(vk, deg))
            print(f"  {nm:<26}{cv:10.4f}{cv-cv_c:+10.4f}")
            if cv < best_cv:
                best_name, best_cv = nm, cv

    print(f"\n★チャンピオン = {best_name}  CV {best_cv:.4f}  (exp265比 {best_cv-cv_265:+.4f})")

    # ---------------------------------------------------------------- P3 安定性・破壊井
    print("\n--- P3: チャンピオンの安定性 ---")
    print(f"  fold別 coef: {meta_out[best_name]}")
    dsse = res[best_name] - res["exp265(基準)"]
    order = np.argsort(dsse)
    print(f"  最大改善井5 / 最大悪化井5(vs exp265):")
    print(f"    {'wid':<10}{'Δsse':>12}{'井RMSE 265':>11}{'井RMSE 新':>10}{'best_arm':>10}{'難易度':>8}")
    for i in list(order[:5]) + list(order[-5:]):
        print(f"    {tab.wid[i]:<10}{dsse[i]:12.0f}{np.sqrt(res['exp265(基準)'][i]/cnt[i]):11.2f}"
              f"{np.sqrt(res[best_name][i]/cnt[i]):10.2f}{tab.best_arm[i]:>10}{tab.or_persist_rmse[i]:8.1f}")
    n_worse = int((dsse > 0).sum())
    print(f"  悪化井数: {n_worse}/{W}({n_worse/W*100:.0f}%)  悪化合計/改善合計 = "
          f"{dsse[dsse>0].sum()/max(-dsse[dsse<0].sum(),1e-9)*100:.0f}%")

    # ---------------------------------------------------------------- P4 有意性・プロファイル
    print("\n--- P4: 有意性と難易度プロファイル ---")
    rng = np.random.default_rng(SEED)
    def boot(a, bnm):
        d = np.empty(NBOOT)
        for i in range(NBOOT):
            p = rng.integers(0, W, W); n = cnt[p].sum()
            d[i] = np.sqrt(res[a][p].sum() / n) - np.sqrt(res[bnm][p].sum() / n)
        return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d < 0).mean())]
    boots = {}
    for base in ["exp265(基準)", "大域c(基準)"]:
        lo, hi, pi = boot(best_name, base)
        boots[base] = [lo, hi, pi]
        print(f"  {best_name} vs {base}: Δ={best_cv-float(np.sqrt(res[base].sum()/N)):+.4f} "
              f"95%CI[{lo:+.4f},{hi:+.4f}] P(改善)={pi:.3f}")
    print(f"\n  {'手法':<26}" + "".join(f"{'Q'+str(q+1):>8}" for q in range(5)))
    prof = {}
    for k in ["大域c(基準)", "w12 poly2", "w12 poly3", best_name]:
        if k not in res:
            continue
        cells = []
        for q in range(5):
            mq = qw5 == q; nn = cnt[mq].sum()
            cells.append(float(np.sqrt(res[k][mq].sum() / nn) - np.sqrt(res["exp265(基準)"][mq].sum() / nn)))
        prof[k] = cells
        print(f"  {k:<26}" + "".join(f"{c:+8.3f}" for c in cells))

    # ---------------------------------------------------------------- P5 deploy 係数
    print("\n--- P5: deploy 用(全773 fit)---")
    # チャンピオン構成を全データで fit(提出NB へ移植する値)
    if best_name.startswith("w12"):
        v_dep = v12; desc = "winsor±12ft(median中心)"
    elif best_name.startswith("max"):
        pr = best_name.split()[0]
        tmin = float(pr.split("(")[1].split(",")[0]); kk = float(pr.split(",")[1].split("·")[0])
        wd = np.maximum(tmin, kk * spread)
        v_dep = W265 @ np.clip(P, med - wd, med + wd); desc = f"winsor max({tmin},{kk}·spread)"
    else:
        kk = float(best_name.split("=")[1].split(" ")[0])
        v_dep = W265 @ np.clip(P, med - kk * spread, med + kk * spread); desc = f"winsor κ={kk}·spread"
    deg = int(best_name.split("poly")[1])
    F = poly_feats(v_dep, deg)
    A = F @ F.T; coef_dep = np.linalg.solve(A + 1e-9 * np.trace(A) / deg * np.eye(deg), F @ y)
    print(f"  構成: {desc} → 奇関数多項式 deg={deg}")
    print(f"  係数(スケール正規化基底): {np.round(coef_dep, 5).tolist()}")
    print(f"  in-sample(参考): {rmse(coef_dep @ F, y):.4f}  (honest {best_cv:.4f})")

    json.dump(dict(cv={k: float(np.sqrt(v.sum() / N)) for k, v in res.items()},
                   champion=best_name, champion_cv=best_cv,
                   fold_meta={k: meta_out[k] for k in meta_out},
                   boot=boots, quintile_vs_exp265=prof,
                   deploy=dict(desc=desc, deg=deg, coef=coef_dep.tolist(),
                               scales=[1.0, 1e-2, 1e-4, 1e-6, 1e-8][:deg])),
              open(ART / "champion.json", "w"), indent=1, default=float, ensure_ascii=False)
    print(f"\n[save] {ART/'champion.json'}")


if __name__ == "__main__":
    main()
