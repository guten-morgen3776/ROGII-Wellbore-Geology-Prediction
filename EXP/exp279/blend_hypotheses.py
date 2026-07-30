#!/usr/bin/env python3
"""exp279 — ブレンド方法の包括仮説スイート(予想を立てて→honest CV で検証)。

ユーザ依頼(2026-07-24): 4手法(full249/HMM/WARP/CNN-SDF)のブレンド方法について、
様々な観点から包括的に予想を立て、検証する形で色々なアイデアを試す。

★前提(既に閉じている経路 — 再訪しない):
  - 凸重み wall 6.8017([exp275])。凸ファミリー内の再パラメタ化では wall を超えられない(理論)。
  - 非線形スタック(exp276 LGBM: −0.03=ノイズ域)/ 井別 routing・距離別重み・地理別重み・
    level補正(exp277 A8/A10: 全滅)/ c の leak-free 条件付け |予測| 分位(exp278 B7: 大域cに届かず)。
  - 現在の最良 = 凸ブレンド(w265)× 大域スケール c = honest 6.7049(exp277 A13)。

★従って残る観点は5つ。各仮説はどれかに属する:
  [ファミリー拡張] 凸+スケールの外の構造(level/swing 分離、距離/符号/信頼度別 c、5本目)
  [目的関数]      MSE最小方向でなく相関最大方向を選ぶ(スケールは後で戻すから)
  [前処理]        アームを個別較正してからブレンド
  [推定器]        OLS/NNLS/切片つき(なぜ1パラメタに負けるかの地図)
  [ロバスト化]    median/trimmed/winsorized 集約(HMM 破綻テールの防御)

━━━ 仮説と事前予想(実行前に記述。検証結果は README に併記)━━━
A1 level/swing 分離 c(2パラメタ, m=井平均予測は leak-free):
   予想: ★本命。縮みは level に濃い(exp277 A11: oracle利得の67%がlevel)→ c_lv > c_sw、
         大域c(6.7049)をさらに更新する可能性が最も高い。
A2 その8パラメタ版(アーム別 level/swing 係数):
   予想: in-sample は最良だが honest では A1 と同等以下(OLS が負けた前例と同じ推定不安定)。
B  相関最大方向+c(max-ρ 凸方向を選んでからスケール):
   予想: 微改善(6.69-6.70)。MSE最適方向は「縮んだまま」の妥協で選ばれた方向のため、
         スケールを戻す前提なら cos 最大方向が理論的に正しい2段構成。
C  アーム個別較正→凸再重み(HMM の自信過剰 c*=0.726 を先に直す):
   予想: 6.70-6.72。span は OLS と同じで制約が違うだけ → 大域cには勝てない。
D  距離依存 c(c(d), 6バンド):
   予想: c は距離とともに単調増だが CV は wash(exp277 A10 の距離重みと同じ運命)。
E  符号依存 c(updip/downdip 非対称):
   予想: 断層 throw は対称([[data-tvt-contains-fault-steps]])→ c+≈c−、wash。
F  信頼度条件 c(|b|×アーム不一致 3×3 / 符号一致数):
   予想: exp278 B7 と同じく大域cに届かない(条件付けは全部 dead の再演)。
G  ロバスト集約(median/trimmed/winsor ±3,6ft)×c:
   予想: pooled は悪化(w265 の重み情報を捨てるため)。テール井(D10)のみ改善の可能性。
H  線形ファミリー地図(OLS/NNLS/切片/wall再fit×c)+fold係数の安定性:
   予想: 全て 6.70-6.75 で1パラメタに負ける。原因は fold 間係数分散(図示する)。
I  滑らか再較正 y≈c1·b+c2·b|b|(B7 のビンの連続版):
   予想: 6.705 前後、届かず(閉じるために測る)。
J  persistence を第5アームに:
   予想: 最適重み≈0で不変(c>1 が効く世界で縮める方向の自由度は使われない)。

全て 773井 honest OOF・geo_kmeans 5-fold・drift 空間。fit は全部 train fold 内(leak-free)。
grid+SLSQP 突合([[simplex-grid-must-be-cross-checked-with-slsqp]])。
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ART = HERE / "artifacts"
ANCH = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
W265 = np.array([0.40, 0.15, 0.05, 0.40])       # ARMS 順(deploy .40/.05/.15/.40 の並べ替え)
SEED, NBOOT = 20260724, 10000
DB = [0, 250, 500, 1000, 2000, 3500, 10 ** 9]   # 距離バンド


# ---------------------------------------------------------------- 最適化ユーティリティ
def simplex_grid(k: int, step: float) -> np.ndarray:
    m = int(round(1 / step))
    pts = [c for c in itertools.product(range(m + 1), repeat=k - 1) if sum(c) <= m]
    return np.array([list(c) + [m - sum(c)] for c in pts], np.float64) / m


GRID4 = simplex_grid(4, 0.02)


def convex_min_mse(M: np.ndarray, a: np.ndarray, grid: np.ndarray = GRID4) -> np.ndarray:
    """min wᵀMw − 2aᵀw s.t. w∈simplex。grid 全列挙 + SLSQP 突合。"""
    q = np.einsum("mi,ij,mj->m", grid, M, grid) - 2 * grid @ a
    w = grid[q.argmin()]; best, bq = w, q.min()
    for x0 in [w, np.full(len(a), 1 / len(a))]:
        r = minimize(lambda x: x @ M @ x - 2 * a @ x, x0, jac=lambda x: 2 * (M @ x - a),
                     method="SLSQP", bounds=[(0, 1)] * len(a),
                     constraints={"type": "eq", "fun": lambda x: x.sum() - 1})
        if r.success and r.fun < bq:
            best, bq = r.x / r.x.sum(), r.fun
    return best


def convex_max_cos(M: np.ndarray, a: np.ndarray) -> np.ndarray:
    """max aᵀw / √(wᵀMw) s.t. w∈simplex(スケール後の MSE 最小と等価)。"""
    num = GRID4 @ a
    den = np.sqrt(np.einsum("mi,ij,mj->m", GRID4, M, GRID4))
    w = GRID4[(num / den).argmax()]; best, bc = w, (num / den).max()
    for x0 in [w, W265]:
        r = minimize(lambda x: -(a @ x) / np.sqrt(x @ M @ x), x0, method="SLSQP",
                     bounds=[(0, 1)] * 4,
                     constraints={"type": "eq", "fun": lambda x: x.sum() - 1})
        if r.success and -r.fun > bc:
            best, bc = r.x / r.x.sum(), -r.fun
    return best


def main():
    ART.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(REPO / "EXP/exp277/artifacts/well_table.csv")
    well, y, _ = load_arms()
    N, W = len(y), len(tab)
    cnt = tab["n_eval"].to_numpy(np.int64)
    codes = np.repeat(np.arange(W), cnt)
    rf = tab["fold"].to_numpy(int)[codes]
    P = np.vstack([np.load(ANCH / f"{a}_oof.npy").astype(np.float64) for a in ARMS])
    b = W265 @ P
    dist = (np.arange(N) - np.repeat(np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)).astype(float)
    bidx = np.digitize(dist, DB[1:-1])
    qw5 = pd.qcut(tab["or_persist_rmse"], 5, labels=False).to_numpy()

    # ---------------------------------------------------------------- gates
    assert abs(rmse(np.zeros(N), y) - 15.9099) < 1e-3
    assert abs(rmse(b, y) - 6.8087) < 2e-3
    print("=" * 100)
    print("exp279 — ブレンド方法の包括仮説スイート(773井 honest OOF / geo_kmeans 5-fold / drift 空間)")
    print("=" * 100)
    print(f"[gate] persistence 15.9099 OK / exp265 blend 6.8087 OK   N={N:,} W={W}")

    results: dict[str, dict] = {}

    def honest(name, fit, note=""):
        """fit(tr_mask) -> (predict(te_mask)->vec, meta)。5-fold honest。"""
        ph = np.empty(N); metas = []
        for f in range(5):
            tr, te = rf != f, rf == f
            pred, meta = fit(tr)
            ph[te] = pred(te)
            metas.append(meta)
        sse_w = np.bincount(codes, weights=(ph - y) ** 2, minlength=W)
        cv = float(np.sqrt(sse_w.sum() / N))
        results[name] = dict(cv=cv, sse_w=sse_w, fold_meta=metas, note=note)
        print(f"  {name:<52} {cv:8.4f}   {note}")
        return cv

    def fit_c(v, tr):
        return float(v[tr] @ y[tr] / (v[tr] @ v[tr]))

    print("\n--- 基準(再現ゲート)---")
    honest("基準: exp265 凸重み(凍結)", lambda tr: ((lambda te: b[te]), {}))
    cv_c = honest("基準: × 大域スケール c(exp277 A13)",
                  lambda tr: ((lambda te, c=fit_c(b, tr): c * b[te]), {"c": fit_c(b, tr)}))
    assert abs(cv_c - 6.7049) < 2e-3, "大域 c の再現に失敗"

    # ================================================================ A1 level/swing c
    print("\n--- 仮説A: level/swing 分離 c[ファミリー拡張] ---")
    m_w = np.bincount(codes, weights=b, minlength=W) / cnt     # 井平均予測(leak-free)
    m = m_w[codes]
    s = b - m                                                   # 井内 swing(train/test 直交)
    def fit_ls(tr):
        clv = float(m[tr] @ y[tr] / (m[tr] @ m[tr]))
        csw = float(s[tr] @ y[tr] / (s[tr] @ s[tr]))
        return (lambda te: clv * m[te] + csw * s[te]), {"c_lv": round(clv, 4), "c_sw": round(csw, 4)}
    honest("A1: c_lv·level + c_sw·swing(2パラメタ)", fit_ls)
    def fit_lv_only(tr):
        c = float(m[tr] @ (y - s)[tr] / (m[tr] @ m[tr]))
        return (lambda te: c * m[te] + s[te]), {"c_lv": round(c, 4)}
    def fit_sw_only(tr):
        c = float(s[tr] @ (y - m)[tr] / (s[tr] @ s[tr]))
        return (lambda te: m[te] + c * s[te]), {"c_sw": round(c, 4)}
    honest("A1a: c_lv のみ(swing=1)", fit_lv_only)
    honest("A1b: c_sw のみ(level=1)", fit_sw_only)
    print(f"    fold別 (c_lv, c_sw): {[x['fold_meta'] for k, x in results.items() if k.startswith('A1:')][0]}")

    # A2: アーム別 level/swing 8パラメタ
    Marm = np.vstack([(np.bincount(codes, weights=P[i], minlength=W) / cnt)[codes] for i in range(4)])
    Sarm = P - Marm
    F8 = np.vstack([Marm, Sarm])                                # (8,N)
    def fit_8(tr):
        A = F8[:, tr] @ F8[:, tr].T
        rhs = F8[:, tr] @ y[tr]
        coef = np.linalg.solve(A + 1e-8 * np.eye(8), rhs)
        return (lambda te: coef @ F8[:, te]), {"coef": np.round(coef, 3).tolist()}
    honest("A2: アーム別 level/swing 線形(8パラメタ)", fit_8)

    # ================================================================ B 相関最大方向 + c
    print("\n--- 仮説B: 相関最大方向 + c[目的関数] ---")
    def fit_maxcos(tr):
        M4 = P[:, tr] @ P[:, tr].T
        a4 = P[:, tr] @ y[tr]
        w = convex_max_cos(M4, a4)
        bw = w @ P
        c = fit_c(bw, tr)
        return (lambda te: c * bw[te]), {"w": np.round(w, 3).tolist(), "c": round(c, 4)}
    honest("B: max-ρ 凸方向 × c", fit_maxcos)
    print(f"    fold別 (w, c): {results['B: max-ρ 凸方向 × c']['fold_meta']}")

    # ================================================================ C 個別較正 → 凸再重み
    print("\n--- 仮説C: アーム個別較正 → 凸再重み[前処理] ---")
    def fit_calib(tr, final_c: bool):
        ci = np.array([fit_c(P[i], tr) for i in range(4)])
        Q = ci[:, None] * P
        MQ = Q[:, tr] @ Q[:, tr].T
        aQ = Q[:, tr] @ y[tr]
        w = convex_min_mse(MQ, aQ)
        bq = w @ Q
        c = fit_c(bq, tr) if final_c else 1.0
        return (lambda te: c * bq[te]), {"c_i": np.round(ci, 3).tolist(),
                                         "w": np.round(w, 3).tolist(), "c": round(c, 4)}
    honest("C1: 個別較正 c_i → 凸重み再fit", lambda tr: fit_calib(tr, False))
    honest("C2: 個別較正 c_i → 凸重み再fit → ×c", lambda tr: fit_calib(tr, True))
    print(f"    fold0 meta: {results['C2: 個別較正 c_i → 凸重み再fit → ×c']['fold_meta'][0]}")

    # ================================================================ D 距離依存 c
    print("\n--- 仮説D: 距離依存 c(6バンド)[条件付け] ---")
    def fit_cd(tr):
        cs = {}
        for k in range(len(DB) - 1):
            mk = tr & (bidx == k)
            cs[k] = fit_c(b, mk) if mk.sum() > 5000 else fit_c(b, tr)
        def pred(te):
            o = np.empty(te.sum()); bt = bidx[te]; bb = b[te]
            for k in range(len(DB) - 1):
                o[bt == k] = cs[k] * bb[bt == k]
            return o
        return pred, {"c_d": {f"{DB[k]}-": round(cs[k], 3) for k in cs}}
    honest("D: c(距離バンド別, 6個)", fit_cd)
    print(f"    fold0 c(d): {results['D: c(距離バンド別, 6個)']['fold_meta'][0]['c_d']}")

    # ================================================================ E 符号依存 c
    print("\n--- 仮説E: 符号依存 c(updip/downdip)[条件付け] ---")
    pos = b > 0
    def fit_sgn(tr):
        cp = fit_c(b, tr & pos); cm = fit_c(b, tr & ~pos)
        return (lambda te: np.where(pos[te], cp, cm) * b[te]), {"c+": round(cp, 4), "c−": round(cm, 4)}
    honest("E: c±(予測の符号別)", fit_sgn)
    print(f"    fold別 (c+, c−): {[m for m in results['E: c±(予測の符号別)']['fold_meta']]}")

    # ================================================================ F 信頼度条件 c
    print("\n--- 仮説F: 信頼度条件 c[条件付け] ---")
    absb = np.abs(b)
    spread = P.std(0)
    def fit_2d(tr):
        eb = np.quantile(absb[tr], [1 / 3, 2 / 3]); es = np.quantile(spread[tr], [1 / 3, 2 / 3])
        gb, gs = np.digitize(absb, eb), np.digitize(spread, es)
        gid = 3 * gb + gs
        cs = {g: (fit_c(b, tr & (gid == g)) if (tr & (gid == g)).sum() > 5000 else fit_c(b, tr))
              for g in range(9)}
        return (lambda te: np.array([cs[g] for g in gid[te]]) * b[te]), \
               {"c_grid": np.round([cs[g] for g in range(9)], 3).tolist()}
    honest("F1: c(|予測|×不一致 3×3)", fit_2d)
    sgn_agree = (np.sign(P) == np.sign(b)).sum(0)
    grp_agree = np.clip(sgn_agree, 2, 4) - 2          # 0:≤2, 1:3, 2:4
    def fit_agree(tr):
        cs = {g: fit_c(b, tr & (grp_agree == g)) for g in range(3)}
        return (lambda te: np.array([cs[g] for g in grp_agree[te]]) * b[te]), \
               {"c_agree(≤2,3,4)": np.round([cs[g] for g in range(3)], 3).tolist()}
    honest("F2: c(アーム符号一致数 ≤2/3/4)", fit_agree)
    print(f"    fold0: {results['F2: c(アーム符号一致数 ≤2/3/4)']['fold_meta'][0]}")

    # ================================================================ G ロバスト集約
    print("\n--- 仮説G: ロバスト集約 × c[ロバスト化] ---")
    med = np.median(P, 0)
    trim = (P.sum(0) - P.max(0) - P.min(0)) / 2
    combiners = {"G1: 行median(4アーム)": med, "G2: trimmed mean(中2本)": trim}
    for tau in (3.0, 6.0):
        Cw = np.clip(P, med - tau, med + tau)
        combiners[f"G3: winsor±{tau:.0f}ft → w265"] = W265 @ Cw
    for nm, v in combiners.items():
        honest(nm + " × c", lambda tr, v=v: ((lambda te, c=fit_c(v, tr): c * v[te]),
                                             {"c": round(fit_c(v, tr), 4)}))

    # ================================================================ H 線形ファミリー地図
    print("\n--- 仮説H: 線形ファミリーの地図と fold 係数安定性[推定器] ---")
    def fit_ols(tr, inter=False, nonneg=False):
        X = P[:, tr]
        A = X @ X.T; rhs = X @ y[tr]
        if inter:
            one = np.ones(tr.sum())
            A = np.block([[A, (X @ one)[:, None]], [(X @ one)[None, :], np.array([[tr.sum()]])]])
            rhs = np.concatenate([rhs, [y[tr].sum()]])
        if nonneg:
            r = minimize(lambda x: x @ A @ x - 2 * rhs @ x, np.clip(np.linalg.solve(A, rhs), 0, None),
                         jac=lambda x: 2 * (A @ x - rhs), method="SLSQP",
                         bounds=[(0, None)] * len(rhs))
            coef = r.x
        else:
            coef = np.linalg.solve(A, rhs)
        def pred(te):
            Z = P[:, te]
            o = coef[:4] @ Z
            return o + coef[4] if inter else o
        return pred, {"coef": np.round(coef, 3).tolist()}
    honest("H1: OLS(和1なし 4パラメタ)", lambda tr: fit_ols(tr))
    honest("H2: OLS + 切片(5パラメタ)", lambda tr: fit_ols(tr, inter=True))
    honest("H3: NNLS(非負 4パラメタ)", lambda tr: fit_ols(tr, nonneg=True))
    def fit_wallc(tr):
        M4 = P[:, tr] @ P[:, tr].T; a4 = P[:, tr] @ y[tr]
        w = convex_min_mse(M4, a4)
        bw = w @ P; c = fit_c(bw, tr)
        return (lambda te: c * bw[te]), {"w": np.round(w, 3).tolist(), "c": round(c, 4)}
    honest("H4: 凸重み再fit(wall)× c", fit_wallc)
    print("    fold係数の散らばり(std across folds):")
    for k in ["H1: OLS(和1なし 4パラメタ)", "H4: 凸重み再fit(wall)× c"]:
        cf = np.array([mm.get("coef", mm.get("w")) for mm in results[k]["fold_meta"]], dtype=float)
        print(f"      {k:<38} std={np.round(cf.std(0), 4).tolist()}")
    cstd = np.std([mm["c"] for mm in results["基準: × 大域スケール c(exp277 A13)"]["fold_meta"]])
    print(f"      {'大域 c':<38} std={cstd:.4f}")

    # ================================================================ I 滑らか再較正
    print("\n--- 仮説I: 滑らか再較正 y≈c1·b + c2·b|b|[条件付けの連続版] ---")
    b2 = b * np.abs(b)
    def fit_quad(tr):
        X = np.vstack([b[tr], b2[tr]])
        coef = np.linalg.solve(X @ X.T, X @ y[tr])
        return (lambda te: coef[0] * b[te] + coef[1] * b2[te]), {"c1": round(coef[0], 4),
                                                                "c2": round(coef[1], 6)}
    honest("I: 2次再較正(c1·b + c2·b|b|)", fit_quad)

    # ================================================================ J persistence 第5アーム
    print("\n--- 仮説J: persistence(=0)を第5アームに[ファミリー拡張] ---")
    P5 = np.vstack([P, np.zeros(N)])
    G5R = simplex_grid(5, 0.05)
    def fit_p5(tr):
        M5 = P5[:, tr] @ P5[:, tr].T; a5 = P5[:, tr] @ y[tr]
        w = convex_min_mse(M5, a5, grid=G5R)
        return (lambda te: w @ P5[:, te]), {"w5": np.round(w, 3).tolist()}
    honest("J: 5アーム凸(persistence込み)", fit_p5)
    print(f"    fold0 w5: {results['J: 5アーム凸(persistence込み)']['fold_meta'][0]['w5']}  (第5=persistence)")

    # ================================================================ 総括
    print("\n" + "=" * 100)
    print("総括 — honest CV 順(vs 大域c 6.7049)")
    print("=" * 100)
    base_c = results["基準: × 大域スケール c(exp277 A13)"]["cv"]
    base_265 = results["基準: exp265 凸重み(凍結)"]["cv"]
    order = sorted(results.items(), key=lambda kv: kv[1]["cv"])
    for k, v in order:
        print(f"  {v['cv']:8.4f}  {v['cv']-base_c:+8.4f}  {k}")

    # 最良の新手法 vs 大域 c: 井単位ペア bootstrap + 難易度プロファイル
    news = [k for k, _ in order if not k.startswith("基準")]
    best = news[0]
    s_best = results[best]["sse_w"]; s_c = results["基準: × 大域スケール c(exp277 A13)"]["sse_w"]
    s_265 = results["基準: exp265 凸重み(凍結)"]["sse_w"]
    rng = np.random.default_rng(SEED)
    d = np.empty(NBOOT)
    for i in range(NBOOT):
        p = rng.integers(0, W, W); n = cnt[p].sum()
        d[i] = np.sqrt(s_best[p].sum() / n) - np.sqrt(s_c[p].sum() / n)
    print(f"\n  最良新手法「{best}」vs 大域c: Δ={results[best]['cv']-base_c:+.4f} "
          f"95%CI[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}] "
          f"P(改善)={float((d<0).mean()):.3f}")

    print(f"\n  難易度5分位プロファイル(vs exp265 凍結)…上位5手法+基準c:")
    show = ["基準: × 大域スケール c(exp277 A13)"] + news[:5]
    print(f"  {'手法':<48}" + "".join(f"{'Q'+str(q+1):>8}" for q in range(5)))
    prof_out = {}
    for k in show:
        cells = []
        for q in range(5):
            mq = qw5 == q; nn = cnt[mq].sum()
            cells.append(float(np.sqrt(results[k]['sse_w'][mq].sum() / nn) -
                               np.sqrt(s_265[mq].sum() / nn)))
        prof_out[k] = cells
        print(f"  {k:<48}" + "".join(f"{c:+8.3f}" for c in cells))

    json.dump({"cv": {k: v["cv"] for k, v in results.items()},
               "fold_meta": {k: v["fold_meta"] for k, v in results.items()},
               "best_new": best,
               "boot_best_vs_c": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
                                  float((d < 0).mean())],
               "quintile_profile_vs_exp265": prof_out},
              open(ART / "hypotheses.json", "w"), indent=1, default=float, ensure_ascii=False)
    np.savez_compressed(ART / "sse_per_well.npz",
                        **{k.replace(":", "").replace(" ", "_")[:60]: v["sse_w"]
                           for k, v in results.items()})
    print(f"\n[save] {ART/'hypotheses.json'} / sse_per_well.npz")


if __name__ == "__main__":
    main()
