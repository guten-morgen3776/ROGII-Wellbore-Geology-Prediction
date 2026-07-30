#!/usr/bin/env python3
"""exp277 STEP2 — 「どの井でどのアームが良い/悪いか」を定量化する。

問い(ユーザ依頼 2026-07-24): exp276 で LGBM スタックが線形ブレンドに何も足さないと分かった。
別の道を探すために、まず **full249 / HMM / WARP / CNN-SDF の4アームが、それぞれ
どういう井で強く、どういう井で弱いか**を分析する。

出す答え(A1-A8):
  A1 井別成績の分布と SSE 集中(どのアームがどれだけテール依存か)
  A2 勝敗(井別 argmin / 総当たり)と勝ちの「価値」(SSE 重み)
  A3 誤差の内訳(level = 井別レベルずれ / swing = 形のずれ)
  A4 PS からの距離プロファイル(誤差がどう育つか)
  A5 共変量との相関 — ★絶対値でなく **相対順位**(そのアームが他アームよりどれだけ良いか)
  A6 regime の記述(相対優位を最もよく説明する軸を回帰で特定)
  A7 天井 — global 最適線形 / 井別 oracle 選択 / 井別 oracle 重み
  A8 ★その天井は leak-free に取れるか(geo fold honest CV でのビン別重み・ルータ学習)
     = [[exp189]][[exp194]] の「選択は学習不能」が 4アーム構成でも成立するかの再測定

全て 773井 honest OOF・geo_kmeans fold・drift 空間。
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ART = HERE / "artifacts"
ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
EXP265_W = {"full249": 0.40, "warp": 0.05, "hmm": 0.15, "sdf": 0.40}  # deploy 実績(LB6.004)
SEED, NBOOT = 20260724, 10000


# ---------------------------------------------------------------- 重み最適化
def simplex_grid(k: int, step: float) -> np.ndarray:
    """和1・非負の格子点を全列挙。"""
    m = int(round(1 / step))
    pts = [c for c in itertools.product(range(m + 1), repeat=k - 1) if sum(c) <= m]
    out = np.array([list(c) + [m - sum(c)] for c in pts], np.float64) / m
    return out


def opt_weights(G: np.ndarray, n: float, step: float = 0.01) -> tuple[np.ndarray, float]:
    """Σ_w wᵀG_w w を最小化する凸重み。grid 全列挙 + SLSQP 突合(★[[simplex-grid...]])。"""
    Gs = G.sum(0)
    grid = simplex_grid(G.shape[1], step)
    q = np.einsum("mi,ij,mj->m", grid, Gs, grid)
    w_g = grid[q.argmin()]
    r_g = float(np.sqrt(q.min() / n))
    best = (w_g, r_g)
    for x0 in [w_g, np.full(G.shape[1], 1 / G.shape[1])]:
        res = minimize(lambda w: w @ Gs @ w, x0, method="SLSQP",
                       bounds=[(0, 1)] * G.shape[1],
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        if res.success and float(np.sqrt(max(res.fun, 0) / n)) < best[1]:
            best = (res.x / res.x.sum(), float(np.sqrt(max(res.fun, 0) / n)))
    if abs(best[1] - r_g) > 5e-4:
        print(f"    [warn] grid {r_g:.5f} vs SLSQP {best[1]:.5f}  (差 {r_g-best[1]:.1e})")
    return best


def main():
    out: dict = {}
    tab = pd.read_csv(ART / "well_table.csv")
    G = np.load(ART / "gram.npy")
    band = pd.read_csv(ART / "band_table.csv")
    well, target, _ = load_arms()
    N = len(target)
    W = len(tab)
    cnt = tab["n_eval"].to_numpy(np.float64)
    fold = tab["fold"].to_numpy(int)
    assert cnt.sum() == N

    pred = {a: np.load(REPO / "EXP/exp276/artifacts/anchors" / f"{a}_oof.npy").astype(np.float64)
            for a in ARMS}
    print("=" * 96)
    print("exp277 — 4アームの井別 強み/弱み分析   (773井 honest OOF / geo_kmeans fold / drift空間)")
    print("=" * 96)
    print(f"N={N:,}  wells={W}  flat persistence={rmse(np.zeros(N), target):.4f}")
    print("standalone: " + "  ".join(f"{LBL[a]}={rmse(pred[a],target):.4f}" for a in ARMS))

    # ------------------------------------------------------------ A1 分布
    print("\n" + "=" * 96)
    print("A1. 井別 RMSE の分布と SSE 集中 — 「平均」でなく「テール」でアームを見る")
    print("=" * 96)
    hdr = f"{'arm':<9} {'pooled':>7} {'井別中央':>8} {'p75':>7} {'p90':>7} {'p99':>7} {'max':>7} " \
          f"{'top1%SSE':>9} {'top5%SSE':>9} {'top10%SSE':>10} {'pers劣':>7}"
    print(hdr); print("-" * len(hdr))
    a1 = {}
    for a in ARMS:
        r = tab[f"{a}_rmse"].to_numpy()
        s = tab[f"{a}_sse"].to_numpy()
        srt = np.sort(s)[::-1]
        tot = s.sum()
        shares = {k: float(srt[:max(1, int(round(W * k / 100)))].sum() / tot) for k in (1, 5, 10)}
        worse = float((r > tab["or_persist_rmse"]).mean())
        pooled = float(np.sqrt(tot / N))
        a1[a] = dict(pooled=pooled, median=float(np.median(r)),
                     p75=float(np.percentile(r, 75)), p90=float(np.percentile(r, 90)),
                     p99=float(np.percentile(r, 99)), max=float(r.max()),
                     sse_share=shares, frac_worse_than_persist=worse)
        print(f"{LBL[a]:<9} {pooled:7.3f} {np.median(r):8.3f} {np.percentile(r,75):7.3f} "
              f"{np.percentile(r,90):7.3f} {np.percentile(r,99):7.3f} {r.max():7.2f} "
              f"{shares[1]*100:8.1f}% {shares[5]*100:8.1f}% {shares[10]*100:9.1f}% {worse*100:6.1f}%")
    print("\n  読み: 『top1%SSE』= 最悪 8井 が総SSEの何%を占めるか。高いほどテール依存(=平均は少数の破綻井で決まる)。")
    print("        『pers劣』= persistence(横引き)より悪い井の割合。")
    out["A1"] = a1

    # ------------------------------------------------------------ A2 勝敗
    print("\n" + "=" * 96)
    print("A2. 井別の勝敗 — どのアームが『その井で最良』か")
    print("=" * 96)
    R = tab[[f"{a}_rmse" for a in ARMS]].to_numpy()
    bestj = R.argmin(1)
    win_n = {LBL[a]: int((bestj == j).sum()) for j, a in enumerate(ARMS)}
    # 勝ちの「価値」= その井で2位に対してどれだけ SSE を減らすか
    srt = np.sort(R, 1)
    gain = (srt[:, 1] ** 2 - srt[:, 0] ** 2) * cnt
    val = {LBL[a]: float(gain[bestj == j].sum()) for j, a in enumerate(ARMS)}
    tv = sum(val.values())
    print(f"{'arm':<9} {'勝ち井数':>8} {'割合':>7} {'2位比SSE削減の取り分':>20} {'平均順位':>8}")
    print("-" * 60)
    for j, a in enumerate(ARMS):
        print(f"{LBL[a]:<9} {win_n[LBL[a]]:8d} {win_n[LBL[a]]/W*100:6.1f}% "
              f"{val[LBL[a]]/tv*100:19.1f}% {tab[f'{a}_rank'].mean():8.2f}")
    print("\n  総当たり(行が列に勝った井の割合):")
    print("           " + "".join(f"{LBL[b]:>10}" for b in ARMS))
    h2h = {}
    for a in ARMS:
        cells = []
        for b in ARMS:
            v = np.nan if a == b else float((tab[f"{a}_rmse"] < tab[f"{b}_rmse"]).mean())
            h2h[f"{a}>{b}"] = v
            cells.append("        -" if a == b else f"{v*100:9.1f}%")
        print(f"  {LBL[a]:<9}" + "".join(cells))
    out["A2"] = dict(win_wells=win_n, win_value_share={k: v / tv for k, v in val.items()},
                     head_to_head=h2h,
                     mean_rank={LBL[a]: float(tab[f"{a}_rank"].mean()) for a in ARMS})

    # ------------------------------------------------------------ A3 level/swing
    print("\n" + "=" * 96)
    print("A3. 誤差の内訳 — level(井別レベルずれ) vs swing(井内の形のずれ)")
    print("=" * 96)
    print(f"{'arm':<9} {'pooled':>7} {'level':>7} {'swing':>7} {'level寄与':>9} "
          f"{'|bias|中央':>10} {'bias符号偏り':>11}")
    print("-" * 70)
    a3 = {}
    for a in ARMS:
        e = pred[a] - target
        codes = np.repeat(np.arange(W), cnt.astype(int))
        bias = tab[f"{a}_bias"].to_numpy()
        lv = float(np.sqrt(np.sum(cnt * bias ** 2) / N))
        sw = float(np.sqrt(np.sum(cnt * tab[f"{a}_swing"].to_numpy() ** 2) / N))
        po = float(np.sqrt(np.mean(e ** 2)))
        a3[a] = dict(pooled=po, level=lv, swing=sw, level_share=lv ** 2 / po ** 2,
                     median_abs_bias=float(np.median(np.abs(bias))),
                     mean_bias=float(np.average(bias, weights=cnt)))
        print(f"{LBL[a]:<9} {po:7.3f} {lv:7.3f} {sw:7.3f} {lv**2/po**2*100:8.1f}% "
              f"{np.median(np.abs(bias)):10.3f} {np.average(bias,weights=cnt):+11.3f}")
    print("\n  読み: level寄与が高い = 誤差の大半が『井ごとに一定量ずれる』もの(形は合っている)。")
    print("        [[exp228]] 生WARP誤差の66%は井別offset、という既知の性質と同じ軸。")
    out["A3"] = a3

    # ------------------------------------------------------------ A4 距離
    print("\n" + "=" * 96)
    print("A4. PS からの距離プロファイル — 誤差はどう育つか")
    print("=" * 96)
    b = band[band["lo"] >= 0]
    print(f"{'band':<14} {'n_rows':>10} {'pers':>7} " + "".join(f"{LBL[a]:>9}" for a in ARMS))
    print("-" * 70)
    for _, r in b.iterrows():
        print(f"{r['band']:<14} {int(r['n_rows']):10,d} {r['persist']:7.2f} " +
              "".join(f"{r[a]:9.3f}" for a in ARMS))
    print("\n  相対位置(評価ゾーンを10等分):")
    f = band[band["lo"] < 0]
    print(f"{'band':<14} {'n_rows':>10} {'pers':>7} " + "".join(f"{LBL[a]:>9}" for a in ARMS))
    print("-" * 70)
    for _, r in f.iterrows():
        print(f"{r['band']:<14} {int(r['n_rows']):10,d} {r['persist']:7.2f} " +
              "".join(f"{r[a]:9.3f}" for a in ARMS))
    out["A4"] = band.to_dict("records")

    # ------------------------------------------------------------ A5 共変量相関
    print("\n" + "=" * 96)
    print("A5. 共変量との相関 — ★『絶対 RMSE』でなく『相対優位』で見る")
    print("=" * 96)
    print("  絶対 RMSE は4アームとも井の難易度でほぼ同じように動く(下表の左)。")
    print("  アームの個性は **rel = (そのアームのRMSE) − (4アームの中央値RMSE)** に出る(右)。")
    print("  rel が負に相関する共変量 = その値が大きい井でそのアームが相対的に強い。\n")
    med = np.median(R, 1)
    rel = {a: R[:, j] - med for j, a in enumerate(ARMS)}
    covs = [c for c in tab.columns if c.startswith(("lf_", "or_"))]
    rows = []
    for c in covs:
        v = tab[c].to_numpy(np.float64)
        if np.isnan(v).all() or np.nanstd(v) == 0:
            continue
        m = np.isfinite(v)
        row = {"cov": c, "n": int(m.sum())}
        for j, a in enumerate(ARMS):
            row[f"abs_{a}"] = spearmanr(v[m], R[m, j]).statistic
            row[f"rel_{a}"] = spearmanr(v[m], rel[a][m]).statistic
        row["rel_spread"] = max(row[f"rel_{a}"] for a in ARMS) - min(row[f"rel_{a}"] for a in ARMS)
        rows.append(row)
    cor = pd.DataFrame(rows).sort_values("rel_spread", ascending=False)
    cor.to_csv(ART / "cov_correlation.csv", index=False)
    top = cor.head(16)
    print(f"{'共変量':<24}{'|':<2}" + "".join(f"{'abs '+LBL[a]:>13}" for a in ARMS) +
          "  |" + "".join(f"{'rel '+LBL[a]:>13}" for a in ARMS))
    print("-" * 132)
    for _, r in top.iterrows():
        print(f"{r['cov']:<24}{'|':<2}" + "".join(f"{r['abs_'+a]:13.3f}" for a in ARMS) +
              "  |" + "".join(f"{r['rel_'+a]:13.3f}" for a in ARMS))
    print(f"\n  (全{len(cor)}共変量 → artifacts/cov_correlation.csv。rel_spread 降順 = アーム差が出る軸の順)")
    out["A5_top"] = top.to_dict("records")

    # ------------------------------------------------------------ A6 regime
    print("\n" + "=" * 96)
    print("A6. regime の記述 — 各アームが相対的に強い/弱い井は何が違うか")
    print("=" * 96)
    a6 = {}
    for j, a in enumerate(ARMS):
        r = rel[a]
        q = np.quantile(r, [0.2, 0.8])
        strong, weak = r <= q[0], r >= q[1]
        diffs = []
        for c in covs:
            v = tab[c].to_numpy(np.float64)
            m = np.isfinite(v)
            if m.sum() < 100 or np.nanstd(v) == 0:
                continue
            s, wk = v[strong & m], v[weak & m]
            if len(s) < 30 or len(wk) < 30:
                continue
            pooled = np.sqrt((s.var() + wk.var()) / 2)
            if pooled == 0:
                continue
            diffs.append((c, (s.mean() - wk.mean()) / pooled, s.mean(), wk.mean()))
        diffs.sort(key=lambda x: -abs(x[1]))
        a6[a] = [{"cov": c, "cohen_d": d, "strong_mean": sm, "weak_mean": wm}
                 for c, d, sm, wm in diffs[:8]]
        print(f"\n  ◆ {LBL[a]} : 相対的に強い井(rel下位20%, n={strong.sum()}) vs 弱い井(上位20%, n={weak.sum()})")
        print(f"    {'共変量':<24} {'Cohen d':>8} {'強い井 平均':>12} {'弱い井 平均':>12}")
        for c, d, sm, wm in diffs[:8]:
            print(f"    {c:<24} {d:+8.2f} {sm:12.3f} {wm:12.3f}")
    out["A6"] = a6

    # ------------------------------------------------------------ A7 天井
    print("\n" + "=" * 96)
    print("A7. 天井 — 井別に最良を選べたら/最良重みを使えたら どこまで行くか(全て in-sample oracle)")
    print("=" * 96)
    w_glob, r_glob = opt_weights(G, N, step=0.01)
    w265 = np.array([EXP265_W[a] for a in ARMS])
    r265 = float(np.sqrt(np.einsum("wij,i,j->", G, w265, w265) / N))
    # 井別 oracle 選択(4アームから1本)
    sse_sel = np.array([G[i, bestj[i], bestj[i]] for i in range(W)])
    r_sel = float(np.sqrt(sse_sel.sum() / N))
    # 井別 oracle 凸重み: grid(0.02) 全列挙 → ★全773井を SLSQP で精緻化(grid 粗さを残さない)
    grid = simplex_grid(4, 0.02)
    q = np.einsum("wij,mi,mj->wm", G, grid, grid)
    sse_grid = q.min(1)
    w_pw = grid[q.argmin(1)].copy()
    sse_pw = sse_grid.copy()
    for i in range(W):
        res = minimize(lambda w: w @ G[i] @ w, w_pw[i], method="SLSQP",
                       bounds=[(0, 1)] * 4, constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        if res.success and max(res.fun, 0) < sse_pw[i]:
            sse_pw[i] = max(res.fun, 0)
            w_pw[i] = res.x / res.x.sum()
    r_pw = float(np.sqrt(sse_pw.sum() / N))
    r_pw_grid = float(np.sqrt(sse_grid.sum() / N))
    print(f"  [check] 井別 oracle: grid(0.02) {r_pw_grid:.4f} → SLSQP 精緻化 {r_pw:.4f} "
          f"(差 {r_pw_grid-r_pw:.4f}ft)")
    print(f"\n  {'手法':<38} {'CV':>8} {'vs global':>10}")
    print("  " + "-" * 60)
    print(f"  {'exp265 採用重み .40/.05/.15/.40':<38} {r265:8.4f} {r265-r_glob:+10.4f}")
    print(f"  {'global 最適線形(=壁)':<38} {r_glob:8.4f} {0.0:+10.4f}   "
          f"w=" + "/".join(f"{x:.3f}" for x in w_glob))
    print(f"  {'★oracle 井別 選択(4本から1本)':<38} {r_sel:8.4f} {r_sel-r_glob:+10.4f}")
    print(f"  {'★oracle 井別 凸重み':<38} {r_pw:8.4f} {r_pw-r_glob:+10.4f}")
    print(f"\n  → 井別に完璧に選べれば {r_glob-r_sel:.3f}ft、完璧に重み付けできれば {r_glob-r_pw:.3f}ft の余地。")
    print("     ★これは in-sample oracle。取れるかどうかは A8。")
    # oracle 利得の集中
    sse_glob = np.einsum("wij,i,j->w", G, w_glob, w_glob)
    gain_pw = sse_glob - q.min(1)
    gs = np.sort(gain_pw)[::-1]
    print(f"     oracle 重み利得の集中: top1%井={gs[:8].sum()/gain_pw.sum()*100:.1f}%  "
          f"top5%井={gs[:39].sum()/gain_pw.sum()*100:.1f}%  top10%井={gs[:77].sum()/gain_pw.sum()*100:.1f}%")
    out["A7"] = dict(w_global={LBL[a]: float(w_glob[j]) for j, a in enumerate(ARMS)},
                     cv_global=r_glob, cv_exp265=r265, cv_oracle_select=r_sel,
                     cv_oracle_perwell=r_pw,
                     headroom_select=r_glob - r_sel, headroom_perwell=r_glob - r_pw,
                     gain_conc={"top1%": float(gs[:8].sum() / gain_pw.sum()),
                                "top5%": float(gs[:39].sum() / gain_pw.sum()),
                                "top10%": float(gs[:77].sum() / gain_pw.sum())},
                     cv_oracle_perwell_gridonly=r_pw_grid)

    # ------------------------------------------------------------ A8 leak-free 回収
    print("\n" + "=" * 96)
    print("A8. ★その余地は leak-free に取れるか — geo fold honest CV(5-fold)")
    print("=" * 96)
    print("  ルータの入力は lf_ 列のみ(正解 TVT 由来の or_ は一切使わない)。")
    print("  評価 = geo_kmeans 5-fold。重み/ルータは train fold で決め、held-out fold で測る。\n")
    lfc = [c for c in tab.columns if c.startswith("lf_")]
    Xlf = tab[lfc].to_numpy(np.float64)
    Xlf = np.nan_to_num(Xlf, nan=np.nanmedian(Xlf, 0))

    def honest_cv(assign_fn, name):
        """assign_fn(tr_idx, te_idx) -> te 井ごとの重み (n_te,4)。held-out SSE を積む。"""
        tot = 0.0
        for f in range(5):
            te = np.where(fold == f)[0]
            tr = np.where(fold != f)[0]
            Wte = assign_fn(tr, te)
            tot += np.einsum("wij,wi,wj->", G[te], Wte, Wte)
        return float(np.sqrt(tot / N)), name

    results = []
    # (a) global 最適重み(fold内で決める)= 壁
    fold_w = {}
    def f_global(tr, te):
        w, _ = opt_weights(G[tr], cnt[tr].sum(), step=0.01)
        fold_w[int(fold[te[0]])] = w
        return np.tile(w, (len(te), 1))
    results.append(honest_cv(f_global, "global 最適線形(honest, = 壁)"))

    # ★診断: fold ごとに最適重みがどれだけ動くか(= 重み自体が地理で不安定か)
    print("  [診断] fold 別に fit した最適重み(geo fold = 地理クラスタ)と held-out 成績:")
    print(f"    {'held-out fold':<14} {'n井':>5} " + "".join(f"{LBL[a]:>9}" for a in ARMS) +
          f" {'held RMSE(fold重み)':>19} {'held RMSE(exp265)':>18}")
    fdiag = {}
    for f in sorted(fold_w):
        te = np.where(fold == f)[0]
        n_te = cnt[te].sum()
        w = fold_w[f]
        r_f = float(np.sqrt(np.einsum("wij,i,j->", G[te], w, w) / n_te))
        r_2 = float(np.sqrt(np.einsum("wij,i,j->", G[te], w265, w265) / n_te))
        fdiag[f] = dict(w={LBL[a]: float(w[j]) for j, a in enumerate(ARMS)},
                        held_fold_w=r_f, held_exp265=r_2, n_wells=int(len(te)))
        print(f"    fold{f:<10d} {len(te):5d} " + "".join(f"{w[j]:9.3f}" for j in range(4)) +
              f" {r_f:19.4f} {r_2:18.4f}")
    out["A8_fold_weights"] = fdiag

    # (b) 固定 exp265 重み
    results.append((float(np.sqrt(np.einsum("wij,i,j->", G, w265, w265) / N)),
                    "exp265 固定重み(参考・fold非依存)"))

    # (c) leak-free 共変量でビン分けして、ビンごとに最適重み
    for col, nb in [("lf_arm_disagree", 4), ("lf_arm_spread_level", 4),
                    ("lf_gr_miss_eval", 4), ("lf_eval_len", 4), ("lf_tvtin_lat_std", 4)]:
        def f_bin(tr, te, col=col, nb=nb):
            v = tab[col].to_numpy(np.float64)
            edges = np.nanquantile(v[tr], np.linspace(0, 1, nb + 1)[1:-1])
            btr, bte = np.digitize(v[tr], edges), np.digitize(v[te], edges)
            Wte = np.zeros((len(te), 4))
            for k in range(nb):
                sel = tr[btr == k]
                w = (opt_weights(G[sel], cnt[sel].sum(), step=0.02)[0]
                     if len(sel) >= 40 else opt_weights(G[tr], cnt[tr].sum(), step=0.02)[0])
                Wte[bte == k] = w
            return Wte
        results.append(honest_cv(f_bin, f"ビン別重み({col}, {nb}分位)"))

    # (d) LGBM ルータ: lf_ から「井別 oracle 重み」を回帰し、その重みを使う
    try:
        import lightgbm as lgb
        def f_lgb(tr, te):
            Wte = np.zeros((len(te), 4))
            for j in range(4):
                m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                      min_child_samples=30, verbose=-1, random_state=SEED)
                m.fit(Xlf[tr], w_pw[tr, j])
                Wte[:, j] = m.predict(Xlf[te])
            Wte = np.clip(Wte, 0, None)
            return Wte / np.maximum(Wte.sum(1, keepdims=True), 1e-9)
        results.append(honest_cv(f_lgb, "LGBM ルータ(oracle重みを lf_ で回帰)"))

        # (e) LGBM 分類器: どのアームが勝つかを当てて1本選ぶ
        def f_cls(tr, te):
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   min_child_samples=30, verbose=-1, random_state=SEED)
            m.fit(Xlf[tr], bestj[tr])
            p = m.predict(Xlf[te])
            Wte = np.zeros((len(te), 4)); Wte[np.arange(len(te)), p.astype(int)] = 1
            return Wte
        r_cls, n_cls = honest_cv(f_cls, "LGBM 分類器(勝者を当てて1本選択)")
        results.append((r_cls, n_cls))
        # 勝者当ての精度(honest)
        acc, accs = [], []
        for f in range(5):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   min_child_samples=30, verbose=-1, random_state=SEED)
            m.fit(Xlf[tr], bestj[tr])
            acc.append((m.predict(Xlf[te]) == bestj[te]).mean())
        base_acc = np.bincount(bestj, minlength=4).max() / W
        print(f"  [参考] 勝者当ての honest 精度 = {np.mean(acc)*100:.1f}%  "
              f"(常に最頻アーム = {base_acc*100:.1f}%)")
        out["A8_winner_acc"] = {"lgb": float(np.mean(acc)), "majority": float(base_acc)}
    except Exception as e:
        print(f"  [warn] LightGBM ルータをスキップ: {e}")

    # (f) 半量シュリンク: global と oracle の中間(どれだけ寄せると壊れるか)
    print(f"\n  {'手法':<44} {'honest CV':>10} {'vs 壁':>9}")
    print("  " + "-" * 68)
    wall = results[0][0]
    for r, n in results:
        print(f"  {n:<44} {r:10.4f} {r-wall:+9.4f}")
    print(f"  {'(参考) in-sample oracle 井別重み':<44} {r_pw:10.4f} {r_pw-wall:+9.4f}")
    print(f"  {'(参考) in-sample oracle 井別選択':<44} {r_sel:10.4f} {r_sel-wall:+9.4f}")
    rec = [(r - wall) / (r_pw - wall) for r, _ in results[2:]]
    print(f"\n  → oracle 余地({wall-r_pw:.3f}ft)の leak-free 回収率 = "
          f"最良 {max(rec)*100:.1f}% (負 = 壁より悪化)")
    out["A8"] = {n: r for r, n in results}
    out["A8_wall"] = wall
    out["A8_recovery_best"] = float(max(rec))

    # ------------------------------------------------------------ 誤差相関
    print("\n" + "=" * 96)
    print("A9. 誤差相関(補足) — 脱相関がどこに住んでいるか")
    print("=" * 96)
    E = np.vstack([pred[a] - target for a in ARMS])
    C = np.corrcoef(E)
    print("  点ごと Pearson:")
    print("           " + "".join(f"{LBL[b]:>10}" for b in ARMS))
    for i, a in enumerate(ARMS):
        print(f"  {LBL[a]:<9}" + "".join(f"{C[i,j]:10.3f}" for j in range(4)))
    # 難易度別
    hard = tab["or_persist_rmse"] >= tab["or_persist_rmse"].quantile(0.8)
    codes = np.repeat(np.arange(W), cnt.astype(int))
    hm = hard.to_numpy()[codes]
    print("\n  難しい井(persistence RMSE 上位20%)だけ / 易しい井(下位80%)だけ:")
    print(f"  {'pair':<20} {'全体':>8} {'難井':>8} {'易井':>8}")
    pc = {}
    for i, j in itertools.combinations(range(4), 2):
        ch = np.corrcoef(E[i][hm], E[j][hm])[0, 1]
        ce = np.corrcoef(E[i][~hm], E[j][~hm])[0, 1]
        pc[f"{ARMS[i]}×{ARMS[j]}"] = [float(C[i, j]), float(ch), float(ce)]
        print(f"  {LBL[ARMS[i]]+'×'+LBL[ARMS[j]]:<20} {C[i,j]:8.3f} {ch:8.3f} {ce:8.3f}")
    out["A9"] = {"corr_all": C.tolist(), "by_difficulty": pc}

    np.save(ART / "oracle_weights_perwell.npy", w_pw)
    tab["rel_full249"] = rel["full249"]; tab["rel_hmm"] = rel["hmm"]
    tab["rel_warp"] = rel["warp"]; tab["rel_sdf"] = rel["sdf"]
    for j, a in enumerate(ARMS):
        tab[f"ow_{a}"] = w_pw[:, j]
    tab.to_csv(ART / "well_table.csv", index=False)
    json.dump(out, open(ART / "analysis.json", "w"), indent=1, default=float, ensure_ascii=False)
    print(f"\n[save] {ART/'analysis.json'} / well_table.csv(rel_*, ow_* 追記) / cov_correlation.csv")


if __name__ == "__main__":
    main()
