#!/usr/bin/env python3
"""exp277 STEP3 — 分析から出た「別の道」の候補を honest CV で直接測る。

A4 で見えた事実: アームの優劣は **PS からの距離で入れ替わる**(PS 近傍は HMM が最良、
遠方は full249/CNN-SDF が圧勝)。exp265 は全行に単一の重みを使っている。
距離は **test でも既知**(= leak-free)なので、[[exp189]][[exp194]] が閉じた
「井別 routing(井のどれが良いか = 学習不能)」とは**別の軸**になる。

測るもの:
  A10 距離依存ブレンド — 重みを PS からの距離バンド別にする(leak-free)。honest 5-fold。
  A11 oracle 利得の内訳 — 完璧なルータが直すのは level(井別オフセット)か swing(形)か。
      = ルータに必要な情報の正体を特定する(level なら [[exp029]] pure-nugget = 回収不能)。
  A12 ブレンドの井別レベルずれは leak-free に予測できるか — 「routing」でなく「level 補正」の道。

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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ART = HERE / "artifacts"
ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
EXP265_W = {"full249": 0.40, "warp": 0.05, "hmm": 0.15, "sdf": 0.40}
SEED, NBOOT = 20260724, 10000
# 距離バンド(ft = 行数。1ft サンプリング)。遠方に行数が集中するので log 寄りに切る
DBANDS = [0, 50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 2750, 3500, 4500, 6000, 10**9]


def simplex_grid(k: int, step: float) -> np.ndarray:
    m = int(round(1 / step))
    pts = [c for c in itertools.product(range(m + 1), repeat=k - 1) if sum(c) <= m]
    return np.array([list(c) + [m - sum(c)] for c in pts], np.float64) / m


GRID = simplex_grid(4, 0.01)


def best_w(Gs: np.ndarray) -> np.ndarray:
    """4x4 Gram を最小化する凸重み。grid 全列挙 + SLSQP 突合([[simplex-grid...]])。"""
    q = np.einsum("mi,ij,mj->m", GRID, Gs, GRID)
    w = GRID[q.argmin()]
    best, bq = w, q.min()
    res = minimize(lambda x: x @ Gs @ x, w, method="SLSQP", bounds=[(0, 1)] * 4,
                   constraints={"type": "eq", "fun": lambda x: x.sum() - 1})
    if res.success and max(res.fun, 0) < bq:
        best = res.x / res.x.sum()
    return best


def main():
    out = {}
    tab = pd.read_csv(ART / "well_table.csv")
    G = np.load(ART / "gram.npy")
    well, target, _ = load_arms()
    N, W = len(target), len(tab)
    cnt = tab["n_eval"].to_numpy(np.int64)
    fold = tab["fold"].to_numpy(int)
    codes = np.repeat(np.arange(W), cnt)
    row_fold = fold[codes]
    w265 = np.array([EXP265_W[a] for a in ARMS])

    pred = {a: np.load(REPO / "EXP/exp276/artifacts/anchors" / f"{a}_oof.npy").astype(np.float64)
            for a in ARMS}
    E = np.vstack([pred[a] - target for a in ARMS])       # (4, N) 誤差

    print("=" * 96)
    print("exp277 STEP3 — 分析から出た『別の道』を honest CV で測る")
    print("=" * 96)
    r265 = float(np.sqrt(np.einsum("wij,i,j->", G, w265, w265) / N))
    print(f"  基準: exp265 固定重み .40/.05/.15/.40 = {r265:.4f}  (exp276 の geo anchor 6.8087 と一致すべき)")
    assert abs(r265 - 6.8087) < 2e-3, "exp265 アンカー再現に失敗 = 土台が壊れている"

    # =============================================== A10 距離依存ブレンド
    print("\n" + "=" * 96)
    print("A10. 距離依存ブレンド — 重みを『PS からの距離』で変える(距離は test でも既知 = leak-free)")
    print("=" * 96)
    dist = (np.arange(N) - np.repeat(np.concatenate([[0]], dtype=np.int64).tolist() +
                                     list(np.cumsum(cnt)[:-1]), cnt)).astype(np.float64)
    b = np.digitize(dist, DBANDS[1:-1])
    NB = len(DBANDS) - 1

    # (fold, band) ごとの Gram を一括で作る: key = fold*NB + band
    key = row_fold * NB + b
    Gfb = np.zeros((5, NB, 4, 4))
    for i in range(4):
        for j in range(i, 4):
            s = np.bincount(key, weights=E[i] * E[j], minlength=5 * NB).reshape(5, NB)
            Gfb[:, :, i, j] = s
            Gfb[:, :, j, i] = s
    nfb = np.bincount(key, minlength=5 * NB).reshape(5, NB)

    # honest 5-fold: 重みは train fold の band Gram で決め、held-out fold の同 band に適用
    sse_band, sse_flat = 0.0, 0.0
    band_w = np.zeros((NB, 4))
    for f in range(5):
        tr = [g for g in range(5) if g != f]
        Gtr_band = Gfb[tr].sum(0)                      # (NB,4,4)
        Gtr_all = Gtr_band.sum(0)
        w_flat = best_w(Gtr_all)
        for k in range(NB):
            if nfb[tr, k].sum() < 5000:
                w = w_flat
            else:
                w = best_w(Gtr_band[k])
            sse_band += w @ Gfb[f, k] @ w
            sse_flat += w_flat @ Gfb[f, k] @ w_flat
    r_band = float(np.sqrt(sse_band / N))
    r_flat = float(np.sqrt(sse_flat / N))
    # 全データで band 重みを見る(表示用。honest 値は上)
    Gall_band = Gfb.sum(0)
    for k in range(NB):
        band_w[k] = best_w(Gall_band[k])

    print(f"  {'距離バンド':<14} {'行数':>10} " + "".join(f"{LBL[a]:>9}" for a in ARMS) +
          f" {'そのbandのRMSE':>14}")
    print("  " + "-" * 78)
    for k in range(NB):
        n = nfb[:, k].sum()
        if n == 0:
            continue
        hi = DBANDS[k + 1] if DBANDS[k + 1] < 10 ** 8 else np.inf
        rr = float(np.sqrt(np.einsum("ij,i,j->", Gall_band[k], band_w[k], band_w[k]) / n))
        print(f"  {f'{DBANDS[k]}-{hi:.0f}ft':<14} {n:10,d} " +
              "".join(f"{band_w[k][j]:9.3f}" for j in range(4)) + f" {rr:14.3f}")
    print(f"\n  {'手法':<44} {'honest CV':>10} {'vs 固定重み':>12}")
    print("  " + "-" * 70)
    print(f"  {'固定重み(fold内 fit, 全行同一)':<44} {r_flat:10.4f} {0.0:+12.4f}")
    print(f"  {'★距離バンド別重み(leak-free)':<44} {r_band:10.4f} {r_band-r_flat:+12.4f}")
    print(f"  {'exp265 固定重み(参考)':<44} {r265:10.4f} {r265-r_flat:+12.4f}")

    # 井単位ペア bootstrap(band 重み vs 固定重み)
    def perwell_sse(assign):
        """assign(f,k)->w で各井の SSE を返す(honest fold 重み)。"""
        s = np.zeros(W)
        for f in range(5):
            trm = row_fold == f
            for k in range(NB):
                m = trm & (b == k)
                if not m.any():
                    continue
                w = assign(f, k)
                e = w @ E[:, m]
                np.add.at(s, codes[m], e ** 2)
        return s
    fold_wflat, fold_wband = {}, {}
    for f in range(5):
        tr = [g for g in range(5) if g != f]
        Gtr_band = Gfb[tr].sum(0)
        wf = best_w(Gtr_band.sum(0))
        fold_wflat[f] = wf
        fold_wband[f] = [wf if nfb[tr, k].sum() < 5000 else best_w(Gtr_band[k]) for k in range(NB)]
    s_band = perwell_sse(lambda f, k: fold_wband[f][k])
    s_flat = perwell_sse(lambda f, k: fold_wflat[f])
    assert abs(np.sqrt(s_band.sum() / N) - r_band) < 1e-6
    rng = np.random.default_rng(SEED)
    d = np.empty(NBOOT)
    for i in range(NBOOT):
        p = rng.integers(0, W, W)
        n = cnt[p].sum()
        d[i] = np.sqrt(s_band[p].sum() / n) - np.sqrt(s_flat[p].sum() / n)
    print(f"\n  井単位ペア bootstrap(n={NBOOT}): Δ={r_band-r_flat:+.4f}ft  "
          f"95%CI[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]  "
          f"P(改善)={float((d<0).mean()):.3f}")
    # ★A10b: 「重み再fit のノイズ」と「band レバー」を分離する。
    # 土台を exp265 の凍結重みに固定し、band 方向の逸脱だけを honest に足す(shrink s)。
    # s=0 は厳密に exp265(6.8087)。s>0 で改善するなら band が真のレバー。
    print("\n  [A10b] 土台を exp265 凍結重みに固定し、band 逸脱だけを honest に加える")
    print(f"    {'shrink s':<12} {'honest CV':>10} {'vs exp265':>11}")
    print("    " + "-" * 36)
    a10b = {}
    for s in (0.0, 0.25, 0.5, 0.75, 1.0):
        sse = 0.0
        for f in range(5):
            for k in range(NB):
                w = (1 - s) * w265 + s * fold_wband[f][k]
                sse += w @ Gfb[f, k] @ w
        r = float(np.sqrt(sse / N))
        a10b[s] = r
        print(f"    {s:<12.2f} {r:10.4f} {r-r265:+11.4f}")
    print("    → s=0 は定義上 exp265 と一致(検算)。s を上げて改善しなければ band はレバーでない。")
    assert abs(a10b[0.0] - r265) < 1e-9, "s=0 が exp265 と一致しない = 実装バグ"

    # ★fold ごとの in-sample 最適重み(= 地理で重みがどれだけ違うか)
    print("\n  [A10c] fold(地理クラスタ)ごとの in-sample 最適重み = 重みの地理不安定性")
    print(f"    {'fold':<8} {'n井':>5} " + "".join(f"{LBL[a]:>9}" for a in ARMS) +
          f" {'その fold の RMSE':>16}")
    print("    " + "-" * 62)
    fw_in = {}
    for f in range(5):
        te = np.where(fold == f)[0]
        w = best_w(G[te].sum(0))
        rr = float(np.sqrt(np.einsum("wij,i,j->", G[te], w, w) / cnt[te].sum()))
        fw_in[f] = {LBL[a]: float(w[j]) for j, a in enumerate(ARMS)}
        print(f"    fold{f:<4d} {len(te):5d} " + "".join(f"{w[j]:9.3f}" for j in range(4)) +
              f" {rr:16.4f}")
    out["A10c_infold_weights"] = fw_in
    out["A10b_shrink"] = a10b
    out["A10"] = dict(cv_flat=r_flat, cv_band=r_band, cv_exp265=r265,
                      delta=r_band - r_flat,
                      ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                      p_improve=float((d < 0).mean()),
                      band_weights={f"{DBANDS[k]}-{DBANDS[k+1]}":
                                    {LBL[a]: float(band_w[k][j]) for j, a in enumerate(ARMS)}
                                    for k in range(NB)})

    # =============================================== A11 oracle 利得の内訳
    print("\n" + "=" * 96)
    print("A11. oracle 利得の内訳 — 完璧なルータが直すのは level(井別オフセット)か swing(形)か")
    print("=" * 96)
    bias = np.vstack([np.bincount(codes, weights=E[i], minlength=W) / cnt for i in range(4)])
    Glev = np.einsum("w,iw,jw->wij", cnt.astype(np.float64), bias, bias)
    Gswg = G - Glev
    assert np.abs(Glev + Gswg - G).max() < 1e-6
    w_pw = tab[[f"ow_{a}" for a in ARMS]].to_numpy()          # analyze.py が保存した oracle 重み
    w_glob = best_w(G.sum(0))
    def q(Gx, w):   # w が (4,) でも (W,4) でも
        return (np.einsum("wij,i,j->", Gx, w, w) if w.ndim == 1
                else np.einsum("wij,wi,wj->", Gx, w, w))
    tot_g, tot_o = q(G, w_glob), q(G, w_pw)
    lev_g, lev_o = q(Glev, w_glob), q(Glev, w_pw)
    swg_g, swg_o = q(Gswg, w_glob), q(Gswg, w_pw)
    print(f"  {'':<22} {'global 最適重み':>16} {'井別 oracle 重み':>18} {'削減':>10} {'削減の取り分':>12}")
    print("  " + "-" * 82)
    for nm, a, bq in [("level(井別オフセット)", lev_g, lev_o), ("swing(井内の形)", swg_g, swg_o),
                      ("合計", tot_g, tot_o)]:
        print(f"  {nm:<22} {np.sqrt(a/N):16.4f} {np.sqrt(bq/N):18.4f} "
              f"{np.sqrt(bq/N)-np.sqrt(a/N):+10.4f} {(a-bq)/(tot_g-tot_o)*100:11.1f}%")
    print(f"\n  → oracle 利得の {(lev_g-lev_o)/(tot_g-tot_o)*100:.0f}% は **level(井別オフセット)** の修正。")
    print("     井別オフセットは [[exp029]] で pure-nugget(空間相関ゼロ)、[[exp189]] で leak-free 回収0%。")
    out["A11"] = dict(level_global=float(np.sqrt(lev_g / N)), level_oracle=float(np.sqrt(lev_o / N)),
                      swing_global=float(np.sqrt(swg_g / N)), swing_oracle=float(np.sqrt(swg_o / N)),
                      level_share_of_gain=float((lev_g - lev_o) / (tot_g - tot_o)))

    # =============================================== A12 level 補正の道
    print("\n" + "=" * 96)
    print("A12. 『routing』でなく『level 補正』の道 — ブレンドの井別オフセットは leak-free に読めるか")
    print("=" * 96)
    blend = sum(w265[j] * pred[a] for j, a in enumerate(ARMS))
    eb = blend - target
    bw = np.bincount(codes, weights=eb, minlength=W) / cnt          # 井別 bias(これを消したい)
    sse0 = np.bincount(codes, weights=eb ** 2, minlength=W)
    r0 = float(np.sqrt(sse0.sum() / N))
    r_oracle = float(np.sqrt((sse0 - cnt * bw ** 2).sum() / N))
    print(f"  現状(exp265 ブレンド)            {r0:.4f}")
    print(f"  oracle: 井別 bias を完全に消せたら {r_oracle:.4f}   (余地 {r0-r_oracle:.3f}ft)")

    lfc = [c for c in tab.columns if c.startswith("lf_")]
    X = tab[lfc].to_numpy(np.float64)
    X = np.nan_to_num(X, nan=np.nanmedian(X, 0))
    try:
        import lightgbm as lgb
        rows = []
        for name, params in [("LGBM(既定)", dict(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                                 min_child_samples=30)),
                             ("LGBM(浅い)", dict(n_estimators=200, learning_rate=0.03, num_leaves=7,
                                                min_child_samples=60))]:
            bh = np.zeros(W)
            for f in range(5):
                te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
                m = lgb.LGBMRegressor(**params, verbose=-1, random_state=SEED)
                m.fit(X[tr], bw[tr], sample_weight=cnt[tr])
                bh[te] = m.predict(X[te])
            corr = float(np.corrcoef(bh, bw)[0, 1])
            for shr in (1.0, 0.5, 0.25):
                s = sse0 - 2 * shr * bh * (cnt * bw) + cnt * (shr * bh) ** 2
                rows.append((f"{name} × shrink{shr}", float(np.sqrt(s.sum() / N)), corr))
        print(f"\n  {'井別 bias を予測して差し引く':<34} {'honest CV':>10} {'vs 現状':>9} {'corr(予測,実測)':>14}")
        print("  " + "-" * 72)
        for nm, r, c in rows:
            print(f"  {nm:<34} {r:10.4f} {r-r0:+9.4f} {c:14.3f}")
        best_r = min(r for _, r, _ in rows)
        print(f"\n  → 余地 {r0-r_oracle:.3f}ft の回収率 = {max(0.0,(r0-best_r)/(r0-r_oracle))*100:.1f}%")
        out["A12"] = dict(cv_now=r0, cv_oracle_debias=r_oracle,
                          results=[{"name": n, "cv": r, "corr": c} for n, r, c in rows],
                          recovery=float(max(0.0, (r0 - best_r) / (r0 - r_oracle))))
    except Exception as e:
        print(f"  [warn] LightGBM をスキップ: {e}")

    # =============================================== A13 和1制約を外す(★唯一の当たり)
    print("\n" + "=" * 96)
    print("A13. ★凸制約(重みの和=1)を外す — 図4で全アームが persistence 側に縮んでいるのが見えたので")
    print("=" * 96)
    print("  図4の井別プロットで、全アームが正解より内側(y=0 寄り)に留まる井が目立った。")
    print("  実際、原点通過回帰 pred = k·truth の k は全アーム・全難易度で k<1(= 縮み)。\n")
    kk = {}
    qq = pd.qcut(tab["or_persist_rmse"], 5, labels=False).to_numpy()[codes]
    print(f"  {'難易度':<8}" + "".join(f"{LBL[a]:>11}" for a in ARMS) + f"{'ブレンド':>11}")
    blend265 = w265 @ np.vstack([pred[a] for a in ARMS])
    for k in range(5):
        m = qq == k
        den = (target[m] ** 2).sum()
        ks = [float((pred[a][m] * target[m]).sum() / den) for a in ARMS]
        kb = float((blend265[m] * target[m]).sum() / den)
        kk[f"Q{k+1}"] = dict(zip(ARMS + ["blend"], ks + [kb]))
        print(f"  Q{k+1:<7}" + "".join(f"{v:11.3f}" for v in ks) + f"{kb:11.3f}")
    print("  → WARP が最も縮む(0.48-0.64 = 最も persistence 的)。Q5 で最も伸びるのは HMM(0.870)。")
    print("     凸ブレンド(和=1)はさらに縮むので、**和1を外すと伸ばせる**はず。")

    P4 = np.vstack([pred[a] for a in ARMS])
    def honest_rows(fitfn):
        ph = np.empty(N)
        for f in range(5):
            tr, te = row_fold != f, row_fold == f
            ph[te] = fitfn(tr, te)
        return ph
    def ols(tr, te, inter):
        X = P4[:, tr].T; y = target[tr]
        if inter:
            X = np.column_stack([X, np.ones(len(y))])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        Z = P4[:, te].T
        return (np.column_stack([Z, np.ones(te.sum())]) if inter else Z) @ b
    cands = {
        "exp265 凸重み(基準)": lambda tr, te: blend265[te],
        "★凸ブレンド × 大域スケール c": lambda tr, te: blend265[te] * (
            (blend265[tr] * target[tr]).sum() / (blend265[tr] ** 2).sum()),
        "制約なし線形(和1でない OLS)": lambda tr, te: ols(tr, te, False),
        "制約なし線形 + 切片": lambda tr, te: ols(tr, te, True),
    }
    print(f"\n  {'手法':<34}{'honest CV':>10}{'vs exp265':>11}")
    print("  " + "-" * 56)
    a13 = {}
    sse_w = {}
    for nm, fn in cands.items():
        ph = honest_rows(fn)
        s = np.bincount(codes, weights=(ph - target) ** 2, minlength=W)
        sse_w[nm] = s
        r = float(np.sqrt(s.sum() / N))
        a13[nm] = r
        print(f"  {nm:<34}{r:10.4f}{r-r265:+11.4f}")
    cf = {f: float((blend265[row_fold != f] * target[row_fold != f]).sum() /
                   (blend265[row_fold != f] ** 2).sum()) for f in range(5)}
    print(f"\n  fold別に fit した c = " + " ".join(f"{v:.4f}" for v in cf.values()) + "  (安定)")

    key = "★凸ブレンド × 大域スケール c"
    s0, s1 = sse_w["exp265 凸重み(基準)"], sse_w[key]
    rng = np.random.default_rng(SEED)
    d = np.empty(NBOOT)
    for i in range(NBOOT):
        p = rng.integers(0, W, W); n = cnt[p].sum()
        d[i] = np.sqrt(s1[p].sum() / n) - np.sqrt(s0[p].sum() / n)
    print(f"  井単位ペア bootstrap(n={NBOOT}): Δ={a13[key]-r265:+.4f}ft "
          f"95%CI[{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}] "
          f"P(改善)={float((d<0).mean()):.4f}")

    print("\n  ★★どこで効いているか(難易度5分位)— これが採否の分かれ目:")
    qw = pd.qcut(tab["or_persist_rmse"], 5, labels=False).to_numpy()
    prof = {}
    print(f"  {'':<6}{'exp265':>9}{'×c':>9}{'Δ':>9}")
    for k in range(5):
        m = qw == k; nn = cnt[m].sum()
        a_, b_ = np.sqrt(s0[m].sum() / nn), np.sqrt(s1[m].sum() / nn)
        prof[f"Q{k+1}"] = [float(a_), float(b_), float(b_ - a_)]
        print(f"  Q{k+1:<5}{a_:9.3f}{b_:9.3f}{b_-a_:+9.3f}")
    print("  → ★**易しい井では悪化・難しい井でのみ改善**。pooled が改善するのは Q5 が SSE を支配するから。")
    print("     public LB は favorable(=静かな)井に偏る([[exp175]])ので、**LB では逆に効く危険がある**。")
    out["A13"] = dict(shrink_k=kk, honest=a13, fold_c=cf,
                      delta=a13[key] - r265,
                      ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                      p_improve=float((d < 0).mean()), by_quintile=prof)

    json.dump(out, open(ART / "lever.json", "w"), indent=1, default=float, ensure_ascii=False)
    np.save(ART / "band_weights.npy", band_w)
    print(f"\n[save] {ART/'lever.json'} / band_weights.npy")


if __name__ == "__main__":
    main()
