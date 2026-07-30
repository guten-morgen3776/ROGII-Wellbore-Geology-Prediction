#!/usr/bin/env python3
"""exp278 — 「脱相関は難井でこそ最も弱い」を分解する。

[exp277](../exp277/README.md) A9 で、4アームの誤差 Pearson 相関が易井→難井で軒並み上がると分かった
(full249×CNN-SDF 0.36→0.64 等)。SSE の半分を占める難井でこそ blend の分散低減が効かない、という話。

★本 exp の主題 = **それは「本質(同じ情報で同じように間違える)」か「artifact(全アームが同じように
縮むだけ)」か**。exp277 A13 で全アーム・全難易度で縮み係数 k<1 と分かっている。もし誤差が
  e_i = a_i·y + r_i   (a_i = k_i − 1 < 0 = 縮みぶん、y = 正解 drift)
と書けるなら、難井は Var(y) が大きいので **共通成分 a_i·y が誤差を支配 → 相関は自動的に上がる**。
この場合「脱相関が壊れている」のでなく「全員が同じ縮み方をしている」だけで、対処法は全く違う。

分析(すべて 773井 honest OOF・geo_kmeans fold・drift 空間):
  B1 難易度デシル × 全6ペアの相関曲線 + 有効アーム数(固有値から)
  B2 ★共分散の分解 — 相関のうち「縮み(y比例の共通成分)」由来は何%か。除いた残差相関は?
  B3 level(井別オフセット)相関 と swing(井内の形)相関 に分けるとどちらが上がるのか
  B4 井別ペア相関 → どういう井でアームが揃うのか(共変量との関係)
  B5 距離バンド別の相関(難易度と距離の交絡をほどく)
  B6 多様化利得の実測 — 難易度別に blend が最良単体からどれだけ稼げているか
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
from correlate import load_arms, rmse  # noqa: E402

ART = HERE / "artifacts"
E277 = REPO / "EXP" / "exp277" / "artifacts"
ANCH = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
PAIRS = list(itertools.combinations(range(4), 2))
EXP265_W = np.array([0.40, 0.15, 0.05, 0.40])          # ARMS 順
NDEC = 10


def wcorr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    out = {}
    ART.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(E277 / "well_table.csv")
    well, target, _ = load_arms()
    N, W = len(target), len(tab)
    cnt = tab["n_eval"].to_numpy(np.int64)
    codes = np.repeat(np.arange(W), cnt)
    assert cnt.sum() == N

    pred = {a: np.load(ANCH / f"{a}_oof.npy").astype(np.float64) for a in ARMS}
    for a in ARMS:
        pass
    E = np.vstack([pred[a] - target for a in ARMS])     # (4,N)
    blend = EXP265_W @ np.vstack([pred[a] for a in ARMS])
    assert abs(rmse(np.zeros(N), target) - 15.9099) < 1e-3
    assert abs(rmse(blend, target) - 6.8087) < 2e-3
    print("=" * 100)
    print("exp278 — 「難井で脱相関が弱い」の分解  (773井 honest OOF / geo_kmeans fold / drift 空間)")
    print("=" * 100)
    print(f"N={N:,} wells={W}  persistence=15.9099  exp265 blend=6.8087  [ゲート OK]")

    # 難易度 = 井の persistence RMSE(= |drift| の RMS)。行にブロードキャスト
    diff_w = tab["or_persist_rmse"].to_numpy()
    dec_w = pd.qcut(diff_w, NDEC, labels=False)
    dec = dec_w[codes]

    # ------------------------------------------------------- B1
    print("\n" + "=" * 100)
    print("B1. 難易度デシル × ペア相関 と 有効アーム数")
    print("=" * 100)
    hdr = f"{'十分位':<7}{'井数':>5}{'中央難易度':>10}" + "".join(
        f"{LBL[ARMS[i]][:4]+'×'+LBL[ARMS[j]][:4]:>13}" for i, j in PAIRS) + f"{'平均':>8}{'有効本数':>9}"
    print(hdr); print("-" * len(hdr))
    b1 = []
    for d in range(NDEC):
        m = dec == d
        cs = [wcorr(E[i][m], E[j][m]) for i, j in PAIRS]
        C = np.corrcoef(E[:, m])
        ev = np.linalg.eigvalsh(C)
        neff = float(ev.sum() ** 2 / (ev ** 2).sum())   # 参加行列の有効次元
        row = dict(dec=d + 1, n_wells=int((dec_w == d).sum()),
                   med_diff=float(np.median(diff_w[dec_w == d])),
                   corr_mean=float(np.mean(cs)), n_eff=neff,
                   **{f"{ARMS[i]}x{ARMS[j]}": c for (i, j), c in zip(PAIRS, cs)})
        b1.append(row)
        print(f"D{d+1:<6}{row['n_wells']:5d}{row['med_diff']:10.1f}" +
              "".join(f"{c:13.3f}" for c in cs) + f"{np.mean(cs):8.3f}{neff:9.2f}")
    out["B1"] = b1
    print("\n  有効本数 = 相関行列の固有値から測る「実質何本ぶんの独立なアームか」(4=完全独立/1=全員同じ)。")

    # ------------------------------------------------------- B2 ★本題
    print("\n" + "=" * 100)
    print("B2. ★相関上昇は『全員が同じように縮む』で説明できるか")
    print("=" * 100)
    print("  各アームの誤差を e_i = a_i·y + r_i に分解(a_i = 正解 y への回帰係数 = 縮みぶん、r_i = 残り)。")
    print("  Cov(e_i,e_j) = a_i a_j Var(y) + Cov(r_i,r_j) … 前者が『共通の縮み』、後者が『真に共有する誤り』。\n")
    print(f"  {'十分位':<7}{'a(full249)':>11}{'a(HMM)':>9}{'a(WARP)':>9}{'a(SDF)':>9}"
          f"{'生の平均corr':>13}{'縮み由来%':>11}{'残差の平均corr':>15}")
    print("  " + "-" * 94)
    b2 = []
    for d in range(NDEC):
        m = dec == d
        y = target[m]
        vy = float(y @ y)
        a = np.array([float(E[i][m] @ y / vy) for i in range(4)])     # 原点通過回帰
        R = E[:, m] - np.outer(a, y)                                  # 残差(縮み成分を除去)
        raw = np.mean([wcorr(E[i][m], E[j][m]) for i, j in PAIRS])
        res = np.mean([wcorr(R[i], R[j]) for i, j in PAIRS])
        # 共分散のうち縮み由来の割合(ペア平均)
        share = np.mean([a[i] * a[j] * vy / (E[i][m] @ E[j][m]) for i, j in PAIRS])
        b2.append(dict(dec=d + 1, a=a.tolist(), corr_raw=float(raw),
                       corr_resid=float(res), shrink_share=float(share)))
        print(f"  D{d+1:<6}" + "".join(f"{v:9.3f}  " if k == 0 else f"{v:9.3f}"
                                       for k, v in enumerate(a)) +
              f"{raw:13.3f}{share*100:10.1f}%{res:15.3f}")
    lo, hi = b2[0], b2[-1]
    print(f"\n  ★易(D1) → 難(D10) の変化:")
    print(f"     生の相関         {lo['corr_raw']:.3f} → {hi['corr_raw']:.3f}   (+{hi['corr_raw']-lo['corr_raw']:.3f})")
    print(f"     縮み由来の割合   {lo['shrink_share']*100:.1f}% → {hi['shrink_share']*100:.1f}%")
    print(f"     縮みを除いた相関 {lo['corr_resid']:.3f} → {hi['corr_resid']:.3f}   "
          f"({hi['corr_resid']-lo['corr_resid']:+.3f})")
    out["B2"] = b2

    # ------------------------------------------------------- B3
    print("\n" + "=" * 100)
    print("B3. level(井別オフセット)と swing(井内の形)のどちらが揃うのか")
    print("=" * 100)
    bias = np.vstack([np.bincount(codes, weights=E[i], minlength=W) / cnt for i in range(4)])
    Esw = E - bias[:, codes]                         # 井内で demean した誤差
    print(f"  {'十分位':<7}{'level 相関(井別bias, 井重み)':>28}{'swing 相関(井内)':>20}{'生の相関':>11}")
    print("  " + "-" * 70)
    b3 = []
    for d in range(NDEC):
        mw = dec_w == d
        m = dec == d
        wgt = cnt[mw].astype(float)
        lv = []
        for i, j in PAIRS:
            x, yv = bias[i][mw], bias[j][mw]
            mx = np.average(x, weights=wgt); my = np.average(yv, weights=wgt)
            cov = np.average((x - mx) * (yv - my), weights=wgt)
            lv.append(cov / np.sqrt(np.average((x - mx) ** 2, weights=wgt) *
                                    np.average((yv - my) ** 2, weights=wgt)))
        sw = [wcorr(Esw[i][m], Esw[j][m]) for i, j in PAIRS]
        raw = np.mean([wcorr(E[i][m], E[j][m]) for i, j in PAIRS])
        b3.append(dict(dec=d + 1, level=float(np.mean(lv)), swing=float(np.mean(sw)),
                       raw=float(raw)))
        print(f"  D{d+1:<6}{np.mean(lv):28.3f}{np.mean(sw):20.3f}{raw:11.3f}")
    print(f"\n  ★D1→D10: level {b3[0]['level']:.3f}→{b3[-1]['level']:.3f} "
          f"({b3[-1]['level']-b3[0]['level']:+.3f})  /  swing {b3[0]['swing']:.3f}→{b3[-1]['swing']:.3f} "
          f"({b3[-1]['swing']-b3[0]['swing']:+.3f})")
    out["B3"] = b3

    # ------------------------------------------------------- B4
    print("\n" + "=" * 100)
    print("B4. 井別のペア相関 → どういう井でアームが揃うか")
    print("=" * 100)
    # 井ごとに 4x4 の誤差相関(井内 demean)→ 6ペアの平均を「その井の揃い具合」とする
    def wsum(v):
        return np.bincount(codes, weights=v, minlength=W)
    S = np.zeros((W, 4, 4))
    for i in range(4):
        for j in range(i, 4):
            S[:, i, j] = S[:, j, i] = wsum(Esw[i] * Esw[j])
    sd = np.sqrt(np.stack([S[:, i, i] for i in range(4)], 1))
    agree = np.zeros(W)
    for i, j in PAIRS:
        agree += S[:, i, j] / np.maximum(sd[:, i] * sd[:, j], 1e-12)
    agree /= len(PAIRS)
    tab2 = tab.copy(); tab2["arm_agree"] = agree
    covs = [c for c in tab.columns if c.startswith(("lf_", "or_"))]
    rows = []
    for c in covs:
        v = tab[c].to_numpy(np.float64)
        m = np.isfinite(v)
        if m.sum() < 100 or np.nanstd(v) == 0:
            continue
        rows.append((c, spearmanr(v[m], agree[m]).statistic))
    rows.sort(key=lambda x: -abs(x[1]))
    print(f"  井の『アーム揃い具合』(井内 demean 誤差の6ペア平均相関、中央値 {np.median(agree):.3f})と共変量:")
    print(f"    {'共変量':<26}{'Spearman':>10}")
    for c, r in rows[:12]:
        print(f"    {c:<26}{r:10.3f}")
    out["B4"] = dict(median_agree=float(np.median(agree)),
                     top=[{"cov": c, "rho": float(r)} for c, r in rows[:12]])
    tab2[["wid", "arm_agree"]].to_csv(ART / "well_agreement.csv", index=False)

    # ------------------------------------------------------- B5
    print("\n" + "=" * 100)
    print("B5. 距離バンド別の相関(難易度と距離の交絡をほどく)")
    print("=" * 100)
    dist = (np.arange(N) - np.repeat(np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)).astype(float)
    DB = [0, 250, 500, 1000, 2000, 3500, 10 ** 9]
    bidx = np.digitize(dist, DB[1:-1])
    print(f"  {'距離バンド':<14}{'行数':>11}{'平均corr':>10}{'縮み由来%':>11}{'残差corr':>10}")
    print("  " + "-" * 58)
    b5 = []
    for k in range(len(DB) - 1):
        m = bidx == k
        if m.sum() < 1000:
            continue
        y = target[m]; vy = float(y @ y)
        a = np.array([float(E[i][m] @ y / vy) for i in range(4)])
        R = E[:, m] - np.outer(a, y)
        raw = np.mean([wcorr(E[i][m], E[j][m]) for i, j in PAIRS])
        res = np.mean([wcorr(R[i], R[j]) for i, j in PAIRS])
        share = np.mean([a[i] * a[j] * vy / (E[i][m] @ E[j][m]) for i, j in PAIRS])
        hi = DB[k + 1] if DB[k + 1] < 10 ** 8 else np.inf
        b5.append(dict(band=f"{DB[k]}-{hi}", n=int(m.sum()), raw=float(raw),
                       shrink_share=float(share), resid=float(res)))
        print(f"  {f'{DB[k]}-{hi:.0f}ft':<14}{m.sum():11,d}{raw:10.3f}{share*100:10.1f}%{res:10.3f}")
    out["B5"] = b5

    # ------------------------------------------------------- B6
    print("\n" + "=" * 100)
    print("B6. 多様化利得の実測 — 難易度別に blend は最良単体からどれだけ稼いでいるか")
    print("=" * 100)
    print(f"  {'十分位':<7}{'pers':>8}{'最良単体':>9}{'等重み':>8}{'exp265':>8}"
          f"{'blend−最良単体':>15}{'相対利得%':>11}")
    print("  " + "-" * 70)
    eq = np.full(4, 0.25) @ np.vstack([pred[a] for a in ARMS])
    b6 = []
    for d in range(NDEC):
        m = dec == d
        singles = [rmse(pred[a][m], target[m]) for a in ARMS]
        rb = rmse(blend[m], target[m]); re = rmse(eq[m], target[m])
        rp = rmse(np.zeros(m.sum()), target[m])
        best = min(singles)
        b6.append(dict(dec=d + 1, pers=rp, best_single=best, equal=re, blend=rb,
                       gain=rb - best, rel=(best - rb) / best))
        print(f"  D{d+1:<6}{rp:8.2f}{best:9.3f}{re:8.3f}{rb:8.3f}{rb-best:+15.3f}"
              f"{(best-rb)/best*100:10.1f}%")
    print("\n  ※『最良単体』は各デシルで事後的に最も良かったアーム = oracle 寄りの厳しい基準。")
    out["B6"] = b6

    json.dump(out, open(ART / "corr_analysis.json", "w"), indent=1, default=float,
              ensure_ascii=False)
    print(f"\n[save] {ART/'corr_analysis.json'} / well_agreement.csv")


if __name__ == "__main__":
    main()


def b7():
    """B7 — B2 の含意を実装で確かめる: 共有成分が『縮み』なら、縮みを戻せば効くはず。
    しかも縮み量は難易度で違う(exp277 A13: Q1 で悪化・Q5 で改善)ので、
    **leak-free な難易度代理 = 予測そのものの大きさ |blend|** で c を条件付ければ両立するか?
    """
    import numpy as np, pandas as pd, json
    tab = pd.read_csv(E277 / "well_table.csv")
    well, target, _ = load_arms()
    N, W = len(target), len(tab)
    cnt = tab["n_eval"].to_numpy(np.int64); codes = np.repeat(np.arange(W), cnt)
    fold = tab["fold"].to_numpy(int); rf = fold[codes]
    pred = {a: np.load(ANCH / f"{a}_oof.npy").astype(np.float64) for a in ARMS}
    blend = EXP265_W @ np.vstack([pred[a] for a in ARMS])
    print("\n" + "=" * 100)
    print("B7. ★含意の実装 — 共有成分が『縮み』なら戻せばよい。leak-free な条件付けは可能か")
    print("=" * 100)
    print("  c を条件付ける軸は **予測の大きさ |blend|**(正解を使わない = leak-free な難易度代理)。")
    print("  exp277 A13 の大域 c は易井で悪化・難井で改善だったので、条件付けで両立できるかを見る。\n")

    def fit_c(mask_tr):
        return float((blend[mask_tr] * target[mask_tr]).sum() / (blend[mask_tr] ** 2).sum())

    def honest(assign, name):
        ph = np.empty(N)
        for f in range(5):
            tr, te = rf != f, rf == f
            ph[te] = assign(tr, te)
        s = np.bincount(codes, weights=(ph - target) ** 2, minlength=W)
        return float(np.sqrt(s.sum() / N)), name, s

    absw = np.abs(np.bincount(codes, weights=blend, minlength=W) / cnt)   # 井平均 |予測|
    absrow = np.abs(blend)
    res = []
    res.append(honest(lambda tr, te: blend[te], "exp265 凸重み(基準)"))
    res.append(honest(lambda tr, te: blend[te] * fit_c(tr), "大域スケール c (exp277 A13)"))

    for nb in (3, 5):
        def f_well(tr, te, nb=nb):
            v = absw[codes]
            ed = np.quantile(absw, np.linspace(0, 1, nb + 1)[1:-1])
            btr, bte = np.digitize(v[tr], ed), np.digitize(v[te], ed)
            o = np.empty(te.sum())
            for k in range(nb):
                mt = btr == k
                c = fit_c(np.where(tr)[0][mt]) if mt.sum() > 5000 else fit_c(tr)
                o[bte == k] = blend[te][bte == k] * c
            return o
        res.append(honest(f_well, f"c を井平均|予測|で条件付け({nb}分位)"))

    for nb in (3, 5):
        def f_row(tr, te, nb=nb):
            ed = np.quantile(absrow, np.linspace(0, 1, nb + 1)[1:-1])
            btr, bte = np.digitize(absrow[tr], ed), np.digitize(absrow[te], ed)
            o = np.empty(te.sum())
            for k in range(nb):
                mt = btr == k
                c = fit_c(np.where(tr)[0][mt]) if mt.sum() > 5000 else fit_c(tr)
                o[bte == k] = blend[te][bte == k] * c
            return o
        res.append(honest(f_row, f"c を行ごと|予測|で条件付け({nb}分位)"))

    base = res[0][0]
    print(f"  {'手法':<40}{'honest CV':>10}{'vs exp265':>11}")
    print("  " + "-" * 62)
    for r, n, _ in res:
        print(f"  {n:<40}{r:10.4f}{r-base:+11.4f}")

    qw = pd.qcut(tab["or_persist_rmse"], 5, labels=False).to_numpy()
    print(f"\n  難易度5分位での内訳(vs exp265):")
    print(f"  {'手法':<40}" + "".join(f"{'Q'+str(k+1):>9}" for k in range(5)))
    prof = {}
    s0 = res[0][2]
    for r, n, s in res[1:]:
        cells = []
        for k in range(5):
            m = qw == k; nn = cnt[m].sum()
            cells.append(np.sqrt(s[m].sum() / nn) - np.sqrt(s0[m].sum() / nn))
        prof[n] = [float(c) for c in cells]
        print(f"  {n:<40}" + "".join(f"{c:+9.3f}" for c in cells))
    print("\n  → 条件付き c が大域 c より良く、かつ Q1 の悪化を消せていれば実レバー。")
    json.dump(dict(honest={n: r for r, n, _ in res}, by_quintile=prof),
              open(ART / "b7_deshrink.json", "w"), indent=1, default=float, ensure_ascii=False)


if __name__ == "__main__":
    b7()
