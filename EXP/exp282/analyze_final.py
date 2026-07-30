#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 STEP5 — 64セル完全要因計画の確定解析。

★collect.py の暫定解析には3つの誤りがあり(独立検証 2026-07-27 で判明)、本スクリプトが正。

  誤り1: 主効果を 2β(Yates effect)、交互作用を 4β(2階差の生平均)で報告し、
         「交互作用が主効果の1.7倍」と誤読していた。同一スケールでは 0.85倍で**交互作用の方が小さい**。
  誤り2: 「seed 抽選の床」と「colsample 抽選の床」を独立2本として扱っていた。
         LightGBM の `seed` は feature_fraction_seed も設定するので colsample 抽選は seed 抽選に
         **入れ子**。独立な2本の床ではない。しかも前者は n=3(2df)、後者は n=1 の max 統計量で、
         どちらも閾値に使えない。→ 64セルから 31df で測れる σ_run を使う。
  誤り3: 「主効果の R²=0.117 だから残り88.3%が交互作用+ノイズ」— 帰無(全部ノイズ)でも
         R²_main の期待値は 6/63 = 0.0952。0.117 は偶然そのもの(P=0.291)。

本スクリプトが出すもの:
  1. σ_run … 学習抽選ノイズ。`unused`(gain=0/split==0 の39列)の 32本の独立ペア差から 31df で推定
  2. Yates effect(全て 2β スケール)+ **Lenth PSE / ME / SME**(未反復要因計画の標準法)
  3. omnibus F 検定(主効果のみ / 主+2次)と次数別分散分解 vs 帰無の均等配分
  4. 選択バイアス補正: 「真の効果ゼロ」帰無での min(Δ) 分布と観測最良値の分位
  5. ★終点を rmse でなく **level / swing** にした対比(rmse で相殺されている効果を拾う)
  6. 64本の OOF 残差相関(剪定違いが脱相関アームになるか)
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
E242 = EXP.parent / "exp242" / "artifacts" / "full"
OUT = EXP / "artifacts" / "modelb"
RNG = np.random.default_rng(20260727)


def load() -> tuple[pd.DataFrame, list[str]]:
    order = json.loads((EXP / "groups.json").read_text())["group_order_for_disjointness"]
    rows = []
    for d in sorted(OUT.glob("cell*")):
        f = d / "summary.json"
        if not f.exists() or "_seed" in d.name or "_rep" in d.name:
            continue
        s = json.loads(f.read_text())
        m = d.name.split("_")[1][:6]
        rows.append({"cell": d.name, "mask": m, "n_features": s["n_features"],
                     "rmse": s["rmse"], "level": s["level_resid"], "swing": s["swing_resid"],
                     **{g: (1 if b == "1" else -1) for g, b in zip(order, m)}})
    return pd.DataFrame(rows).sort_values("mask").reset_index(drop=True), order


def design(df: pd.DataFrame, order: list[str]) -> tuple[np.ndarray, list[str]]:
    """±1 コード化した飽和設計行列(切片を除く63本の直交コントラスト)。"""
    cols, names = [], []
    for k in range(1, len(order) + 1):
        for combo in itertools.combinations(range(len(order)), k):
            v = np.ones(len(df))
            for i in combo:
                v = v * df[order[i]].to_numpy()
            cols.append(v)
            names.append("×".join(order[i] for i in combo))
    return np.column_stack(cols), names


def yates(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Yates effect = 2β = 2 * (X'y)/64。直交なので単純内積で出る。"""
    return 2.0 * (X.T @ y) / len(y)


def lenth(eff: np.ndarray, alpha: float = 0.05) -> dict:
    """Lenth の擬似標準誤差(未反復要因計画の標準的な有意性判定)。"""
    s0 = 1.5 * np.median(np.abs(eff))
    keep = eff[np.abs(eff) < 2.5 * s0]
    pse = 1.5 * np.median(np.abs(keep)) if len(keep) else s0
    m = len(eff)
    d = m / 3.0
    # Lenth の近似臨界値(ME: 個別, SME: 同時)
    from scipy import stats
    me = stats.t.ppf(1 - alpha / 2, d) * pse
    gamma = (1 + (1 - alpha) ** (1 / m)) / 2
    sme = stats.t.ppf(gamma, d) * pse
    return {"pse": float(pse), "ME": float(me), "SME": float(sme)}


def sigma_run(df: pd.DataFrame, order: list[str], group: str, endpoint: str) -> dict:
    """★学習抽選ノイズ σ を「情報ゼロ群の 32本の独立ペア差」から 31df で推定する。

    `unused` は baseline で 39/39 が split==0 = どの木も使っていない列。よってこの群を
    落としたペア差は「情報の変化ゼロ」で、残るのは colsample/subsample 抽選の変化だけ。
    """
    i = order.index(group)
    by = {r["mask"]: r[endpoint] for _, r in df.iterrows()}
    diffs = [by[m] - by[m[:i] + "0" + m[i + 1:]] for m in by if m[i] == "1"]
    d = np.array(diffs)
    sd_pair = float(d.std(ddof=1))
    from scipy import stats
    n = len(d)
    lo = sd_pair * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))
    hi = sd_pair * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    return {"group": group, "n_pairs": n, "mean_diff": float(d.mean()),
            "sd_pair": sd_pair, "sigma_run": sd_pair / np.sqrt(2),
            "sigma_ci95": [lo / np.sqrt(2), hi / np.sqrt(2)]}


def perm_test(X: np.ndarray, y: np.ndarray, n: int = 200_000) -> np.ndarray:
    """符号反転置換検定。y を中心化して符号をランダム反転し、|効果| の帰無分布を作る。"""
    yc = y - y.mean()
    s = RNG.choice([-1.0, 1.0], size=(n, len(y)))
    return np.abs(2.0 * (s * yc) @ X / len(y))


def main() -> int:
    from scipy import stats
    df, order = load()
    assert len(df) == 64, f"64セル揃っていない: {len(df)}"
    X, names = design(df, order)
    assert np.allclose(X.T @ X, 64 * np.eye(63)), "設計行列が直交でない"
    base = float(df.loc[df["mask"] == "000000", "rmse"].iloc[0])
    rep: dict = {"n_cells": 64, "baseline_rmse": base}

    print("=" * 84)
    print("exp282 確定解析 — 2^6 完全要因計画 64セル(全て seed=42 / 同一 foldmap / 同一ハイパラ)")
    print("=" * 84)

    # ---------- 1. σ_run ----------
    print("\n【1】学習抽選ノイズ σ_run — 情報ゼロ群 `unused` の32本の独立ペア差(31df)")
    sr = {ep: sigma_run(df, order, "unused", ep) for ep in ("rmse", "level", "swing")}
    for ep, v in sr.items():
        print(f"  {ep:6s} ペア差 mean={v['mean_diff']:+.5f} sd={v['sd_pair']:.5f} → "
              f"σ_run={v['sigma_run']:.5f}  95%CI[{v['sigma_ci95'][0]:.5f}, {v['sigma_ci95'][1]:.5f}]")
    S = sr["rmse"]["sigma_run"]
    rep["sigma_run"] = sr
    print(f"  ★1対1比較(A/B)の Δ の sd = σ√2 = {S*np.sqrt(2):.5f} ft")
    print(f"  ★要因計画の主効果の se = 2σ/√64 = {2*S/8:.5f} ft "
          f"→ MDE(検出力80%, α=.05) = {2.8*2*S/8:.5f} ft")
    rep["mde_main_effect"] = float(2.8 * 2 * S / 8)
    rep["sd_single_ab"] = float(S * np.sqrt(2))
    # 参考: seed 変種(2df)
    sv = []
    for t in ("cell00_000000", "cell00_000000_seed43", "cell00_000000_seed44"):
        p = OUT / t / "summary.json"
        if p.exists():
            sv.append(json.loads(p.read_text())["rmse"])
    if len(sv) > 2:
        sd2 = float(np.std(sv, ddof=1))
        lo = sd2 * np.sqrt(2 / stats.chi2.ppf(0.975, 2))
        hi = sd2 * np.sqrt(2 / stats.chi2.ppf(0.025, 2))
        print(f"  (参考) seed 42/43/44 の sd = {sd2:.5f}  95%CI[{lo:.5f}, {hi:.5f}] "
              f"← 2df で幅{hi/lo:.0f}倍。床には使えない")
        rep["seed_sd_n3"] = {"sd": sd2, "ci95": [lo, hi]}

    # ---------- 2. Yates effect + Lenth ----------
    print("\n【2】効果(全て Yates スケール 2β)と Lenth 判定")
    for ep in ("rmse", "level", "swing"):
        y = df[ep].to_numpy()
        eff = yates(X, y)
        L = lenth(eff)
        nm = perm_test(X, y)
        pvals = (nm >= np.abs(eff)).mean(axis=0)
        main_idx = [names.index(g) for g in order]
        print(f"\n  --- 終点 = {ep} ---   Lenth PSE={L['pse']:.5f} ME={L['ME']:.5f} SME={L['SME']:.5f}")
        print(f"      {'因子':22s} {'効果(2β)':>10s} {'|効果|/ME':>9s} {'perm p':>8s}")
        for i in main_idx:
            star = "★" if abs(eff[i]) > L["SME"] else ("*" if abs(eff[i]) > L["ME"] else " ")
            print(f"   {star}  {names[i]:22s} {eff[i]:+10.5f} {abs(eff[i])/L['ME']:9.2f} {pvals[i]:8.4f}")
        over = [(names[i], eff[i], pvals[i]) for i in range(63) if abs(eff[i]) > L["ME"]]
        print(f"      ME 超え: {len(over)}/63 本" + (f" → {[o[0] for o in over]}" if over else ""))
        k = 6
        by = np.argsort(-np.abs(eff))[:k]
        print(f"      |効果| 上位{k}: " + ", ".join(f"{names[j]}={eff[j]:+.4f}" for j in by))
        rep.setdefault("effects", {})[ep] = {
            "lenth": L,
            "main": {order[i]: {"effect_2beta": float(eff[names.index(order[i])]),
                                "perm_p": float(pvals[names.index(order[i])])} for i in range(6)},
            "n_over_ME": len(over),
            "over_ME": [{"name": o[0], "effect": float(o[1]), "perm_p": float(o[2])} for o in over],
        }
        if ep == "rmse":
            m2 = [abs(eff[names.index("×".join(c))])
                  for c in itertools.combinations(order, 2) if "×".join(c) in names]
            print(f"      ★同一スケール比較: 平均|主効果|={np.mean([abs(eff[i]) for i in main_idx]):.5f} / "
                  f"平均|2次交互作用|={np.mean(m2):.5f} → 比 {np.mean(m2)/np.mean([abs(eff[i]) for i in main_idx]):.3f}倍")
            rep["scale_check"] = {"mean_abs_main_2beta": float(np.mean([abs(eff[i]) for i in main_idx])),
                                 "mean_abs_2fi_2beta": float(np.mean(m2))}

    # ---------- 3. omnibus F + 次数別分散分解 ----------
    print("\n【3】omnibus 検定と次数別分散分解(帰無=全部ノイズ との比較)")
    y = df["rmse"].to_numpy()
    eff = yates(X, y)
    ss = (eff / 2) ** 2 * 64          # 各コントラストの平方和
    tot = float(((y - y.mean()) ** 2).sum())
    deg = [len(n.split("×")) for n in names]
    null_share = {k: sum(1 for d in deg if d == k) / 63 for k in range(1, 7)}
    print(f"      {'次数':6s} {'本数':>4s} {'実測share':>10s} {'帰無share':>10s}")
    for k in range(1, 7):
        idx = [i for i, d in enumerate(deg) if d == k]
        print(f"      {k}次   {len(idx):4d} {ss[idx].sum()/tot*100:9.2f}% {null_share[k]*100:9.2f}%")
    rep["variance_by_order"] = {str(k): {"observed": float(ss[[i for i, d in enumerate(deg) if d == k]].sum() / tot),
                                          "null": null_share[k]} for k in range(1, 7)}
    for lbl, idx, dfn in [("主効果のみ", [i for i, d in enumerate(deg) if d == 1], 6),
                          ("主+2次", [i for i, d in enumerate(deg) if d <= 2], 21)]:
        err = [i for i, d in enumerate(deg) if d >= 3]
        F = (ss[idx].sum() / dfn) / (ss[err].sum() / len(err))
        p = 1 - stats.f.cdf(F, dfn, len(err))
        print(f"      omnibus {lbl:8s}: F({dfn},{len(err)})={F:.3f}  p={p:.4f}"
              f"  {'← 帰無を棄却できない' if p > 0.05 else '★有意'}")
        rep.setdefault("omnibus", {})[lbl] = {"F": float(F), "df": [dfn, len(err)], "p": float(p)}

    # ---------- 4. 選択バイアス ----------
    print("\n【4】選択バイアス — 「真の効果ゼロ」で64回引いたときの最良値")
    d63 = df[df["mask"] != "000000"]["rmse"].to_numpy() - base
    obs_min = float(d63.min())
    mu, sd = float(d63.mean()), float(d63.std(ddof=1))
    sim = RNG.normal(mu, sd, size=(200_000, len(d63))).min(axis=1)
    q = float((sim <= obs_min).mean())
    # ★符号反転置換は「中心化した値」どうしで比べる(観測側も中心化しないと基準がズレる)
    yc = df["rmse"].to_numpy() - df["rmse"].mean()
    obs_centered = float(yc.min())
    s = RNG.choice([-1.0, 1.0], size=(200_000, 64))
    pmin = float(((s * yc).min(axis=1) <= obs_centered).mean())
    best = df.loc[df["rmse"].idxmin()]
    print(f"      63セルの Δ: mean={mu:+.5f} sd={sd:.5f} min={obs_min:+.5f}({best['cell']})")
    print(f"      帰無 N({mu:+.4f},{sd:.4f}) から63回引いた min の期待値 = {sim.mean():+.5f}")
    print(f"      ★観測最良の分位 P(min_null <= 観測) = {q:.3f} "
          f"→ {'ちょうど期待どおり(選択バイアスで完全に説明)' if 0.2 < q < 0.8 else '期待から外れる'}")
    print(f"      符号反転置換での P = {pmin:.4f}")
    rep["selection_bias"] = {"best_cell": best["cell"], "best_delta": obs_min,
                             "null_min_expected": float(sim.mean()), "quantile": q,
                             "permutation_p": pmin,
                             "mean_delta_63": mu, "sd_delta_63": sd}

    # ---------- 5. 「列を触ると一律 +0.02 の税金」 ----------
    print("\n【5】列集合を触ることの一律コスト(shift 成分。コントラストには入らない)")
    print(f"      63セルの Δ 平均 = {mu:+.5f}  (SE {sd/np.sqrt(63):.5f}, t={mu/(sd/np.sqrt(63)):.2f})")
    if len(sv) > 2:
        t, p = stats.ttest_ind(d63 + base, sv, equal_var=False)
        print(f"      ただし baseline は seed42 の1ドロー。seed 3本平均 {np.mean(sv):.5f} と比べると")
        print(f"      差 = {np.mean(d63+base)-np.mean(sv):+.5f}, Welch t={t:.2f}, p={p:.4f}"
              f"  {'← 有意でない' if p > 0.05 else '★有意'}")
        rep["column_touch_tax"] = {"mean_delta_vs_seed42": mu,
                                   "vs_seed_mean": float(np.mean(d63 + base) - np.mean(sv)),
                                   "welch_p": float(p)}

    # ---------- 6. 剪定違いは脱相関アームになるか ----------
    print("\n【6】64本の OOF 残差相関(剪定違いを別アームとしてブレンドに使えるか)")
    xy = pd.read_parquet(E242 / "Xy.parquet", columns=["target"])
    t = xy["target"].to_numpy(np.float64)
    R = np.stack([np.load(OUT / c / "oof.npy").astype(np.float64) - t for c in df["cell"]])
    C = np.corrcoef(R)
    off = C[np.triu_indices(64, 1)]
    print(f"      残差相関: min={off.min():.4f} median={np.median(off):.4f} max={off.max():.4f}")
    mean_pred = np.stack([np.load(OUT / c / "oof.npy").astype(np.float64) for c in df["cell"]]).mean(0)
    rmse_avg = float(np.sqrt(((mean_pred - t) ** 2).mean()))
    print(f"      64本単純平均の CV = {rmse_avg:.5f}  (baseline {base:.5f}, 最良セル {base+obs_min:.5f})")
    print(f"      → 残差相関 {off.min():.3f} 以上 = 全部同じ1モデル。脱相関アームにはならない")
    rep["oof_correlation"] = {"min": float(off.min()), "median": float(np.median(off)),
                              "max": float(off.max()), "ensemble_of_64_rmse": rmse_avg}

    (EXP / "final_analysis.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    print(f"\n[out] {EXP/'final_analysis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
