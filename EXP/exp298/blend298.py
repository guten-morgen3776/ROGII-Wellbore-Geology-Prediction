"""exp298 STEP3/STEP4 — U2Net421 を第8アームとして線形層に足したときの利得を測る。

線形層は [exp287/blend.py](../exp287/blend.py) の `run_blend` を **import して使う**(fork しない)。
U2Net 以外のアーム・後処理(row-wise winsor κ=1.25 → 非負和1 凸重み → 奇3次)・fold は 1バイト不変。

ラダー(README §6):
  V5 = modelb421 + warp + hmm + sdf + tabm                     … base 6.3134(public LB 5.789)
  F6 = modelb441 + warp + hmm + sdf + tabm + m2                … base 6.0744
  B1 = F6 + c354                                               … base 5.9947(過去最良 CV)
  U-*  = 各 base + **u2net**                                   … ★主処置は U-B1
  N-*  = 各 base + **無情報アーム**                             … ★★exp294 §13-5 の必須対照
  X-B1 = B1 の tabm を u2net に差し替え / Y-B1 = U-B1 − sdf

出力: artifacts/blend298.json / rho298.csv / rho_level298.csv / per_well298.csv
"""
from __future__ import annotations

import json
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
E292 = REPO / "EXP" / "exp292"
E293 = REPO / "EXP" / "exp293"
YIYU = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, solve_convex, well_bootstrap  # noqa: E402

EXPECT_FLAT = 15.9099
EXPECT_STANDALONE = {"warp": 11.0542, "hmm": 11.0444, "sdf": 7.5081, "tabm": 6.7058,
                     "modelb": 6.6913, "modelb441": 6.4906, "m2": 9.3354, "c354": 6.9715}
EXPECT_BASE = {"V5": 6.3134, "F6": 6.0744, "B1": 5.9947}
N_ROWS = 3_783_989
GRID_STEP = 0.05
MDE = 0.0132

BASES = {
    "V5": ["modelb", "warp", "hmm", "sdf", "tabm"],
    "F6": ["modelb441", "warp", "hmm", "sdf", "tabm", "m2"],
    "B1": ["modelb441", "warp", "hmm", "sdf", "tabm", "m2", "c354"],
}
# 無情報アームの3変種(★どれを基準にするかで結論が変わらないことを示すため全部測る)
NOISE = ["noise_perm", "noise_gauss", "noise_zero"]

LADDER = {}
for _b, _arms in BASES.items():
    LADDER[_b] = list(_arms)
    LADDER[f"U-{_b}"] = list(_arms) + ["u2net"]
    for _n, _sfx in zip(NOISE, ["Np", "Ng", "Nz"]):
        LADDER[f"{_sfx}-{_b}"] = list(_arms) + [_n]
LADDER["X-B1"] = ["modelb441", "warp", "hmm", "sdf", "m2", "c354", "u2net"]   # tabm ↔ u2net 差替
LADDER["Y-B1"] = ["modelb441", "warp", "hmm", "tabm", "m2", "c354", "u2net"]  # sdf 除去

PAIRS = [("U-B1", "B1"), ("U-F6", "F6"), ("U-V5", "V5"),
         ("U-B1", "X-B1"), ("U-B1", "Y-B1")]


def load_arms(u2net_path: Path):
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    A = {
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        "sdf": base["sdf"].astype(np.float64),
        "modelb": np.load(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy").astype(np.float64),
        "modelb441": np.load(E293 / "artifacts/modelb/arm_upf_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
        "c354": np.load(YIYU / "frozen_oof" / "d_strict_oof.npy").astype(np.float64).ravel(),
        "u2net": np.load(u2net_path).astype(np.float64),
    }
    return A, t, fold, wells


def make_uninformative(arm: np.ndarray, fold: np.ndarray, seed=298):
    """★exp294 §13-5 の「無情報アーム基準」— **3変種**を作る。

    無情報アームは1本足すだけで CV を +0.0245 悪化させる(row-wise winsor のクリップ位置が動くため)。
    ただしその値は**無情報アームの分散**に依存するので、1変種だけだと基準が恣意的になる:

    - `noise_perm` : u2net の予測を fold 内で行シャッフル。周辺分布は u2net と完全に同一(高分散)
    - `noise_gauss`: 同じ平均/分散の iid ガウス(同上・平滑性なし)
    - `noise_zero` : ほぼ 0(sd 0.1)= **exp294 が実際に測ったもの**
                     (y を shuffle して学習したモデルは ≈0 を吐き、単体 15.831 だった)

    3本の基準がどれも同じ結論を出すことを確認してから採否を決める。
    """
    rng = np.random.default_rng(seed)
    perm = arm.copy()
    for k in range(5):
        idx = np.flatnonzero(fold == k)
        perm[idx] = arm[rng.permutation(idx)]
    gauss = rng.normal(arm.mean(), arm.std(), size=len(arm))
    zero = rng.normal(0.0, 0.1, size=len(arm))
    return perm, gauss, zero


def well_level(res, codes, nw):
    s = np.bincount(codes, weights=res, minlength=nw)
    c = np.maximum(np.bincount(codes, minlength=nw).astype(np.float64), 1.0)
    return s / c


def grid_vs_slsqp(arms, t, step=GRID_STEP):
    """グリッド全列挙 × SLSQP。★判定は座標でなく**目的関数値**(exp292 §15-4)。"""
    A = np.vstack(arms).astype(np.float64)
    r = A - t[None, :]
    Cm = (r @ r.T) / A.shape[1]
    w_s = solve_convex(Cm)
    k, n = A.shape[0], int(round(1.0 / step))
    W = np.array([[c.count(i) for i in range(k)]
                  for c in combinations_with_replacement(range(k), n)], dtype=np.float64) * step
    obj = np.einsum("ij,jk,ik->i", W, Cm, W)
    j = int(np.argmin(obj))
    return {"step": step, "n_grid": int(len(W)), "slsqp_w": w_s.tolist(),
            "grid_w": W[j].tolist(), "mse_slsqp": float(w_s @ Cm @ w_s),
            "mse_grid": float(obj[j]), "obj_gap": float(w_s @ Cm @ w_s - obj[j])}


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--u2net", default=str(ART / "oof_u2net421_mean.npy"))
    ap.add_argument("--tag", default="", help="出力ファイル名の接尾辞(例 _s42)")
    args = ap.parse_args()
    T = args.tag

    A, t, fold, wells = load_arms(Path(args.u2net))
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731
    out: dict = {"gates": {}, "standalone": {}, "blend": {}, "bootstrap": {},
                 "grid": {}, "u2net_src": args.u2net}

    # ---------------------------------------------------------- ゲート
    flat = rmse(np.zeros_like(t))
    out["gates"]["G1_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G1 失敗: flat={flat}"
    for k, exp in EXPECT_STANDALONE.items():
        got = rmse(A[k])
        out["standalone"][k] = got
        assert abs(got - exp) < 5e-4, f"G5 失敗 {k}: {got:.4f} != {exp}"
    assert A["u2net"].shape == (N_ROWS,) and np.isfinite(A["u2net"]).all()
    out["standalone"]["u2net"] = rmse(A["u2net"])
    print(f"[G1] flat={flat:.4f}  [G5] 既存アーム standalone 全一致", flush=True)

    A["noise_perm"], A["noise_gauss"], A["noise_zero"] = make_uninformative(A["u2net"], fold)
    for k in NOISE:
        out["standalone"][k] = rmse(A[k])
    print("\n=== standalone (773 honest CV, geo fold) ===")
    for k, v in sorted(out["standalone"].items(), key=lambda kv: kv[1]):
        print(f"  {k:12s} {v:8.4f}")

    # ---------------------------------------------------------- ρ / ρ_level
    uw, codes = np.unique(wells, return_inverse=True)
    nw = len(uw)
    names = ["modelb", "modelb441", "warp", "hmm", "sdf", "tabm", "m2", "c354", "u2net"]
    res = {k: A[k] - t for k in names}
    wl = {k: well_level(res[k], codes, nw) for k in names}
    rho = pd.DataFrame([[float(np.corrcoef(res[a], res[b])[0, 1]) for b in names] for a in names],
                       index=names, columns=names)
    rho_l = pd.DataFrame([[float(np.corrcoef(wl[a], wl[b])[0, 1]) for b in names] for a in names],
                         index=names, columns=names)
    rho.round(4).to_csv(ART / f"rho298{T}.csv")
    rho_l.round(4).to_csv(ART / f"rho_level298{T}.csv")
    out["rho_row"] = {a: {b: round(float(rho.loc[a, b]), 4) for b in names} for a in names}
    out["rho_level"] = {a: {b: round(float(rho_l.loc[a, b]), 4) for b in names} for a in names}
    print("\n=== 残差相関 u2net vs 既存アーム ===")
    for b in names[:-1]:
        print(f"  u2net - {b:10s} row={rho.loc['u2net', b]:6.3f}  level={rho_l.loc['u2net', b]:6.3f}")

    # ---------------------------------------------------------- level / swing 分解
    # ★[[exp282-rmse-hides-level-swing-cancellation]]: 終点を RMSE だけにしない
    def lvl_swing(r):
        lv = well_level(r, codes, nw)
        sw = r - lv[codes]
        return float(np.sqrt(np.mean(lv[codes] ** 2))), float(np.sqrt(np.mean(sw ** 2)))

    out["level_swing"] = {k: dict(zip(("level", "swing"), lvl_swing(res[k]))) for k in names}
    print("\n=== 残差の level / swing 分解 ===")
    for k in names:
        d = out["level_swing"][k]
        print(f"  {k:10s} level={d['level']:6.3f} swing={d['swing']:6.3f} "
              f"(level が MSE の {100*d['level']**2/(d['level']**2+d['swing']**2):.0f}%)")

    # ---------------------------------------------------------- S1 井別 dsse テール(§5)
    # ★スクリーンは **既存の採用済みアームを対照に置いて**読む。
    #   u2net だけを見ると「ModelB より弱いモデルは必ずテールを持つ」という自明を
    #   exp144 型の破綻と誤読する([[feedback-subset-comparison-needs-independent-axis]])。
    cnt = np.bincount(codes, minlength=nw).astype(np.float64)
    per_arm = {k: np.sqrt(np.bincount(codes, weights=res[k] ** 2, minlength=nw) / cnt)
               for k in names}
    r_m = per_arm["modelb"]
    out["S1"] = {}
    for k in ["u2net", "tabm", "sdf", "c354", "m2"]:
        ratio = per_arm[k] / np.maximum(r_m, 1e-9)
        out["S1"][k] = {
            "standalone": out["standalone"][k],
            "n_ge_2": int((ratio >= 2.0).sum()), "n_ge_1.5": int((ratio >= 1.5).sum()),
            "ratio_p50": float(np.median(ratio)), "ratio_p95": float(np.percentile(ratio, 95)),
            "ratio_max": float(ratio.max()),
            "n_abs_ge_20ft_and_modelb_lt_10": int(((per_arm[k] >= 20) & (r_m < 10)).sum()),
            "worst": [{"well": str(uw[i]), "arm": float(per_arm[k][i]), "modelb": float(r_m[i]),
                       "ratio": float(ratio[i]), "n": int(cnt[i])} for i in np.argsort(-ratio)[:5]]}
    pd.DataFrame({"well": uw, "n": cnt, **{f"rmse_{k}": per_arm[k] for k in names}}
                 ).to_csv(ART / f"per_well298{T}.csv", index=False)
    print("\n[S1] 井別 RMSE の ModelB421 比(★対照として既存採用アームも同じ screen にかける)")
    print(f"  {'arm':10s} {'単体':>7s} {'≥2倍':>5s} {'≥1.5倍':>6s} {'中央値':>7s} {'最大':>6s}  "
          f"{'★≥20ft かつ ModelB<10ft':>10s}")
    for k, d in out["S1"].items():
        print(f"  {k:10s} {d['standalone']:7.3f} {d['n_ge_2']:5d} {d['n_ge_1.5']:6d} "
              f"{d['ratio_p50']:7.3f} {d['ratio_max']:6.2f}  {d['n_abs_ge_20ft_and_modelb_lt_10']:10d}")

    # ---------------------------------------------------------- ラダー
    preds = {}
    print("\n=== ラダー(held-fold crossfit, winsor+cubic)===")
    for tag, arms in LADDER.items():
        r, p = run_blend([A[a] for a in arms], t, fold, winsor=True, cubic=True)
        preds[tag] = p
        wmean = np.mean(np.array(r["held_weights"]), axis=0)
        r["arms"] = arms
        r["held_weight_mean"] = {a: round(float(w), 4) for a, w in zip(arms, wmean)}
        r["held_weight_zero_folds"] = {a: int(sum(1 for ws in r["held_weights"] if ws[i] < 1e-6))
                                       for i, a in enumerate(arms)}
        out["blend"][tag] = r
        print(f"  {tag:7s} CV={r['cv']:.4f}  w={r['held_weight_mean']}")

    for k, exp in EXPECT_BASE.items():
        got = out["blend"][k]["cv"]
        out["gates"][f"G6_{k}"] = got
        assert abs(got - exp) < 2e-3, f"G6 失敗 {k}: {got:.4f} != {exp}"
    print("[G6] base 3本(V5/F6/B1)すべて再現", flush=True)

    # G11 無情報アーム3種の広がり(基準の恣意性を測る)
    ncv = {b: {s: out["blend"][f"{s}-{b}"]["cv"] for s in ("Np", "Ng", "Nz")} for b in BASES}
    out["gates"]["G11_noise_cv"] = ncv
    print("[G11] 無情報アーム基準(3変種):")
    for b, d in ncv.items():
        print(f"   {b}: perm={d['Np']:.4f} gauss={d['Ng']:.4f} zero={d['Nz']:.4f} "
              f"(base={out['blend'][b]['cv']:.4f}, 広がり {max(d.values())-min(d.values()):.4f})")

    # G8/G9 グリッド×SLSQP・重み和
    out["grid"]["U-B1"] = grid_vs_slsqp([A[a] for a in LADDER["U-B1"]], t)
    g = out["grid"]["U-B1"]
    print(f"[G8] grid(step {g['step']}, {g['n_grid']:,}点) vs SLSQP: "
          f"mse_slsqp={g['mse_slsqp']:.6f} <= mse_grid={g['mse_grid']:.6f} "
          f"{'OK' if g['obj_gap'] <= 1e-9 else 'NG'}")
    for tag, r in out["blend"].items():
        for ws in r["held_weights"]:
            assert abs(sum(ws) - 1.0) < 1e-9 and min(ws) >= -1e-12, f"G9 失敗 {tag}"
    print("[G9] 全構成で Σw=1・w≥0 OK")

    # ---------------------------------------------------------- 有意性
    print("\n=== 井単位 paired bootstrap(2000回, seed=298)===")
    pairs = list(PAIRS)
    for b in BASES:  # ★無情報アーム基準(3変種の最小 = 最も厳しい)に対する有意性
        sfx = min(ncv[b], key=ncv[b].get)
        pairs.append((f"U-{b}", f"{sfx}-{b}"))
    for new, base in pairs:
        b = well_bootstrap(preds[new], preds[base], t, wells, n_boot=2000, seed=298)
        out["bootstrap"][f"{new}_vs_{base}"] = b
        print(f"  {new:6s} vs {base:6s}: Δ={b['delta_p50']:+.4f} "
              f"CI90[{b['delta_p05']:+.4f},{b['delta_p95']:+.4f}] P(改善)={b['p_improve']:.3f}")

    # ---------------------------------------------------------- 情報量まとめ
    print("\n=== ★情報量(無情報アーム基準との差)===")
    summ = {}
    for b in BASES:
        cv_b, cv_u = out["blend"][b]["cv"], out["blend"][f"U-{b}"]["cv"]
        # ★基準は3変種の**最小値**(= 一番厳しい基準)を採る。恣意的に有利な基準を選ばない
        cv_n = min(ncv[b].values())
        w = out["blend"][f"U-{b}"]["held_weight_mean"]["u2net"]
        summ[b] = {"base": cv_b, "plus_u2net": cv_u, "uninformative": cv_n,
                   "uninformative_all": ncv[b],
                   "apparent": cv_u - cv_b, "information": cv_u - cv_n, "weight": w}
        print(f"  {b}: base={cv_b:.4f} +u2net={cv_u:.4f} 無情報(最小)={cv_n:.4f} "
              f"→ 見かけ {cv_u-cv_b:+.4f} / ★情報量 {cv_u-cv_n:+.4f}  (w={w:.3f})")
    out["summary"] = summ

    # ---------------------------------------------------------- LB 感度
    w_eff = summ["V5"]["weight"]
    gap_old = -0.524   # exp292 V5 の実測 gap(LB 5.789 − CV 6.3134)
    lb_tbl = [{"gap_arm": g, "gap_new": (1 - w_eff) * gap_old + w_eff * g,
               "lb_pred": summ["V5"]["plus_u2net"] + (1 - w_eff) * gap_old + w_eff * g}
              for g in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0)]
    out["lb_sensitivity_V5"] = {"w_eff": w_eff, "gap_old": gap_old, "table": lb_tbl}
    print(f"\n=== LB 感度(U-V5, w_eff={w_eff:.3f}, gap_old={gap_old})===")
    for r in lb_tbl:
        print(f"  gap_arm={r['gap_arm']:+.2f} → gap_new={r['gap_new']:+.3f}  LB予測={r['lb_pred']:.3f}")
    if w_eff > 1e-9:
        be = (5.789 - summ["V5"]["plus_u2net"] - (1 - w_eff) * gap_old) / w_eff
        out["lb_sensitivity_V5"]["breakeven_gap"] = be
        print(f"  ★public 最良(5.789)を更新する分岐点: gap_u2net = {be:+.3f}")

    np.save(ART / f"oof_U-B1{T}.npy", preds["U-B1"].astype(np.float32))
    (ART / f"blend298{T}.json").write_text(json.dumps(out, indent=2))
    print(f"\n書き出し: {ART}/blend298{T}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
