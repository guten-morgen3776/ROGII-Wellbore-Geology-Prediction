"""exp264 / STEP 4 — exp264(wody_wody CNN-SDF)と既存アームの誤差相関 + blend 価値。

正準ローダは EXP/exp242/correlate.py の load_arms() をそのまま再利用する
(12 アーム: full249 / cb / pf / uk / selector_decorr / cseg / geoM2 / geoM3 / cnn / warp / hmm / pers)。
そこへ exp264(argmin / viterbi) と WARP の別変種を足して 13+ アームで測る。

ゲート:
  G1 flat persistence(drift 空間で 0 予測) = 15.9099
  G2 exp264 の井別行数が canonical と一致 / drift フレーム一致 (|Δ| < 1e-3)
  G3 blend ソルバの既知値再現: exp259 の 3arm(full249+warp_ms+hmm) = 7.5173
     ★grid と SLSQP を突き合わせる (memory: simplex-grid-must-be-cross-checked-with-slsqp)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
sys.path.insert(0, str(REPO / "EXP" / "exp242"))

for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc",
           str(Path.home() / "Library/Fonts/ipaexg.ttf")]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break

from correlate import load_arms, rmse  # noqa: E402


# ── exp264 を canonical 行順に整列 ────────────────────────────────────────────
def build_exp264_arm(well: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    cache = EXP_DIR / "arm264_canonical.npz"
    if cache.is_file():
        z = np.load(cache)
        print(f"[cache] {cache.name}")
        return {k: z[k].astype(np.float64) for k in z.files}

    z = np.load(EXP_DIR / "oof_preds.npz")
    # canonical の well 出現順(=昇順)と各井の行数
    uniq, first_idx, counts = np.unique(well, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    wells_in_order = uniq[order]
    counts_in_order = counts[order]

    out: dict[str, list[np.ndarray]] = {"argmin": [], "viterbi": [], "true": []}
    for wid, n in zip(wells_in_order, counts_in_order):
        df = pd.read_csv(REPO / "input" / "train" / f"{wid}__horizontal_well.csv",
                         usecols=["TVT", "TVT_input"])
        m = df["TVT_input"].isna().values
        assert int(m.sum()) == n, f"{wid}: n_eval {m.sum()} != canonical {n}"
        out["true"].append(df["TVT"].values[m].astype(np.float64))
        for dec in ("argmin", "viterbi"):
            p = z[f"{wid}__{dec}"].astype(np.float64)
            assert len(p) == n, f"{wid}/{dec}: len {len(p)} != {n}"
            out[dec].append(p)

    res = {k: np.concatenate(v) for k, v in out.items()}
    # drift 変換: (pred - true) + target  ≡ pred - last_tvt   [correlate.py と同じ流儀]
    arm = {f"exp264_{dec}": (res[dec] - res["true"]) + target for dec in ("argmin", "viterbi")}
    arm["_true_abs"] = res["true"]
    np.savez_compressed(cache, **arm)
    return arm


def extra_warp_arms(well: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    """blend に実際に居る WARP 変種も並べる(memory: 相関は実際の同僚と測れ)。"""
    out = {}
    z = np.load(REPO / "EXP/exp229/idea5/results-5/oof_multiseed.npz", allow_pickle=True)
    w = np.repeat(z["wid"].astype(str), z["n"])
    assert np.array_equal(w, well), "warp_multiseed の well 順が canonical と不一致"
    out["warp_ms"] = (z["ensemble"].astype(np.float64) - z["true"].astype(np.float64)) + target

    zf = np.load(REPO / "EXP/exp253/oof_film_e6_raw_best.npz", allow_pickle=True)
    wf = np.repeat(zf["wid"].astype(str), zf["n"])
    assert np.array_equal(wf, well), "warp_film_e6 の well 順が canonical と不一致"
    out["warp_film"] = (zf["pred"].astype(np.float64) - zf["true"].astype(np.float64)) + target
    return out


# ── blend ソルバ(grid と SLSQP を突合) ────────────────────────────────────────
def blend_rmse(P: np.ndarray, w: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((P @ w - target) ** 2)))


def solve_simplex(P: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """凸結合(w>=0, Σw=1)の最小二乗解を SLSQP で。"""
    k = P.shape[1]
    w0 = np.full(k, 1.0 / k)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bnds = [(0.0, 1.0)] * k
    r = minimize(lambda w: blend_rmse(P, w, target), w0, method="SLSQP",
                 bounds=bnds, constraints=cons,
                 options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(r.x, 0, None)
    w = w / w.sum()
    return w, blend_rmse(P, w, target)


def solve_grid(P: np.ndarray, target: np.ndarray, step: float = 0.02) -> tuple[np.ndarray, float]:
    """粗グリッド(和=1 を厳密に保つ)で SLSQP の答えを突き合わせる。"""
    k = P.shape[1]
    m = int(round(1 / step))
    best_w, best_r = None, np.inf

    def rec(prefix, remaining, depth):
        nonlocal best_w, best_r
        if depth == k - 1:
            w = np.array(prefix + [remaining / m], dtype=np.float64)
            r = blend_rmse(P, w, target)
            if r < best_r:
                best_r, best_w = r, w
            return
        for i in range(remaining + 1):
            rec(prefix + [i / m], remaining - i, depth + 1)

    rec([], m, 0)
    return best_w, best_r


def bootstrap_gain(P_base: np.ndarray, P_new: np.ndarray, target: np.ndarray,
                   well: np.ndarray, n_boot: int = 400, seed: int = 0) -> float:
    """井単位 bootstrap で「exp264 を足した方が良い」確率。重みは各リサンプルで再最適化。"""
    uniq, inv = np.unique(well, return_inverse=True)
    idx_by_well = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([idx_by_well[i] for i in pick])
        t = target[rows]
        _, r_base = solve_simplex(P_base[rows], t)
        _, r_new = solve_simplex(P_new[rows], t)
        wins += int(r_new < r_base)
    return wins / n_boot


def main() -> int:
    well, target, arms = load_arms()
    N = len(target)
    print(f"canonical: N={N:,} wells={len(np.unique(well))}")
    g1 = rmse(np.zeros(N), target)
    print(f"[G1] flat persistence = {g1:.4f} (期待 15.9099)  ->  {abs(g1-15.9099)<0.002}")

    arm264 = build_exp264_arm(well, target)
    true_abs = arm264.pop("_true_abs")
    arms.update({k: v for k, v in arm264.items()})
    arms.update(extra_warp_arms(well, target))

    # [G2] drift フレーム一致の検算: 我々が読んだ true と canonical target の差 = last_tvt (井内一定)
    dfchk = pd.DataFrame({"well": well, "d": true_abs - target})
    spread = dfchk.groupby("well")["d"].agg(lambda s: s.max() - s.min())
    print(f"[G2] 井内 (true - target) のばらつき max = {spread.max():.6f} ft (0 なら行整列 OK)")
    assert spread.max() < 1e-3

    names = list(arms.keys())
    print("\n=== standalone pooled RMSE (773 CV, drift 空間) ===")
    stand = {k: rmse(arms[k], target) for k in names}
    for k in sorted(stand, key=stand.get):
        print(f"  {k:16s} {stand[k]:7.4f}")

    # ── 相関 ─────────────────────────────────────────────────────────────────
    err = {k: arms[k] - target for k in names}
    dfw = pd.DataFrame({"well": well, **{f"p_{k}": arms[k] for k in names}, "t": target})
    gm = dfw.groupby("well", sort=False).mean()
    lvl = {k: (gm[f"p_{k}"] - gm["t"]).to_numpy() for k in names}

    def corr_mat(vecs, method="pearson"):
        M = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                M[i, j] = (np.corrcoef(vecs[a], vecs[b])[0, 1] if method == "pearson"
                           else spearmanr(vecs[a], vecs[b]).statistic)
        return pd.DataFrame(M, index=names, columns=names)

    pp = corr_mat(err)
    lv = corr_mat(lvl)
    pp.to_csv(EXP_DIR / "errcorr_perpoint_pearson.csv")
    lv.to_csv(EXP_DIR / "errcorr_level_pearson.csv")
    corr_mat(lvl, "spearman").to_csv(EXP_DIR / "errcorr_level_spearman.csv")

    key = ["full249", "hmm", "warp", "warp_ms", "warp_film", "cnn", "cb", "pf", "cseg",
           "geoM2", "uk", "exp264_viterbi"]
    print("\n=== exp264_argmin との誤差相関 ===")
    print(f"  {'arm':16s} {'ρ_level':>8s} {'ρ_point':>8s}   standalone")
    for k in key:
        print(f"  {k:16s} {lv.loc[k,'exp264_argmin']:8.3f} {pp.loc[k,'exp264_argmin']:8.3f}"
              f"   {stand[k]:7.4f}")

    # ── blend ───────────────────────────────────────────────────────────────
    print("\n=== [G3] blend ソルバの既知値再現 (exp259: full249+warp_ms+hmm = 7.5173) ===")
    base3 = ["full249", "warp_ms", "hmm"]
    P3 = np.stack([arms[k] for k in base3], 1)
    w_s, r_s = solve_simplex(P3, target)
    w_g, r_g = solve_grid(P3, target, step=0.02)
    print(f"  SLSQP w={np.round(w_s,3).tolist()} rmse={r_s:.4f}")
    print(f"  grid  w={np.round(w_g,3).tolist()} rmse={r_g:.4f}   |Δ|={abs(r_s-r_g):.5f}")
    print(f"  exp259 記録値 7.5173 との差: {r_s-7.5173:+.4f}")

    print("\n=== exp264 を足す価値 ===")
    rows = []
    for base in (["full249"], ["full249", "hmm"], base3,
                 ["full249", "warp_ms", "hmm", "cseg"],
                 ["full249", "warp", "hmm"], ["full249", "cb", "warp_ms", "hmm"]):
        for newarm in ("exp264_argmin",):
            Pb = np.stack([arms[k] for k in base], 1)
            Pn = np.stack([arms[k] for k in base + [newarm]], 1)
            wb, rb = solve_simplex(Pb, target)
            wn, rn = solve_simplex(Pn, target)
            wg, rg = solve_grid(Pn, target, step=0.05)
            rows.append({"base": "+".join(base), "add": newarm,
                         "base_rmse": round(rb, 4), "with_rmse": round(rn, 4),
                         "gain": round(rn - rb, 4), "w_new": round(wn[-1], 3),
                         "w_all": np.round(wn, 3).tolist(),
                         "grid_check": round(rg, 4)})
            print(f"  {'+'.join(base):34s} {rb:7.4f} → {rn:7.4f}  "
                  f"gain {rn-rb:+.4f}  w(exp264)={wn[-1]:.3f}  [grid {rg:.4f}]")
    pd.DataFrame(rows).to_csv(EXP_DIR / "blend_gain.csv", index=False)

    print("\n=== 井単位 bootstrap: exp249 3arm に exp264 を足すと良くなる確率 ===")
    Pb = np.stack([arms[k] for k in base3], 1)
    Pn = np.stack([arms[k] for k in base3 + ["exp264_argmin"]], 1)
    p_win = bootstrap_gain(Pb, Pn, target, well, n_boot=300)
    print(f"  P(4arm < 3arm) = {p_win:.3f}")

    # ── 図 ──────────────────────────────────────────────────────────────────
    show = ["exp264_argmin", "exp264_viterbi", "full249", "cb", "pf", "cseg",
            "cnn", "warp", "warp_ms", "warp_film", "hmm", "geoM2", "uk", "pers"]
    sub = lv.loc[show, show]
    fig, axes = plt.subplots(1, 2, figsize=(19, 8))
    for ax, M, ttl in ((axes[0], lv.loc[show, show], "per-well LEVEL 誤差 Pearson"),
                       (axes[1], pp.loc[show, show], "per-point 誤差 Pearson")):
        im = ax.imshow(M.values, vmin=0, vmax=1, cmap="RdYlGn_r")
        ax.set_xticks(range(len(show))); ax.set_xticklabels(show, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(show))); ax.set_yticklabels(show, fontsize=9)
        for i in range(len(show)):
            for j in range(len(show)):
                ax.text(j, i, f"{M.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"exp264: {ttl}\n(低いほど blend 価値大)")
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig(EXP_DIR / "exp264_errcorr.png", dpi=130); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, other in zip(axes, ["full249", "hmm", "warp_ms"]):
        ax.scatter(lvl[other], lvl["exp264_argmin"], s=5, alpha=0.35)
        lim = max(np.abs(lvl[other]).max(), np.abs(lvl["exp264_argmin"]).max())
        ax.plot([-lim, lim], [-lim, lim], "r--", lw=1)
        ax.set_xlabel(f"{other} 井別 level 誤差 [ft]")
        ax.set_ylabel("exp264 (CNN-SDF) 井別 level 誤差 [ft]")
        ax.set_title(f"r = {lv.loc[other,'exp264_argmin']:.3f}")
        ax.grid(alpha=0.3)
    plt.suptitle("exp264: 井別 level 誤差の散布 — 既存アームとの脱相関")
    plt.tight_layout(); plt.savefig(EXP_DIR / "exp264_level_scatter.png", dpi=130); plt.close()

    json.dump({"standalone": stand,
               "rho_level_vs_exp264": {k: float(lv.loc[k, "exp264_argmin"]) for k in names},
               "rho_point_vs_exp264": {k: float(pp.loc[k, "exp264_argmin"]) for k in names},
               "g3_3arm_slsqp": r_s, "g3_3arm_grid": r_g,
               "blend": rows, "p_boot_4arm_better": p_win},
              open(EXP_DIR / "corr_results.json", "w"), indent=1)
    print(f"\nsaved -> {EXP_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
