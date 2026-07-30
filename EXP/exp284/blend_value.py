"""exp284 / STEP 3 — 「単体 −0.63 は blend 利得に変わるか」。

★ 論点 (memory: blend-gains-come-from-decorrelation-not-arm-polish /
   material-arm-choose-by-correlation-not-standalone):
   2版平均は **同じ族の 2 draw を平均して縮めた**もの。縮みは共通成分を残すので、
   既存アーム(full249/HMM/WARP)との相関が **上がる**可能性がある。
   その場合、単体 −0.63 は blend にはそのまま乗らない。ここを実測する。

ゲート (exp264/corr_arms.py と同一):
   G1 flat persistence = 15.9099
   G2 drift フレーム整列 (井内 (true-target) が一定)
   G3 exp259 3arm(full249+warp_ms+hmm) = 7.5173 を SLSQP と grid の双方で再現
      (memory: simplex-grid-must-be-cross-checked-with-slsqp)

出力: artifacts/blend_value.json, artifacts/errcorr_level.csv, exp284_blend.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
ART = EXP / "artifacts"
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
sys.path.insert(0, str(REPO / "EXP" / "exp264"))

for _p in [str(Path.home() / "Library/Fonts/ipaexg.ttf"),
           "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

from correlate import load_arms, rmse  # noqa: E402
from corr_arms import build_exp264_arm, extra_warp_arms  # noqa: E402

# blend アームとして評価する exp284 セル(全15は冗長なので代表を絞る)
CELLS = ["v351_argmin", "avg_argmin", "avg_argmin_sg", "avg_vit_best", "avg_fused"]
BASE3 = ["full249", "warp_ms", "hmm"]


def blend_rmse(P, w, t):
    return float(np.sqrt(np.mean((P @ w - t) ** 2)))


def solve_simplex(P, t):
    k = P.shape[1]
    r = minimize(lambda w: blend_rmse(P, w, t), np.full(k, 1 / k), method="SLSQP",
                 bounds=[(0.0, 1.0)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                 options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(r.x, 0, None)
    return w / w.sum(), blend_rmse(P, w / w.sum(), t)


def solve_grid(P, t, step=0.05):
    k, m = P.shape[1], int(round(1 / step))
    best = [None, np.inf]

    def rec(prefix, rem, depth):
        if depth == k - 1:
            w = np.array(prefix + [rem / m])
            r = blend_rmse(P, w, t)
            if r < best[1]:
                best[0], best[1] = w, r
            return
        for i in range(rem + 1):
            rec(prefix + [i / m], rem - i, depth + 1)

    rec([], m, 0)
    return best[0], best[1]


def build_exp284_arms(well, target):
    """exp284 の各セルを canonical 行順の drift 空間へ。"""
    cache = ART / "arm284_canonical.npz"
    if cache.is_file():
        z = np.load(cache)
        need = {f"e284_{c}" for c in CELLS} | {"_true_abs"}
        if need <= set(z.files):          # 部分キャッシュなら黙って使わず作り直す
            print(f"[cache] {cache.name}")
            return {k: z[k].astype(np.float64) for k in z.files}
        print(f"[cache] {cache.name} は不完全({sorted(need - set(z.files))})→ 再構築")
    z = np.load(ART / "oof_preds.npz")
    uniq, first, counts = np.unique(well, return_index=True, return_counts=True)
    order = np.argsort(first)
    wells, ns = uniq[order], counts[order]

    acc = {c: [] for c in CELLS}
    true = []
    for wid, n in zip(wells, ns):
        df = pd.read_csv(REPO / "input" / "train" / f"{wid}__horizontal_well.csv",
                         usecols=["TVT", "TVT_input"])
        m = df["TVT_input"].isna().values
        assert int(m.sum()) == n, f"{wid}: n_eval {m.sum()} != canonical {n}"
        true.append(df["TVT"].values[m].astype(np.float64))
        for c in CELLS:
            p = z[f"{wid}__{c}"].astype(np.float64)
            assert len(p) == n
            acc[c].append(p)
    tr = np.concatenate(true)
    out = {f"e284_{c}": (np.concatenate(v) - tr) + target for c, v in acc.items()}
    out["_true_abs"] = tr
    np.savez_compressed(cache, **out)
    return out


def main() -> int:
    well, target, arms = load_arms()
    N = len(target)
    g1 = rmse(np.zeros(N), target)
    print(f"canonical N={N:,} wells={len(np.unique(well))}")
    print(f"[G1] flat persistence = {g1:.4f} (期待 15.9099) -> {abs(g1-15.9099)<0.002}")

    a264 = build_exp264_arm(well, target)
    a264.pop("_true_abs", None)
    arms.update(a264)
    arms.update(extra_warp_arms(well, target))

    a284 = build_exp284_arms(well, target)
    true_abs = a284.pop("_true_abs")
    arms.update(a284)

    d = pd.DataFrame({"well": well, "d": true_abs - target}).groupby("well")["d"]
    spread = float((d.max() - d.min()).max())
    print(f"[G2] 井内 (true-target) ばらつき max = {spread:.6f} ft -> {spread<1e-3}")
    assert spread < 1e-3

    P3 = np.stack([arms[k] for k in BASE3], 1)
    ws, rs = solve_simplex(P3, target)
    wg, rg = solve_grid(P3, target, 0.02)
    print(f"[G3] 3arm SLSQP={rs:.4f} grid={rg:.4f} |Δ|={abs(rs-rg):.5f} "
          f"(exp259 記録 7.5173, 差 {rs-7.5173:+.4f}) -> {abs(rs-7.5173)<0.01}")

    names = list(arms.keys())
    stand = {k: rmse(arms[k], target) for k in names}
    print("\n=== standalone (drift 空間 773 CV) ===")
    for k in ["e284_avg_fused", "e284_avg_argmin_sg", "e284_avg_vit_best", "e284_avg_argmin",
              "e284_v351_argmin", "exp264_argmin", "full249", "warp_ms", "hmm"]:
        print(f"  {k:22s} {stand[k]:7.4f}")

    # ── 相関 (level) ─────────────────────────────────────────────────────────
    dfw = pd.DataFrame({"well": well, **{f"p_{k}": arms[k] for k in names}, "t": target})
    gm = dfw.groupby("well", sort=False).mean()
    lvl = {k: (gm[f"p_{k}"] - gm["t"]).to_numpy() for k in names}
    err = {k: arms[k] - target for k in names}

    peers = ["full249", "hmm", "warp_ms", "cb", "pf", "cseg", "cnn", "geoM2", "uk"]
    focus = ["exp264_argmin"] + [f"e284_{c}" for c in CELLS]
    L = pd.DataFrame({a: {b: float(np.corrcoef(lvl[a], lvl[b])[0, 1]) for b in peers + focus}
                      for a in focus})
    L.to_csv(ART / "errcorr_level.csv")
    print("\n=== ρ_level vs 既存アーム (低いほど blend 価値大) ===")
    print(f"  {'arm':22s} " + " ".join(f"{p:>8s}" for p in peers[:4]) + "   standalone")
    for a in focus:
        print(f"  {a:22s} " + " ".join(f"{L.loc[p,a]:8.3f}" for p in peers[:4])
              + f"   {stand[a]:7.4f}")

    # vit_best と argmin_sg は同じ「平滑化」の別実装か?
    r_vb_sg = float(np.corrcoef(err["e284_avg_vit_best"], err["e284_avg_argmin_sg"])[0, 1])
    r_vb_am = float(np.corrcoef(err["e284_avg_vit_best"], err["e284_avg_argmin"])[0, 1])
    print(f"\n復号どうしの誤差相関(点): vit_best vs argmin_sg = {r_vb_sg:.4f} / "
          f"vit_best vs argmin = {r_vb_am:.4f}")

    # ── blend ────────────────────────────────────────────────────────────────
    print("\n=== exp249 3arm(=7.5171) に足す価値 ===")
    rows = []
    for add in ["exp264_argmin"] + [f"e284_{c}" for c in CELLS]:
        Pn = np.stack([arms[k] for k in BASE3 + [add]], 1)
        wn, rn = solve_simplex(Pn, target)
        _, rgd = solve_grid(Pn, target, 0.05)
        rows.append({"add": add, "standalone": round(stand[add], 4),
                     "base_rmse": round(rs, 4), "with_rmse": round(rn, 4),
                     "gain": round(rn - rs, 4), "w_new": round(float(wn[-1]), 3),
                     "w_all": np.round(wn, 3).tolist(), "grid_check": round(rgd, 4)})
        print(f"  +{add:22s} {rs:.4f} → {rn:7.4f}  gain {rn-rs:+.4f}  "
              f"w={wn[-1]:.3f}  [grid {rgd:.4f}]  standalone {stand[add]:.4f}")

    # exp264 を exp284 に差し替えた場合(同じ族なので同時採用は意味が薄い → 排他比較)
    print("\n=== exp264 を差し替える価値 (3arm + 1 の入れ替え) ===")
    base4 = rows[0]["with_rmse"]
    for r in rows[1:]:
        print(f"  exp264_argmin({base4:.4f}) → {r['add']:22s} {r['with_rmse']:.4f}  "
              f"Δ={r['with_rmse']-base4:+.4f}")

    # 両方入れたら?(v3.1 単独 + 2版平均 は情報が重複)
    Pboth = np.stack([arms[k] for k in BASE3 + ["exp264_argmin", "e284_avg_argmin_sg"]], 1)
    wboth, rboth = solve_simplex(Pboth, target)
    print(f"\n  5arm(3arm + exp264_argmin + e284_avg_argmin_sg) = {rboth:.4f}  "
          f"w={np.round(wboth,3).tolist()}")

    out = {"gates": {"g1_persistence": g1, "g2_spread": spread,
                     "g3_3arm_slsqp": rs, "g3_3arm_grid": rg},
           "standalone": {k: stand[k] for k in focus + peers},
           "rho_level": L.to_dict(), "blend": rows,
           "decode_err_corr": {"vit_best_vs_argmin_sg": r_vb_sg,
                               "vit_best_vs_argmin": r_vb_am},
           "five_arm": {"rmse": rboth, "w": np.round(wboth, 3).tolist()}}
    (ART / "blend_value.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ── 図 ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    ax = axes[0]
    M = L.loc[peers, focus].values
    im = ax.imshow(M, vmin=0.2, vmax=0.9, cmap="RdYlGn_r")
    ax.set_xticks(range(len(focus)), [f.replace("e284_", "") for f in focus],
                  rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(peers)), peers, fontsize=9)
    for i in range(len(peers)):
        for j in range(len(focus)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("ρ_level: 既存アーム(行) × exp284 候補(列)\n低いほど blend 価値大", fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]
    lbl = [r["add"].replace("e284_", "").replace("exp264_argmin", "exp264\n(v3.1 argmin)")
           for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["standalone"] for r in rows], 0.4, label="standalone RMSE", color="#adb5bd")
    ax.bar(x + 0.2, [r["with_rmse"] for r in rows], 0.4, label="3arm に足した後の blend RMSE",
           color="#1971c2")
    for i, r in enumerate(rows):
        ax.text(i + 0.2, r["with_rmse"] + 0.025, f"{r['with_rmse']:.4f}\nw={r['w_new']:.2f}",
                ha="center", fontsize=8)
        ax.text(i - 0.2, r["standalone"] + 0.025, f"{r['standalone']:.3f}", ha="center", fontsize=8)
    ax.axhline(rs, color="r", ls="--", lw=1, label=f"3arm base {rs:.4f}")
    ax.set_xticks(x, lbl, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("773 CV pooled RMSE (ft)")
    ax.set_ylim(6.3, 8.55)   # ★0 起点だと差が潰れるので関心領域に拡大
    ax.set_title("単体の改善は blend 利得に変わるか\n(★単体 −0.63 のうち blend に届くのは −0.15)",
                 fontsize=11)
    ax.legend(fontsize=8.5, loc="lower left", framealpha=0.95)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("exp284 — blend アームとしての価値", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EXP / "exp284_blend.png", dpi=140)
    plt.close(fig)
    print(f"\nwrote {ART/'blend_value.json'} / {EXP/'exp284_blend.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
