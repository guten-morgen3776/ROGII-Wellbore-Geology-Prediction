#!/usr/bin/env python3
"""exp294 STEP5 — L3 ラダー(README §6-2)。スタッカ列をアームとして線形層に戻す.

F-A  5アーム + スタッカ1本      ★主処置(ユーザ設計)
F-B  [base ブレンド, スタッカ]   ★ユーザの字義どおりの2本合成
F-C  5アーム + Ridge + LGBM 系スタッカ
F-D  5アーム + Gr(残差)スタッカ  ← F-A と同形だが個別に記録

C(cheap)= 長さ n の列をそのままアームに。N(nested)= outer fold ごとに列を差し替え。

出力: artifacts/blend294.json
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
from common294 import (ARM_NAMES, ART, EXPECT_BASE, N_FOLD, level_swing,  # noqa: E402
                       load_arms, rho_level, rmse, run_blend_nested, well_bootstrap)


def load_stack(cid, mode, seed, n):
    fn = ART / f"stack_{cid}_{mode}_s{seed}.npy"
    if not fn.exists():
        return None
    v = np.load(fn).astype(np.float64)
    return [v] * N_FOLD if mode == "C" else [v[k] for k in range(N_FOLD)]


def held_view(sbf, fold, n):
    out = np.empty(n)
    for k in range(N_FOLD):
        out[fold == k] = sbf[k][fold == k]
    return out


def simplex_grid(n, step):
    m = int(round(1.0 / step))
    for cut in combinations(range(m + n - 1), n - 1):
        prev, w = -1, []
        for c in cut:
            w.append(c - prev - 1)
            prev = c
        w.append(m + n - 2 - prev)
        yield np.asarray(w, np.float64) / m


def grid_vs_slsqp(A, t, step=0.02):
    res = A - t[None, :]
    C = (res @ res.T) / A.shape[1]
    n = C.shape[0]
    r = minimize(lambda w: float(w @ C @ w), np.full(n, 1.0 / n), jac=lambda w: 2.0 * C @ w,
                 method="SLSQP", bounds=[(0.0, 1.0)] * n,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                              "jac": lambda w: np.ones(n)}, options={"maxiter": 1000, "ftol": 1e-14})
    W = np.array(list(simplex_grid(n, step)))
    mse = np.einsum("ij,jk,ik->i", W, C, W)
    i = int(np.argmin(mse))
    return {"n_grid": int(len(W)), "step": step, "slsqp": r.x.tolist(), "grid": W[i].tolist(),
            "mse_slsqp": float(r.fun), "mse_grid": float(mse[i]),
            "rel_mse_gap": float(abs(r.fun - mse[i]) / mse[i]),
            "absdiff": float(np.max(np.abs(r.x - W[i])))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="blend294.json")
    ap.add_argument("--tag", default="")
    ap.add_argument("--modes", default="C,N")
    ap.add_argument("--seedsel", default="all", help="all | main(=s42/s0 と smean のみ)")
    a = ap.parse_args()

    arms, t, fold, wells, code = load_arms()
    n, nw = len(t), int(code.max()) + 1
    base = np.load(ART / "oof_base_v5.npy")
    cols = [arms[k] for k in ARM_NAMES]
    have = json.loads((ART / "stack294_cols.json").read_text())
    out = {"ladder": {}, "checks": {}, "base": {"cv": rmse(base, t)}}

    def record(key, arm_cols, names, sbf, ref=base):
        r, p = run_blend_nested(arm_cols, sbf, t, fold)
        w = np.round(r["mean_weights"], 4).tolist()
        out["ladder"][key] = {"arms": names, "cv": r["cv"], "delta_base": r["cv"] - EXPECT_BASE,
                              "fold_rmse": r["fold_rmse"], "weights": dict(zip(names, w)),
                              "held_weights": r["held_weights"],
                              **level_swing(p, t, code, nw),
                              "boot_vs_base": well_bootstrap(p, ref, t, code)}
        b = out["ladder"][key]
        print(f"[{key:22s}] CV={b['cv']:.4f} (Δ{b['delta_base']:+.4f}) "
              f"w_stack={w[-1] if sbf is not None else 0:.3f} "
              f"P(改善)={b['boot_vs_base']['p_improve']:.3f}", flush=True)
        return p

    # ---- V5(base 再現)
    record("V5_base", cols, ARM_NAMES, None)
    assert abs(out["ladder"]["V5_base"]["cv"] - EXPECT_BASE) < 2e-3

    # ---- F-A: 全スタッカ × mode × seed
    keys = sorted({k.split("|")[0] for k in have})
    order = ["R_x0", "R_x1", "R_x3", "G_x0", "G_x2", "G_x3", "Gr_x0", "Gr_x3", "L_x3"]
    keys = [k for k in order if k in keys]
    stack_std = {}
    MODES = tuple(a.modes.split(","))
    for cid in keys:
        for mode in MODES:
            seeds = sorted({int(k.split("|s")[1]) for k in have
                            if k.startswith(cid + "|") and f"|{mode}|" in k})
            use = seeds if a.seedsel == "all" else [s for s in seeds if s in (42, 0)]
            for seed in use:
                sbf = load_stack(cid, mode, seed, n)
                if sbf is None:
                    continue
                h = held_view(sbf, fold, n)
                stack_std[f"{cid}|{mode}|s{seed}"] = {
                    "standalone": rmse(h, t), "rho_level_vs_base": rho_level(h, base, t, code, nw),
                    **level_swing(h, t, code, nw)}
                record(f"FA|{cid}|{mode}|s{seed}", cols, ARM_NAMES + [cid], sbf)
            # seed 平均(G/Gr/L のみ)
            if len(seeds) > 1:
                mats = [np.load(ART / f"stack_{cid}_{mode}_s{s}.npy").astype(np.float64)
                        for s in seeds]
                mean = np.mean(mats, axis=0)
                sbf = [mean] * N_FOLD if mode == "C" else [mean[k] for k in range(N_FOLD)]
                h = held_view(sbf, fold, n)
                stack_std[f"{cid}|{mode}|smean"] = {
                    "standalone": rmse(h, t), "rho_level_vs_base": rho_level(h, base, t, code, nw),
                    **level_swing(h, t, code, nw)}
                record(f"FA|{cid}|{mode}|smean", cols, ARM_NAMES + [cid], sbf)
    out["stack_standalone"] = stack_std

    # ---- 最良スタッカ(N, held CV ベース)を選ぶ
    nested_tag = MODES[-1]
    fa = {k: v for k, v in out["ladder"].items()
          if k.startswith("FA|") and f"|{nested_tag}|" in k}
    best_key = min(fa, key=lambda k: fa[k]["cv"])
    bid, bmode, bseed = best_key.split("|")[1:]
    out["best_stack"] = {"key": best_key, "cv": fa[best_key]["cv"]}
    print(f"\n[best F-A] {best_key} = {fa[best_key]['cv']:.4f}", flush=True)

    def get(cid, mode, seed):
        if seed == "smean":
            seeds = sorted({int(k.split("|s")[1]) for k in have
                            if k.startswith(cid + "|") and f"|{mode}|" in k})
            m = np.mean([np.load(ART / f"stack_{cid}_{mode}_s{s}.npy").astype(np.float64)
                         for s in seeds], axis=0)
        else:
            m = np.load(ART / f"stack_{cid}_{mode}_s{seed.lstrip('s')}.npy").astype(np.float64)
        return [m] * N_FOLD if mode == "C" else [m[k] for k in range(N_FOLD)]

    bsbf = get(bid, bmode, bseed)

    # ---- F-B: [base, スタッカ] の2本
    record(f"FB|{bid}|{bmode}|{bseed}", [base], ["base_blend"], bsbf)

    # ---- F-D: Gr 系(あれば)
    for cid in ("Gr_x3", "Gr_x0"):
        if any(k.startswith(f"{cid}|{nested_tag}|") for k in have):
            record(f"FD|{cid}|{nested_tag}|smean", cols, ARM_NAMES + [cid],
                   get(cid, nested_tag, "smean"))

    # ---- F-C: 5アーム + Ridge + LGBM 系(2本のスタッカ)
    if any(k.startswith(f"R_x3|{nested_tag}|") for k in have) and bid.startswith(("G", "L")):
        rx = held_view(get("R_x3", nested_tag, "s0"), fold, n)
        record(f"FC|R_x3+{bid}", cols + [rx], ARM_NAMES + ["R_x3", bid], bsbf)
        out["checks"]["FC_note"] = "R_x3 は held view(N)を固定列として渡した近似"

    # ---- G4 グリッド×SLSQP(F-A best の 6アーム、held fold 0 の列で代表)
    A6 = np.vstack(cols + [bsbf[0]])
    gc = grid_vs_slsqp(A6, t, step=0.02)
    out["checks"]["G4_grid_vs_slsqp"] = gc
    print(f"[G4] mse slsqp/grid = {gc['mse_slsqp']:.6f}/{gc['mse_grid']:.6f} "
          f"(相対差 {gc['rel_mse_gap']:.2e})", flush=True)
    assert gc["mse_slsqp"] <= gc["mse_grid"] + 1e-9 and gc["rel_mse_gap"] < 1e-3, f"G4 失敗: {gc}"

    # ---- G5 重み和
    for k, v in out["ladder"].items():
        for w in v["held_weights"]:
            w = np.asarray(w)
            assert abs(w.sum() - 1) < 1e-8 and (w >= -1e-12).all(), f"G5 失敗 {k}: {w}"
    out["checks"]["G5_weights_ok"] = True

    # ---- G7 F-B ≦ F-A(自由度の包含)
    fb = out["ladder"][f"FB|{bid}|{bmode}|{bseed}"]["cv"]
    out["checks"]["G7_FB_ge_FA"] = {"FA": fa[best_key]["cv"], "FB": fb,
                                    "ok": bool(fb >= fa[best_key]["cv"] - 2e-3)}
    print(f"[G7] F-B({fb:.4f}) ≧ F-A({fa[best_key]['cv']:.4f}) : "
          f"{out['checks']['G7_FB_ge_FA']['ok']}", flush=True)

    # ---- seed σ(F-A の CV を seed 間で)
    sig = {}
    for cid in keys:
        for mode in MODES:
            cvs = [v["cv"] for k, v in out["ladder"].items()
                   if k.startswith(f"FA|{cid}|{mode}|s") and not k.endswith("smean")]
            if len(cvs) > 1:
                sig[f"{cid}|{mode}"] = {"cvs": cvs, "sd": float(np.std(cvs, ddof=1))}
    out["checks"]["seed_sigma"] = sig

    # ---- C − N の楽観量
    opt = {}
    for cid in keys:
        for s in ("s42", "s43", "s44", "s0", "smean"):
            kc, kn = f"FA|{cid}|{MODES[0]}|{s}", f"FA|{cid}|{nested_tag}|{s}"
            if kc in out["ladder"] and kn in out["ladder"]:
                opt[f"{cid}|{s}"] = {"C": out["ladder"][kc]["cv"], "N": out["ladder"][kn]["cv"],
                                     "optimism": out["ladder"][kn]["cv"] - out["ladder"][kc]["cv"]}
    out["checks"]["cheap_minus_nested"] = opt

    (ART / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART/a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
