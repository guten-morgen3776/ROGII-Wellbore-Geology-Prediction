#!/usr/bin/env python3
"""CV6.10 D recipe: Track-B relative_core on gsn-ensemble only, then same 5-arm postprocess.

Arms (unchanged except gsn):
  C354 strict + gsn_ensemble' + warp(strict) + hmm + m2
  Winsor(κ=1.25) + held-fold convex + odd cubic

gsn' = Ridge(α=100) on [gsn_ensemble, Δpf_ancc, Δbeam_mean, Δcal_proj, Δnoc_proj]

protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
OUT = OOF / "cv610_gsne_trackb_relative_core_blend_geo5_20260802"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"
C354 = OOF / "cv609_strict_geo5_rebuild_20260729/D_354_strict_v2/c_model/oof/oof.npy"
GSNE = OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy"
# reuse prior TrackB gsn-ensemble if identical recipe
PRIOR_GSNE_TB = OOF / "arm_relative_core_direct_blend_geo5_20260802/gsn_ensemble_relative_core_oof.npy"
WARP = OOF / "cv609_strict_geo5_rebuild_20260729/warp_final_geo5_checkpoint_replay/oof_final_geo5_checkpoint_replay_d.npy"
HMM = OOF / "hmm_exp224/oof.npy"
M2 = OOF / "cv62_m2_bc_ablation_geo5_20260729/m2_nested/foldout.npy"
REF_CV610 = 6.101265172372747
KAPPA = 1.25
RIDGE_ALPHA = 100.0
CORE = ["pf_ancc_d", "beam_mean_d", "cal_proj_d", "noc_proj_d"]
INITIAL = np.array([0.4666, 0.4461, 0.0753, 0.0120, 0.0], np.float64)
NAMES = ["fg2_nupf_a2_m2", "gsn_ensemble_trackb", "warp", "hmm", "m2"]
PROTOCOL = "geo_kmeans_5fold + future_only_unknown_segment + private_safe"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, float)) else str(o))
        + "\n"
    )


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit_relative_core(base, path, y, folds, name="gsn_ensemble"):
    X = np.nan_to_num(
        np.column_stack([base] + [path[c] - base for c in CORE]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    pred = np.empty(len(y), dtype=np.float64)
    model_dir = OUT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    for held in range(5):
        tr = folds != held
        va = folds == held
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(X[tr], y[tr])
        pred[va] = model.predict(X[va])
        fr = rmse(pred[va], y[va])
        fold_rows.append({"fold": held, "rmse": fr, "n_rows": int(va.sum())})
        dump(model, model_dir / f"{name}_relative_core_fold{held}.joblib")
        print(f"[trackb] {name} fold={held} rmse={fr:.6f}", flush=True)
    return pred, fold_rows


def basis(v):
    return np.column_stack([v, v * np.abs(v), v**3])


def fit_cubic(v, truth):
    x = basis(v)
    scale = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 1e-12)
    coef, *_ = np.linalg.lstsq(x / scale, truth, rcond=None)
    return coef / scale


def winsorize(arms):
    median = np.median(arms, axis=0)
    spread = np.std(arms, axis=0)
    return np.clip(arms, median - KAPPA * spread, median + KAPPA * spread)


def profiled(weights, arms, truth):
    value = weights @ arms
    coef = fit_cubic(value, truth)
    pred = basis(value) @ coef
    residual = pred - truth
    derivative = coef[0] + 2 * coef[1] * np.abs(value) + 3 * coef[2] * value**2
    grad = 2 * np.mean(arms * (residual * derivative)[None, :], axis=1)
    return float(np.mean(residual**2)), grad


def solve_convex(gram):
    n = gram.shape[0]

    def obj(w):
        return float(w @ gram @ w), 2 * gram @ w

    best = None
    for start in (np.full(n, 1 / n), np.eye(n)[0], np.eye(n)[1]):
        res = minimize(
            obj,
            start,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 200},
        )
        if best is None or res.fun < best.fun:
            best = res
    w = np.maximum(best.x, 0)
    return w / w.sum()


def solve_profiled(arms, truth, starts):
    best = None
    n = arms.shape[0]
    for start in starts:
        res = minimize(
            lambda w: profiled(w, arms, truth),
            start,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 150},
        )
        if best is None or res.fun < best.fun:
            best = res
    if best is None or not best.success:
        raise RuntimeError("profiled solve failed")
    w = np.maximum(best.x, 0)
    return w / w.sum()


def postprocess(raw_arms, y, folds, names, initial):
    arms = winsorize(raw_arms)
    pred = np.empty_like(y)
    rows = []
    for held in range(5):
        valid = folds == held
        train = ~valid
        residual = arms[:, train] - y[train][None, :]
        convex = solve_convex((residual @ residual.T) / train.sum())
        weights = solve_profiled(arms[:, train], y[train], [initial, convex, np.full(len(names), 1 / len(names))])
        coef = fit_cubic(weights @ arms[:, train], y[train])
        pred[valid] = basis(weights @ arms[:, valid]) @ coef
        rows.append(
            {
                "held_fold": held,
                **{f"weight_{n}": float(w) for n, w in zip(names, weights)},
                "cubic_coef": coef.tolist(),
                "valid_rmse": rmse(pred[valid], y[valid]),
            }
        )
        print(f"[post] held={held} cv={rows[-1]['valid_rmse']:.6f} w={weights}", flush=True)
    formal = rmse(pred, y)
    full_w = solve_profiled(
        arms,
        y,
        [initial, np.mean([[r[f"weight_{n}"] for n in names] for r in rows], 0), np.full(len(names), 1 / len(names))],
    )
    full_c = fit_cubic(full_w @ arms, y)
    full_pred = basis(full_w @ arms) @ full_c
    return pred, formal, rows, full_w, full_c, rmse(full_pred, y)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    if sha256(FOLD_CSV) != EXPECTED_FOLD_SHA:
        raise RuntimeError("fold map sha mismatch")

    print("[load]", flush=True)
    df = pd.read_parquet(CANON, columns=["fold", "target"] + CORE)
    y = df["target"].to_numpy(np.float64)
    folds = df["fold"].to_numpy(np.int8)
    path = {c: df[c].to_numpy(np.float64) for c in CORE}

    c354 = np.load(C354).astype(np.float64)
    gsne = np.load(GSNE).astype(np.float64)
    warp = np.load(WARP).astype(np.float64)
    hmm = np.load(HMM).astype(np.float64)
    m2 = np.load(M2).astype(np.float64)
    for name, arr in [("c354", c354), ("gsne", gsne), ("warp", warp), ("hmm", hmm), ("m2", m2)]:
        if len(arr) != len(y) or not np.isfinite(arr).all():
            raise RuntimeError(name)

    print(f"[base] gsne={rmse(gsne, y):.6f} c354={rmse(c354, y):.6f}", flush=True)

    if PRIOR_GSNE_TB.exists():
        gsne_tb = np.load(PRIOR_GSNE_TB).astype(np.float64)
        # verify it matches refitting (quick check length); still report as reuse
        mode = f"reuse:{PRIOR_GSNE_TB}"
        fold_rows = []
        print(f"[trackb] reuse prior gsn-ensemble relative_core", flush=True)
    else:
        gsne_tb, fold_rows = fit_relative_core(gsne, path, y, folds)
        mode = "fit_relative_core_ridge100"

    # always refit to save models in this OUT (ensures reproducibility here)
    if mode.startswith("reuse"):
        gsne_tb2, fold_rows = fit_relative_core(gsne, path, y, folds)
        if not np.allclose(gsne_tb, gsne_tb2, atol=1e-4, rtol=0):
            print("[warn] prior TrackB differs; using freshly fitted", flush=True)
            gsne_tb = gsne_tb2
            mode = "fit_relative_core_ridge100 (prior mismatch)"
        else:
            gsne_tb = gsne_tb2  # prefer this OUT's fit
            mode = "fit_relative_core_ridge100 (matches prior)"

    gsne_tb_rmse = rmse(gsne_tb, y)
    print(f"[trackb] gsne'={gsne_tb_rmse:.6f} Δ={gsne_tb_rmse - rmse(gsne, y):+.6f} ({mode})", flush=True)
    np.save(OUT / "gsn_ensemble_base.npy", gsne.astype(np.float32))
    np.save(OUT / "gsn_ensemble_relative_core_oof.npy", gsne_tb.astype(np.float32))

    print("[sanity] original CV6.10 D", flush=True)
    raw0 = np.vstack([c354, gsne, warp, hmm, m2])
    _, formal0, _, _, _, _ = postprocess(
        raw0, y, folds, ["fg2_nupf_a2_m2", "gsn_ensemble", "warp", "hmm", "m2"], INITIAL
    )
    print(f"[sanity] formal={formal0:.9f} ref={REF_CV610:.9f} Δ={formal0 - REF_CV610:+.6e}", flush=True)

    print("[post] CV6.10 D with TrackB gsn-ensemble", flush=True)
    raw = np.vstack([c354, gsne_tb, warp, hmm, m2])
    pred, formal, rows, full_w, full_c, full_rmse = postprocess(raw, y, folds, NAMES, INITIAL)
    np.save(OUT / "joint_weight_cubic_outer_oof.npy", pred.astype(np.float32))
    pd.DataFrame(rows).to_csv(OUT / "fold_weights.csv", index=False)

    summary = {
        "protocol": PROTOCOL,
        "method": "TrackB relative_core on gsn-ensemble only; CV6.10 D otherwise unchanged",
        "gsn_ensemble_base": str(GSNE),
        "gsn_ensemble_base_rmse": rmse(gsne, y),
        "gsn_ensemble_trackb_rmse": gsne_tb_rmse,
        "gsn_ensemble_trackb_delta": gsne_tb_rmse - rmse(gsne, y),
        "gsn_trackb_folds": fold_rows,
        "gsn_trackb_mode": mode,
        "unchanged_arms": {
            "fg2_nupf_a2_m2": str(C354),
            "warp": str(WARP),
            "hmm": str(HMM),
            "m2": str(M2),
        },
        "sanity_reproduce_cv610_formal": formal0,
        "ref_cv610_strict_d": REF_CV610,
        "formal_outer_rmse": formal,
        "delta_vs_cv610": formal - REF_CV610,
        "fullfit_diagnostic_rmse": full_rmse,
        "fullfit_weights": {n: float(w) for n, w in zip(NAMES, full_w)},
        "fullfit_cubic": full_c.tolist(),
        "fold_rows": rows,
        "standalone_rmse": {
            "fg2_nupf_a2_m2": rmse(c354, y),
            "gsn_ensemble_trackb": gsne_tb_rmse,
            "warp": rmse(warp, y),
            "hmm": rmse(hmm, y),
            "m2": rmse(m2, y),
        },
        "elapsed_s": time.time() - t0,
    }
    write_json(OUT / "SUMMARY.json", summary)
    (OUT / "RETRO.md").write_text(
        "\n".join(
            [
                "# CV6.10 + TrackB gsn-ensemble only",
                "",
                f"- protocol: `{PROTOCOL}`",
                f"- gsn-ensemble: {rmse(gsne, y):.6f} → **{gsne_tb_rmse:.6f}**",
                f"- sanity CV6.10: {formal0:.9f}",
                f"- **formal CV: {formal:.6f}** (Δ vs CV6.10 {formal - REF_CV610:+.6f})",
            ]
        )
        + "\n"
    )
    print("=== FINAL ===", flush=True)
    print(
        json.dumps(
            {
                "gsne_base_rmse": summary["gsn_ensemble_base_rmse"],
                "gsne_trackb_rmse": gsne_tb_rmse,
                "sanity_reproduce_cv610": formal0,
                "formal_outer_rmse": formal,
                "delta_vs_cv610": formal - REF_CV610,
                "fullfit_diagnostic_rmse": full_rmse,
                "fullfit_weights": summary["fullfit_weights"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
