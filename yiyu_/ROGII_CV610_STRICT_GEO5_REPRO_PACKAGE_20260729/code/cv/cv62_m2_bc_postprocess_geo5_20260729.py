#!/usr/bin/env python3
"""Run CV6.2 Winsor + joint weight/odd-cubic postprocess for B and C."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from blend_sweep_stride1086_5arm_geo5 import metrics, solve_convex


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
REPRO = ROOT / "experiments/repro_1086"
EXP = OOF / "cv62_m2_bc_ablation_geo5_20260729"
CANONICAL = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"
BASELINE = OOF / "exp279_nou_gsnensemble_weight_sweep_geo5_20260728_v2/joint_weight_and_cubic_outer_crossfit.npy"
GSNE = OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy"
WARP = OOF / "OOF_exp265/warp_d.npy"
HMM = OOF / "OOF_exp265/hmm_d.npy"
FG2 = OOF / "full249_fg2_nestedupf_a2_geo5_20260726/FG2_NUPF_A2/oof/oof.npy"
M2 = EXP / "m2_nested/foldout.npy"
C_OOF = EXP / "c_model/oof/oof.npy"
KAPPA = 1.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def assemble_c_oof() -> None:
    if C_OOF.exists():
        return
    canonical = pd.read_parquet(CANONICAL, columns=["id", "well", "target", "fold"])
    id_to_pos = pd.Series(
        np.arange(len(canonical), dtype=np.int64), index=canonical.id.astype(str).to_numpy()
    )
    prediction = np.full(len(canonical), np.nan, dtype=np.float32)
    fold_rows = []
    for fold in range(5):
        path = EXP / f"c_model/fold_{fold}/FG2_NUPF_A2_M2/oof_fold{fold}.parquet"
        part = pd.read_parquet(path)
        pos = id_to_pos.reindex(part.id.astype(str)).to_numpy()
        if np.any(pd.isna(pos)) or not np.all(canonical.fold.to_numpy()[pos.astype(int)] == fold):
            raise RuntimeError(f"C fold{fold}: canonical alignment failed")
        truth = canonical.target.to_numpy()[pos.astype(int)]
        if not np.allclose(truth, part.target.to_numpy(), atol=1e-5, rtol=0):
            raise RuntimeError(f"C fold{fold}: target alignment failed")
        prediction[pos.astype(int)] = part.pred.to_numpy(np.float32)
        fold_rows.append({
            "fold": fold,
            "rows": len(part),
            "rmse": float(np.sqrt(np.mean((part.pred.to_numpy() - part.target.to_numpy()) ** 2))),
        })
    if not np.isfinite(prediction).all():
        raise RuntimeError("C OOF is incomplete")
    C_OOF.parent.mkdir(parents=True, exist_ok=True)
    np.save(C_OOF, prediction)
    summary = {
        "variant": "FG2_NUPF_A2_M2",
        "features": 354,
        "rows": len(prediction),
        "folds": fold_rows,
        "rmse": float(np.sqrt(np.mean((prediction - canonical.target.to_numpy()) ** 2))),
        "oof": str(C_OOF),
        "oof_sha256": sha256(C_OOF),
        "private_safe": True,
        "target_oof": True,
    }
    (C_OOF.parent / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")


def basis(v: np.ndarray) -> np.ndarray:
    return np.column_stack([v, v * np.abs(v), v**3])


def fit_cubic(v: np.ndarray, truth: np.ndarray) -> np.ndarray:
    x = basis(v)
    scale = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 1e-12)
    coef, *_ = np.linalg.lstsq(x / scale, truth, rcond=None)
    return coef / scale


def winsorize(arms: np.ndarray) -> np.ndarray:
    median = np.median(arms, axis=0)
    spread = np.std(arms, axis=0)
    return np.clip(arms, median - KAPPA * spread, median + KAPPA * spread)


def profiled(weights: np.ndarray, arms: np.ndarray, truth: np.ndarray):
    value = weights @ arms
    coef = fit_cubic(value, truth)
    pred = basis(value) @ coef
    residual = pred - truth
    derivative = coef[0] + 2 * coef[1] * np.abs(value) + 3 * coef[2] * value**2
    grad = 2 * np.mean(arms * (residual * derivative)[None, :], axis=1)
    return float(np.mean(residual**2)), grad


def solve_profiled(arms: np.ndarray, truth: np.ndarray, starts: list[np.ndarray]):
    best = None
    audits = []
    n = arms.shape[0]
    for start in starts:
        result = minimize(
            lambda w: profiled(w, arms, truth), start, method="SLSQP", jac=True,
            bounds=[(0.0, 1.0)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                         "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 150},
        )
        audits.append({"success": bool(result.success), "mse": float(result.fun),
                       "iterations": int(result.nit), "message": str(result.message)})
        if best is None or result.fun < best.fun:
            best = result
    if best is None or not best.success:
        raise RuntimeError(f"profiled solve failed: {audits}")
    weights = np.maximum(best.x, 0)
    return weights / weights.sum(), audits


def run_variant(name: str, names: list[str], paths: list[Path], initial: np.ndarray,
                truth: np.ndarray, wells: np.ndarray, folds: np.ndarray) -> dict:
    out = EXP / name
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    raw = np.vstack([np.load(path).astype(np.float64) for path in paths])
    if raw.shape != (len(names), len(truth)) or not np.isfinite(raw).all():
        raise RuntimeError(f"{name}: arm alignment/finite gate failed")
    arms = winsorize(raw)
    prediction = np.empty_like(truth)
    rows = []
    for held in range(5):
        valid = folds == held
        train = ~valid
        residual = arms[:, train] - truth[train][None, :]
        convex = solve_convex((residual @ residual.T) / train.sum())
        weights, audit = solve_profiled(
            arms[:, train], truth[train], [initial, convex, np.full(len(names), 1 / len(names))]
        )
        coef = fit_cubic(weights @ arms[:, train], truth[train])
        prediction[valid] = basis(weights @ arms[:, valid]) @ coef
        rows.append({
            "held_fold": held,
            **{f"weight_{n}": float(w) for n, w in zip(names, weights)},
            "cubic_coef": coef.tolist(),
            "valid_rmse": float(np.sqrt(np.mean((prediction[valid] - truth[valid]) ** 2))),
            "optimizer": audit,
        })
        print(f"[{name}] held={held} cv={rows[-1]['valid_rmse']:.6f} weights={weights}", flush=True)

    full_weights, full_audit = solve_profiled(
        arms, truth, [initial, np.mean([[r[f"weight_{n}"] for n in names] for r in rows], axis=0),
                      np.full(len(names), 1 / len(names))]
    )
    full_coef = fit_cubic(full_weights @ arms, truth)
    full_pred = basis(full_weights @ arms) @ full_coef
    mean_weights = np.mean([[r[f"weight_{n}"] for n in names] for r in rows], axis=0)
    mean_pred = np.empty_like(truth)
    mean_coefs = []
    for held in range(5):
        train = folds != held
        valid = ~train
        coef = fit_cubic(mean_weights @ arms[:, train], truth[train])
        mean_coefs.append({"held_fold": held, "cubic_coef": coef.tolist()})
        mean_pred[valid] = basis(mean_weights @ arms[:, valid]) @ coef

    np.save(out / "joint_weight_cubic_outer_oof.npy", prediction.astype(np.float32))
    np.save(out / "fullfit_diagnostic_oof.npy", full_pred.astype(np.float32))
    np.save(out / "meanweight_cubic_crossfit_oof.npy", mean_pred.astype(np.float32))
    pd.DataFrame([{k: v for k, v in row.items() if k != "optimizer"} for row in rows]).to_csv(
        out / "fold_weights.csv", index=False
    )
    summary = {
        "variant": name,
        "protocol": "per-row Winsor 1.25 sigma; held-fold joint weights and odd cubic; no U",
        "fold_csv": str(FOLD_CSV),
        "fold_sha256": sha256(FOLD_CSV),
        "arms": {n: {"path": str(p), "sha256": sha256(p)} for n, p in zip(names, paths)},
        "clip_rates": dict(zip(names, np.mean(arms != raw, axis=1).tolist())),
        "formal_outer": {"metrics": metrics(prediction, truth, wells, folds), "folds": rows,
                         "oof": str(out / "joint_weight_cubic_outer_oof.npy")},
        "fullfit_diagnostic": {"weights": dict(zip(names, full_weights.tolist())),
                               "cubic_coef": full_coef.tolist(),
                               "metrics": metrics(full_pred, truth, wells, folds),
                               "optimizer": full_audit},
        "meanweight_diagnostic": {"weights": dict(zip(names, mean_weights.tolist())),
                                  "outer_cubic_coefs": mean_coefs,
                                  "metrics": metrics(mean_pred, truth, wells, folds)},
        "private_safe": True,
        "target_oof": True,
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    global EXP, GSNE, WARP, HMM, M2, C_OOF
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["b", "c", "d", "both", "report"], default="both")
    parser.add_argument("--exp-root", type=Path, default=EXP)
    parser.add_argument("--gsn", type=Path, default=GSNE)
    parser.add_argument("--warp", type=Path, default=WARP)
    parser.add_argument("--hmm", type=Path, default=HMM)
    parser.add_argument("--m2", type=Path, default=M2)
    parser.add_argument("--c-oof", type=Path, default=None)
    args = parser.parse_args()
    EXP = args.exp_root
    GSNE = args.gsn
    WARP = args.warp
    HMM = args.hmm
    M2 = args.m2
    C_OOF = args.c_oof or (EXP / "c_model/oof/oof.npy")
    truth = np.load(REPRO / "truth.npy").astype(np.float64)
    wells = np.load(REPRO / "wells.npy", allow_pickle=True).astype(str)
    folds = np.load(REPRO / "folds.npy").astype(np.int8)
    if sha256(FOLD_CSV) != EXPECTED_FOLD_SHA:
        raise RuntimeError("canonical Geo5 checksum mismatch")
    canonical = pd.read_parquet(CANONICAL, columns=["well", "target", "fold"])
    if (
        len(canonical) != len(truth)
        or not np.array_equal(canonical.well.astype(str).to_numpy(), wells)
        or not np.array_equal(canonical.fold.to_numpy(np.int8), folds)
        or not np.allclose(canonical.target.to_numpy(np.float64), truth, atol=1e-3, rtol=0)
    ):
        raise RuntimeError("canonical truth/well/fold alignment failure")
    baseline = np.load(BASELINE).astype(np.float64)
    summaries = {}
    if args.variant in ("b", "both"):
        summaries["B"] = run_variant(
            "B_m2_direct", ["fg2_nupf_a2", "gsn_ensemble", "warp", "hmm", "m2"],
            [FG2, GSNE, WARP, HMM, M2], np.array([0.437, 0.461, 0.086, 0.016, 0.0]),
            truth, wells, folds,
        )
    if args.variant in ("c", "both"):
        assemble_c_oof()
        summaries["C"] = run_variant(
            "C_m2_feature", ["fg2_nupf_a2_m2", "gsn_ensemble", "warp", "hmm"],
            [C_OOF, GSNE, WARP, HMM], np.array([0.437, 0.461, 0.086, 0.016]),
            truth, wells, folds,
        )
    if args.variant == "d":
        assemble_c_oof()
        summaries["D"] = run_variant(
            "D_m2_feature_and_direct",
            ["fg2_nupf_a2_m2", "gsn_ensemble", "warp", "hmm", "m2"],
            [C_OOF, GSNE, WARP, HMM, M2],
            np.array([0.4666, 0.4461, 0.0753, 0.0120, 0.0]),
            truth, wells, folds,
        )
    variants = {}
    for key, directory in (
        ("B", "B_m2_direct"),
        ("C", "C_m2_feature"),
        ("D", "D_m2_feature_and_direct"),
    ):
        path = EXP / directory / "SUMMARY.json"
        if path.exists():
            variants[key] = json.loads(path.read_text())["formal_outer"]["metrics"]
    codes, unique_wells = pd.factorize(wells, sort=False)
    counts = np.bincount(codes)
    baseline_well = np.sqrt(np.bincount(codes, weights=(baseline - truth) ** 2) / counts)
    ranks = pd.Series(baseline_well).rank(method="first")
    buckets = pd.qcut(ranks, 5, labels=False).to_numpy(np.int8) + 1
    diagnostics = {}
    rng = np.random.default_rng(20260729)
    for key, directory in (
        ("B", "B_m2_direct"),
        ("C", "C_m2_feature"),
        ("D", "D_m2_feature_and_direct"),
    ):
        path = EXP / directory / "joint_weight_cubic_outer_oof.npy"
        if not path.exists():
            continue
        pred = np.load(path).astype(np.float64)
        well_sse = np.bincount(codes, weights=(pred - truth) ** 2)
        well_rmse = np.sqrt(well_sse / counts)
        boot = []
        baseline_sse = np.bincount(codes, weights=(baseline - truth) ** 2)
        for _ in range(10000):
            sample = rng.integers(0, len(unique_wells), len(unique_wells))
            denom = counts[sample].sum()
            boot.append(
                np.sqrt(well_sse[sample].sum() / denom)
                - np.sqrt(baseline_sse[sample].sum() / denom)
            )
        diagnostics[key] = {
            "delta_vs_baseline": float(np.sqrt(np.mean((pred - truth) ** 2))
                                       - np.sqrt(np.mean((baseline - truth) ** 2))),
            "improved_wells": int(np.sum(well_rmse < baseline_well)),
            "worsened_wells": int(np.sum(well_rmse >= baseline_well)),
            "prediction_correlation": float(np.corrcoef(pred, baseline)[0, 1]),
            "residual_correlation": float(np.corrcoef(pred - truth, baseline - truth)[0, 1]),
            "bootstrap_delta_p05_p50_p95": np.quantile(boot, [0.05, 0.5, 0.95]).tolist(),
            "bootstrap_p_improve": float(np.mean(np.asarray(boot) < 0)),
            "bucket_rmse": {
                f"Q{q}": float(np.sqrt(np.mean((pred[buckets[codes] == q]
                                                - truth[buckets[codes] == q]) ** 2)))
                for q in range(1, 6)
            },
        }

    c_direct = None
    if C_OOF.exists():
        c_pred = np.load(C_OOF).astype(np.float64)
        c_direct = metrics(c_pred, truth, wells, folds)
    importance = None
    feature_list_path = EXP / "c_model/fold_0/SUMMARY.json"
    if feature_list_path.exists():
        m2_features = json.loads(feature_list_path.read_text())["m2_features"]
        parts = []
        for fold in range(5):
            parts.append(pd.read_csv(
                EXP / f"c_model/fold_{fold}/FG2_NUPF_A2_M2/feature_importance.csv"
            ))
        table = pd.concat(parts).groupby("feature", as_index=False)[["gain", "split"]].sum()
        selected = table[table.feature.isin(m2_features)].sort_values("gain", ascending=False)
        importance = {
            "m2_feature_count": len(selected),
            "gain_share": float(selected.gain.sum() / table.gain.sum()),
            "split_share": float(selected.split.sum() / table.split.sum()),
            "top_features": selected.head(12).to_dict("records"),
        }
    report = {
        "experiment": "CV6.2-preserving M2 B/C ablation",
        "baseline_cv": float(np.sqrt(np.mean((baseline - truth) ** 2))),
        "variants": variants,
        "diagnostics": diagnostics,
        "c_direct": c_direct,
        "c_m2_feature_importance": importance,
    }
    (EXP / "BC_SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
