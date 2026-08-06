#!/usr/bin/env python3
"""Direct continuous synthesis of GSN and observable path arms.

Every hidden row receives a regression prediction from path values already
available at inference time.  There is no candidate ranking or target-based
candidate selection.  The q variants let the continuous weights change with
normalized hidden depth.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
BASE = OOF / "OOF_exp265/gsn_d.npy"
OUT = OOF / "gsn_direct_path_synthesis_geo5_20260802"

CORE = ["pf_ancc_d", "beam_mean_d", "cal_proj_d", "noc_proj_d"]
EXTRA = ["beam_med_d", "ext_200", "ext_50", "sc_ens_d"]


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n")


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def load_data():
    cols = ["id", "well", "fold", "target", "frac"] + CORE + EXTRA
    df = pd.read_parquet(CANON, columns=cols)
    base = np.load(BASE).astype(np.float64).reshape(-1)
    if len(df) != len(base) or not df["id"].is_unique:
        raise RuntimeError("canonical/base alignment failed")
    if not np.isfinite(df[CORE + EXTRA].to_numpy(float)).all():
        raise RuntimeError("path arms contain non-finite values")

    groups = []
    wells = df["well"].astype(str).to_numpy()
    start = 0
    for i in range(1, len(df)):
        if wells[i] != wells[i - 1]:
            groups.append((wells[start], start, i))
            start = i
    groups.append((wells[start], start, len(df)))
    if len(groups) != df["well"].nunique():
        raise RuntimeError("canonical rows are not contiguous by well")
    q = np.empty(len(df), dtype=np.float64)
    for _, lo, hi in groups:
        q[lo:hi] = np.linspace(0.0, 1.0, hi - lo, dtype=np.float64)
    return df, base, q, groups


def make_designs(df: pd.DataFrame, base: np.ndarray, q: np.ndarray) -> dict[str, tuple[np.ndarray, list[str]]]:
    arm_arrays = {"gsn": base}
    arm_arrays.update({c: df[c].to_numpy(np.float64) for c in CORE + EXTRA})
    core = ["gsn"] + CORE
    all_arms = ["gsn"] + CORE + EXTRA
    designs: dict[str, tuple[np.ndarray, list[str]]] = {}

    def stack(names):
        return np.column_stack([arm_arrays[n] for n in names]), names

    designs["fixed_core"] = stack(core)
    designs["fixed_all"] = stack(all_arms)

    def relative(names, with_q=False):
        cols = [base]
        labels = ["gsn"]
        for n in names:
            d = arm_arrays[n] - base
            cols.append(d)
            labels.append(f"delta_{n}")
            if with_q:
                cols.append(d * q)
                labels.append(f"delta_{n}_x_q")
                cols.append(d * q * (1.0 - q))
                labels.append(f"delta_{n}_x_curv")
        if with_q:
            cols += [q, q * (1.0 - q)]
            labels += ["q", "q_curv"]
        return np.column_stack(cols), labels

    designs["relative_core"] = relative(CORE)
    designs["relative_core_q"] = relative(CORE, with_q=True)
    designs["relative_all_q"] = relative(CORE + EXTRA, with_q=True)
    return designs


def fit_oof(X: np.ndarray, y: np.ndarray, folds: np.ndarray, name: str) -> tuple[np.ndarray, list[dict]]:
    pred = np.empty(len(y), dtype=np.float64)
    rows = []
    for held in range(5):
        tr = folds != held
        va = folds == held
        model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        model.fit(X[tr], y[tr])
        pred[va] = model.predict(X[va])
        fold_rmse = rmse(pred[va], y[va])
        rows.append({"fold": held, "rmse": fold_rmse, "n_rows": int(va.sum())})
        dump(model, OUT / "models" / f"{name}_fold{held}.joblib")
        print(f"  {name} fold={held} rmse={fold_rmse:.6f}", flush=True)
    return pred, rows


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    print("[load] canonical path arms", flush=True)
    df, base, q, groups = load_data()
    y = df["target"].to_numpy(np.float64)
    folds = df["fold"].to_numpy(np.int8)
    print(f"[load] rows={len(y)} wells={len(groups)} gsn={rmse(base, y):.6f}", flush=True)
    designs = make_designs(df, base, q)
    results = [{"name": "gsn_base", "rmse": rmse(base, y), "folds": []}]
    outputs = {"gsn_base": base.astype(np.float32)}
    individual = [{"name": "gsn", "rmse": rmse(base, y)}]
    for n in CORE + EXTRA:
        a = df[n].to_numpy(np.float64)
        individual.append({"name": n, "rmse": rmse(a, y), "residual_corr_vs_gsn": float(np.corrcoef(a - y, base - y)[0, 1])})
    pd.DataFrame(individual).to_csv(OUT / "individual_metrics.csv", index=False)

    for name, (X, labels) in designs.items():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"[fit] {name} features={len(labels)}", flush=True)
        pred, fold_rows = fit_oof(X, y, folds, name)
        r = rmse(pred, y)
        result = {
            "name": name,
            "rmse": r,
            "delta_vs_gsn": r - results[0]["rmse"],
            "residual_corr_vs_gsn": float(np.corrcoef(pred - y, base - y)[0, 1]),
            "feature_count": len(labels),
            "features": labels,
            "folds": fold_rows,
        }
        results.append(result)
        outputs[name] = pred.astype(np.float32)
        np.save(OUT / f"{name}_oof.npy", pred.astype(np.float32))
        print(f"  {name}: {r:.6f} delta={r - results[0]['rmse']:+.6f}", flush=True)

    rows = []
    for result in results:
        p = outputs[result["name"]].astype(np.float64)
        row = {k: v for k, v in result.items() if k not in {"folds", "features"}}
        row["mean_move_vs_gsn"] = float(np.mean(p - base))
        rows.append(row)
    pd.DataFrame(rows).sort_values("rmse").to_csv(OUT / "metrics.csv", index=False)
    best = min(results, key=lambda x: x["rmse"])
    np.save(OUT / "best_oof.npy", outputs[best["name"]])
    (OUT / "BEST.txt").write_text(f"{best['name']}\n{best['rmse']:.9f}\n")
    write_json(OUT / "SUMMARY.json", {
        "experiment": "GSN direct path synthesis",
        "protocol": "canonical geo5 + future-only observable path arms + fold-honest Ridge",
        "canonical": str(CANON),
        "base": str(BASE),
        "n_rows": len(y),
        "n_wells": len(groups),
        "best": best,
        "results": results,
        "individual_metrics": individual,
        "elapsed_seconds": time.time() - t0,
    })
    print("=== FINAL ===", flush=True)
    print(json.dumps({"best": best, "results": sorted(results, key=lambda x: x["rmse"])}, indent=2, default=_default), flush=True)


if __name__ == "__main__":
    main()
