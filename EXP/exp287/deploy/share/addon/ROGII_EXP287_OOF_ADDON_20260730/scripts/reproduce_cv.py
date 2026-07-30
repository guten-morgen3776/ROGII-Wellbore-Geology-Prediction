#!/usr/bin/env python3
"""exp287 add-on — reproduce the reported CV numbers from the original OOF files.

Reads the files **exactly as they are laid out in our repository**, so the paths match the ones you
asked for. By default it resolves them relative to the add-on root (the directory containing `EXP/`
and `yiyu_/`); pass `--root` to point somewhere else, e.g. a checkout of our repo.

Requirements: numpy + scipy only. No torch, no LightGBM, no competition data.

Files read (all six):
  EXP/exp276/artifacts/modelb/geo_v5na/oof.npy                    ModelB drift (float32)
  EXP/exp271/oof_raw_geo.npz                                      WARP, absolute TVT in `pred`
  EXP/exp223/cv773_hmm.npz                                        HMM,  absolute TVT in `hmm`
  EXP/exp284/artifacts/arm284_canonical.npz                       CNN-SDF 2-version decodes (drift)
  EXP/exp264/arm264_canonical.npz                                 CNN-SDF v3.1 only (drift)
  yiyu_/ROGII_CV610_.../frozen_oof/canonical_compact.npz          truth / folds / wells

Note that WARP and HMM are stored as **absolute TVT** in their npz files, so this script converts
them to drift with `pred - (true - truth)`. Everything else is already drift.

Usage:
    python scripts/reproduce_cv.py --quick     # ~1 min, the submitted cell only
    python scripts/reproduce_cv.py             # ~15 min, the full grid
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
KAPPA = 1.25

REL = {
    "modelb": "EXP/exp276/artifacts/modelb/geo_v5na/oof.npy",
    "warp": "EXP/exp271/oof_raw_geo.npz",
    "hmm": "EXP/exp223/cv773_hmm.npz",
    "sdf284": "EXP/exp284/artifacts/arm284_canonical.npz",
    "sdf264": "EXP/exp264/arm264_canonical.npz",
    "canon": "yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/frozen_oof/canonical_compact.npz",
}

SUBMITTED_SDF = "e284_avg_argmin_sg"
SUBMITTED_W = (0.44881312930851425, 0.09198748673199132, 0.09155899789915678, 0.3676403860603376)
SUBMITTED_CUBIC = (1.1023104272546658, -0.005959078197605541, 0.00013105427643571822)

EXPECT = {
    "flat": 15.9099,
    "standalone": {"modelb": 6.7735, "warp": 11.0542, "hmm": 11.0444,
                   "e264_argmin": 8.0830, "e284_avg_argmin": 7.5081,
                   "e284_avg_argmin_sg": 7.4904, "e284_avg_fused": 7.4508},
    "grid": {
        "e264_argmin|P0": 6.7314, "e264_argmin|P1": 6.6974,
        "e264_argmin|P2": 6.6638, "e264_argmin|P3": 6.6234,
        "e284_avg_argmin_sg|P0": 6.6114, "e284_avg_argmin_sg|P1": 6.5720,
        "e284_avg_argmin_sg|P2": 6.5300, "e284_avg_argmin_sg|P3": 6.4932,
        "e284_avg_fused|P0": 6.6089, "e284_avg_fused|P1": 6.5708,
        "e284_avg_fused|P2": 6.5157, "e284_avg_fused|P3": 6.4788,
        "e284_avg_argmin|P3": 6.4808,   # not submitted, but the better recipe (see README)
    },
    "fullfit_insample": 6.409141,
}
TOL = 5e-4


def basis(v):
    return np.column_stack([v, v * np.abs(v), v ** 3])


def fit_cubic(v, y):
    d = basis(v)
    s = np.maximum(np.sqrt(np.mean(d * d, axis=0)), 1e-12)
    c, *_ = np.linalg.lstsq(d / s, y, rcond=None)
    return c / s


def winsorize(A):
    med = np.median(A, axis=0)
    sd = np.std(A, axis=0)
    return np.clip(A, med - KAPPA * sd, med + KAPPA * sd)


def solve_convex(C):
    n = C.shape[0]
    r = minimize(lambda w: float(w @ C @ w), np.full(n, 1.0 / n), jac=lambda w: 2.0 * C @ w,
                 method="SLSQP", bounds=[(0.0, 1.0)] * n,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                              "jac": lambda w: np.ones_like(w)},
                 options={"ftol": 1e-12, "maxiter": 200})
    w = np.maximum(r.x, 0.0)
    return w / w.sum()


def _profiled(w, A, y):
    v = w @ A
    c = fit_cubic(v, y)
    res = basis(v) @ c - y
    der = c[0] + 2.0 * c[1] * np.abs(v) + 3.0 * c[2] * v ** 2
    return float(np.mean(res ** 2)), 2.0 * np.mean(A * (res * der)[None, :], axis=1)


def solve_weights(A, y, cubic: bool):
    res = A - y[None, :]
    cvx = solve_convex((res @ res.T) / A.shape[1])
    if not cubic:
        return cvx
    best = None
    for s in (cvx, np.full(A.shape[0], 1.0 / A.shape[0])):
        r = minimize(lambda w: _profiled(w, A, y), s, method="SLSQP", jac=True,
                     bounds=[(0.0, 1.0)] * A.shape[0],
                     constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                  "jac": lambda w: np.ones_like(w)},
                     options={"ftol": 1e-12, "maxiter": 200})
        if best is None or r.fun < best.fun:
            best = r
    w = np.maximum(best.x, 0.0)
    return w / w.sum()


def held_fold_cv(arms, t, fold, winsor: bool, cubic: bool):
    """Strict meta-OOF: for held fold k, weights AND cubic are fitted on the other four folds."""
    A = np.vstack(arms).astype(np.float64)
    if winsor:
        A = winsorize(A)
    pred = np.empty_like(t)
    ws = []
    for k in range(5):
        v, tr = fold == k, fold != k
        w = solve_weights(A[:, tr], t[tr], cubic)
        if cubic:
            c = fit_cubic(w @ A[:, tr], t[tr])
            pred[v] = basis(w @ A[:, v]) @ c
        else:
            pred[v] = w @ A[:, v]
        ws.append(w)
    return float(np.sqrt(np.mean((pred - t) ** 2))), np.mean(ws, axis=0)


def load_arms(root: Path):
    paths = {k: root / v for k, v in REL.items()}
    missing = {k: str(p) for k, p in paths.items() if not p.exists()}
    if missing:
        raise SystemExit("missing input files:\n  " + "\n  ".join(missing.values())
                         + f"\n(resolved against root={root}; pass --root to change)")
    can = np.load(paths["canon"])
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)

    mb = np.load(paths["modelb"]).astype(np.float64)
    # ★WARP / HMM の npz は **絶対TVT** を持つので drift に直す
    wo = np.load(paths["warp"])
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(paths["hmm"])
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    z284 = np.load(paths["sdf284"])
    z264 = np.load(paths["sdf264"])
    sdf = {
        "e264_argmin": z264["exp264_argmin"].astype(np.float64),
        "e284_avg_argmin": z284["e284_avg_argmin"].astype(np.float64),
        "e284_avg_argmin_sg": z284["e284_avg_argmin_sg"].astype(np.float64),
        "e284_avg_fused": z284["e284_avg_fused"].astype(np.float64),
    }
    return t, fold, mb, warp, hmm, sdf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent), help="dir containing EXP/ and yiyu_/")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    print(f"root: {root}")

    t, fold, mb, warp, hmm, sdf = load_arms(root)
    rmse = lambda x: float(np.sqrt(np.mean((np.asarray(x, np.float64) - t) ** 2)))  # noqa: E731
    report: dict = {"root": str(root), "pass": True, "checks": []}

    def check(name, got, want, tol=TOL):
        ok = abs(got - want) <= tol
        report["checks"].append({"name": name, "got": got, "expected": want, "ok": ok})
        report["pass"] &= ok
        print(f"  {'OK  ' if ok else 'FAIL'} {name:30s} {got:10.6f}  (expected {want:.6f})", flush=True)

    print("[1] sanity")
    check("flat persistence", rmse(np.zeros_like(t)), EXPECT["flat"], 5e-3)

    print("[2] arm standalone RMSE")
    check("modelb", rmse(mb), EXPECT["standalone"]["modelb"])
    check("warp", rmse(warp), EXPECT["standalone"]["warp"])
    check("hmm", rmse(hmm), EXPECT["standalone"]["hmm"])
    for k, v in sdf.items():
        check(k, rmse(v), EXPECT["standalone"][k])

    LADDER = {"P0": (False, False), "P1": (True, False), "P2": (False, True), "P3": (True, True)}
    print(f"[3] held-fold cross-fitted CV{' (submitted cell only)' if a.quick else ' (grid)'}")
    cells = ([(SUBMITTED_SDF, "P3")] if a.quick
             else [(s, p) for s in sdf for p in LADDER])
    for sk, p in cells:
        key = f"{sk}|{p}"
        if key not in EXPECT["grid"]:
            continue
        wi, cu = LADDER[p]
        cv, w = held_fold_cv([mb, warp, hmm, sdf[sk]], t, fold, wi, cu)
        check(key, cv, EXPECT["grid"][key])
        if key == f"{SUBMITTED_SDF}|P3":
            print(f"       mean held-fold weights: modelb {w[0]:.4f} / warp {w[1]:.4f} / "
                  f"hmm {w[2]:.4f} / sdf {w[3]:.4f}   <- SUBMITTED", flush=True)

    print("[4] frozen deployment coefficients (in-sample value of the full-OOF fit; NOT a CV)")
    A = winsorize(np.vstack([mb, warp, hmm, sdf[SUBMITTED_SDF]]).astype(np.float64))
    w = np.array(SUBMITTED_W)
    if abs(w.sum() - 1.0) > 1e-9 or (w < 0).any():
        raise SystemExit(f"frozen weights are not a valid simplex point: {w}")
    v = w @ A
    c1, c2, c3 = SUBMITTED_CUBIC
    check("fullfit in-sample", rmse(c1 * v + c2 * v * np.abs(v) + c3 * v ** 3),
          EXPECT["fullfit_insample"])

    (HERE / "reproduce_cv_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n{'PASS' if report['pass'] else 'FAIL'}  -> scripts/reproduce_cv_report.json")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
