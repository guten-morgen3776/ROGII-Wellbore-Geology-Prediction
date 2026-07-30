#!/usr/bin/env python3
"""exp287 add-on — drop-in replacement for `source/verify_blend.py` of the main archive.

The version in the main archive resolved the OOF arrays from paths inside our repository, which is
why it failed for you. This one reads the **same original files** shipped in this add-on
(`EXP/...`, `yiyu_/...`) and resolves them relative to the add-on root.

It checks that the coefficients frozen in the inference engine are exactly the ones fitted in the
experiment, and that applying them to the OOF arms gives the expected in-sample value.

Requirements: numpy + scipy only.

Usage (from the add-on root):
    python scripts/verify_blend.py
    python scripts/verify_blend.py --root /path/to/repo --engine /path/to/infer_exp287.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from reproduce_cv import load_arms, winsorize, SUBMITTED_SDF, SUBMITTED_W, SUBMITTED_CUBIC

HERE = Path(__file__).resolve().parent
KAPPA_EXPECT = 1.25
REF_HELD_FOLD_CV = 6.493222      # strict meta-OOF -- this is the number to quote
REF_FULLFIT_INSAMPLE = 6.409141  # in-sample value of the full-OOF fit -- NOT a CV


def find_engine(explicit):
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"engine not found: {p}")
        return p
    for c in (HERE / "infer_exp287.py",
              HERE.parent.parent / "source" / "infer_exp287.py",
              Path.cwd() / "infer_exp287.py"):
        if c.exists():
            return c
    raise SystemExit("infer_exp287.py not found -- pass --engine <path>")


def load_consts(engine: Path) -> dict:
    """Pull the BLEND_* constants out of the engine without importing it (no torch needed)."""
    ns: dict = {}
    for line in engine.read_text(encoding="utf-8").splitlines():
        if line.startswith(("BLEND_ARMS", "BLEND_KAPPA", "BLEND_W", "BLEND_CUBIC", "BLEND_CV_REF")):
            exec(line, ns)  # noqa: S102 - constant assignment lines only
    missing = [k for k in ("BLEND_ARMS", "BLEND_KAPPA", "BLEND_W", "BLEND_CUBIC") if k not in ns]
    if missing:
        raise SystemExit(f"could not read {missing} from {engine}")
    return ns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent), help="dir containing EXP/ and yiyu_/")
    ap.add_argument("--engine", default=None)
    a = ap.parse_args()

    engine = find_engine(a.engine)
    c = load_consts(engine)
    print(f"engine: {engine}")
    print(f"root:   {Path(a.root).resolve()}")

    t, fold, mb, warp, hmm, sdf = load_arms(Path(a.root).resolve())
    arms = np.vstack([mb, warp, hmm, sdf[SUBMITTED_SDF]]).astype(np.float64)

    w = np.array(c["BLEND_W"], dtype=np.float64)
    kappa = float(c["BLEND_KAPPA"])
    cub = np.array(c["BLEND_CUBIC"], dtype=np.float64)

    clipped = winsorize(arms) if abs(kappa - KAPPA_EXPECT) < 1e-12 else None
    if clipped is None:
        raise SystemExit(f"engine kappa={kappa} != {KAPPA_EXPECT}; refusing to verify")
    v = w @ clipped
    drift = cub[0] * v + cub[1] * v * np.abs(v) + cub[2] * v ** 3
    rmse = float(np.sqrt(np.mean((drift - t) ** 2)))

    names = list(c["BLEND_ARMS"])
    print("\narm standalone RMSE and clip rate:")
    for j, nm in enumerate(names):
        r = float(np.sqrt(np.mean((arms[j] - t) ** 2)))
        cr = float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9))
        print(f"  {nm:9s} {r:8.4f}   clip_rate={cr:.4f}")

    dw = float(np.max(np.abs(w - np.array(SUBMITTED_W))))
    dc = float(np.max(np.abs(cub - np.array(SUBMITTED_CUBIC))))
    print(f"\nweights   max|delta| vs experiment = {dw:.3e}")
    print(f"cubic     max|delta| vs experiment = {dc:.3e}")
    print(f"kappa     {kappa}")
    print(f"fullfit in-sample RMSE = {rmse:.6f}   (expected {REF_FULLFIT_INSAMPLE:.6f})")
    print(f"held-fold cross-fitted CV (the number to quote) = {REF_HELD_FOLD_CV:.6f}")
    print("  -> run  python scripts/reproduce_cv.py  to recompute that one from scratch")

    ok = True
    if abs(w.sum() - 1.0) > 1e-9 or (w < 0).any():
        print("FAIL: weights are not a valid simplex point"); ok = False
    if dw > 1e-12:
        print("FAIL: weights differ from the experiment"); ok = False
    if dc > 1e-12:
        print("FAIL: cubic coefficients differ from the experiment"); ok = False
    if abs(rmse - REF_FULLFIT_INSAMPLE) > 5e-4:
        print("FAIL: in-sample value does not match"); ok = False
    if not rmse < REF_HELD_FOLD_CV:
        print("FAIL: in-sample should be below the held-fold CV"); ok = False
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
