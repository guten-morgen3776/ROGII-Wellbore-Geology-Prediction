#!/usr/bin/env python3
"""exp287 deploy — NB に埋め込んだブレンド式が「実験で fit したもの」と同一かを OOF で検算する。

エンジン `infer_exp287.py` から `BLEND_*` 定数を**そのまま読み込み**、
exp287 の OOF アーム(ModelB/WARP/HMM/SDF arm)に適用して RMSE を出す。

期待:
  * fullfit in-sample 値が results.json の値と一致(= 定数の転記ミスが無い)
  * held-fold crossfit の 6.4932 より **少しだけ良い**(in-sample なので当然。CV ではない)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
CANON = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729" / "frozen_oof" / "canonical_compact.npz"


def load_consts() -> dict:
    """エンジンを import せず(torch 不要)、定数行だけを exec して取り出す。"""
    src = (HERE / "infer_exp287.py").read_text(encoding="utf-8")
    ns: dict = {}
    for line in src.splitlines():
        if line.startswith(("BLEND_ARMS", "BLEND_KAPPA", "BLEND_W", "BLEND_CUBIC", "BLEND_CV_REF")):
            exec(line, ns)  # noqa: S102
    for k in ("BLEND_ARMS", "BLEND_KAPPA", "BLEND_W", "BLEND_CUBIC", "BLEND_CV_REF"):
        if k not in ns:
            raise SystemExit(f"{k} をエンジンから取り出せない")
    return ns


def main() -> int:
    c = load_consts()
    w = np.array(c["BLEND_W"], dtype=np.float64)
    if abs(w.sum() - 1.0) > 1e-9 or (w < 0).any():
        raise SystemExit(f"BLEND_W が非負・和1でない: {w} sum={w.sum()}")

    can = np.load(CANON)
    t = can["truth"].astype(np.float64)
    E = REPO / "EXP"
    mb = np.load(E / "exp276/artifacts/modelb/geo_v5na/oof.npy").astype(np.float64)
    wo = np.load(E / "exp271/oof_raw_geo.npz")
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(E / "exp223/cv773_hmm.npz")
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    sdf = np.load(E / "exp284/artifacts/arm284_canonical.npz")["e284_avg_argmin_sg"].astype(np.float64)

    arms = np.vstack([mb, warp, hmm, sdf])
    # ★エンジン本体と同一の式(コピーではなく同じ順序・同じ定数で書く)
    med = np.median(arms, axis=0)
    sd = np.std(arms, axis=0)
    clipped = np.clip(arms, med - c["BLEND_KAPPA"] * sd, med + c["BLEND_KAPPA"] * sd)
    v = w @ clipped
    c1, c2, c3 = c["BLEND_CUBIC"]
    drift = c1 * v + c2 * v * np.abs(v) + c3 * v ** 3
    rmse = float(np.sqrt(np.mean((drift - t) ** 2)))

    ref = json.loads((HERE.parent / "artifacts" / "results.json").read_text())
    held_cv = ref["blend"]["e284_argmin_sg|P3"]["cv"]
    ref_w = np.array(ref["blend"]["e284_argmin_sg|P3"]["fullfit_weights"])
    ref_c = np.array(ref["blend"]["e284_argmin_sg|P3"]["fullfit_cubic"])

    print("arm standalone:")
    for nm, a in zip(c["BLEND_ARMS"], arms):
        print(f"  {nm:8s} {float(np.sqrt(np.mean((a - t) ** 2))):8.4f}  "
              f"clip_rate={float(np.mean(np.abs(a - clipped[list(c['BLEND_ARMS']).index(nm)]) > 1e-9)):.4f}")
    print(f"\nfullfit in-sample RMSE = {rmse:.6f}   (held-fold crossfit CV = {held_cv:.6f})")
    print(f"weights  max|Δ vs results.json| = {float(np.max(np.abs(w - ref_w))):.3e}")
    print(f"cubic    max|Δ vs results.json| = {float(np.max(np.abs(np.array(c['BLEND_CUBIC']) - ref_c))):.3e}")

    ok = True
    if float(np.max(np.abs(w - ref_w))) > 1e-12:
        print("FAIL: 重みが results.json と一致しない"); ok = False
    if float(np.max(np.abs(np.array(c["BLEND_CUBIC"]) - ref_c))) > 1e-12:
        print("FAIL: 3次係数が results.json と一致しない"); ok = False
    if not (rmse < held_cv):
        print("FAIL: in-sample が held-fold CV より悪い(定数の転記か式の順序を疑う)"); ok = False
    if abs(c["BLEND_CV_REF"] - held_cv) > 5e-4:
        print(f"FAIL: BLEND_CV_REF {c['BLEND_CV_REF']} != {held_cv}"); ok = False
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
