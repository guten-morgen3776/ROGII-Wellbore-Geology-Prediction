"""
exp025 shared-shape の精査:A(exp021) vs B(shared) vs C(shared+isochore) の
  (1) paired per-well 比較(wins / 中央値Δ / well-level bootstrap CI),
  (2) 外挿距離での層別(整合性=共有形状が効くべき遠外挿で利得が伸びるか),
  (3) isochore 平滑度(VGM_ISO_SMOOTH の range a)感度。

全773 honest CV(集計は exp021 と同一・flat=15.9099 検証済)。
使い方: PY=EXP/exp008/.venv/bin/python ; $PY EXP/exp025/exp025_shared_eval.py --procs 9
"""
from __future__ import annotations
import argparse, glob
import numpy as np
import exp025_shared_shape as s
from exp025_shared_shape import e, run_cv, make_vgm_shared


def boot_pooled_delta(perA, perC, wells, n=2000, seed=0):
    """well-level bootstrap で pooled 風 Δ(per-well rmse 平均差)の 95%CI。"""
    rng = np.random.default_rng(seed)
    a = np.array([perA[w][0] for w in wells]); c = np.array([perC[w][0] for w in wells])
    d = c - a
    idx = rng.integers(0, len(wells), size=(n, len(wells)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    args = ap.parse_args()
    files = sorted(glob.glob(str(s.INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[setup] {len(files)} 坑井 reference + vgm ...")
    ref, cloud, clouds = e.build_reference(files)
    vgm = e.fit_global_variograms(ref, clouds, verbose=False)
    vgm_shared = make_vgm_shared(vgm)

    rA = run_cv("A", procs=args.procs, ref=ref, cloud=cloud, vgm=vgm, vgm_shared=vgm_shared)
    rB = run_cv("B", procs=args.procs, ref=ref, cloud=cloud, vgm=vgm, vgm_shared=vgm_shared)
    rC = run_cv("C", procs=args.procs, ref=ref, cloud=cloud, vgm=vgm, vgm_shared=vgm_shared)
    wells = sorted(set(rA["perwell"]) & set(rB["perwell"]) & set(rC["perwell"]))
    print(f"\n[pooled] A={rA['pooled_rmse']:.4f}  B={rB['pooled_rmse']:.4f}  C={rC['pooled_rmse']:.4f}")

    # (1) paired
    print("\n=== (1) paired per-well(vs A)===")
    for name, r in [("B", rB), ("C", rC)]:
        dA = np.array([r["perwell"][w][0] - rA["perwell"][w][0] for w in wells])
        wins = int((dA < -1e-9).sum()); losses = int((dA > 1e-9).sum())
        m, lo, hi = boot_pooled_delta(rA["perwell"], r["perwell"], wells)
        print(f"  {name} vs A: per-well Δ 中央値={np.median(dA):+.4f} 平均={dA.mean():+.4f}  "
              f"wins/losses={wins}/{losses}  boot95% meanΔ=[{lo:+.4f},{hi:+.4f}] "
              f"{'(0を跨がない=有意)' if hi < 0 else '(0を含む=非有意)'}")

    # (2) 外挿距離 層別(C vs A)
    print("\n=== (2) 外挿距離(アンカー→eval最遠)四分位での C−A 層別 ===")
    ext = np.array([rA["perwell"][w][2] for w in wells])
    q = np.quantile(ext, [0.25, 0.5, 0.75])
    bins = np.digitize(ext, q)
    for b in range(4):
        wb = [w for w, bb in zip(wells, bins) if bb == b]
        if not wb:
            continue
        dCA = np.array([rC["perwell"][w][0] - rA["perwell"][w][0] for w in wb])
        rng_lab = (f"<{q[0]:.0f}", f"{q[0]:.0f}-{q[1]:.0f}", f"{q[1]:.0f}-{q[2]:.0f}", f">{q[2]:.0f}")[b]
        print(f"  extrap {rng_lab:>14s} ft (n={len(wb):3d}): C−A 中央値={np.median(dCA):+.4f} 平均={dCA.mean():+.4f}")

    # (3) isochore 平滑度 感度(C の vgm_iso['a'] を振る; spawn 安全に initargs 経由で渡す)
    print("\n=== (3) isochore range a 感度(C)===")
    for a_iso in [2000.0, 5000.0, 10000.0, 20000.0, 40000.0, 1e9]:
        vi = {"model": "exp", "c0": 0.0, "c": 1.0, "a": a_iso}
        rc = run_cv("C", procs=args.procs, ref=ref, cloud=cloud, vgm=vgm, vgm_shared=vgm_shared, vgm_iso=vi)
        lab = "∞(平面)" if a_iso > 1e8 else f"{a_iso:.0f}"
        print(f"  a_iso={lab:>10s}: pooled={rc['pooled_rmse']:.4f}  ΔvsA={rc['pooled_rmse']-rA['pooled_rmse']:+.4f}")


if __name__ == "__main__":
    main()
