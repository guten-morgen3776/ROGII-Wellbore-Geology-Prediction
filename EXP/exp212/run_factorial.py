"""
exp212 factorial runner — per well, 全変種の予測を1パスで算出し npz 保存。
MC-family(mc_variants) + (--beam 指定で beam-family も)。全変種 np.interp emission で
統制(interp 差の交絡を排除)。base=Gaussian+mean が exp160 PF(~10.72)を再現するはず。

  python run_factorial.py --limit 40            # smoke (MC only)
  python run_factorial.py                        # full 773 MC
  python run_factorial.py --beam                 # full 773 MC+beam
出力: factorial.npz (wids, ns, true, per_sse, <variant>=flat preds)
"""
import os, sys, time, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
sys.path.insert(0, HERE)
from pf_common import prep_well, list_train_wells  # noqa
import mc_variants  # noqa


def variants_for_well(S, seeds, npart, use_beam):
    import seg_pf  # noqa
    pg, lg = mc_variants.run_ens_full(S, n_seeds=seeds, n_particles=npart, use_cauchy=0)
    pc, lc = mc_variants.run_ens_full(S, n_seeds=seeds, n_particles=npart, use_cauchy=1)
    pa, la = mc_variants.run_ens_full(S, n_seeds=seeds, n_particles=npart, use_cauchy=0, seed_root=99999)
    out = {
        "base": mc_variants.ensemble(pg, lg, "mean"),            # Gaussian+mean per-row (=exp160 PF)
        "base_altseed": mc_variants.ensemble(pa, la, "mean"),    # RNG null floor (別seed)
        "B_cauchy": mc_variants.ensemble(pc, lc, "mean"),        # 軸B 尤度
        "A_lite_argmax": mc_variants.ensemble(pg, lg, "argmax"), # A_lite: across-seed MAP(confound probe)
        "C_segment_pf": seg_pf.run(S, n_seeds=seeds, n_particles=npart),  # 軸C セグメント(SMC mean)
    }
    if use_beam:
        import beam  # noqa
        out["A_beam_perrow"] = beam.beam_perrow(S, use_cauchy=0, K=600, n_g=13)  # 軸A 単独(MAP)
        out["full_backbone"] = beam.seg_beam(S, use_cauchy=1)       # A+B+C ≈ writeup backbone
        out["full_backbone_gauss"] = beam.seg_beam(S, use_cauchy=0)  # A+C
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--np", dest="npart", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beam", action="store_true")
    ap.add_argument("--out", default="factorial.npz")
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    t0 = time.time()
    rows = []
    for i, wid in enumerate(wells):
        S = prep_well(wid)
        if S is None or S["true"] is None:
            continue
        preds = variants_for_well(S, args.seeds, args.npart, args.beam)
        rows.append((wid, S["true"], float(np.sum((S["true"] - S["last_tvt"]) ** 2)), preds))
        if (i + 1) % 25 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    names = list(rows[0][3].keys())
    wids = np.array([r[0] for r in rows])
    ns = np.array([len(r[1]) for r in rows])
    true = np.concatenate([r[1] for r in rows])
    per_sse = np.array([r[2] for r in rows])
    data = {"wids": wids, "ns": ns, "true": true, "per_sse": per_sse}
    for nm in names:
        data[nm] = np.concatenate([r[3][nm] for r in rows])
    np.savez(os.path.join(HERE, args.out), **data)

    dt = time.time() - t0
    pooled_per = np.sqrt(per_sse.sum() / ns.sum())
    print(f"=== exp212 factorial | wells={len(rows)} seeds={args.seeds} beam={args.beam} | {dt:.0f}s ===")
    print(f"pooled persist : {pooled_per:.4f}  (exp001=15.9099 で集計健全)")
    for nm in names:
        rmse = np.sqrt(np.sum((true - data[nm]) ** 2) / ns.sum())
        tag = "  <- base (exp160≈10.7248 を interp で再現)" if nm == "base" else ""
        print(f"pooled {nm:18s}: {rmse:.4f}{tag}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
