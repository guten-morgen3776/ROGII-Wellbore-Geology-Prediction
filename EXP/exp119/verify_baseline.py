"""
exp119 / verify_baseline.py
exp94(現状CVベスト) = 0.85*d41 + 0.15*sub75 + projection の honest 再現を確認し、
UK 差し替えの土台を固める。

確認項目:
  1) bundle(analysis_bundle.npz)と exp034_components.npz の整列(well/sel/uk/target 一致)。
  2) build_exp041_oof(exp093 と verbatim 同一 recipe)で d41 を再構成 → bundle d41 と一致。
  3) blend = 0.85*d41 + 0.15*sub75 = 8.2582 / flat = 15.9099。
  4) projection(deg4, raw_w=0.45)→ 8.1824。

usage: EXP/exp008/.venv/bin/python EXP/exp119/verify_baseline.py
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp093"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp094"))
import combiner as C
import exp093_run as E93
import postproc as PP

BUNDLE = os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz")
COMP034 = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
PARQUET = os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet")
W_BLEND = 0.85


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def pooled(d, t):
    return float(np.sqrt(np.mean((d - t) ** 2)))


def main():
    t0 = time.time()
    b = np.load(BUNDLE, allow_pickle=True)
    well = b["well"].astype(str)
    tgt = b["target"].astype(np.float64)
    sel = b["sel"].astype(np.float64)
    uk = b["uk"].astype(np.float64)
    d41_bundle = b["d41"].astype(np.float64)
    sub75 = b["sub75"].astype(np.float64)
    group = b["group"].astype(int)

    # 1) exp034_components alignment
    c = np.load(COMP034, allow_pickle=True)
    log("=== alignment: bundle vs exp034_components ===")
    print("  well equal      :", np.array_equal(well, c["well"].astype(str)))
    print("  sel max|Δ|      :", float(np.max(np.abs(sel - c["sel_delta"].astype(np.float64)))))
    print("  uk  max|Δ|      :", float(np.max(np.abs(uk - c["uk_delta"].astype(np.float64)))))
    print("  target max|Δ|   :", float(np.max(np.abs(tgt - c["target"].astype(np.float64)))))

    flat = pooled(np.zeros_like(tgt), tgt)
    log(f"flat persistence pooled = {flat:.4f}  (expect 15.9099)")

    # 2) reconstruct d41 via build_exp041_oof (exp093 recipe — uses exp034_components NPZ internally)
    log("building exp041 gated OOF (full FEATS, tw fold, lambda=0.5) ...")
    aw, bw, group_map, fmap_tw, pooled41 = E93.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41_recon = a_pt * sel + b_pt * uk
    r41_recon = pooled(d41_recon, tgt)
    r41_bundle = pooled(d41_bundle, tgt)
    log(f"d41 recon pooled  = {r41_recon:.4f}   bundle d41 pooled = {r41_bundle:.4f}  (expect ~8.349)")
    log(f"d41 recon vs bundle max|Δ| = {float(np.max(np.abs(d41_recon - d41_bundle))):.3e}")

    # 3) blend + flat asserts
    blend = W_BLEND * d41_bundle + (1 - W_BLEND) * sub75
    base = pooled(blend, tgt)
    log(f"blend 0.85*d41+0.15*sub75 = {base:.4f}  (expect 8.2582)")

    # 4) projection (need md_since, dz from parquet, aligned to bundle)
    log("loading parquet md_since/dz for projection ...")
    df = pq.read_table(PARQUET, columns=["well", "md_since", "dz"]).to_pandas()
    assert np.array_equal(df["well"].to_numpy().astype(str), well), "parquet not aligned"
    md_since = df["md_since"].to_numpy(np.float64); dz = df["dz"].to_numpy(np.float64)
    proj = PP.projection(blend, well, md_since, dz, deg=4, raw_w=0.45)
    rproj = pooled(proj, tgt)
    log(f"projection(deg4,raw0.45) = {rproj:.4f}  (expect 8.1824)")

    # summary verdict
    ok = (abs(flat - 15.9099) < 1e-3 and abs(base - 8.2582) < 2e-3
          and abs(rproj - 8.1824) < 2e-3 and np.max(np.abs(d41_recon - d41_bundle)) < 1e-6)
    log(f"\nBASELINE REPRODUCED: {'YES' if ok else 'NO'}   (done {time.time()-t0:.0f}s)")
    # save the recon machinery outputs we'll reuse
    np.savez_compressed(os.path.join(HERE, "baseline_cache.npz"),
                        well=well, a_pt=a_pt, b_pt=b_pt, group=group,
                        md_since=md_since, dz=dz)
    log("saved baseline_cache.npz (a_pt,b_pt,md_since,dz)")


if __name__ == "__main__":
    main()
