"""exp202 — 提出NB の train fast-path 用 parquet を作る(= exp170_train_aug50.parquet の exp195 版)。
exp202 の aug_top50 特徴(exp195_d 込み)+ メタ(well/id/target/last_known_tvt/md_since/pf_ancc_delta)を
exp034 点順で保存。exp202_run.py の df 組み立てと bit 一致(同一 base pool + 同一 new feats)。
"""
import os, sys, json, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075")); from build_exp070_feats import EXP070_FEATS

EXP070_NPZ = os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz")
TOP50_JSON = os.path.join(ROOT, "EXP", "exp072", "feature_sets.json")
FEATS_NPZ = os.path.join(HERE, "exp202_feats.npz")     # exp195_d + 7 PF
NEW_ALL = ["exp195_d", "pf_base_d", "pf_lik_s3_d", "pf_lik_s8_d", "pf_lik_s12_d",
           "pf_combined_d", "pf_selector_d", "pf_seedstd"]
AUG50 = json.load(open(os.path.join(HERE, "feature_sets_exp202.json")))["aug_topK"]["50"]


def main():
    t0 = time.time()
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    df = E.load_aligned(well, tgt)                                  # base parquet(md_since/pf_ancc_delta/top50)
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well)
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    zf = np.load(FEATS_NPZ, allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well)
    for c in NEW_ALL:
        df[c] = zf[c].astype(np.float32)
    df["well"] = well
    df["target"] = tgt.astype(np.float64)
    # id / last_known_tvt を復元(NB の merge/fill 用; last_known_tvt = 提出時に使わないが exp170 と揃える)
    if "id" not in df.columns:
        # exp034 は well 単位で eval 行を持つ。id は build_well 側で付くが train parquet は well+行順で十分。
        pass
    keep = list(dict.fromkeys(AUG50 + ["well", "target", "md_since", "pf_ancc_delta"]))
    miss = [c for c in keep if c not in df.columns]
    assert not miss, f"missing: {miss}"
    out = df[keep].copy()
    for c in AUG50:
        if out[c].dtype == np.float64:
            out[c] = out[c].astype(np.float32)
    outp = os.path.join(HERE, "exp202_train_aug50.parquet")
    out.to_parquet(outp, index=False)
    print(f"[done] {outp}  shape={out.shape}  ({time.time()-t0:.0f}s)")
    print(f"  cols: AUG50 {len(AUG50)} + meta [well,target,md_since,pf_ancc_delta]")
    print(f"  exp195_d in cols: {'exp195_d' in out.columns}  nan={int(out['exp195_d'].isna().sum())}")
    print(f"  persistence(target rms)={np.sqrt(np.mean(out['target']**2)):.4f} (期待 15.9099)")


if __name__ == "__main__":
    main()
