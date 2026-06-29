"""
exp144 — parity test: does augment_feats (deploy path) reproduce the TRAINING cache columns?

For N sample TRAIN wells, build ctx from all train, run augment_well(exclude_self=wid) and compare
the 8 channels to features_cache_aug.pkl[:, 56:64]. The 7 deterministic channels (uk, dip, bnb,
disagree, width, neff, loglik) must match closely; pf_conf_C is expected to differ (deploy model =
all-train logistic vs training C = well-grouped GroupKFold OOF) but stay highly correlated.

Run: EXP/exp008/.venv/bin/python EXP/exp144/parity_test.py [N]
"""
import sys, glob, os
from pathlib import Path
import numpy as np, pandas as pd, joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import augment_feats as A

NAMES = ["uk_dist_d", "tvt116_dip_d", "exp116_bnb", "pf_disagree", "pf_width", "pf_neff", "pf_loglik", "pf_conf_C"]
DETERMINISTIC = [0, 1, 2, 3, 4, 5, 6]   # all but C


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    wd = joblib.load(HERE / "features_cache_aug.pkl")
    cache = {d["wid"]: d for d in wd}
    c_models = joblib.load(HERE / "C_deploy_models.pkl")
    train_files = sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv")))
    print(f"building ctx from {len(train_files)} train wells ...", flush=True)
    ctx = A.build_ctx(train_files, c_models)
    print(f"ctx: uk_ref={len(ctx['uk_ref'])} e116={len(ctx['e116']['wids'])}", flush=True)

    # pick N wells spread across the list
    wids = [d["wid"] for d in wd]
    pick = [wids[i] for i in np.linspace(0, len(wids) - 1, N).astype(int)]

    diffs = {k: [] for k in range(8)}
    corrs = {k: ([], []) for k in range(8)}   # (deploy, train) concat for corr
    for wid in pick:
        f = ROOT / "input" / "train" / f"{wid}__horizontal_well.csv"
        twf = ROOT / "input" / "train" / f"{wid}__typewell.csv"
        hw = pd.read_csv(f); tw = pd.read_csv(twf)
        ms_ref = np.asarray(cache[wid]["md_since"], np.float64)
        add = A.augment_well(hw, tw, wid, ms_ref, ctx, exclude_self=wid)
        train_cols = cache[wid]["features"][:, 56:64]
        for k in range(8):
            d = np.abs(add[:, k] - train_cols[:, k])
            diffs[k].append(d.max())
            corrs[k][0].append(add[:, k]); corrs[k][1].append(train_cols[:, k])
        print(f"  {wid}: " + " ".join(f"{NAMES[k][:6]}={np.abs(add[:,k]-train_cols[:,k]).max():.3g}" for k in range(8)), flush=True)

    print("\n=== parity summary (over {} wells) ===".format(N))
    print(f"{'channel':14s} {'max|Δ|':>10s} {'corr':>8s} {'verdict':>10s}")
    all_ok = True
    for k in range(8):
        mx = max(diffs[k])
        dep = np.concatenate(corrs[k][0]); trn = np.concatenate(corrs[k][1])
        cc = np.corrcoef(dep, trn)[0, 1] if dep.std() > 0 and trn.std() > 0 else 1.0
        if k in DETERMINISTIC:
            ok = mx < 0.05 or cc > 0.999
            verdict = "OK" if ok else "MISMATCH"
            all_ok = all_ok and ok
        else:
            ok = cc > 0.9
            verdict = "OK(C~)" if ok else "C-LOW"
        print(f"{NAMES[k]:14s} {mx:10.4g} {cc:8.4f} {verdict:>10s}")
    print("\n" + ("✅ PARITY PASS (deterministic channels reproduce training)" if all_ok
                  else "❌ PARITY FAIL — investigate mismatched channels"))


if __name__ == "__main__":
    main()
