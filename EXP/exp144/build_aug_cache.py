"""
exp144 — assemble the "kitchen-sink" augmented feature cache for the standalone U2Net.

Takes the exp137 56-feature cache (features_cache.pkl) and APPENDS the not-yet-exploited
signals the user named ("use every feature, no holding back"):

  +1  uk_dist_d    : offset-UK K=4 prediction, delta space (exp029/exp117; leak-free, ~10.64 standalone)
  +1  tvt116_dip_d : exp116 leak-free structural dip-term  b_nb*dN - dZ  (delta)
  +1  exp116_bnb   : exp116 neighbor-inferred dip rate (per-well scalar, broadcast)
  +5  pf_disagree, pf_width, pf_neff, pf_loglik, pf_conf_C : underused PF-ensemble diagnostics (exp125)

=> 56 + 8 = 64 channels.  Everything is aligned to the U2Net eval points:
  - UK: positionally (exp119 npz well order == exp034 == cache; verified 0/0 target+len mismatch),
  - exp116_dip & pf_diag: by exact per-well md_since match (exp143 protocol), then positional copy.

Sanity: flat-persistence pooled == 15.9099 (== exp001) confirms the eval-point set/aggregation
is the official 773 harness and the cache wasn't perturbed.

Out: EXP/exp144/features_cache_aug.pkl  (list of per-well dicts, 'features'=[N,64])
     EXP/exp144/feature_names_aug.json

Run: EXP/exp008/.venv/bin/python EXP/exp144/build_aug_cache.py
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp137"))
import u2net_core as U   # noqa: E402

NEW_NAMES = ["uk_dist_d", "tvt116_dip_d", "exp116_bnb",
             "pf_disagree", "pf_width", "pf_neff", "pf_loglik", "pf_conf_C"]


def main():
    t0 = time.time()
    # ---- base 56-feat cache ----
    wd = joblib.load(ROOT / "EXP" / "exp137" / "features_cache.pkl")
    print(f"[aug] base cache: {len(wd)} wells, {wd[0]['features'].shape[1]} feats", flush=True)
    assert wd[0]["features"].shape[1] == 56 and U.FEATURE_NAMES[-1] == "azimuth"

    # ---- UK delta (exp119, positionally exact to exp034/cache) ----
    z = np.load(ROOT / "EXP" / "exp119" / "uk_aug_aligned.npz", allow_pickle=True)
    uk_well = z["well"].astype(str)
    uk_val = z["uk_dist_recon"].astype(np.float32)
    uk_by_well = {}
    i = 0
    while i < len(uk_well):
        w = uk_well[i]; j = i
        while j < len(uk_well) and uk_well[j] == w:
            j += 1
        uk_by_well[w] = uk_val[i:j]
        i = j

    # ---- exp116 dip + pf diagnostics (md_since keyed) ----
    dip = joblib.load(HERE / "exp116_dip.pkl")
    pfd = joblib.load(HERE / "pf_diag.pkl")

    target_all, persist_all = [], []
    n_pts = 0
    for d in wd:
        wid = d["wid"]
        n = d["n_eval"]
        ms = np.asarray(d["md_since"], np.float64)

        # UK (positional; verify count)
        uk = uk_by_well[wid]
        assert len(uk) == n, f"{wid}: UK len {len(uk)} != {n}"

        # exp116 dip (md_since match)
        dd = dip[wid]
        assert len(dd["dip_term"]) == n and np.allclose(dd["md_since"], ms, atol=1e-2), \
            f"{wid}: exp116 dip md_since mismatch"
        dip_term = dd["dip_term"].astype(np.float32)
        bnb = np.full(n, np.float32(dd["b_nb"]), np.float32)

        # pf diagnostics (md_since match)
        pp = pfd[wid]
        assert len(pp["disagree"]) == n and np.allclose(pp["md_since"], ms, atol=1e-2), \
            f"{wid}: pf_diag md_since mismatch"

        add = np.column_stack([
            uk.astype(np.float32),
            dip_term,
            bnb,
            pp["disagree"].astype(np.float32),
            pp["width"].astype(np.float32),
            pp["neff"].astype(np.float32),
            pp["loglik"].astype(np.float32),
            pp["C"].astype(np.float32),
        ])
        add = np.nan_to_num(add, nan=0.0, posinf=0.0, neginf=0.0)
        d["features"] = np.column_stack([d["features"], add]).astype(np.float32)
        assert d["features"].shape == (n, 64)

        if "target" in d:
            last = d["last_tvt"]
            target_all.append(d["target"] + last)
            persist_all.append(np.full(n, last, np.float32))
        n_pts += n

    feat_names = list(U.FEATURE_NAMES) + NEW_NAMES
    assert len(feat_names) == 64

    # ---- sanity: persistence pooled == 15.9099 ----
    tt = np.concatenate(target_all); pe = np.concatenate(persist_all)
    pers = float(np.sqrt(np.mean((tt - pe) ** 2)))
    print(f"[aug] points={n_pts:,}  persistence pooled = {pers:.4f}  (expect 15.9099)", flush=True)
    assert abs(pers - 15.9099) < 1e-3, "persistence mismatch -> alignment/aggregation bug"

    # ---- corr_target of each NEW channel (delta space) ----
    tgt = np.concatenate([d["target"] for d in wd if "target" in d]).astype(np.float64)
    print("[aug] new-channel corr_target (delta):")
    for k, nm in enumerate(NEW_NAMES):
        col = np.concatenate([d["features"][:, 56 + k] for d in wd]).astype(np.float64)
        c = np.corrcoef(col, tgt)[0, 1] if col.std() > 0 else float("nan")
        print(f"    {nm:14s} corr={c:+.3f}")

    joblib.dump(wd, HERE / "features_cache_aug.pkl")
    json.dump(feat_names, open(HERE / "feature_names_aug.json", "w"), indent=2)
    print(f"[aug] saved features_cache_aug.pkl + feature_names_aug.json "
          f"({len(feat_names)} feats, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
