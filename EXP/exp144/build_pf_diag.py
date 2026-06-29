"""
exp144 — underused PF diagnostics @ FULL resolution, aligned by md_since (leak-free).

exp125 produced per-step PF-ensemble diagnostics (disagree / width / neff / loglik) and a
calibrated confidence C = P_hit3 - P_big10 (AUC~0.75), but only stored a STRIDE-4 subsample
with integer well ids and NO md_since -> not alignable to the U2Net eval points.

This script regenerates the SAME diagnostics at full resolution (stride 1) for all 773 train
wells, emitting md_since (= md_v - last_MD) per point so they can be injected into the U2Net
feature cache by exact (well, md_since) match (same protocol as exp143 likpf injection).

Leak-free:
  - disagree/width/neff/loglik are PF-internal only (no TVT used).
  - C is calibrated with well-grouped GroupKFold(5) (each well's C from a model that never
    saw that well) exactly as exp125/confidence_fn.py. ae (= |ens_pred - true|) is used ONLY
    as the calibration target inside GroupKFold, never as a feature.

Reuses exp125 pf_ensemble_feat.run_ensemble (16-seed x 200-particle lik-weighted PF, identical
hyperparams to pf_core). Fast (~0.4s/well) -> ~1-2 min with 8 workers.

Out: EXP/exp144/pf_diag.pkl  = {wid: dict(md_since, disagree, width, neff, loglik, C)}

Run: EXP/exp008/.venv/bin/python EXP/exp144/build_pf_diag.py
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from multiprocessing import get_context

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EXP" / "exp125"))
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf           # noqa: E402
import pf_instrument as P      # noqa: E402
import pf_ensemble_feat as E   # noqa: E402

HERE = Path(__file__).resolve().parent
N_SEEDS, N_PART = 16, 200


def one(wid):
    try:
        hw, tw = pf.load_well(wid)
    except Exception:
        return None
    if "TVT" not in hw.columns:
        return None
    S = P.setup(hw, tw)
    if S is None:
        return None
    r = E.run_ensemble(S, n_seeds=N_SEEDS, n_part=N_PART)
    md_since = (r["md_v"] - S["last_MD"]).astype(np.float64)
    return dict(wid=wid,
                md_since=md_since,
                disagree=r["disagree"].astype(np.float32),
                width=r["width"].astype(np.float32),
                neff=r["neff"].astype(np.float32),
                loglik=r["loglik"].astype(np.float32),
                ae=r["ae"].astype(np.float32))


def calibrate_C(diag, well_order):
    """Full-resolution C = P_hit3 - P_big10 via well-grouped GroupKFold(5) logistic (exp125)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold

    cols = ["disagree", "width", "neff", "loglik", "ae"]
    pooled = {c: [] for c in cols}
    groups = []
    lengths = []
    for gi, wid in enumerate(well_order):
        d = diag[wid]
        for c in cols:
            pooled[c].append(d[c])
        groups.append(np.full(len(d["disagree"]), gi))
        lengths.append(len(d["disagree"]))
    for c in cols:
        pooled[c] = np.concatenate(pooled[c])
    groups = np.concatenate(groups)

    disagree, width, neff, loglik, ae = (pooled[c] for c in cols)
    X = pd.DataFrame({
        "log_disagree": np.log1p(disagree),
        "log_width": np.log(width + 0.1),
        "log_width2": np.log(width + 0.1) ** 2,
        "log_neff": np.log(np.clip(neff, 1, None)),
        "loglik": np.clip(loglik, -50, 0),
        "log_ratio": np.log1p(disagree / (width + 0.1)),
    })
    gkf = GroupKFold(n_splits=5)

    def oof_logit(y):
        oof = np.zeros(len(y))
        for tr, te in gkf.split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            m.fit(X.iloc[tr], y[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        return oof

    p_hit3 = oof_logit((ae <= 3).astype(int))
    p_big10 = oof_logit((ae > 10).astype(int))
    C = (p_hit3 - p_big10).astype(np.float32)

    # scatter C back per well in the same order
    off = 0
    for wid, L in zip(well_order, lengths):
        diag[wid]["C"] = C[off:off + L]
        off += L

    # ---- DEPLOY models: refit P_hit3 / P_big10 on ALL train (for test-time C) ----
    m_hit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    m_big = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    m_hit.fit(X, (ae <= 3).astype(int))
    m_big.fit(X, (ae > 10).astype(int))
    joblib.dump({"m_hit": m_hit, "m_big": m_big,
                 "feat_cols": list(X.columns)}, HERE / "C_deploy_models.pkl")
    return diag


def main():
    t0 = time.time()
    wells = pf.list_train_wells()
    print(f"[pf_diag] {len(wells)} train wells, {N_SEEDS}-seed x {N_PART}-particle ensemble PF", flush=True)
    ctx = get_context("spawn")
    with ctx.Pool(8) as pool:
        res = pool.map(one, wells)
    diag = {x["wid"]: x for x in res if x is not None}
    print(f"[pf_diag] computed {len(diag)} wells in {time.time()-t0:.0f}s", flush=True)

    well_order = [w for w in wells if w in diag]
    diag = calibrate_C(diag, well_order)

    # drop ae from the saved feature dict (it was only a calibration target)
    out = {}
    for wid, d in diag.items():
        out[wid] = dict(md_since=d["md_since"], disagree=d["disagree"], width=d["width"],
                        neff=d["neff"], loglik=d["loglik"], C=d["C"])
    joblib.dump(out, HERE / "pf_diag.pkl")
    tot = sum(len(d["disagree"]) for d in out.values())
    print(f"[pf_diag] saved pf_diag.pkl  ({len(out)} wells, {tot:,} points)  "
          f"C range=[{min(d['C'].min() for d in out.values()):.3f},"
          f"{max(d['C'].max() for d in out.values()):.3f}]  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
