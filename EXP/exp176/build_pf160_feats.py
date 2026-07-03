"""
exp176 — 773井の likpf(4scale) + PF診断(disagree/width/neff/loglik) を exp160 正準PF(numba_grid,
128seed×500粒子, spread2.0, grid, SeedSequence)で計算し、C を GroupKFold(5) 較正(exp144 と同一手順)。

Out: EXP/exp176/pf160_feats.pkl = {wid: dict(md_since, likpf_s3/s5/s8/s12, disagree,width,neff,loglik,C)}
     EXP/exp176/C_deploy_models.pkl (test-time C 用, exp144 と同型)
Run: EXP/exp008/.venv/bin/python EXP/exp176/build_pf160_feats.py
"""
import os, sys, time
os.environ.setdefault("NUMBA_NUM_THREADS", "8")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp160"))
sys.path.insert(0, str(HERE))
import pf_common as C          # noqa: E402
import pf_numba_diag as PD     # noqa: E402

SCALES = (3.0, 5.0, 8.0, 12.0)


def calibrate_C(diag, well_order):
    """Full-resolution C = P_hit3 - P_big10 via well-grouped GroupKFold(5) logistic (exp144/exp125 同一)."""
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
    Cvec = (p_hit3 - p_big10).astype(np.float32)

    off = 0
    for wid, L in zip(well_order, lengths):
        diag[wid]["C"] = Cvec[off:off + L]
        off += L

    m_hit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    m_big = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    m_hit.fit(X, (ae <= 3).astype(int))
    m_big.fit(X, (ae > 10).astype(int))
    joblib.dump({"m_hit": m_hit, "m_big": m_big, "feat_cols": list(X.columns)},
                HERE / "C_deploy_models.pkl")
    return diag


def main():
    t0 = time.time()
    wells = C.list_train_wells()
    print(f"[pf160] {len(wells)} train wells; NUMBA_NUM_THREADS={os.environ.get('NUMBA_NUM_THREADS')}", flush=True)

    # JIT 暖機
    S0 = C.prep_well(wells[0])
    _ = PD.run_ens_multi(S0, n_seeds=8, n_particles=64, grid=True)
    print("[pf160] JIT warm", flush=True)

    diag = {}
    n_ok = 0
    for k, wid in enumerate(wells):
        S = C.prep_well(wid)
        if S is None:
            continue
        r = PD.run_ens_multi(S, n_seeds=128, n_particles=500, scales=SCALES,
                             diag_scale=5.0, grid=True)
        md_since = (S["md_v"] - S["last_MD"]).astype(np.float64)
        true = S["true"]
        ae = (np.abs(r["ens_pred"] - true) if true is not None
              else np.zeros(S["n"])).astype(np.float32)
        diag[wid] = dict(
            md_since=md_since,
            likpf_s3=r["likpf"][3.0].astype(np.float32),
            likpf_s5=r["likpf"][5.0].astype(np.float32),
            likpf_s8=r["likpf"][8.0].astype(np.float32),
            likpf_s12=r["likpf"][12.0].astype(np.float32),
            disagree=r["disagree"].astype(np.float32),
            width=r["width"].astype(np.float32),
            neff=r["neff"].astype(np.float32),
            loglik=r["loglik"].astype(np.float32),
            ae=ae,
        )
        n_ok += 1
        if (k + 1) % 50 == 0:
            print(f"[pf160] {k+1}/{len(wells)}  ok={n_ok}  {time.time()-t0:.0f}s", flush=True)

    print(f"[pf160] computed {n_ok} wells in {time.time()-t0:.0f}s; calibrating C ...", flush=True)
    well_order = [w for w in wells if w in diag]
    diag = calibrate_C(diag, well_order)

    out = {}
    for wid, d in diag.items():
        out[wid] = dict(md_since=d["md_since"],
                        likpf_s3=d["likpf_s3"], likpf_s5=d["likpf_s5"],
                        likpf_s8=d["likpf_s8"], likpf_s12=d["likpf_s12"],
                        disagree=d["disagree"], width=d["width"], neff=d["neff"],
                        loglik=d["loglik"], C=d["C"])
    joblib.dump(out, HERE / "pf160_feats.pkl")
    tot = sum(len(d["disagree"]) for d in out.values())
    print(f"[pf160] saved pf160_feats.pkl ({len(out)} wells, {tot:,} pts)  "
          f"C=[{min(d['C'].min() for d in out.values()):.3f},{max(d['C'].max() for d in out.values()):.3f}]  "
          f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
