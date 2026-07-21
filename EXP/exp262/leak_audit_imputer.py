#!/usr/bin/env python3
"""exp262 leak audit (suspicion B/C): quantify imputer-construction leakage in full249.

For a sample of wells, rebuild each imputer under 4 regimes and measure the change of
the *actual feature values* (ft):

  LEAK  : imputer built on all 773 wells, self_wid=None       (what a naive/leaky build does)
  CV    : imputer built on all 773 wells, self_wid=w          (what exp242/full249 actually does in train mode)
  NOSELF: imputer rebuilt on 772 wells (w removed), self_wid=None
  NOFOLD: imputer rebuilt on 773 - fold(w) wells, self_wid=None  (strict fold-honest)

CV vs NOSELF  -> is the query-time self-exclusion exact?
CV vs NOFOLD  -> how much do fold-mate wells contribute? (transductive component)
CV vs LEAK    -> scale reference: how big would a real self-leak have been?
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
DATA = ROOT / "input"
SRC = ROOT / "yiyu_" / "full249"
OUT = ROOT / "EXP/exp262/artifacts/leak_audit"
OUT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("DATA_DIR", str(DATA))
sys.path.insert(0, str(SRC))

# ---- cache pd.read_csv so rebuilding imputers is cheap -----------------------
_CACHE = {}
_orig_read_csv = pd.read_csv


def cached_read_csv(p, usecols=None, **kw):
    key = (str(p), tuple(usecols) if isinstance(usecols, (list, tuple)) else str(usecols))
    if key not in _CACHE:
        _CACHE[key] = _orig_read_csv(p, usecols=usecols, **kw)
    return _CACHE[key].copy()


import public_xgb_train19_source as S  # noqa: E402

S.pd.read_csv = cached_read_csv

FORMATIONS = S.FORMATIONS
TRAIN = DATA / "train"
train_wids = [p.stem.replace("__horizontal_well", "") for p in sorted(TRAIN.glob("*__horizontal_well.csv"))]
print(f"train wells: {len(train_wids)}", flush=True)

# ---- fold map: GroupKFold(5) over well in sorted-glob order (same as exp242 run_cv) ----
from sklearn.model_selection import GroupKFold  # noqa: E402

XY = ROOT / "EXP/exp242/artifacts/full/Xy.parquet"
groups = pd.read_parquet(XY, columns=["well"])["well"].to_numpy()
gkf = GroupKFold(n_splits=5)
fold_of = {}
dummy = np.zeros((len(groups), 1), np.float32)
for k, (_tr, va) in enumerate(gkf.split(dummy, np.zeros(len(groups)), groups), 1):
    for w in np.unique(groups[va]):
        fold_of[w] = k
print(f"fold map built: {len(fold_of)} wells, sizes={pd.Series(list(fold_of.values())).value_counts().to_dict()}", flush=True)

# ---- sample wells: one per fold, spread over well count ----------------------
rng = np.random.default_rng(0)
SAMPLE = []
for k in range(1, 6):
    cand = sorted([w for w, f in fold_of.items() if f == k and w in set(train_wids)])
    SAMPLE.append(cand[len(cand) // 3])
print("sample wells:", SAMPLE, flush=True)

t0 = time.time()
print("warming csv cache (4 usecols sets x 773 wells)...", flush=True)
FULL = {
    "FI": S.FormationPlaneKNN(train_wids, TRAIN),
    "DI": S.DenseANCCImputer(train_wids, TRAIN),
    "SI": S.SurfaceImputer(train_wids, TRAIN),
    "DF": S.DipField(train_wids, TRAIN),
}
print(f"full imputers built ({time.time()-t0:.0f}s)", flush=True)


def build_subset(wids):
    return {
        "FI": S.FormationPlaneKNN(wids, TRAIN),
        "DI": S.DenseANCCImputer(wids, TRAIN),
        "SI": S.SurfaceImputer(wids, TRAIN),
        "DF": S.DipField(wids, TRAIN),
    }


def well_geom(wid):
    hw = _orig_read_csv(TRAIN / f"{wid}__horizontal_well.csv")
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    return hw, kn, ev


def probe(imp, wid, ev, kn, self_wid):
    """Return the imputer-derived quantities that feed named full249 features (ft)."""
    Xe = ev["X"].to_numpy(float); Ye = ev["Y"].to_numpy(float); Ze = ev["Z"].to_numpy(float)
    xy_ev = np.column_stack([Xe, Ye])
    lk = kn.iloc[-1]
    x0, y0, z0 = float(lk["X"]), float(lk["Y"]), float(lk["Z"])
    last_tvt = float(lk["TVT_input"]); s0 = last_tvt + z0
    out = {}

    # SurfaceImputer -> srf_nbr_d / srf_nbrcal_d / srf_nbr_std
    surf_nbr, nbr_std, _ = imp["SI"].impute(xy_ev, self_wid=self_wid)
    out["srf_nbr_d"] = surf_nbr.astype(float) - Ze - last_tvt
    out["srf_nbr_std"] = nbr_std.astype(float)
    Xk = kn["X"].to_numpy(float); Yk = kn["Y"].to_numpy(float)
    sk = kn["TVT_input"].to_numpy(float) + kn["Z"].to_numpy(float)
    surf_nbr_k, _, _ = imp["SI"].impute(np.column_stack([Xk, Yk]), self_wid=self_wid)
    bias = float(np.median(sk - surf_nbr_k.astype(float)))
    out["srf_nbrcal_d"] = surf_nbr.astype(float) + bias - Ze - last_tvt
    out["srf_bias"] = np.array([bias])

    # DipField -> dipint_d (integrated), dip_mag
    a, b, _ = imp["DF"].gradient(xy_ev, self_wid=self_wid)
    px = np.concatenate([[x0], Xe]); py = np.concatenate([[y0], Ye])
    ds = a * np.diff(px) + b * np.diff(py)
    out["dipint_d"] = s0 + np.cumsum(ds) - Ze - last_tvt
    out["dip_mag"] = np.sqrt(a ** 2 + b ** 2)

    # FormationPlaneKNN -> tvtF_*_d family (via seg_b_well on known zone)
    ktvt = kn["TVT_input"].to_numpy(np.float32); kz = kn["Z"].to_numpy(np.float32)
    form_ev, _ = imp["FI"].impute(xy_ev, self_wid=self_wid)
    form_kn, _ = imp["FI"].impute(np.column_stack([Xk, Yk]), self_wid=self_wid)
    z_ev = Ze.astype(np.float32)
    fl = []
    for fi2, fn in enumerate(FORMATIONS):
        b_full, b_late, b_wls = S.seg_b_well(ktvt, kz, form_kn[:, fi2])
        tvt_f = (-z_ev + form_ev[:, fi2] + b_full).astype(np.float64)
        out[f"tvtF_{fn}_d"] = tvt_f - last_tvt
        fl.append(tvt_f)
    out["form_mean_d"] = np.stack(fl, 1).mean(1) - last_tvt

    # DenseANCCImputer -> tvt_dense (d_ancc)
    d_ancc, _, _ = imp["DI"].impute(xy_ev, self_wid=self_wid)
    d_kn, _, _ = imp["DI"].impute(np.column_stack([Xk, Yk]), self_wid=self_wid)
    b_d, _, _ = S.seg_b_well(ktvt, kz, d_kn)
    out["tvt_dense_d"] = (-z_ev + d_ancc + b_d).astype(np.float64) - last_tvt
    return out


def diff_stats(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return {
        "mae": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d ** 2))),
        "max": float(np.max(np.abs(d))),
        "mean": float(np.mean(d)),
    }


results = {}
for wid in SAMPLE:
    tw = time.time()
    hw, kn, ev = well_geom(wid)
    k = fold_of[wid]
    print(f"\n=== {wid} fold={k} n_ev={len(ev)} n_kn={len(kn)} ===", flush=True)
    noself = build_subset([w for w in train_wids if w != wid])
    nofold = build_subset([w for w in train_wids if fold_of.get(w) != k])
    regimes = {
        "LEAK": probe(FULL, wid, ev, kn, None),
        "CV": probe(FULL, wid, ev, kn, wid),
        "NOSELF": probe(noself, wid, ev, kn, None),
        "NOFOLD": probe(nofold, wid, ev, kn, None),
    }
    tvt_true = hw.loc[ev.index, "TVT"].to_numpy(float)
    last_tvt = float(kn.iloc[-1]["TVT_input"])
    truth_d = tvt_true - last_tvt
    r = {"fold": k, "n_ev": int(len(ev)), "n_kn": int(len(kn)), "feats": {}, "acc": {}}
    for feat in regimes["CV"]:
        r["feats"][feat] = {
            "CV_vs_NOSELF": diff_stats(regimes["CV"][feat], regimes["NOSELF"][feat]),
            "CV_vs_NOFOLD": diff_stats(regimes["CV"][feat], regimes["NOFOLD"][feat]),
            "CV_vs_LEAK": diff_stats(regimes["CV"][feat], regimes["LEAK"][feat]),
        }
    # predictive accuracy of the leading surface feature under each regime
    for feat in ["srf_nbr_d", "srf_nbrcal_d", "dipint_d", "form_mean_d", "tvt_dense_d"]:
        r["acc"][feat] = {
            reg: float(np.sqrt(np.mean((regimes[reg][feat] - truth_d) ** 2)))
            for reg in regimes
        }
    results[wid] = r
    for feat in ["srf_nbr_d", "srf_nbrcal_d", "dipint_d", "form_mean_d", "tvt_dense_d"]:
        f = r["feats"][feat]
        print(f"  {feat:16s} dCV-NOSELF rmse={f['CV_vs_NOSELF']['rmse']:.6f} "
              f"dCV-NOFOLD rmse={f['CV_vs_NOFOLD']['rmse']:.4f} "
              f"dCV-LEAK rmse={f['CV_vs_LEAK']['rmse']:.4f} | "
              f"acc CV={r['acc'][feat]['CV']:.3f} NOFOLD={r['acc'][feat]['NOFOLD']:.3f} "
              f"LEAK={r['acc'][feat]['LEAK']:.3f}", flush=True)
    print(f"  ({time.time()-tw:.0f}s)", flush=True)

payload = {
    "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    "n_train_wells": len(train_wids),
    "sample_wells": SAMPLE,
    "regimes": {
        "LEAK": "imputers on all 773, self_wid=None (self-well included)",
        "CV": "imputers on all 773, self_wid=w (what full249/exp242 does in train mode)",
        "NOSELF": "imputers rebuilt on 772 (w dropped), self_wid=None",
        "NOFOLD": "imputers rebuilt on 773-minus-fold(w), self_wid=None",
    },
    "results": results,
}
with open(OUT / "imputer_leak.json", "w") as f:
    json.dump(payload, f, indent=2)
print(f"\nwrote {OUT/'imputer_leak.json'}", flush=True)
