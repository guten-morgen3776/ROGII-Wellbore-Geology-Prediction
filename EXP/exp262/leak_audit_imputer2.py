#!/usr/bin/env python3
"""exp262 leak audit pass 2: fold-mate (transductive) component at scale.

The imputers are built from ALL 773 train wells with query-time self-exclusion.
In CV, the valid well's neighbours therefore include its 154 fold-mates.
Question: does that make the imputer-derived features SYSTEMATICALLY more accurate
than they would be under a strict fold-honest build?

NOFOLD imputers depend only on the fold, so build 5 sets once and reuse over many wells.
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

_CACHE = {}
_orig = pd.read_csv


def cached(p, usecols=None, **kw):
    key = (str(p), tuple(usecols) if isinstance(usecols, (list, tuple)) else str(usecols))
    if key not in _CACHE:
        _CACHE[key] = _orig(p, usecols=usecols, **kw)
    return _CACHE[key].copy()


import public_xgb_train19_source as S  # noqa: E402

S.pd.read_csv = cached
FORMATIONS = S.FORMATIONS
TRAIN = DATA / "train"
wids = [p.stem.replace("__horizontal_well", "") for p in sorted(TRAIN.glob("*__horizontal_well.csv"))]

from sklearn.model_selection import GroupKFold  # noqa: E402

groups = pd.read_parquet(ROOT / "EXP/exp242/artifacts/full/Xy.parquet", columns=["well"])["well"].to_numpy()
fold_of = {}
for k, (_t, va) in enumerate(GroupKFold(n_splits=5).split(np.zeros((len(groups), 1)), np.zeros(len(groups)), groups), 1):
    for w in np.unique(groups[va]):
        fold_of[w] = k

N_PER_FOLD = int(os.environ.get("N_PER_FOLD", "20"))
rng = np.random.default_rng(42)
sample = []
for k in range(1, 6):
    cand = sorted([w for w in wids if fold_of.get(w) == k])
    sample += list(rng.choice(cand, size=min(N_PER_FOLD, len(cand)), replace=False))
print(f"sample {len(sample)} wells", flush=True)

t0 = time.time()
FULL = {"FI": S.FormationPlaneKNN(wids, TRAIN), "DI": S.DenseANCCImputer(wids, TRAIN),
        "SI": S.SurfaceImputer(wids, TRAIN), "DF": S.DipField(wids, TRAIN)}
NOFOLD = {}
for k in range(1, 6):
    sub = [w for w in wids if fold_of.get(w) != k]
    NOFOLD[k] = {"FI": S.FormationPlaneKNN(sub, TRAIN), "DI": S.DenseANCCImputer(sub, TRAIN),
                 "SI": S.SurfaceImputer(sub, TRAIN), "DF": S.DipField(sub, TRAIN)}
    print(f"  NOFOLD[{k}] built from {len(sub)} wells ({time.time()-t0:.0f}s)", flush=True)


def probe(imp, ev, kn, self_wid):
    Xe = ev["X"].to_numpy(float); Ye = ev["Y"].to_numpy(float); Ze = ev["Z"].to_numpy(float)
    xy_ev = np.column_stack([Xe, Ye])
    lk = kn.iloc[-1]
    x0, y0, z0 = float(lk["X"]), float(lk["Y"]), float(lk["Z"])
    last_tvt = float(lk["TVT_input"]); s0 = last_tvt + z0
    Xk = kn["X"].to_numpy(float); Yk = kn["Y"].to_numpy(float)
    sk = kn["TVT_input"].to_numpy(float) + kn["Z"].to_numpy(float)
    o = {}
    surf, std, _ = imp["SI"].impute(xy_ev, self_wid=self_wid)
    o["srf_nbr_d"] = surf.astype(float) - Ze - last_tvt
    sk_hat, _, _ = imp["SI"].impute(np.column_stack([Xk, Yk]), self_wid=self_wid)
    bias = float(np.median(sk - sk_hat.astype(float)))
    o["srf_nbrcal_d"] = surf.astype(float) + bias - Ze - last_tvt
    a, b, _ = imp["DF"].gradient(xy_ev, self_wid=self_wid)
    ds = a * np.diff(np.concatenate([[x0], Xe])) + b * np.diff(np.concatenate([[y0], Ye]))
    o["dipint_d"] = s0 + np.cumsum(ds) - Ze - last_tvt
    ktvt = kn["TVT_input"].to_numpy(np.float32); kz = kn["Z"].to_numpy(np.float32)
    z_ev = Ze.astype(np.float32)
    fe, _ = imp["FI"].impute(xy_ev, self_wid=self_wid)
    fk, _ = imp["FI"].impute(np.column_stack([Xk, Yk]), self_wid=self_wid)
    fl = []
    for i in range(len(FORMATIONS)):
        bf, _, _ = S.seg_b_well(ktvt, kz, fk[:, i])
        fl.append((-z_ev + fe[:, i] + bf).astype(np.float64))
    o["form_mean_d"] = np.stack(fl, 1).mean(1) - last_tvt
    da, _, _ = imp["DI"].impute(xy_ev, self_wid=self_wid)
    dk, _, _ = imp["DI"].impute(np.column_stack([Xk, Yk]), self_wid=self_wid)
    bd, _, _ = S.seg_b_well(ktvt, kz, dk)
    o["tvt_dense_d"] = (-z_ev + da + bd).astype(np.float64) - last_tvt
    return o


FEATS = ["srf_nbr_d", "srf_nbrcal_d", "dipint_d", "form_mean_d", "tvt_dense_d"]
rows = []
for i, wid in enumerate(sample):
    hw = _orig(TRAIN / f"{wid}__horizontal_well.csv")
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) < 10:
        continue
    k = fold_of[wid]
    truth = hw.loc[ev.index, "TVT"].to_numpy(float) - float(kn.iloc[-1]["TVT_input"])
    pcv = probe(FULL, ev, kn, wid)
    pnf = probe(NOFOLD[k], ev, kn, None)
    r = {"well": wid, "fold": k, "n_ev": int(len(ev))}
    for f in FEATS:
        r[f"{f}__cv"] = float(np.sqrt(np.mean((pcv[f] - truth) ** 2)))
        r[f"{f}__nofold"] = float(np.sqrt(np.mean((pnf[f] - truth) ** 2)))
        r[f"{f}__delta_rmse"] = float(np.sqrt(np.mean((pcv[f] - pnf[f]) ** 2)))
    rows.append(r)
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(sample)} ({time.time()-t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "imputer_nofold_perwell.csv", index=False)

summary = {}
print("\n=== pooled over %d wells (point-weighted) ===" % len(df))
for f in FEATS:
    # point-weighted pooled RMSE
    w = df["n_ev"].to_numpy(float)
    cv = float(np.sqrt(np.sum(w * df[f"{f}__cv"] ** 2) / w.sum()))
    nf = float(np.sqrt(np.sum(w * df[f"{f}__nofold"] ** 2) / w.sum()))
    dl = float(np.sqrt(np.sum(w * df[f"{f}__delta_rmse"] ** 2) / w.sum()))
    wins = int((df[f"{f}__cv"] < df[f"{f}__nofold"]).sum())
    summary[f] = {"pooled_rmse_CV": cv, "pooled_rmse_NOFOLD": nf,
                  "pooled_delta_ft": dl, "n_wells_CV_better": wins, "n_wells": int(len(df))}
    print(f"  {f:14s} CV={cv:8.3f}  NOFOLD={nf:8.3f}  (CV-NOFOLD={cv-nf:+7.3f})  "
          f"|delta|={dl:7.3f}ft  CV better in {wins}/{len(df)} wells", flush=True)

json.dump({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "n_wells": int(len(df)),
           "n_per_fold": N_PER_FOLD, "summary": summary},
          open(OUT / "imputer_nofold_summary.json", "w"), indent=2)
print("\nwrote", OUT / "imputer_nofold_summary.json")
