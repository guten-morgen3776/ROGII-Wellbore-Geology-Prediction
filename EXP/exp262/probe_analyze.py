#!/usr/bin/env python3
"""probe の集計: 井単位 bootstrap + 「gain の正体」診断 + probe.json / probe.png 出力."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe_shuffle import make_shuffle  # noqa: E402

XY = HERE.parent / "exp242" / "artifacts" / "full" / "Xy.parquet"
OUT = HERE / "artifacts" / "leak_audit"
RUNS = OUT / "probe_runs"
NW = 250

tbl = ds.dataset(str(XY), format="parquet").to_table(columns=["well", "target"])
wells = tbl.column("well").to_numpy(zero_copy_only=False).astype(str)
y = tbl.column("target").to_numpy(zero_copy_only=False).astype(np.float32)
_, fi = np.unique(wells, return_index=True)
keep = set(wells[np.sort(fi)][:NW])
hi = int(np.max(np.nonzero(np.isin(wells, list(keep)))[0])) + 1
wells, y = wells[:hi], y[:hi]
uw, inv = np.unique(wells, return_inverse=True)
nW = len(uw)


def const_oof(yv):
    o = np.empty(len(yv), np.float64)
    for tr, va in GroupKFold(5).split(np.arange(len(yv)), yv, wells):
        o[va] = yv[tr].mean()
    return o


def boot(se_a, se_b, n=10000, seed=0):
    """井単位 bootstrap で RMSE(a) - RMSE(b) の分布。se_* は行ごとの二乗誤差。"""
    rng = np.random.default_rng(seed)
    sa = np.bincount(inv, weights=se_a, minlength=nW)
    sb = np.bincount(inv, weights=se_b, minlength=nW)
    cnt = np.bincount(inv, minlength=nW).astype(np.float64)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, nW, nW)
        c = cnt[idx].sum()
        d[i] = np.sqrt(sa[idx].sum() / c) - np.sqrt(sb[idx].sum() / c)
    return d


res = {"n_wells": nW, "n_rows": int(len(y)), "runs": {}}
MODES = [("control", "probe_control_w250", 20260721),
         ("shuffle_full", "probe_shuffle_full_w250", 20260721),
         ("shuffle_level", "probe_shuffle_level_w250", 20260721),
         ("shuffle_full_seed777", "probe_shuffle_full_s777", 777),
         ("pc_broken_folds", "probe_pc_broken_folds_w250", 20260721),
         ("pc_level_leak", "probe_pc_level_leak_w250", 20260721)]

for name, tag, sd in MODES:
    mode = ("control" if name in ("control", "pc_level_leak")
            else "shuffle_level" if name == "shuffle_level" else "shuffle_full")
    yv = y.astype(np.float64) if mode == "control" else make_shuffle(wells, y, mode, sd)[0].astype(np.float64)
    oof = np.load(RUNS / tag / "oof.npy").astype(np.float64)
    assert len(oof) == len(yv)
    co = const_oof(yv)
    se_m, se_c, se_p = (yv - oof) ** 2, (yv - co) ** 2, yv ** 2
    d_const = boot(se_c, se_m, seed=1)      # const - model : >0 なら model が勝ち
    d_pers = boot(se_p, se_m, seed=2)
    r = {
        "rmse_model": float(np.sqrt(se_m.mean())),
        "rmse_const_mean": float(np.sqrt(se_c.mean())),
        "rmse_persistence": float(np.sqrt(se_p.mean())),
        "gain_vs_persistence": float(np.sqrt(se_p.mean()) - np.sqrt(se_m.mean())),
        "gain_vs_const_mean": float(np.sqrt(se_c.mean()) - np.sqrt(se_m.mean())),
        "boot_gain_vs_const_ci95": [float(np.percentile(d_const, 2.5)), float(np.percentile(d_const, 97.5))],
        "boot_P_model_better_than_const": float((d_const > 0).mean()),
        "boot_gain_vs_pers_ci95": [float(np.percentile(d_pers, 2.5)), float(np.percentile(d_pers, 97.5))],
        "boot_P_model_better_than_pers": float((d_pers > 0).mean()),
    }
    sm = json.loads((RUNS / tag / "summary.csv").read_text().splitlines()[0]) if False else None
    import csv
    with open(RUNS / tag / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    r["best_iters"] = [int(float(x["best_iteration"])) for x in rows if int(float(x["fold"])) > 0]
    r["level_resid"] = float([x for x in rows if int(float(x["fold"])) == 0][0]["level_resid"])
    r["swing_resid"] = float([x for x in rows if int(float(x["fold"])) == 0][0]["swing_resid"])
    res["runs"][name] = r
    print(name, json.dumps(r, indent=1))

# --- gain の正体診断: eval ゾーン内の相対位置と |target| の関係（shuffle 後も残る構造）
pos = np.empty(len(y))
for w in range(nW):
    m = inv == w
    k = m.sum()
    pos[m] = np.arange(k) / max(k - 1, 1)
ys = make_shuffle(wells, y, "shuffle_full", 20260721)[0].astype(np.float64)
bins = np.clip((pos * 5).astype(int), 0, 4)
res["position_structure_survives_shuffle"] = {
    "note": "target = TVT - last_tvt なので評価ゾーン先頭では必ず ~0。"
            "ドナー系列も同じ性質を持つため shuffle 後も位置依存の分散構造が残り、"
            "GBDT はこれを relpos 系特徴から学べる（リークではない）。",
    "rms_target_by_relpos_quintile_original": [float(np.sqrt((y[bins == b].astype(np.float64) ** 2).mean())) for b in range(5)],
    "rms_target_by_relpos_quintile_shuffled": [float(np.sqrt((ys[bins == b] ** 2).mean())) for b in range(5)],
}
print(json.dumps(res["position_structure_survives_shuffle"], ensure_ascii=False, indent=1))

(OUT / "probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("wrote", OUT / "probe.json")
