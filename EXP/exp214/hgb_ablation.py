"""
exp214 — モデルの観点の比較: 純GR WARP(sequence CNN + dTVT cumsum 積分)と **完全同一の自坑井
入力(GR7ch/幾何8ch)** を、point-wise の HGB(勾配ブースティング)に食わせるとどうなるか。

狙い: 「WARP の そこそこ精度は、GR ではなく (a) 幾何 + (b) dTVT積分アンカー + (c) シーケンス
アーキ のどれが効いているか」の内、**モデルクラス**を切り分ける。

- 過去の GR-in-ML(exp075/072 HGB)は GR importance≈0、効いたのは **cross-well 近傍幾何(geom_drift_o)**
  で 10.41 だった。本 exp では cross-well 特徴を一切使わず、WARP と同じ **自坑井のみ**の G/R/G+R を
  point-wise HGB に入れて standalone honest CV と permutation importance を測る。
- WARP と同じ target(delta = TVT - last_tvt)・同じ recovered_fold・同じ 773井 プールで比較可能。
- PF(exp201)との誤差相関も測り、「脱相関は sequence アーキ由来か point-wise でも出るか」を見る。

  ../exp008/.venv/bin/python hgb_ablation.py
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"

CH_NAMES = ["hgr", "gr_d1", "gr_d2", "gr_env", "gr_sm5", "gr_sm15", "gr_lstd",
            "z_rel", "dzdmd", "dxdmd", "dydmd", "md_since", "frac", "dxy", "azimuth"]
GR_IDX = list(range(0, 7)); GEOM_IDX = list(range(7, 15))
SETS = {"geom": GEOM_IDX, "gr": GR_IDX, "all": list(range(15))}

HGB_KW = dict(max_iter=400, learning_rate=0.05, max_depth=None, max_leaf_nodes=63,
              min_samples_leaf=200, l2_regularization=1.0, random_state=0)


def build_matrix(wells):
    """全評価点を1行に展開。X(N,15), y=delta, wid_idx, last_tvt/true(復元用), fold。"""
    Xs, ys, wid_of_row, fold_of_row = [], [], [], []
    meta = []  # per well: (wid, start, n, last_tvt, fold, true)
    row = 0
    for wi, w in enumerate(wells):
        f = w["features"].astype(np.float32); n = f.shape[0]
        Xs.append(f); ys.append(w["target_delta"].astype(np.float32))
        wid_of_row.append(np.full(n, wi, np.int32)); fold_of_row.append(np.full(n, w["fold"], np.int8))
        meta.append(dict(wid=w["wid"], start=row, n=n, last_tvt=w["last_tvt"],
                         fold=w["fold"], true=w["target_tvt"].astype(np.float32)))
        row += n
    return (np.concatenate(Xs), np.concatenate(ys),
            np.concatenate(wid_of_row), np.concatenate(fold_of_row), meta)


def honest_oof(X, y, fold_row, cols):
    """5-fold honest OOF の delta 予測(各点を除外foldのmodelで)。"""
    oof = np.full(len(y), np.nan, np.float32)
    Xc = X[:, cols]
    for f in range(5):
        tr = fold_row != f; va = fold_row == f
        m = HistGradientBoostingRegressor(**HGB_KW)
        m.fit(Xc[tr], y[tr])
        oof[va] = m.predict(Xc[va]).astype(np.float32)
    return oof


def main():
    wells = joblib.load(CACHE)
    X, y, wid_row, fold_row, meta = build_matrix(wells)
    N = len(y)
    true = np.concatenate([m["true"] for m in meta])
    last = np.concatenate([np.full(m["n"], m["last_tvt"], np.float32) for m in meta])
    flat = float(np.sqrt(np.mean((true - last) ** 2)))
    print(f"[exp214 HGB] N_eval={N:,} wells={len(meta)} flat={flat:.4f} (want 15.9099)", flush=True)

    # PF for corr
    pf = pf_true = None
    if EXP201.exists():
        d = np.load(EXP201, allow_pickle=True)
        wid_order = [m["wid"] for m in meta]
        if list(d["wid"]) == wid_order:
            pf = d["base"]; pf_true = d["true"]

    results = {}
    for name, cols in SETS.items():
        t0 = time.time()
        oof_delta = honest_oof(X, y, fold_row, cols)
        pred_tvt = oof_delta + last
        cv = float(np.sqrt(np.mean((pred_tvt - true) ** 2)))
        rec = dict(cv=cv, n_feat=len(cols), time_s=time.time() - t0)
        line = f"[HGB {name:4s}] {len(cols):2d}ch  honest OOF = {cv:.4f}"
        if pf is not None:
            err = pred_tvt - true
            corr = float(np.corrcoef(err, pf - pf_true)[0, 1])
            pf_pool = float(np.sqrt(np.mean((pf - pf_true) ** 2)))
            sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred_tvt - true) ** 2)))
                     for wb in np.arange(0.5, 1.001, 0.05)}
            bw = min(sweep, key=sweep.get)
            rec.update(pf_corr=corr, blend_w=bw, blend=sweep[bw], blend_delta=sweep[bw] - pf_pool)
            line += f" | PF corr={corr:.4f} | PF×HGB w={bw}={sweep[bw]:.4f} (Δ={sweep[bw]-pf_pool:+.4f})"
        print(line + f"  ({rec['time_s']:.0f}s)", flush=True)
        np.savez_compressed(HERE / f"oof_hgb_{name}.npz",
                            wid=np.array([m["wid"] for m in meta]),
                            pred=np.concatenate([pred_tvt[m["start"]:m["start"]+m["n"]] for m in meta]),
                            true=true)
        results[name] = rec

    # permutation importance on the full 15ch (fold0 holdout) — 再現: GR importance≈0?
    print("\n[exp214 HGB] permutation importance (all 15ch, fold0 holdout, n_repeats=5)...", flush=True)
    tr = fold_row != 0; va = fold_row == 0
    m = HistGradientBoostingRegressor(**HGB_KW).fit(X[tr], y[tr])
    # subsample val rows for speed (importance is stable)
    rng = np.random.RandomState(0)
    idx = rng.choice(np.where(va)[0], size=min(200_000, va.sum()), replace=False)
    pi = permutation_importance(m, X[idx], y[idx], n_repeats=5, random_state=0, n_jobs=4)
    imp = sorted(zip(CH_NAMES, pi.importances_mean, pi.importances_std), key=lambda t: -t[1])
    imp_list = []
    for nm, mu, sd in imp:
        kind = "GR" if CH_NAMES.index(nm) < 7 else "GEOM"
        print(f"    {nm:8s} [{kind:4s}]  imp={mu:.4f} ± {sd:.4f}", flush=True)
        imp_list.append(dict(feat=nm, kind=kind, imp=float(mu), std=float(sd)))

    out = dict(flat=flat, hgb_kw=HGB_KW, sets=results, importance=imp_list)
    json.dump(out, open(HERE / "res_hgb.json", "w"), indent=2, default=str)
    print("\n[exp214 HGB] saved res_hgb.json", flush=True)


if __name__ == "__main__":
    main()
