"""Validate exp218_tuning_matrix.npz reproduces the exp218 protocol end-to-end:
  (1) masks reconstructed from saved es_wells == harness R._fold_es_masks (bit identical)
  (2) LGB aug_top50 on the matrix reproduces exp218 pp=8.3427 (X/target/folds/es/d41/apply_pp all correct)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp218")); import exp218_run as R

Z = np.load(os.path.join(HERE, "exp218_tuning_matrix.npz"), allow_pickle=True)
X = Z["X"]; feats = list(Z["feats"]); tgt = Z["target"].astype(np.float64)
well = Z["well"].astype(str); folds = Z["folds"]; d41 = Z["d41"]
aug50 = list(Z["aug50"]); aug30 = list(Z["aug30"])
print(f"X {X.shape} feats {len(feats)} aug30==prefix30: {aug30 == aug50[:30]}")

# (1) mask reconstruction vs harness
harness = R._fold_es_masks(folds, well)
ok = True
for f in range(5):
    esw = Z[f"es_wells_f{f}"].astype(str)
    es_mask = np.isin(well, esw)
    te = folds == f
    fit_mask = (folds != f) & ~es_mask
    hte, hfit, hes = harness[f]
    if not (np.array_equal(te, hte) and np.array_equal(fit_mask, hfit) and np.array_equal(es_mask, hes)):
        ok = False; print(f"  fold{f} MASK MISMATCH")
print(f"(1) masks reconstructed from es_wells == harness: {'OK' if ok else 'FAIL'}")

# (2) reproduce exp218 LGB aug_top50 (pp target 8.3427)
mi = feats.index("md_since"); pi = feats.index("pf_ancc_delta")
md_since = X[:, mi].astype(np.float64); pf_delta = X[:, pi].astype(np.float64)
import lightgbm as lgb
pred = np.zeros(len(X))
for f in range(5):
    esw = Z[f"es_wells_f{f}"].astype(str); es_mask = np.isin(well, esw)
    te = folds == f; fit_mask = (folds != f) & ~es_mask
    t0 = time.time()
    m = lgb.LGBMRegressor(objective="regression", n_estimators=R.ES_MAXCAP, learning_rate=R.LR,
                          num_leaves=R.NUM_LEAVES, max_depth=-1, min_child_samples=R.MIN_LEAF,
                          reg_lambda=R.L2, max_bin=255, n_jobs=8, random_state=0, verbosity=-1)
    m.fit(X[fit_mask], tgt[fit_mask].astype(np.float32),
          eval_set=[(X[es_mask], tgt[es_mask].astype(np.float32))], eval_metric="rmse",
          callbacks=[lgb.early_stopping(R.ES_ROUNDS, verbose=False)])
    pred[te] = m.predict(X[te], num_iteration=m.best_iteration_)
    print(f"  lgb fold{f}: best_iter={m.best_iteration_} ({time.time()-t0:.0f}s)")
raw = float(np.sqrt(np.mean((pred - tgt) ** 2)))
d_sub1 = E.apply_pp(md_since, pred, pf_delta, **E.PP)
pp = float(np.sqrt(np.mean((d_sub1 - tgt) ** 2)))
ws = np.round(np.arange(0, 1.0001, 0.05), 2)
bb = min(float(np.sqrt(np.mean((w * d41 + (1 - w) * d_sub1 - tgt) ** 2))) for w in ws)
print(f"(2) LGB aug_top50 from matrix: raw={raw:.4f} pp={pp:.4f} blend={bb:.4f}  "
      f"(exp218 expects raw=8.3605 pp=8.3427 blend=7.8973)  "
      f"{'OK' if abs(pp - 8.3427) < 1e-3 else 'MISMATCH'}")
