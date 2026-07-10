"""Smoke-test LGB/XGB/CB early-stopping + best-iteration predict + NaN handling on synthetic data.
Verifies the exact API calls exp218_run.py will use, fast (no parquet)."""
import numpy as np
import time

rng = np.random.default_rng(0)
N, D = 60000, 20
X = rng.standard_normal((N, D)).astype(np.float32)
# inject NaN like the real PF features
X[rng.random(X.shape) < 0.05] = np.nan
y = (np.nan_to_num(X[:, :5]).sum(1) + 0.3 * rng.standard_normal(N)).astype(np.float32)
tr = slice(0, 45000); es = slice(45000, 52000); te = slice(52000, N)
Xf, yf = X[tr], y[tr]
Xe, ye = X[es], y[es]
Xt, yt = X[te], y[te]
NT = 8
CAP = 400
ROUNDS = 60


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def run_lgb():
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="regression", n_estimators=CAP, learning_rate=0.05,
                          num_leaves=63, max_depth=-1, min_child_samples=40, reg_lambda=10.0,
                          max_bin=255, n_jobs=NT, random_state=0, verbosity=-1)
    m.fit(Xf, yf, eval_set=[(Xe, ye)], eval_metric="rmse",
          callbacks=[lgb.early_stopping(ROUNDS, verbose=False)])
    bi = m.best_iteration_
    p = m.predict(Xt, num_iteration=bi)
    return bi, rmse(p, yt)


def run_xgb():
    import xgboost as xgb
    m = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=CAP, learning_rate=0.05,
                         tree_method="hist", grow_policy="lossguide", max_leaves=63, max_depth=0,
                         min_child_weight=40, reg_lambda=10.0, max_bin=256, n_jobs=NT,
                         random_state=0, early_stopping_rounds=ROUNDS, eval_metric="rmse")
    m.fit(Xf, yf, eval_set=[(Xe, ye)], verbose=False)
    bi = m.best_iteration
    p = m.predict(Xt, iteration_range=(0, bi + 1))
    return bi, rmse(p, yt)


def run_cb():
    from catboost import CatBoostRegressor
    m = CatBoostRegressor(loss_function="RMSE", iterations=CAP, learning_rate=0.05,
                          depth=6, min_data_in_leaf=40, l2_leaf_reg=10.0, border_count=255,
                          thread_count=NT, random_seed=0, od_type="Iter", od_wait=ROUNDS,
                          use_best_model=True, allow_writing_files=False, verbose=False)
    m.fit(Xf, yf, eval_set=(Xe, ye))
    bi = m.get_best_iteration()
    p = m.predict(Xt)
    return bi, rmse(p, yt)


for name, fn in [("lgb", run_lgb), ("xgb", run_xgb), ("cb", run_cb)]:
    t0 = time.time()
    try:
        bi, r = fn()
        print(f"[OK]  {name:4} best_iter={bi:4d} test_rmse={r:.4f}  ({time.time()-t0:.1f}s)")
    except Exception as e:
        import traceback
        print(f"[ERR] {name:4} {type(e).__name__}: {e}")
        traceback.print_exc()
