"""
exp160 ベンチ/正当性ハーネス。

- prep_wells(wells): {wid: prep dict}
- run_serial(ens_fn, preps): 各 well を逐次実行(プロセスノイズなしの公平な時間計測用)。
  返り値 dict(time, rmse, n_pts, preds)
- compare(predsA, predsB): max|diff|, 各wellの最大diff, pooled rmse diff

ens_fn(S) -> eval ゾーン予測 (np.ndarray, len = S['n'])
"""
import os, sys, time, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pf_common import prep_well, pooled_rmse, list_train_wells  # noqa: E402


def prep_wells(wells):
    preps = {}
    for w in wells:
        S = prep_well(w)
        if S is not None and S["true"] is not None:
            preps[w] = S
    return preps


def run_serial(ens_fn, preps, warmup=False):
    """逐次実行。warmup=True なら最初の1 well を計測前に1回回す(JIT等の暖機)。"""
    wells = list(preps.keys())
    if warmup and wells:
        ens_fn(preps[wells[0]])
    t0 = time.perf_counter()
    preds = {}
    for w in wells:
        preds[w] = np.asarray(ens_fn(preps[w]), dtype=np.float64)
    dt = time.perf_counter() - t0
    rmse, n = pooled_rmse(preds, preps)
    return dict(time=dt, rmse=rmse, n_pts=n, preds=preds)


def compare(predsA, predsB):
    """2つの {wid: pred} の差。"""
    keys = sorted(set(predsA) & set(predsB))
    maxabs = 0.0
    per_well = {}
    for k in keys:
        d = float(np.max(np.abs(predsA[k] - predsB[k])))
        per_well[k] = d
        maxabs = max(maxabs, d)
    worst = sorted(per_well.items(), key=lambda kv: -kv[1])[:5]
    return dict(max_abs=maxabs, worst=worst, n_wells=len(keys))


def save_preds(path, preds):
    np.savez_compressed(path, **{k: v for k, v in preds.items()})


def load_preds(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def default_wells(k=40):
    return list_train_wells()[:k]
