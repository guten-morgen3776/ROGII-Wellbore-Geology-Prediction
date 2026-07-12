"""
exp224: GPU版 HMM(numba.cuda)単体の提出NB生成(LB確認用, ブレンドなし)。

exp223 の CPU版 standalone 提出NB(submission_exp223_hmm_nb)の GPU版。
CV は CPU と等価([[exp224]] 11.0503 vs 11.0444)だが GPU版そのものの LB を測る。

  python build_hmm_submission_nb.py  -> submission_exp224_hmm_gpu_nb.ipynb

GPU(T4)必須。test ~200井で推論 ~8-15分。出力 submission.csv(id,tvt)。
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- 検証済み HMM 実装を inline(exp226 提出NB と同一手順)----
gpu_src = open(os.path.join(HERE, "hmm2_gpu.py")).read()          # _prep/_build_tables/_identity_pad_tables(torch有=Kaggle可)
cuda_src = open(os.path.join(HERE, "hmm2_cuda.py")).read()
cuda_src = cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n", "")
assert "from hmm2_gpu import" not in cuda_src
assert "cache=True" not in (gpu_src + cuda_src), "njit cache=True 混入(Kaggleノートで失敗)"

MD0 = """# exp224 — GPU版 HMM(numba.cuda)**standalone** submission(LB確認用)

exp223 の厳密2次 HMM forward-backward スムーサーを exp224 で numba.cuda 融合カーネル化したもの([hmm2_cuda.py])の
**単体 LB を測る**(ブレンドなし)。CPU版と CV等価([[exp224]]: pooled 11.0503 vs CPU 11.0444, Δ+0.006)。

## 🗂️ アタッチ / 実行要件
| 用途 | Kaggle パス | 必須 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ 必須 |

- **Accelerator = GPU (T4)** ← 必須(numba.cuda)。外部モデル/重み: **不要**(HMMは各井自己完結)。
- 出力: `submission.csv`(id,tvt)。想定 ~8-15分(test ~200井, 2.5s/well)。
- パスは冒頭「🗂️ パス設定」セル1つに集約。提出は **id 照合で map**(順序貼り付けバグは不採用)。
"""

CELL_CFG = '''import os
# =========================================================
# 🗂️ パス設定  ここだけ直せば全て済む(自動探索なし)
# =========================================================
COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
if not os.path.isdir(os.path.join(COMP_DIR, "test")):
    for _c in ("/kaggle/input/rogii-wellbore-geology-prediction", "input"):
        if os.path.isdir(os.path.join(_c, "test")):
            COMP_DIR = _c; break

BUDGET_GB = 6.0    # alpha メモリ予算(T4 16GB に余裕)
TPB       = 128    # threads / block

for _n, _p in [("COMP_DIR", COMP_DIR), ("test", os.path.join(COMP_DIR, "test")),
               ("sample_submission", os.path.join(COMP_DIR, "sample_submission.csv"))]:
    print(("OK  " if os.path.exists(_p) else "⚠ MISSING ") + f"{_n} = {_p}")

from numba import cuda
print("cuda.is_available():", cuda.is_available())
assert cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"
'''

CELL_DRIVER = '''# ===== GPU HMM を test 全井で推論 → submission.csv(id照合, 単体) =====
import os, glob, time
import numpy as np, pandas as pd

HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")  # ★exp224 CV=11.05 の構成
TEST_DIR = os.path.join(COMP_DIR, "test")
SAMPLE   = os.path.join(COMP_DIR, "sample_submission.csv")


def _load(wid):
    hw = pd.read_csv(os.path.join(TEST_DIR, wid + "__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TEST_DIR, wid + "__typewell.csv"))
    return hw, tw


def _buckets(preps, budget_gb):
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur); Pmax = max(preps[j]["em"].shape[1] for j in cur)
        if (Tmax + 1) * len(cur) * Pmax * 41 * 4 > budget_gb * 1e9 and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


twells = sorted(os.path.basename(f).split("__")[0]
                for f in glob.glob(os.path.join(TEST_DIR, "*__horizontal_well.csv")))
print("test wells:", len(twells))

# prep(+ persistence フォールバック用 last_tvt を控える)
preps = []; pers_map = {}
for w in twells:
    hw, tw = _load(w)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    last_tvt = float(kn["TVT_input"].iloc[-1]) if len(kn) else 0.0
    for idx in ev.index.values:
        pers_map[f"{w}_{int(idx)}"] = last_tvt          # フォールバック値
    S = _prep(hw, tw, **HMM_CFG)
    if S is None:
        continue
    S["_wid"] = w; preps.append(S)

buckets = _buckets(preps, BUDGET_GB)
print(f"{len(preps)} wells, {len(buckets)} buckets (sizes {min(len(b) for b in buckets)}-{max(len(b) for b in buckets)})")

pred_map = {}
t0 = time.time()
for bi, b in enumerate(buckets):
    res = run_batch_cuda([preps[i] for i in b], tpb=TPB)
    for i, (mean, std) in zip(b, res):
        S = preps[i]
        for idx, val in zip(S["ev_index"], mean):
            v = float(val)
            pred_map[f"{S['_wid']}_{int(idx)}"] = v if np.isfinite(v) else pers_map.get(f"{S['_wid']}_{int(idx)}", 0.0)
    if (bi + 1) % 10 == 0:
        print(f"bucket {bi+1}/{len(buckets)}  {time.time()-t0:.0f}s")
print(f"HMM done: {len(pred_map)} preds in {time.time()-t0:.0f}s")

# ---- submission: sample_submission の id 順に map(順序貼り付けはしない)----
ss = pd.read_csv(SAMPLE)
ss["tvt"] = ss["id"].map(pred_map)
n_missing = int(ss["tvt"].isna().sum())
if n_missing:
    print("⚠ missing after HMM map:", n_missing, "→ persistence で補完")
    ss["tvt"] = ss["tvt"].fillna(ss["id"].map(pers_map))
assert ss["tvt"].isna().sum() == 0, "still missing after fallback"
ss.to_csv("submission.csv", index=False)
print(f"saved submission.csv {ss.shape} | tvt mean {ss['tvt'].mean():.2f} std {ss['tvt'].std():.2f}")
print(ss.head())
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


HMM_CODE = code(
    "# ===== GPU HMM 実装(exp224: hmm2_gpu prep/tables + hmm2_cuda 融合カーネル)=====\n"
    + gpu_src + "\n\n# ================= numba.cuda kernels =================\n" + cuda_src)

nb = {
    "cells": [md(MD0), code(CELL_CFG), HMM_CODE, code(CELL_DRIVER)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
    "nbformat": 4, "nbformat_minor": 5,
}

# 健全性
txt = json.dumps(nb)
assert "from hmm2_gpu import" not in txt and "cache=True" not in txt
assert "run_batch_cuda" in txt and "id" in txt
out = os.path.join(HERE, "submission_exp224_hmm_gpu_nb.ipynb")
json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
print("wrote", out, "| cells", len(nb["cells"]))
