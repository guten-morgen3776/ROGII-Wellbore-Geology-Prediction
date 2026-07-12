"""
exp224: numba.cuda HMM の Kaggle T4 ベンチマークNB を生成(自己完結)。
検証済み hmm2_gpu.py(prep+tables)/ hmm2_cuda.py(kernels+driver)を inline 化。

  python build_bench_nb.py  -> bench_exp224_cuda_nb.ipynb

full-773 honest CV(train, 真値あり)+ 速度を測る = 提出でなくベンチ。GPU(T4)必須。
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))

# --- 検証済みソースを inline 化 ---
gpu_src = open(os.path.join(HERE, "hmm2_gpu.py")).read()   # _prep/_build_tables/_identity_pad_tables ほか(torch有=Kaggleで可)
cuda_src = open(os.path.join(HERE, "hmm2_cuda.py")).read()
# hmm2_cuda 内のクロスインポートを除去(同一NBに hmm2_gpu を先に inline 済みのため)
cuda_src = cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n", "")

MD0 = """# exp224 — numba.cuda HMM **ベンチマーク**(full-773 honest CV + 速度)@ Kaggle T4

exp223 の厳密HMM forward-backward を numba.cuda 融合カーネル化したもの([hmm2_cuda.py])の
**速度と CV等価**を実測する(train 773井, 真値あり = 提出でなくベンチ)。

## 🗂️ アタッチ / 実行要件
| 用途 | Kaggle パス | 必須 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ 必須 |

- **Accelerator = GPU (T4)** ← 必須(numba.cuda)。Settings → Accelerator → GPU T4 ×2 でも1枚使用。
- 外部モデル/重み: 不要(HMMは各井自己完結)。出力: `/kaggle/working/cv773_cuda.npz`(HMM OOF予測)。
- パスと実行規模は次の「🗂️ 設定」セル1つに集約。**まず `N_WELLS=20` で smoke → 0(全773)で本番**。

## 合否ゲート
- **pooled CV が CPU 11.0444 と |Δ|≤0.02** なら CV等価。**pooled persist = 15.9099**(全773時)で集計健全。
- 速度 = s/well と総時間を出力(CPUは97分/773=7.5s/well相当のマルチプロセス)。
"""

CELL_CFG = '''import os
# =========================================================
# 🗂️ 設定  ここだけ直せば全て済む
# =========================================================
COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
if not os.path.isdir(os.path.join(COMP_DIR, "train")):
    for _c in ("/kaggle/input/rogii-wellbore-geology-prediction", "input"):
        if os.path.isdir(os.path.join(_c, "train")):
            COMP_DIR = _c; break

N_WELLS   = 0      # 0 = 全773井。★まず 20 で smoke → 0 で本番
BUDGET_GB = 8.0    # alpha メモリ予算(T4 16GB なら 8 で安全)
TPB       = 128    # threads / block

print(("OK  " if os.path.isdir(os.path.join(COMP_DIR, "train")) else "⚠ MISSING ") + f"COMP_DIR={COMP_DIR}")

from numba import cuda
print("cuda.is_available():", cuda.is_available())
assert cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"
_d = cuda.get_current_device()
try:
    print("GPU:", _d.name.decode())
except Exception:
    print("GPU:", _d.name)
'''

CELL_PF = '''# --- データ読込(pf_common 相当を COMP_DIR 版で inline) ---
import glob
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")


def train_dir():
    return os.path.join(COMP_DIR, "train")


def list_train_wells(base=None):
    base = base or train_dir()
    return sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(base, "*__horizontal_well.csv")))


def load_well(wid, base):
    hw = pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(base, f"{wid}__typewell.csv"))
    return hw, tw
'''

CELL_DRIVER = '''# --- ベンチ本体: T ソート+メモリ予算で動的Bバケット → run_batch_cuda → pooled CV + 速度 ---
import time

CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
           sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")


def make_buckets(preps, budget_gb):
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    budget = budget_gb * 1e9
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur)
        Pmax = max(preps[j]["em"].shape[1] for j in cur)
        need = (Tmax + 1) * len(cur) * Pmax * 41 * 4
        if need > budget and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


base = train_dir()
wells = list_train_wells(base)
if N_WELLS:
    wells = wells[:N_WELLS]

preps, wids, trues = [], [], []
for w in wells:
    hw, tw = load_well(w, base)
    S = _prep(hw, tw, **CFG)
    if S is None or "TVT" not in hw.columns:
        continue
    ev = hw["TVT_input"].isna().to_numpy()
    preps.append(S); wids.append(w)
    trues.append(hw["TVT"].to_numpy(float)[ev])
    S["last_tvt"] = float(hw[hw["TVT_input"].notna()]["TVT_input"].iloc[-1])
print("prepped", len(preps), "wells")

buckets = make_buckets(preps, BUDGET_GB)
print(len(buckets), "buckets, sizes", min(len(b) for b in buckets), "-", max(len(b) for b in buckets))

# warmup(JITコンパイルを計測から除外)
_ = run_batch_cuda([preps[i] for i in buckets[0]], tpb=TPB)

preds = [None] * len(preps)
t0 = time.time()
for bi, bk in enumerate(buckets):
    res = run_batch_cuda([preps[i] for i in bk], tpb=TPB)
    for i, (mean, std) in zip(bk, res):
        preds[i] = mean
    if (bi + 1) % 10 == 0:
        print(f"bucket {bi+1}/{len(buckets)}  {time.time()-t0:.0f}s")
dt = time.time() - t0

sse = per = n = 0.0
for i in range(len(preps)):
    t = trues[i]; p = preds[i]
    sse += float(np.sum((t - p) ** 2))
    per += float(np.sum((t - preps[i]["last_tvt"]) ** 2))
    n += len(t)
pooled = float(np.sqrt(sse / n)); pooled_per = float(np.sqrt(per / n))

print("=" * 54)
print(f"wells            : {len(preps)}")
print(f"pooled HMM(cuda) : {pooled:.4f}   (CPU=11.0444, |Δ|<=0.02 で CV等価)")
print(f"pooled persist   : {pooled_per:.4f}   (全773なら 15.9099 で集計健全)")
print(f"time             : {dt:.0f}s   ({dt/len(preps):.3f} s/well, {len(buckets)} buckets)")

flat_true = np.concatenate(trues)
flat_pred = np.concatenate([preds[i] for i in range(len(preps))])
np.savez("/kaggle/working/cv773_cuda.npz", wid=np.array(wids),
         n=np.array([len(t) for t in trues]), true=flat_true, hmm=flat_pred)
print("saved /kaggle/working/cv773_cuda.npz  (HMM OOF 予測=後段ブレンド突合用)")
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {
    "cells": [md(MD0), code(CELL_CFG), code(CELL_PF), code(gpu_src), code(cuda_src), code(CELL_DRIVER)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

# 健全性スキャン
txt = json.dumps(nb)
assert "from hmm2_gpu import" not in txt, "クロスインポートが残存"
assert "cache=True" not in txt, "njit cache=True が混入(Kaggleノートで失敗)"
assert "run_batch_cuda" in txt and "_prep" in txt and "@cuda.jit" in txt

out = os.path.join(HERE, "bench_exp224_cuda_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "| cells", len(nb["cells"]))
