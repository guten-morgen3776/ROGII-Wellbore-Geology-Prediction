"""exp218 — 提出 NB 生成: aug_top50 **チューニング済 CatBoost(GPU)** standalone。

= exp202 の提出NB([../exp202/submission_exp202_nb.ipynb])の **HGB 学習器を CatBoost(exp218 tuned combo)に差し替え**た版。
  honest tw-fold 773 CV(apply_pp)= 8.2251(exp218 GPU tuning combo, HGB aug_top50 8.3540 を −0.129)。

★方針: exp202 の **検証済みセル(build_well / e70 / PF engine / exp195 / test特徴 / predict)を byte 完全流用**し、
  置換するのは 4 つだけ:
    (0) intro markdown → CB 版
    (+) 🗂️ パス設定セルを冒頭に挿入(単一集約, glob 廃止 ← CLAUDE.md 2026-07-10 ルール)
    (1) env → CFG.dataset_path = Path(COMP_DIR) + catboost import + GPU チェック
    (2) cfg_train → CB_KW(combo) + TRAIN_PARQUET fast-path
    (3) hgb_train → cb_train(CatBoost GPU, 10%well-holdout 早停止→best_iter→全train再fit)
  他セルは exp202 の aug_top50 特徴をそのまま生成 → CB がそれを消費。

  EXP/exp008/.venv/bin/python EXP/exp218/build_submission_nb.py
出力: EXP/exp218/submission_exp218_cb_nb.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "EXP", "exp202", "submission_exp202_nb.ipynb")
OUT = os.path.join(HERE, "submission_exp218_cb_nb.ipynb")

AUG50 = json.load(open(os.path.join(ROOT, "EXP", "exp202", "feature_sets_exp202.json")))["aug_topK"]["50"]
NEW = ["exp195_d", "pf_combined_d", "pf_seedstd"]
E70C = [c for c in AUG50 if c.startswith("e70_")]
PAR = [c for c in AUG50 if (not c.startswith("e70_")) and (c not in NEW)]
assert len(AUG50) == 50 and set(PAR) | set(E70C) | set(NEW) == set(AUG50)


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# ======================= (0) intro markdown =======================
INTRO = md("""# 🛢️ ROGII — exp218 提出: aug_top50 **チューニング済 CatBoost(GPU)** standalone

**honest tw-fold 773 CV(apply_pp)= 8.2251**（exp218 GPU tuning の combo。HGB aug_top50 **8.3540**→LB 8.139 を CV で **−0.129**）。
= exp202 提出NB（単一HGB, LB **8.139**）の **学習器を CatBoost に差し替え**た版。特徴・後処理・PF・exp195 は exp202 verbatim。

- **combo params**: `depth=4 / learning_rate=0.03 / l2_leaf_reg=1 / border_count=254 / task_type='GPU'`（[[exp218]] 主要param軽チューニング）。
  `min_data_in_leaf` は GPU SymmetricTree で無効のため未設定。深く(depth8/10)/`border128`/Bernoulli は悪化ゆえ不採用。
- 学習器以外は exp202 と同一 → **UK→exp195 差替の LB 転移(−0.71)の上に、HGB→CB の CV −0.13 が LB 転移するかを実測**。

## 🔌 アタッチするデータセット
| データ | Kaggle パス（🗂️ パス設定セルで指定） | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/competitions/rogii-wellbore-geology-prediction`（train/ test/ sample_submission.csv） | **必須** |
| **exp202_train_aug50.parquet** | `/kaggle/input/<slug>/exp202_train_aug50.parquet`（~480MB, exp202 と同一ファイル） | **必須**（train 特徴 fast-path＝CV 厳密一致） |
| 外部モデル/コード | — | **不要**（build_well=numba・PF=numba・exp195=numpy・CB=catboost） |

- **★Accelerator = GPU**（CatBoost `task_type='GPU'`。CPU だと tuned 挙動が再現しない）・**Internet**: Off 可・**出力**: `submission.csv`
- **コスト**: 隠し井あたり build_well + exp160 PF 2 arm(base/combined 各128seed) + exp195(numpy) は CPU(numba)で exp202 と同じ（PF律速, ≤9h 想定, 逼迫時 `N_SEEDS`→64）。CatBoost 学習は GPU で数分。

## CV↔LB を読む上の注意
- honest CV は **leak-free**（apply_pp α1/τ85/w_pf.09、exp195=PS前anchor+他井ドリフト内挿+幾何Zのみ）。
- ⚠ **これは honest CV**。HGB→CB の CV −0.129 が LB 8.139 を下回るかは本提出で実測（exp218 の bootstrap CI は僅かに0またぎ、GPU↔CPU エンジン差も +0.038 あるため過信禁物）。
""")


# ======================= (+) 🗂️ パス設定セル(冒頭に挿入) =======================
CELL_PATHS = code(r'''# ========================== 🗂️ パス設定(ここだけ直せば全て済む) ==========================
import os
from pathlib import Path
# コンペデータ(train/ test/ sample_submission.csv を含むディレクトリ)
COMP_DIR      = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
# exp202_train_aug50.parquet(train 特徴 fast-path, aug_top50)= exp202 提出と同一ファイル。
# ★別 slug でアタッチした場合はこの1行だけ実際のパスに変更。
TRAIN_PARQUET = "/kaggle/input/exp202-train-aug50/exp202_train_aug50.parquet"

for _lab, _p in [("COMP_DIR", COMP_DIR), ("TRAIN_PARQUET", TRAIN_PARQUET)]:
    print(("OK   " if os.path.exists(_p) else "⚠ MISSING ") + f"{_lab} = {_p}")
''')


# ======================= (1) env(Path(COMP_DIR)+catboost) =======================
ENV = code(r'''import os, glob, time, json, warnings, multiprocessing
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from joblib import Parallel, delayed
from catboost import CatBoostRegressor
warnings.filterwarnings("ignore")

NUMBA_OK = False
try:
    import numba
    from numba import njit, prange
    NUMBA_OK = True
    print(f"[numba] version={numba.__version__} threads={numba.get_num_threads()} (prange並列)")
except Exception as e:
    print(f"[numba] import失敗 -> numpy フォールバックで継続: {e!r}")

N_SEEDS = 128
N_PART  = 500
SCALE   = 5.0
SPREAD  = 2.0
ENTROPY = 12345
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5

class CFG:
    dataset_path = Path(COMP_DIR)            # ← 🗂️ パス設定セルで定義

INPUT_DIR = str(CFG.dataset_path)
TRAIN_DIR = os.path.join(INPUT_DIR, "train")
TEST_DIR  = os.path.join(INPUT_DIR, "test")

def load_well(wid, base):
    return (pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv")),
            pd.read_csv(os.path.join(base, f"{wid}__typewell.csv")))

# GPU 可用性チェック(CatBoost task_type='GPU' 必須)
try:
    from catboost.utils import get_gpu_device_count
    _ngpu = get_gpu_device_count()
    print(f"[catboost] GPU devices = {_ngpu}" + ("" if _ngpu else "  ⚠ GPU未検出 → Accelerator=GPU を有効化してください"))
except Exception as _e:
    print("[catboost] GPU check skip:", repr(_e))

print("dataset_path =", CFG.dataset_path)
print("n train:", len(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv"))),
      " n test:", len(glob.glob(os.path.join(TEST_DIR, "*__horizontal_well.csv"))))
''')


# ======================= (2) cfg_train(CB_KW + parquet fast-path) =======================
CFG_TRAIN = code(f'''# ===== aug_top50 特徴セット + CatBoost(exp218 tuned combo) 設定 =====
AUG50 = {json.dumps(AUG50)}
NEW   = {json.dumps(NEW)}                    # exp202 追加: exp195 + exp160 PF
PAR   = {json.dumps(PAR)}                    # build_well 由来
E70C  = {json.dumps(E70C)}                   # e70_infer 由来
assert len(AUG50) == 50

# ★exp218 チューニング済 CatBoost combo(GPU): depth4 / lr0.03 / l2_leaf_reg=1 / border254
#   honest tw-fold 773 CV(apply_pp) = 8.2251(HGB aug_top50 8.3540 を −0.129)。
#   min_data_in_leaf は GPU SymmetricTree で無効のため未設定(=default)。
CB_KW = dict(loss_function="RMSE", depth=4, learning_rate=0.03, l2_leaf_reg=1.0,
             border_count=254, task_type="GPU", devices="0", random_seed=0,
             allow_writing_files=False, verbose=False)
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

# ===== TRAIN 特徴: fast-path(exp202_train_aug50.parquet, aug_top50 = CV 厳密一致)=====
if not os.path.exists(TRAIN_PARQUET):
    raise FileNotFoundError(f"TRAIN_PARQUET が見つかりません: {{TRAIN_PARQUET}}  (🗂️ パス設定セルを確認)")
t0 = time.time()
train_df = pd.read_parquet(TRAIN_PARQUET)
miss = [c for c in AUG50 if c not in train_df.columns]
assert not miss, f"train missing cols: {{miss}}"
y = train_df["target"].to_numpy(np.float64)
Xtr = train_df[AUG50]
print(f"[TRAIN] fast-path {{TRAIN_PARQUET}}  X={{Xtr.shape}} "
      f"persistence(ΔTVT rms)={{np.sqrt(np.mean(y**2)):.3f}} ({{time.time()-t0:.0f}}s)")
''')


# ======================= (3) cb_train(CatBoost GPU) =======================
CB_TRAIN = code(r'''# ===== CatBoost combo を全 train で学習(CV と同一の 10% well-holdout 早停止→best_iter→全train再fit)=====
ES_MAXCAP, OD_WAIT = 4000, 150
t0 = time.time()
rng = np.random.default_rng(0)
wtr = train_df["well"].to_numpy().astype(str)
uw = np.unique(wtr)
es_wells = set(rng.choice(uw, max(1, len(uw) // 10), replace=False))
es_mask = np.isin(wtr, np.array(list(es_wells)))
Xf, yf = Xtr[~es_mask], y[~es_mask]
Xe, ye = Xtr[es_mask], y[es_mask]

m_es = CatBoostRegressor(iterations=ES_MAXCAP, od_type="Iter", od_wait=OD_WAIT,
                         use_best_model=True, **CB_KW)
m_es.fit(Xf, yf, eval_set=(Xe, ye))
best_it = int(m_es.get_best_iteration())
raw_es = float(np.sqrt(np.mean((m_es.predict(Xe) - ye) ** 2)))
print(f"[FIT] best_iter={best_it}  well-holdout raw-delta RMSE={raw_es:.4f}  (tuning combo raw≈8.19)")
d_es = apply_pp(train_df["md_since"].to_numpy(np.float64)[es_mask], m_es.predict(Xe),
                train_df["pf_ancc_delta"].to_numpy(np.float64)[es_mask], **PP)
print(f"[SANITY] holdout apply_pp RMSE = {np.sqrt(np.mean((d_es - ye)**2)):.4f}  (5-fold CV apply_pp=8.2251, 単一holdoutは参考値)")

# 全 train で best_it 本 再学習(eval_set 無し = 100% train, tuning と同一 combo)
model = CatBoostRegressor(iterations=best_it, **CB_KW).fit(Xtr, y)
print(f"[FIT] refit on all train (iterations={best_it})  ({time.time()-t0:.0f}s)")
''')


# ---- exp202 の NB を読み、対象セルだけ差し替え(他は byte 完全流用) ----
src = json.load(open(SRC_NB))
src_cells = src["cells"]


def is_target(cell, needle):
    return needle in "".join(cell["source"])


out_cells = []
replaced = {"intro": 0, "env": 0, "cfg": 0, "train": 0}
for i, c in enumerate(src_cells):
    s = "".join(c["source"])
    if c["cell_type"] == "markdown" and "exp202 提出" in s and "アタッチ" in s:
        out_cells.append(INTRO); out_cells.append(CELL_PATHS)   # intro を CB 版に + パス設定を直後に挿入
        replaced["intro"] += 1
    elif "_find_comp" in s:
        out_cells.append(ENV); replaced["env"] += 1
    elif "HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63" in s:
        out_cells.append(CFG_TRAIN); replaced["cfg"] += 1
    elif "HistGradientBoostingRegressor(warm_start=True" in s:
        out_cells.append(CB_TRAIN); replaced["train"] += 1
    else:
        out_cells.append(c)

assert all(v == 1 for v in replaced.values()), f"cell replacement mismatch: {replaced}"

nb = {"cells": out_cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT} | cells: {len(out_cells)} | replaced: {replaced}")
