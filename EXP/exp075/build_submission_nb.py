"""
exp075 — 提出用 NB を生成。combined_top40 特徴の単一 HGB を **ノート内で学習→推論→submission.csv**。

構成(全て検証済み部品を verbatim 再利用):
  Cell1 = imports(koolbox/LGB/CB 不要にトリム)+ コンペデータ自動検出 CFG
  Cell2 = 公開NB `dual-pipeline` cell10 を verbatim(build_well + build_dataset + FormationPlaneKNN/DenseANCCImputer + PF/beam/NCC kernels)
  Cell3 = e70_infer.py を embed(exp070特徴の self-contained 推論; train=cloud, test=query)
  Cell4 = TOP40 定義 + apply_pp + TRAIN特徴(fast-path=precomputed parquet / fallback=ノート内 build)
  Cell5 = 単一 HGB を全 train で学習
  Cell6 = TEST特徴を build(build_well 195系 + e70 29系 を id でマージ → TOP40)
  Cell7 = 予測 → apply_pp → submission.csv(sample_submission で完全性保証)

出力: EXP/exp075/submission_top40_nb.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "pub_nb", "rogii-dual-pipeline-self-verifying.ipynb")
E70 = os.path.join(HERE, "e70_infer.py")
OUT = os.path.join(HERE, "submission_top40_nb.ipynb")
TOP40 = json.load(open(os.path.join(HERE, "feature_sets.json")))["combined_top40"]


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# --- pull pub_nb cell 10 verbatim (build_well + imputers + kernels) ---
src = json.load(open(SRC_NB))
CELL10 = "".join(src["cells"][10]["source"])
E70SRC = open(E70).read()

intro = md(f"""# 🛢️ ROGII — exp075 提出: combined_top40 特徴の単一 HGB(ノート内 学習→推論)

**目的**: CV↔LB の関係を確認する。honest tw-fold 773CV(exp075)= **combined_top40 sub_1 単体 apply_pp = 10.4373**。
このNBは **ノート内で HGB を学習し test を推論**して `submission.csv` を出力する(exp041 ブレンドなし)。

## 特徴(40本 = parquet系31 + exp070系9)
exp072 top50 を exp070 近傍幾何で補強し top40 に刈り込んだセット(exp075)。最強の上乗せは `e70_geom_drift_o`(近傍構造ドリフト)。

## ★アタッチするデータセット(パスは自動検出。手動修正不要のはず)
1. **コンペデータ**(train/ test/ sample_submission.csv)→ `/kaggle/input/<comp>/` を自動検出。
2. **(推奨)precomputed train 特徴** `exp075_train_top40.parquet`(394MB)→ 添付すると **fast-path** で読み込み
   (= CV と厳密一致のモデル)。**添付しない場合**は train 特徴を **ノート内で build_well + e70 から再構築**(同一コードなので等価, ~10–30分)。

## 注意(CV↔LB を読む上で)
- **新フィールド転移**: 支配特徴 `tvt_dense50_d`/`geom_drift_o` は近傍 train 井がある前提(optimistic)。隠し test が
  新フィールドだと崩落しうる(exp010/067/070)→ **LB > CV のギャップはここが主因**になりうる。
- **`_c`(cons)特徴**: test は typewell_group が無く group=-1 → 同group除外が効かず `_o` 相当になる(train とは算法差; リークではない)。
- 後処理は **apply_pp(α1/τ85/w_pf.09)のみ・SavGol なし**(CV と一致)。Code Comp 制約: ネット無効 / ≤9h / 出力 `submission.csv`。
""")

cell_imports = code('''import os, glob, time, json, warnings, multiprocessing
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from joblib import Parallel, delayed
from numba import njit
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")

def _find_comp():
    cands = []
    for base in ["/kaggle/input", "input", "."]:
        if not os.path.isdir(base):
            continue
        for d in [base] + sorted(glob.glob(base + "/*")):
            if (os.path.isdir(os.path.join(d, "train")) and os.path.isdir(os.path.join(d, "test"))
                    and os.path.exists(os.path.join(d, "sample_submission.csv"))):
                cands.append(d)
    if not cands:
        raise FileNotFoundError("competition data (train/ test/ sample_submission.csv) not found")
    return Path(cands[0])

class CFG:
    dataset_path = _find_comp()

print("dataset_path =", CFG.dataset_path)
print("n train:", len(glob.glob(str(CFG.dataset_path / "train" / "*__horizontal_well.csv"))),
      " n test:", len(glob.glob(str(CFG.dataset_path / "test" / "*__horizontal_well.csv"))))
''')

cell10_hdr = md("""---
## Cell 2 · 公開NB `dual-pipeline` の特徴ビルダー(cell 10 を verbatim)
`build_well` / `build_dataset` / `FormationPlaneKNN` / `DenseANCCImputer` / PF・beam・NCC kernels。
FI/DI は `CFG.dataset_path/"train"` の offset 井で自動 fit(test 井に tops が無くても近傍 train から計算)。""")

cell_e70_hdr = md("""---
## Cell 3 · exp070 特徴の self-contained 推論ビルダー(`e70_infer` を embed)
`load_wells_e70` / `build_e70`。test の e70 特徴 = 近傍 train 井(cloud)から計算。id は build_well と一致。""")

cell_cfg = code(f'''# ===== TOP40 特徴(exp075 combined_top40)=====
TOP40 = {json.dumps(TOP40)}
PAR = [c for c in TOP40 if not c.startswith("e70_")]   # build_well 由来 31
E70C = [c for c in TOP40 if c.startswith("e70_")]       # exp070 由来 9
assert len(TOP40) == 40 and len(PAR) == 31 and len(E70C) == 9

HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
              l2_regularization=10.0, max_bins=255, random_state=0)
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)   # exp071/072/075 と同一(SavGol なし)

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

# ===== TRAIN 特徴: fast-path(precomputed)/ fallback(ノート内 build)=====
slim = (glob.glob("/kaggle/input/**/exp075_train_top40.parquet", recursive=True)
        + glob.glob("input/**/exp075_train_top40.parquet", recursive=True)
        + ([os.path.join("EXP", "exp075", "exp075_train_top40.parquet")]
           if os.path.exists(os.path.join("EXP", "exp075", "exp075_train_top40.parquet")) else []))
t0 = time.time()
if slim:
    train_df = pd.read_parquet(slim[0])
    print(f"[TRAIN] fast-path: {{slim[0]}}  {{train_df.shape}}")
else:
    print("[TRAIN] precomputed not found -> building from scratch (build_well + e70) ...")
    tr_paths = sorted((CFG.dataset_path / "train").glob("*__horizontal_well.csv"))
    tr_par = build_dataset(tr_paths, is_train=True, label="train")          # 195 + target + id
    gmap = None
    gcsv = (glob.glob("/kaggle/input/**/typewell_groups.csv", recursive=True)
            + (["EDA/typewell_groups.csv"] if os.path.exists("EDA/typewell_groups.csv") else []))
    if gcsv:
        gg = pd.read_csv(gcsv[0]); gmap = dict(zip(gg["case"], gg["typewell_group"]))
        print("   e70 train groups from", gcsv[0])
    else:
        print("   WARN: typewell_groups.csv なし -> e70 _c は除外なし(CV と僅差の可能性)")
    cloud = load_wells_e70(tr_paths, is_train=True, group_map=gmap)
    tr_e70 = build_e70(cloud, cloud)                                        # query=cloud(self除外)
    train_df = tr_par[["well", "id", "target", "last_known_tvt"] + PAR].merge(tr_e70[["id"] + E70C], on="id", how="left")
    print(f"[TRAIN] built: {{train_df.shape}}")
miss = [c for c in TOP40 if c not in train_df.columns]
assert not miss, f"train missing cols: {{miss}}"
train_df[E70C] = train_df[E70C].fillna(train_df[E70C].median())
y = train_df["target"].to_numpy(np.float64)
Xtr = train_df[TOP40]
print(f"[TRAIN] X={{Xtr.shape}}  persistence(=ΔTVT rms)={{np.sqrt(np.mean(y**2)):.3f}}  ({{time.time()-t0:.0f}}s)")
''')

cell_train = code('''# ===== 単一 HGB を全 train で学習 =====
# CV(exp071/072/075)と同一の早停止プロトコル: 10% well-holdout を切り warm_start で best_iter 探索
# → best_iter で全 train に再fit(deploy)。well-holdout RMSE は CV(10.4373)の sanity ゲージ。
ES_STEP, ES_PATIENCE, ES_MAXCAP = 50, 3, 1500
t0 = time.time()
rng = np.random.default_rng(0)
wtr = train_df["well"].to_numpy().astype(str)
uw = np.unique(wtr)
es_wells = set(rng.choice(uw, max(1, len(uw) // 10), replace=False))
es_mask = np.isin(wtr, np.array(list(es_wells)))
Xf, yf = Xtr[~es_mask], y[~es_mask]
Xe, ye = Xtr[es_mask], y[es_mask]
m = HistGradientBoostingRegressor(warm_start=True, max_iter=ES_STEP, early_stopping=False, **HGB_KW)
best_rmse, best_it, bad, it = np.inf, ES_STEP, 0, ES_STEP
while it <= ES_MAXCAP:
    m.max_iter = it
    m.fit(Xf, yf)
    r = float(np.sqrt(np.mean((m.predict(Xe) - ye) ** 2)))
    if r < best_rmse - 1e-4:
        best_rmse, best_it, bad = r, it, 0
    else:
        bad += 1
        if bad >= ES_PATIENCE:
            break
    it += ES_STEP
print(f"[FIT] best_iter={best_it}  well-holdout raw-delta RMSE={best_rmse:.4f}  (5-fold CV raw=10.50)")
# --- 自己検証: holdout の apply_pp RMSE(5-fold CV apply_pp=10.437 と比較; 単一10%drawなのでブレあり)---
m_es = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW).fit(Xf, yf)
d_es = apply_pp(train_df["md_since"].to_numpy(np.float64)[es_mask], m_es.predict(Xe),
                train_df["pf_ancc_delta"].to_numpy(np.float64)[es_mask], **PP)
print(f"[SANITY] holdout apply_pp RMSE = {np.sqrt(np.mean((d_es - ye)**2)):.4f}  (5-fold CV apply_pp=10.437)")
model = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW)
model.fit(Xtr, y)   # 全 train に再fit(deploy)
print(f"[FIT] refit on all train (n_iter={model.n_iter_})  ({time.time()-t0:.0f}s)")
''')

cell_test_hdr = md("""---
## Cell 6 · TEST 特徴(build_well 195系 + e70 29系)→ TOP40""")

cell_test = code('''# ===== TEST 特徴 =====
t0 = time.time()
test_paths = sorted((CFG.dataset_path / "test").glob("*__horizontal_well.csv"))
print(f"[TEST] {len(test_paths)} wells")
# parquet-side(build_well; id / last_known_tvt / md_since / pf_ancc も取得)
test_par = build_dataset(test_paths, is_train=False, label="test")
print(f"[TEST] build_well: {test_par.shape} ({time.time()-t0:.0f}s)")
# e70-side(cloud=train 井)
cloud = load_wells_e70(sorted((CFG.dataset_path / "train").glob("*__horizontal_well.csv")), is_train=True)
qtest = load_wells_e70(test_paths, is_train=False)   # group=-1 -> _c は除外なし
test_e70 = build_e70(qtest, cloud)
print(f"[TEST] e70: {test_e70.shape} ({time.time()-t0:.0f}s)")
test = test_par.merge(test_e70[["id"] + E70C], on="id", how="left")
test[E70C] = test[E70C].fillna(train_df[E70C].median())
miss = [c for c in TOP40 if c not in test.columns]
assert not miss, f"test missing cols: {miss}"
Xte = test[TOP40]
print(f"[TEST] X={Xte.shape}")
''')

cell_sub = code('''# ===== 予測 → apply_pp → submission.csv =====
model_delta = model.predict(Xte)
pf_delta = test["pf_ancc"].to_numpy(np.float64) - test["last_known_tvt"].to_numpy(np.float64)
d = apply_pp(test["md_since"].to_numpy(np.float64), model_delta, pf_delta, **PP)
test["pred"] = test["last_known_tvt"].to_numpy(np.float64) + d

sample = pd.read_csv(CFG.dataset_path / "sample_submission.csv")
sub = sample[["id"]].merge(test[["id", "pred"]].rename(columns={"pred": "tvt"}), on="id", how="left")
n_missing = int(sub["tvt"].isna().sum())
if n_missing:
    # 欠損 id(build 失敗等)は per-well last_known 近傍が取れないので全体中央値で埋める(保険)
    sub["tvt"] = sub["tvt"].fillna(float(np.nanmedian(test["pred"])))
sub.to_csv("submission.csv", index=False)
print(f"[SUBMIT] submission.csv rows={len(sub)}  filled_missing={n_missing}  "
      f"tvt mean={sub['tvt'].mean():.2f} std={sub['tvt'].std():.2f}")
assert len(sub) == len(sample) and sub["tvt"].notna().all(), "submission incomplete!"
sub.head()
''')

nb = {"cells": [intro, cell_imports, cell10_hdr, code(CELL10), cell_e70_hdr, code(E70SRC),
                cell_cfg, cell_train, cell_test_hdr, cell_test, cell_sub],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "cells:", len(nb["cells"]))
