"""
exp075 — 提出用 NB を生成: **combined_top50 単一HGB sub_1 × exp041(gated)の 0.85/0.15 ブレンド**。

  submission = 0.85 · exp041_gated(test) + 0.15 · exp075_sub1_top50(test)

= exp075 README の未提出『次手』(honest tw-fold 773CV = combined_top50 × exp041 ブレンド **8.2582 @ w(exp041)=0.85**)。
exp059(8.305→LB8.729)を honest CV で更新する候補。両者とも **絶対TVT** を出すので per-id ブレンド = CV のΔブレンドと厳密等価。

構成(全て検証済み部品を verbatim 再利用):
  Part A = sub_1: exp075 標準パイプライン(build_well + e70_infer + 単一HGB top50)を **ノート内 学習→推論** → sub1_df(id, tvt)
    - Cell1 imports(koolbox/LGB/CB 不要; numba/scipy/sklearn のみ)
    - Cell2 公開NB `dual-pipeline` cell10 verbatim(build_well/build_dataset/FormationPlaneKNN/DenseANCCImputer/PF/beam/NCC kernels)
    - Cell3 e70_infer.py embed(exp070特徴の self-contained 推論)
    - Cell4 TOP50 定義 + apply_pp + TRAIN特徴(fast-path=exp075_train_top50.parquet / fallback=ノート内 build)
    - Cell5 単一HGB を全 train で学習(CV と同一 warm_start 10%well-holdout 早停止 → best_iter で全train再fit)
    - Cell6 TEST特徴 build(build_well 195系 + e70 → TOP50)
    - Cell7 sub_1 予測 → apply_pp → **sub1_df**(submission.csv は書かない)
  Part B = exp041: `predict_gated.py`(__main__除去 + __file__ シム)を inline → train_gbdt() + run_predictions() → exp041_df(id, tvt)
  Part C = ブレンド 0.85·exp041 + 0.15·sub_1 → submission.csv(sample_submission 左結合で完全性保証)

出力: EXP/exp075/submission_blend_top50_nb.ipynb

★アタッチするデータセット(パスは自動検出):
  1. コンペデータ(train/ test/ sample_submission.csv)
  2. (推奨)exp075_train_top50.parquet  — sub_1 train特徴の fast-path(= CV と厳密一致)。無ければノート内 build へフォールバック。
  3. exp041_train_table.csv             — exp041 ゲート学習テーブル(predict_gated が /kaggle/input/** から探索)。
  → koolbox / LightGBM / CatBoost は **不要**。Code Comp 制約(ネット無効 / ≤9h / 出力 submission.csv)準拠。
  ⚠ test 物理は Part A(build_well の PF)と Part B(selector-PF+beam+UK)で2回計算される(exp059 と同様, ≤9h 想定)。
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "pub_nb", "rogii-dual-pipeline-self-verifying.ipynb")
E70 = os.path.join(HERE, "e70_infer.py")
PG = os.path.join(ROOT, "EXP", "exp041", "predict_gated.py")
OUT = os.path.join(HERE, "submission_blend_top50_nb.ipynb")
TOP50 = json.load(open(os.path.join(HERE, "feature_sets.json")))["combined_top50"]
W_EXP041 = 0.85   # exp075 honest tw-fold 最適(combined_top50; sub_1 weight = 0.15)


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# --- pull verified source verbatim ---
src = json.load(open(SRC_NB))
CELL10 = "".join(src["cells"][10]["source"])           # build_well + imputers + kernels
E70SRC = open(E70).read()                              # exp070 features self-contained inference

pg = open(PG).read()                                   # exp041 gated combiner (self-contained)
marker = '\nif __name__ == "__main__":'
pg_body = pg[:pg.index(marker)] if marker in pg else pg
shim = ('# notebook shim: predict_gated.py references __file__ (paths fall back to /kaggle/input glob)\n'
        'try:\n    __file__\nexcept NameError:\n    __file__ = "/kaggle/working/predict_gated.py"\n\n')
pg_body = shim + pg_body

intro = md(f"""# 🛢️ ROGII — exp075 提出: `0.85 · exp041(gated) + 0.15 · combined_top50 単一HGB sub_1`

**honest tw-fold 773CV**: exp041 単体 **8.349** → combined_top50 sub_1 単体 **10.406** → **blend(w=0.85)= 8.2582**
(exp059 の 8.305 / 195特徴スタックを honest CV で更新する候補。exp093 の検証で sub_1 の standalone 精度向上は
直交性天井でブレンドに効きにくいと判明 → **シンプルな exp075 単一HGB + exp041 ブレンドで実質最良の 8.258 が取れる**)。

## 構成(検証済みコードを verbatim 再利用)
- **Part A** = sub_1: build_well(公開NB cell10)+ e70_infer + **combined_top50 単一HGB** を ノート内 学習→推論 → `sub1_df`(id, tvt)。
- **Part B** = exp041: `predict_gated.py`(selector-PF ⊥ offset-UK の per-well gated 物理ブレンド)→ `exp041_df`(id, tvt)。
- **Part C** = `0.85·exp041 + 0.15·sub_1` → `submission.csv`。両者とも **絶対TVT** なので per-id ブレンド = CV のΔブレンドと厳密等価。

## ★アタッチするデータセット(パスは自動検出。手動修正不要のはず)
1. **コンペデータ**(train/ test/ sample_submission.csv)→ 自動検出。
2. **(推奨)`exp075_train_top50.parquet`**(~490MB)→ sub_1 train特徴の **fast-path**(= CV と厳密一致)。無ければノート内 build(~10–30分)。
3. **`exp041_train_table.csv`** → exp041 ゲート学習テーブル(predict_gated が `/kaggle/input/**` から探索)。

> **koolbox / LightGBM / CatBoost は不要**(build_well=numba/scipy・sub_1=sklearn HGB・exp041=自己完結)。Accelerator は **CPU で可**。
> ⚠ test 物理が Part A(build_well の PF)と Part B(selector-PF+beam+UK)で **2回** 計算される(exp059 と同様, ≤9h 想定)。

## CV↔LB を読む上の注意
- **新フィールド転移**: 支配特徴 `tvt_dense50_d`/`e70_geom_drift_o` は optimistic 近傍前提 → 隠し test が新フィールドだと崩落しうる(LB>CV の主因候補。exp075 単体は LB9.971<CV10.44 だった)。
- **`_c`(cons)特徴**: test は typewell_group 不明 → group=-1 で同group除外が効かず `_o` 相当(train とは算法差; リークではない)。
- 後処理は **apply_pp(α1/τ85/w_pf.09)のみ・SavGol なし**(CV と一致)。提出は **TVT 絶対値**。
""")

# ===================== Part A · sub_1 (exp075 top50 single HGB) =====================
partA_md = md("""---
# Part A · sub_1 = combined_top50 単一HGB(build_well + e70 → 学習→推論)""")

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
## Cell · 公開NB `dual-pipeline` の特徴ビルダー(cell 10 を verbatim)
`build_well` / `build_dataset` / `FormationPlaneKNN` / `DenseANCCImputer` / PF・beam・NCC kernels。
FI/DI は `CFG.dataset_path/"train"` の offset 井で自動 fit(test 井に tops が無くても近傍 train から計算)。""")

cell_e70_hdr = md("""---
## Cell · exp070 特徴の self-contained 推論ビルダー(`e70_infer` を embed)
`load_wells_e70` / `build_e70`。test の e70 特徴 = 近傍 train 井(cloud)から計算。id は build_well と一致。""")

cell_cfg = code(f'''# ===== TOP50 特徴(exp075 combined_top50)=====
TOP50 = {json.dumps(TOP50)}
PAR = [c for c in TOP50 if not c.startswith("e70_")]   # build_well 由来 37
E70C = [c for c in TOP50 if c.startswith("e70_")]       # exp070 由来 13
assert len(TOP50) == 50 and len(PAR) == 37 and len(E70C) == 13, (len(TOP50), len(PAR), len(E70C))

HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
              l2_regularization=10.0, max_bins=255, random_state=0)
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)   # exp071/072/075 と同一(SavGol なし)

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

# ===== TRAIN 特徴: fast-path(precomputed top50)/ fallback(ノート内 build)=====
slim = (glob.glob("/kaggle/input/**/exp075_train_top50.parquet", recursive=True)
        + glob.glob("input/**/exp075_train_top50.parquet", recursive=True)
        + ([os.path.join("EXP", "exp075", "exp075_train_top50.parquet")]
           if os.path.exists(os.path.join("EXP", "exp075", "exp075_train_top50.parquet")) else []))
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
miss = [c for c in TOP50 if c not in train_df.columns]
assert not miss, f"train missing cols: {{miss}}"
train_df[E70C] = train_df[E70C].fillna(train_df[E70C].median())
y = train_df["target"].to_numpy(np.float64)
Xtr = train_df[TOP50]
print(f"[TRAIN] X={{Xtr.shape}}  persistence(=ΔTVT rms)={{np.sqrt(np.mean(y**2)):.3f}}  ({{time.time()-t0:.0f}}s)")
''')

cell_train = code('''# ===== 単一 HGB を全 train で学習 =====
# CV(exp071/072/075)と同一の早停止プロトコル: 10% well-holdout を切り warm_start で best_iter 探索
# → best_iter で全 train に再fit(deploy)。well-holdout RMSE は CV(combined_top50 apply_pp=10.406)の sanity ゲージ。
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
print(f"[FIT] best_iter={best_it}  well-holdout raw-delta RMSE={best_rmse:.4f}  (5-fold CV raw=10.47)")
# --- 自己検証: holdout の apply_pp RMSE(5-fold CV apply_pp=10.406 と比較; 単一10%drawなのでブレあり)---
m_es = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW).fit(Xf, yf)
d_es = apply_pp(train_df["md_since"].to_numpy(np.float64)[es_mask], m_es.predict(Xe),
                train_df["pf_ancc_delta"].to_numpy(np.float64)[es_mask], **PP)
print(f"[SANITY] holdout apply_pp RMSE = {np.sqrt(np.mean((d_es - ye)**2)):.4f}  (5-fold CV apply_pp=10.406)")
model = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW)
model.fit(Xtr, y)   # 全 train に再fit(deploy)
print(f"[FIT] refit on all train (n_iter={model.n_iter_})  ({time.time()-t0:.0f}s)")
''')

cell_test_hdr = md("""---
## Cell · TEST 特徴(build_well 195系 + e70 29系)→ TOP50""")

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
miss = [c for c in TOP50 if c not in test.columns]
assert not miss, f"test missing cols: {miss}"
Xte = test[TOP50]
print(f"[TEST] X={Xte.shape}")
''')

cell_sub1 = code('''# ===== sub_1 予測 → apply_pp → sub1_df(submission.csv は書かない)=====
model_delta = model.predict(Xte)
pf_delta = test["pf_ancc"].to_numpy(np.float64) - test["last_known_tvt"].to_numpy(np.float64)
d = apply_pp(test["md_since"].to_numpy(np.float64), model_delta, pf_delta, **PP)
test["pred"] = test["last_known_tvt"].to_numpy(np.float64) + d
# 非有限は last_known_tvt へフォールバック(9h ランを1点のNaNで落とさず完走優先; 通常0件)
last_arr = test["last_known_tvt"].to_numpy(np.float64)
bad = ~np.isfinite(test["pred"].to_numpy(float))
if bad.any():
    fill = np.where(np.isfinite(last_arr), last_arr, np.nanmedian(test["pred"]))
    test.loc[bad, "pred"] = fill[bad]
sub1_df = test[["id", "pred"]].rename(columns={"pred": "tvt"}).copy()
print(f"[sub_1] {sub1_df.shape}  non_finite_filled={int(bad.sum())}  "
      f"tvt mean={sub1_df['tvt'].mean():.2f} std={sub1_df['tvt'].std():.2f}")
sub1_df.head()
''')

# ===================== Part B · exp041 (predict_gated inline) =====================
partB_md = md("""---
# Part B · exp041 — selector-PF ⊥ offset-UK の per-well GATED ブレンド

`predict_gated.py` を verbatim インライン(`__main__` のみ除去 + `__file__` シム)。`train_gbdt()` で整合性ゲートを学習し、
`run_predictions(...)` で test を予測 → **`exp041_df`**(id, tvt)。要 `exp041_train_table.csv`(/kaggle/input から探索)。""")

partB_driver = code('''# --- exp041 を実行して予測 df を得る(submission.csv は書かない)---
_ma, _mb, _med = train_gbdt()
print(f"[exp041] gate trained on {len(pd.read_csv(find_train_table()))} train wells", flush=True)
exp041_df = run_predictions(find_input_dir(), _ma, _mb, _med, force_hidden=False)
exp041_df = exp041_df[["id", "tvt"]].copy()
_nbad = int((~np.isfinite(exp041_df["tvt"].to_numpy(float))).sum())
if _nbad:
    exp041_df["tvt"] = exp041_df["tvt"].fillna(float(np.nanmedian(exp041_df["tvt"])))  # 完走優先(通常0件)
print(f"exp041_df: {exp041_df.shape}  non_finite_filled={_nbad}")
exp041_df.head()
''')

# ===================== Part C · blend =====================
partC_md = md(f"""---
# Part C · ブレンド `{W_EXP041:.2f}·exp041 + {1-W_EXP041:.2f}·sub_1` → submission.csv

honest tw-fold 最適 w(exp041)=**{W_EXP041:.2f}**(combined_top50; w=0.80〜0.85 はほぼフラット)。両者とも **絶対TVT** なので per-id 線形結合。""")

blend = code(f'''W_EXP041 = {W_EXP041}   # exp075 honest tw-fold 最適(combined_top50; sub_1 weight = {1-W_EXP041:.2f})

_e = exp041_df.rename(columns={{"tvt": "tvt_exp041"}})[["id", "tvt_exp041"]].copy()
_s = sub1_df.rename(columns={{"tvt": "tvt_sub1"}})[["id", "tvt_sub1"]].copy()
# exp041_df は sample 全 id を網羅(run_predictions が sample 行を走査)。sub_1 は build_well が井を
# drop すると欠ける場合がある → exp041 へ LEFT 結合し、欠けた sub_1 は exp041 で埋める(その id は実質 w=1)。
# inner+len 一致 assert は1井 drop で数十分後に落ち、下の完全性フォールバックを潰すため不使用。
_m = _e.merge(_s, on="id", how="left")
n_sub1_missing = int(_m["tvt_sub1"].isna().sum())
_m["tvt_sub1"] = _m["tvt_sub1"].fillna(_m["tvt_exp041"])
_m["tvt"] = W_EXP041 * _m["tvt_exp041"].astype(float) + (1.0 - W_EXP041) * _m["tvt_sub1"].astype(float)

# sample_submission の id 順・完全性を保証して書き出し
_sample = pd.read_csv(CFG.dataset_path / "sample_submission.csv")[["id"]]
submission = _sample.merge(_m[["id", "tvt"]], on="id", how="left")
n_missing = int(submission["tvt"].isna().sum())
if n_missing:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(_m["tvt"])))   # 最終保険
submission.to_csv("submission.csv", index=False)
print(f"wrote submission.csv {{submission.shape}} | sub1_missing_ids={{n_sub1_missing}} sample_filled={{n_missing}} "
      f"| mean|blend-exp041|={{float((_m['tvt']-_m['tvt_exp041']).abs().mean()):.3f}} "
      f"| tvt mean={{submission['tvt'].mean():.2f}} std={{submission['tvt'].std():.2f}}")
assert len(submission) == len(_sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
''')

cells = ([intro, partA_md, cell_imports, cell10_hdr, code(CELL10), cell_e70_hdr, code(E70SRC),
          cell_cfg, cell_train, cell_test_hdr, cell_test, cell_sub1,
          partB_md, code(pg_body), partB_driver,
          partC_md, blend])

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "| cells:", len(cells), "| W_EXP041:", W_EXP041)
