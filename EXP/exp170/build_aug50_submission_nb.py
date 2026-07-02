"""
exp170 — 提出用 NB を生成: **aug_top50 単一HGB standalone**(exp075 pool + exp117 UK + exp160 128-seed PF)。

honest tw-fold 773 CV(単一HGB, apply_pp)= **8.4275**(base_top30 10.4142 から −1.99ft)。
= exp075 の build_well+e70+HGB パイプラインに、exp170 で効いた 3 特徴(uk117_d / pf_combined_d / pf_seedstd)を
足しただけ(feature set = aug_top50)。ブレンドなし standalone(LB 転移の実測用)。

構成(全て検証済み部品を verbatim/exec で再利用・自己完結):
  ENV        = 統一 import + パス + 定数(N_SEEDS128/N_PART500/SCALE5/SPREAD2/SeedSequence12345)
  build_well = 公開NB dual-pipeline cell10(parquet 特徴; @njit cache は notebook 制約で除去)
  e70        = exp075 e70_infer(近傍 train から e70 特徴)
  CELL_ENGINE= exp166 pf_engine インライン(exp160 numba_grid base, run_store/combine/prep_well/build_setup)
  UK_CELL    = exp169 の exp117 augment_k4_a1 UK(build_reference/group照合/predict_uk_aug/uk_eval; VGM/groups 埋込)
  → TEST 特徴 = build_dataset(parquet) + e70(batch)+ per-well{uk117_d, pf_combined_d, pf_seedstd}(merge on id)
  → 単一HGB(aug_top50, CV と同一 warm_start 早停止→best_iter 全再fit)→ apply_pp → submission.csv

★アタッチ:
  1. コンペデータ(train/ test/ sample_submission.csv)
  2. (推奨)exp170_train_aug50.parquet — train 特徴 fast-path(= CV 厳密一致)。無ければノート内 build(重い)。
  → koolbox/LightGBM/CatBoost 不要。Code Comp(ネット無効/≤9h/出力 submission.csv)。Accelerator=CPU。

出力: EXP/exp170/submission_aug50_nb.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "pub_nb", "rogii-dual-pipeline-self-verifying.ipynb")
E70 = os.path.join(HERE, "..", "exp075", "e70_infer.py")
EXP169_BS = os.path.join(ROOT, "EXP", "exp169", "build_submission.py")
OUT = os.path.join(HERE, "submission_aug50_nb.ipynb")

AUG50 = json.load(open(os.path.join(HERE, "feature_sets_exp170.json")))["aug_topK"]["50"]
NEW = ["uk117_d", "pf_combined_d", "pf_seedstd"]              # exp170 で追加(UK + exp160 PF)
E70C = [c for c in AUG50 if c.startswith("e70_")]
PAR = [c for c in AUG50 if (not c.startswith("e70_")) and (c not in NEW)]
assert len(AUG50) == 50 and set(PAR) | set(E70C) | set(NEW) == set(AUG50)
assert len(NEW) == 3, NEW
print(f"aug50: {len(AUG50)} = PAR {len(PAR)} + e70 {len(E70C)} + NEW {len(NEW)}")


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# ---- pull verified sources ----
src = json.load(open(SRC_NB))
CELL10 = "".join(src["cells"][10]["source"]).replace("cache=True", "cache=False")   # notebook: cache 除去
E70SRC = open(E70).read()

# exp169 build_submission.py の head を exec して CELL_ENGINE / UK_CELL を得る(exp117 augment UK, exp160 PF engine)
_src169 = open(EXP169_BS).read()
_head = _src169.split("# ---------------------------------------------------------------- gate cell (Blend B)")[0]
_ns = {"__file__": EXP169_BS}
exec(_head, _ns)
CELL_ENGINE = _ns["CELL_ENGINE"]      # exp166 pf_engine インライン(run_store/combine/prep_well/build_setup)
UK_CELL = _ns["UK_CELL"]              # exp117 augment_k4_a1 UK(build_reference/group照合/uk_eval)


# ======================= cell0 markdown (attach table) =======================
intro = md("""# 🛢️ ROGII — exp170 提出: aug_top50 単一HGB(exp075 pool + exp117 UK + exp160 128-seed PF)

**honest tw-fold 773 CV(単一HGB, apply_pp)= 8.4275**(base_top30 10.4142 → **−1.99ft**、U2Net 9.30 / exp143 HGB+likpf 9.54 を上回る)。
exp075 の build_well+e70+HGB パイプラインに、exp170 で効いた **3 特徴**を足しただけ:
- **uk117_d** = exp117 offset-UK(group-aware augment_k4_a1, permutation importance rank1)
- **pf_combined_d** = exp160 128-seed lik-PF(combined-ref ramp, rank2)
- **pf_seedstd** = 128 seed 予測の点別 std(seed 不一致=confidence)

ブレンドなしの **standalone**(LB 転移の実測用)。

## ★アタッチするデータセット(パスは自動検出)
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(train/ test/ sample_submission.csv) | **必須**(自動マウント) |
| exp170_train_aug50.parquet | `/kaggle/input/**/exp170_train_aug50.parquet`(~490MB) | **推奨**(train 特徴 fast-path = CV 厳密一致)。無ければノート内 build(重い) |
| 外部モデル/コード | — | **不要**(build_well=numba/scipy・PF=numba・UK=verbatim インライン・HGB=sklearn) |

- **Accelerator**: **CPU** ・ **Internet**: Off 可 ・ **出力**: `submission.csv`
- **コスト**: 隠し井あたり build_well(ANCC-PF+motion-PF+beam)+ exp160 PF **2 arm**(base 128seed=seedstd / combined 128seed)+ UK。
  exp075(build_well+exp041)と同程度〜やや重(≤9h 想定)。9h 逼迫時は `N_SEEDS` を 64 へ(CV 定数は 128)。

## CV↔LB を読む上の注意(重要)
- honest CV は **leak-free**(UK は PS前既知 anchor+他井 kriged 面+幾何Z のみ、PF は型井 GR+自坑井 MD/Z/GR のみ、評価真値不使用)。
- ⚠ **支配特徴 uk117_d は exp117 UK 由来で単体 LB−CV=+0.90 の spatial-CV 楽観**を持つ(exp117 CV10.62→LB11.52)。
  honest CV 8.43 はこの楽観と thin-tail を継承しうる → **LB は本提出で実測**(過信禁物)。
- 後処理は **apply_pp(α1/τ85/w_pf.09)のみ・SavGol なし**(CV と一致)。提出は **TVT 絶対値**(=last_known+Δ)。
- test は typewell_group 不明 → e70 `_c`/UK は group 照合(RMSE<2.0)or grp=-1 fallback(=exp029/leak-free、train と算法差)。
""")


# ======================= ENV (unified imports + paths + constants) =======================
env = code(r'''import os, glob, time, json, warnings, multiprocessing
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")

NUMBA_OK = False
try:
    import numba
    from numba import njit, prange
    NUMBA_OK = True
    print(f"[numba] version={numba.__version__} threads={numba.get_num_threads()} (prange並列)")
except Exception as e:
    print(f"[numba] import失敗 -> numpy フォールバックで継続: {e!r}")

# PF 定数(exp160/exp166 と同一 = honest CV を測った当のもの)
N_SEEDS = 128
N_PART  = 500
SCALE   = 5.0
SPREAD  = 2.0
ENTROPY = 12345
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5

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

INPUT_DIR = str(CFG.dataset_path)
TRAIN_DIR = os.path.join(INPUT_DIR, "train")
TEST_DIR  = os.path.join(INPUT_DIR, "test")

def load_well(wid, base):
    return (pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv")),
            pd.read_csv(os.path.join(base, f"{wid}__typewell.csv")))

print("dataset_path =", CFG.dataset_path)
print("n train:", len(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv"))),
      " n test:", len(glob.glob(os.path.join(TEST_DIR, "*__horizontal_well.csv"))))
''')

hdr_bw = md("""---
## Cell · build_well(公開NB dual-pipeline cell10 verbatim; parquet 特徴)
`@njit(cache=True)` はノート制約で `cache=False` に変換済(セッション内1回コンパイル)。FI/DI は train offset 井で fit。""")
hdr_e70 = md("""---
## Cell · e70_infer(exp070 特徴の self-contained 推論; 近傍 train 雲から)""")
hdr_eng = md("""---
## Cell · exp160/exp166 PF エンジン(numba_grid, exp169 と bit 一致)
`run_store` / `combine` / `prep_well(hw,tw)` / `build_setup(hw)`。base(seedstd)+ combined(ramp) を test 井で計算。""")
hdr_uk = md("""---
## Cell · exp117 offset-UK(augment_k4_a1, exp169 verbatim)
`build_reference` / `build_group_profiles` / `assign_test_group_tw` / `predict_uk_aug` / `uk_eval`。
VGM(exp029 partA)と train groups は埋込済(self-contained)。test は typewell を train group へ照合 or grp=-1 fallback。""")


# ======================= config + apply_pp + TRAIN + HGB train =======================
cfg_train = code(f'''# ===== aug_top50 特徴セット(exp170 importance 刈込)=====
AUG50 = {json.dumps(AUG50)}
NEW   = {json.dumps(NEW)}                    # exp170 追加: UK + exp160 PF
PAR   = {json.dumps(PAR)}                    # build_well 由来
E70C  = {json.dumps(E70C)}                   # e70_infer 由来
assert len(AUG50) == 50

HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
              l2_regularization=10.0, max_bins=255, random_state=0)   # exp071/075 と同一
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

# ===== TRAIN 特徴: fast-path(exp170_train_aug50.parquet)/ fallback(ノート内 build)=====
slim = (glob.glob("/kaggle/input/**/exp170_train_aug50.parquet", recursive=True)
        + glob.glob("input/**/exp170_train_aug50.parquet", recursive=True)
        + ([os.path.join("EXP", "exp170", "exp170_train_aug50.parquet")]
           if os.path.exists(os.path.join("EXP", "exp170", "exp170_train_aug50.parquet")) else []))
t0 = time.time()
if slim:
    train_df = pd.read_parquet(slim[0])
    print(f"[TRAIN] fast-path: {{slim[0]}}  {{train_df.shape}}")
else:
    raise FileNotFoundError(
        "exp170_train_aug50.parquet が見つかりません。データセットとしてアタッチしてください"
        "(train の UK LOO + 128seed PF のノート内 build は非現実的に重いため fast-path 必須)。")
miss = [c for c in AUG50 if c not in train_df.columns]
assert not miss, f"train missing cols: {{miss}}"
y = train_df["target"].to_numpy(np.float64)
Xtr = train_df[AUG50]
print(f"[TRAIN] X={{Xtr.shape}} persistence(ΔTVT rms)={{np.sqrt(np.mean(y**2)):.3f}} ({{time.time()-t0:.0f}}s)")
''')

hgb_train = code('''# ===== 単一 HGB を全 train で学習(CV と同一 warm_start 10%well-holdout 早停止 → best_iter 全再fit)=====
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
print(f"[FIT] best_iter={best_it}  well-holdout raw-delta RMSE={best_rmse:.4f}  (5-fold CV raw=8.42)")
m_es = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW).fit(Xf, yf)
d_es = apply_pp(train_df["md_since"].to_numpy(np.float64)[es_mask], m_es.predict(Xe),
                train_df["pf_ancc_delta"].to_numpy(np.float64)[es_mask], **PP)
print(f"[SANITY] holdout apply_pp RMSE = {np.sqrt(np.mean((d_es - ye)**2)):.4f}  (5-fold CV apply_pp=8.4275)")
model = HistGradientBoostingRegressor(max_iter=best_it, early_stopping=False, **HGB_KW).fit(Xtr, y)
print(f"[FIT] refit on all train (n_iter={model.n_iter_})  ({time.time()-t0:.0f}s)")
''')

hdr_test = md("""---
## Cell · TEST 特徴 = build_well(parquet)+ e70(batch)+ per-well{uk117_d, pf_combined_d, pf_seedstd}(merge on id)""")

test_feats = code('''# ===== TEST 特徴 =====
t0 = time.time()
test_paths = sorted((CFG.dataset_path / "test").glob("*__horizontal_well.csv"))
test_wells = [p.name.split("__")[0] for p in test_paths]
print(f"[TEST] {len(test_paths)} wells")

# --- (1) parquet 特徴(build_well; id / last_known_tvt / md_since / pf_ancc)---
test_par = build_dataset(test_paths, is_train=False, label="test")
print(f"[TEST] build_well: {test_par.shape} ({time.time()-t0:.0f}s)")

# --- (2) e70 特徴(cloud=train 井)---
cloud = load_wells_e70(sorted((CFG.dataset_path / "train").glob("*__horizontal_well.csv")), is_train=True)
qtest = load_wells_e70(test_paths, is_train=False)      # group=-1 -> _c は除外なし
test_e70 = build_e70(qtest, cloud)
test = test_par.merge(test_e70[["id"] + E70C], on="id", how="left")
print(f"[TEST] e70: {test_e70.shape} ({time.time()-t0:.0f}s)")

# --- (3) per-well 新特徴: uk117_d(exp117 UK)/ pf_combined_d, pf_seedstd(exp160 128-seed PF)---
# UK 参照(train 全井)+ group プロファイル
REF, CLOUD = build_reference(sorted(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv"))))
GPROF = build_group_profiles(sorted(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv"))))
print(f"[UK] reference wells={0 if REF is None else len(REF)} group profiles={0 if GPROF is None else len(GPROF)}")

new_rows = []
n_ukfail = 0
for wi, wid in enumerate(test_wells):
    try:
        hw, tw = load_well(wid, TEST_DIR)
    except Exception as e:
        print("  load fail", wid, repr(e)); continue
    S = prep_well(hw, tw)
    if S is None:
        continue
    ev_idx = S["ev_index"]; last = float(S["last_tvt"])
    # exp160 base 128-seed -> seedstd
    pb, lb = run_store(S, "base", n_seeds=N_SEEDS, init_spread=SPREAD)
    seedstd = pb.std(axis=0)
    # exp160 combined(ramp)128-seed -> pf_combined_d
    bs = build_setup(hw)
    pc, lc = run_store(S, "combined", n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    pf_comb_d = combine(pc, lc, SCALE) - last
    # exp117 augment UK -> uk117_d
    uk_d = np.full(len(ev_idx), np.nan)
    try:
        u = uk_eval(hw, tw, wid, ev_idx, REF, CLOUD, GPROF)
        if u is not None:
            uk_d = np.asarray(u, float) - last
        else:
            n_ukfail += 1
    except Exception as e:
        n_ukfail += 1
    for k, ridx in enumerate(ev_idx):
        new_rows.append({"id": f"{wid}_{int(ridx)}", "uk117_d": uk_d[k],
                         "pf_combined_d": pf_comb_d[k], "pf_seedstd": seedstd[k]})
    if (wi + 1) % 20 == 0:
        print(f"  new-feat {wi+1}/{len(test_wells)} wells  {time.time()-t0:.0f}s")

new_df = pd.DataFrame(new_rows)
n_match = int(test["id"].isin(set(new_df["id"])).sum())
print(f"[NEW] rows={new_df.shape} matched test ids={n_match}/{len(test)} uk_fail_wells={n_ukfail}")
assert n_match > 0, "id merge failed (build_well id != per-well id convention) — abort"
test = test.merge(new_df, on="id", how="left")
# NaN fill(未整合井/UK失敗)を train 中央値で(HGB は NaN も可だが CV と揃える)
for c in NEW:
    test[c] = test[c].fillna(float(train_df[c].median()))
for c in E70C:
    test[c] = test[c].fillna(float(train_df[c].median()))
miss = [c for c in AUG50 if c not in test.columns]
assert not miss, f"test missing cols: {miss}"
Xte = test[AUG50]
print(f"[TEST] X={Xte.shape} ({time.time()-t0:.0f}s)")
''')

hdr_pred = md("""---
## Cell · 予測 → apply_pp → submission.csv""")

predict = code('''# ===== 予測 → apply_pp → submission.csv =====
model_delta = model.predict(Xte)
pf_delta = test["pf_ancc"].to_numpy(np.float64) - test["last_known_tvt"].to_numpy(np.float64)
d = apply_pp(test["md_since"].to_numpy(np.float64), model_delta, pf_delta, **PP)
test["pred"] = test["last_known_tvt"].to_numpy(np.float64) + d
# 非有限は last_known へフォールバック(9h ランを1点で落とさず完走優先; 通常0件)
last_arr = test["last_known_tvt"].to_numpy(np.float64)
bad = ~np.isfinite(test["pred"].to_numpy(float))
if bad.any():
    fill = np.where(np.isfinite(last_arr), last_arr, np.nanmedian(test["pred"]))
    test.loc[bad, "pred"] = fill[bad]
pred_df = test[["id", "pred"]].rename(columns={"pred": "tvt"}).copy()

# sample_submission の id 順・完全性を保証して書き出し
_sample = pd.read_csv(CFG.dataset_path / "sample_submission.csv")[["id"]]
submission = _sample.merge(pred_df, on="id", how="left")
n_missing = int(submission["tvt"].isna().sum())
if n_missing:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(pred_df["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"wrote submission.csv {submission.shape} | non_finite_filled={int(bad.sum())} sample_filled={n_missing} "
      f"| tvt mean={submission['tvt'].mean():.2f} std={submission['tvt'].std():.2f} "
      f"min={submission['tvt'].min():.1f} max={submission['tvt'].max():.1f}")
assert len(submission) == len(_sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
''')

cells = [intro, env,
         hdr_bw, code(CELL10),
         hdr_e70, code(E70SRC),
         hdr_eng, code(CELL_ENGINE),
         hdr_uk, code(UK_CELL),
         cfg_train, hgb_train,
         hdr_test, test_feats,
         hdr_pred, predict]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}, "accelerator": "none"},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "| cells:", len(cells))
