"""
exp185 — UK抜きGBDT(gbdt_noUK, aug49)standalone 提出NB生成。
exp170 aug_top50 提出NB から **UK(uk117 + kriging)を除去**した版。honest tw-fold(固定300iter)CV=9.0401。
狙い: gbdt_noUK の実 public LB を測り LB−CV(favorable度)を確定(exp185 の鍵の不確実性を解消)。

構成 = exp170 提出NB と同じ検証済み部品(build_well=公開NB cell10 / e70=exp075 / PF engine=exp166 numba_grid)
から **UK_CELL を外し**、特徴を **aug49**(uk117_d 除外)、TEST 特徴から uk117_d 計算を除去、HGB は **固定 max_iter=300**
(= build_gbdt_nouk の OOF と一致)。apply_pp(α1/τ85/w_pf.09)は exp170 と同一(pf_ancc の混合=UKでない、favorable保持)。

Run: EXP/exp008/.venv/bin/python EXP/exp185/build_gbdt_submission_nb.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "pub_nb", "rogii-dual-pipeline-self-verifying.ipynb")
E70 = os.path.join(ROOT, "EXP", "exp075", "e70_infer.py")
EXP169_BS = os.path.join(ROOT, "EXP", "exp169", "build_submission.py")
OUT = os.path.join(HERE, "submission_gbdt_nouk_nb.ipynb")

AUG50 = json.load(open(os.path.join(ROOT, "EXP", "exp170", "feature_sets_exp170.json")))["aug_topK"]["50"]
AUG49 = [c for c in AUG50 if c != "uk117_d"]
NEW = ["pf_combined_d", "pf_seedstd"]                 # UK抜き=PF系のみ(uk117_d を除外)
E70C = [c for c in AUG49 if c.startswith("e70_")]
PAR = [c for c in AUG49 if (not c.startswith("e70_")) and (c not in NEW)]
assert len(AUG49) == 49 and "uk117_d" not in AUG49 and set(PAR) | set(E70C) | set(NEW) == set(AUG49)
print(f"aug49: {len(AUG49)} = PAR {len(PAR)} + e70 {len(E70C)} + NEW {len(NEW)}(UK抜き)")


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# ---- verified building blocks (exp170 と同じ) ----
src = json.load(open(SRC_NB))
CELL10 = "".join(src["cells"][10]["source"]).replace("cache=True", "cache=False")
E70SRC = open(E70).read()
for _p in ("exp169", "exp166", "exp160", "exp023", "exp117"):
    sys.path.insert(0, os.path.join(ROOT, "EXP", _p))
_src169 = open(EXP169_BS).read()
_head = _src169.split("# ---------------------------------------------------------------- gate cell (Blend B)")[0]
_ns = {"__file__": EXP169_BS}
exec(_head, _ns)
CELL_ENGINE = _ns["CELL_ENGINE"]   # exp166 pf_engine(numba_grid); UK_CELL は取り込まない


intro = md("""# 🛢️ ROGII — exp185 提出: **UK抜きGBDT(gbdt_noUK, aug49)** standalone

exp170 aug_top50 単一HGB から **UK(uk117_d + offset-UK kriging)を除去**した版(=49特徴, 全て PF/parquet/e70 = favorable)。
**honest tw-fold 773 CV(固定300iter, apply_pp)= 9.0401**。uk117 除去後の最強特徴は **pf_combined_d(exp160 combined-PF)**。

狙い = **gbdt_noUK の実 public LB を測り LB−CV(favorable度)を確定**する(exp185 の鍵)。UK を持たない分 exp170 より軽い。

## ★アタッチするデータセット(パスは自動検出)
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(train/ test/ sample_submission.csv) | **必須**(自動マウント) |
| exp170_train_aug50.parquet | `/kaggle/input/**/exp170_train_aug50.parquet`(~490MB) | **必須**(train 特徴 fast-path。uk117_d は NB 内で不使用) |
| 外部モデル/コード | — | **不要**(build_well=numba/scipy・PF=numba・HGB=sklearn。**UK不要**) |

- **Accelerator**: **CPU** ・ **Internet**: Off 可 ・ **出力**: `submission.csv`
- **コスト**: exp170 より軽い(UK kriging 無し)。隠し井あたり build_well + exp160 PF **2 arm**(base 128seed=seedstd / combined 128seed=pf_combined_d)。9h 逼迫時は `N_SEEDS=64`。
- 構成 = exp170 提出NB と同じ検証済み部品から **UK を除去**、特徴 aug49、HGB 固定 max_iter=300(OOF と一致)。
""")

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
    print(f"[numba] import失敗 -> numpy フォールバック: {e!r}")

# PF 定数(exp160/exp166 と同一 = OOF を測った当のもの)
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

hdr_bw = md("---\n## Cell · build_well(公開NB dual-pipeline cell10 verbatim; parquet 特徴)\n`@njit(cache=True)`→`cache=False`。")
hdr_e70 = md("---\n## Cell · e70_infer(exp070 特徴, 近傍 train 雲から)")
hdr_eng = md("---\n## Cell · exp160/exp166 PF エンジン(numba_grid)\n`run_store`/`combine`/`prep_well(hw,tw)`/`build_setup(hw)`。base(seedstd)+ combined(pf_combined_d)を test 井で計算。**UK なし**。")

cfg_train = code(f'''# ===== aug49 特徴セット(UK抜き=uk117_d 除外)=====
AUG49 = {json.dumps(AUG49)}
NEW   = {json.dumps(NEW)}                    # UK抜き: PF系のみ(pf_combined_d, pf_seedstd)
PAR   = {json.dumps(PAR)}                    # build_well 由来
E70C  = {json.dumps(E70C)}                   # e70_infer 由来
assert len(AUG49) == 49 and "uk117_d" not in AUG49

HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63, max_depth=None, min_samples_leaf=40,
              l2_regularization=10.0, max_bins=255, early_stopping=False, random_state=0)   # exp071 と同一
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

# ===== TRAIN 特徴: fast-path(exp170_train_aug50.parquet, uk117_d 列は不使用)=====
slim = (glob.glob("/kaggle/input/**/exp170_train_aug50.parquet", recursive=True)
        + glob.glob("input/**/exp170_train_aug50.parquet", recursive=True)
        + ([os.path.join("EXP", "exp170", "exp170_train_aug50.parquet")]
           if os.path.exists(os.path.join("EXP", "exp170", "exp170_train_aug50.parquet")) else []))
t0 = time.time()
if slim:
    train_df = pd.read_parquet(slim[0])
    print(f"[TRAIN] fast-path: {{slim[0]}}  {{train_df.shape}}")
else:
    raise FileNotFoundError("exp170_train_aug50.parquet が見つかりません。データセットとしてアタッチしてください。")
miss = [c for c in AUG49 if c not in train_df.columns]
assert not miss, f"train missing cols: {{miss}}"
y = train_df["target"].to_numpy(np.float64)
Xtr = train_df[AUG49]                         # ★ uk117_d は選ばない(UK抜き)
print(f"[TRAIN] X={{Xtr.shape}} persistence(ΔTVT rms)={{np.sqrt(np.mean(y**2)):.3f}} ({{time.time()-t0:.0f}}s)")
''')

hgb_train = code('''# ===== 単一 HGB を全 train で学習(固定 max_iter=300 = build_gbdt_nouk OOF と一致)=====
t0 = time.time()
model = HistGradientBoostingRegressor(max_iter=300, **HGB_KW).fit(Xtr, y)
# sanity: 全学習データ上 apply_pp RMSE(honest tw-OOF=9.0401 の妥当範囲)
d_tr = apply_pp(train_df["md_since"].to_numpy(np.float64), model.predict(Xtr),
                train_df["pf_ancc_delta"].to_numpy(np.float64), **PP)
print(f"[FIT] fixed max_iter=300 n_iter={model.n_iter_}  in-sample apply_pp RMSE={np.sqrt(np.mean((d_tr-y)**2)):.4f} "
      f"(honest tw-OOF=9.0401)  ({time.time()-t0:.0f}s)")
''')

hdr_test = md("---\n## Cell · TEST 特徴 = build_well(parquet)+ e70(batch)+ per-well{pf_combined_d, pf_seedstd}(**UK なし**)")

test_feats = code('''# ===== TEST 特徴(UK 無し)=====
t0 = time.time()
test_paths = sorted((CFG.dataset_path / "test").glob("*__horizontal_well.csv"))
test_wells = [p.name.split("__")[0] for p in test_paths]
print(f"[TEST] {len(test_paths)} wells")

# --- (1) parquet 特徴(build_well; id / last_known_tvt / md_since / pf_ancc)---
test_par = build_dataset(test_paths, is_train=False, label="test")
print(f"[TEST] build_well: {test_par.shape} ({time.time()-t0:.0f}s)")

# --- (2) e70 特徴(cloud=train 井)---
cloud = load_wells_e70(sorted((CFG.dataset_path / "train").glob("*__horizontal_well.csv")), is_train=True)
qtest = load_wells_e70(test_paths, is_train=False)
test_e70 = build_e70(qtest, cloud)
test = test_par.merge(test_e70[["id"] + E70C], on="id", how="left")
print(f"[TEST] e70: {test_e70.shape} ({time.time()-t0:.0f}s)")

# --- (3) per-well PF 特徴(exp160 128-seed): pf_seedstd(base std)/ pf_combined_d(combined) ★UK なし ---
new_rows = []
for wi, wid in enumerate(test_wells):
    try:
        hw, tw = load_well(wid, TEST_DIR)
    except Exception as e:
        print("  load fail", wid, repr(e)); continue
    S = prep_well(hw, tw)
    if S is None:
        continue
    ev_idx = S["ev_index"]; last = float(S["last_tvt"])
    pb, lb = run_store(S, "base", n_seeds=N_SEEDS, init_spread=SPREAD)
    seedstd = pb.std(axis=0)
    bs = build_setup(hw)
    pc, lc = run_store(S, "combined", n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    pf_comb_d = combine(pc, lc, SCALE) - last
    for k, ridx in enumerate(ev_idx):
        new_rows.append({"id": f"{wid}_{int(ridx)}", "pf_combined_d": pf_comb_d[k], "pf_seedstd": seedstd[k]})
    if (wi + 1) % 20 == 0:
        print(f"  pf-feat {wi+1}/{len(test_wells)} wells  {time.time()-t0:.0f}s")

new_df = pd.DataFrame(new_rows)
n_match = int(test["id"].isin(set(new_df["id"])).sum())
print(f"[NEW] rows={new_df.shape} matched test ids={n_match}/{len(test)}")
assert n_match > 0, "id merge failed — abort"
test = test.merge(new_df, on="id", how="left")
for c in NEW + E70C:
    test[c] = test[c].fillna(float(train_df[c].median()))
miss = [c for c in AUG49 if c not in test.columns]
assert not miss, f"test missing cols: {miss}"
Xte = test[AUG49]
print(f"[TEST] X={Xte.shape} ({time.time()-t0:.0f}s)")
''')

hdr_pred = md("---\n## Cell · 予測 → apply_pp → submission.csv")

predict = code('''# ===== 予測 → apply_pp → submission.csv =====
model_delta = model.predict(Xte)
pf_delta = test["pf_ancc"].to_numpy(np.float64) - test["last_known_tvt"].to_numpy(np.float64)
d = apply_pp(test["md_since"].to_numpy(np.float64), model_delta, pf_delta, **PP)
test["pred"] = test["last_known_tvt"].to_numpy(np.float64) + d
last_arr = test["last_known_tvt"].to_numpy(np.float64)
bad = ~np.isfinite(test["pred"].to_numpy(float))
if bad.any():
    fill = np.where(np.isfinite(last_arr), last_arr, np.nanmedian(test["pred"]))
    test.loc[bad, "pred"] = fill[bad]
pred_df = test[["id", "pred"]].rename(columns={"pred": "tvt"}).copy()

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

cells = [intro, env, hdr_bw, code(CELL10), hdr_e70, code(E70SRC), hdr_eng, code(CELL_ENGINE),
         cfg_train, hgb_train, hdr_test, test_feats, hdr_pred, predict]
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}, "accelerator": "none"},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "| cells:", len(cells), "(UK除去=exp170-2セル)")
