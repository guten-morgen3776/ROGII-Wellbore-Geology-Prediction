"""
exp231 — 提出 NB 生成: aug_top50 **CatBoost(GPU) standalone、PF 特徴を GPU 版に差し替え**た版。

= exp218 提出NB([../exp218/submission_exp218_cb_nb.ipynb], LB 8.011)の
  **PF 特徴を CPU numba → GPU(numba.cuda)** にし、**学習を exp231_matrix_gpu.npz** に切り替えたもの。
  honest tw-fold 773 CV(apply_pp) = **8.2125**(exp231 実測。CPU-PF 版 8.1969 に対し Δ+0.0156 = wash)。

★狙い(精度でなく速度): exp230 の律速 = CB のテスト特徴生成(per-well CPU PF, **90-135 分**)。
  GPU PF にすると **200 井で ~2-3 分**。train も GPU-PF で学習済(exp231_matrix_gpu.npz)なので
  **train/test の PF 実現が揃う**(これが exp230 で「やらない」と保留されていた前提条件)。

★置換するセル(exp218 提出NB からの差分。他は byte 完全流用):
  (0) intro markdown          → exp231 版(アタッチ表: parquet 不要 → matrix_gpu.npz)
  (1) 🗂️ パス設定             → COMP_DIR + MATRIX_GPU(exp231_matrix_gpu.npz)
  (+) GPU PF エンジンセルを PF エンジンセルの直後に挿入(pf_gpu_engine231.py を埋め込み)
  (2) cfg_train               → parquet fast-path → **exp231_matrix_gpu.npz** から Xtr/y/well を作る
  (3) cb_train                → 同一プロトコル(10% well-holdout 早停止→best_iter→全train再fit)を npz 上で
  (4) TEST 特徴               → per-well CPU `run_store` → **GPU batched**(base:seedstd / combined:pf_combined_d)

  EXP/exp008/.venv/bin/python EXP/exp231/build_submission_nb.py
出力: EXP/exp231/submission_exp231_cb_gpupf_nb.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "EXP", "exp218", "submission_exp218_cb_nb.ipynb")
OUT = os.path.join(HERE, "submission_exp231_cb_gpupf_nb.ipynb")

AUG50 = json.load(open(os.path.join(ROOT, "EXP", "exp202", "feature_sets_exp202.json")))["aug_topK"]["50"]
NEW = ["exp195_d", "pf_combined_d", "pf_seedstd"]
E70C = [c for c in AUG50 if c.startswith("e70_")]
PAR = [c for c in AUG50 if (not c.startswith("e70_")) and (c not in NEW)]
assert len(AUG50) == 50 and set(PAR) | set(E70C) | set(NEW) == set(AUG50)

# ---- GPU エンジン: build_setup/incl_deg/make_ref は **NB 側(exp202 検証済)を使う**ので埋め込まない ----
_ENG = open(os.path.join(HERE, "pf_gpu_engine231.py")).read()
_CUT = _ENG.index("# =============================================================================\n"
                  "# build 参照(REF=1)のセットアップ")
ENGINE_SRC = _ENG[:_CUT].rstrip() + "\n"
assert "def build_setup" not in ENGINE_SRC, "build_setup は NB 側を使う(シグネチャが違うため上書き厳禁)"
assert "def build_momentum_engine" in ENGINE_SRC and "__file__" not in ENGINE_SRC


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


# ======================= (0) intro =======================
INTRO = md("""# 🛢️ ROGII — exp231 提出: aug_top50 CatBoost(GPU) standalone × **PF 特徴 GPU 版**

= exp218 提出NB(単一 CatBoost, **LB 8.011**)の **PF 特徴を CPU numba → GPU(numba.cuda)** に差し替えた版。
**学習も GPU-PF で作った特徴(`exp231_matrix_gpu.npz`)で行う**ので、train/test の PF 実現が揃う。

- **honest tw-fold 773 CV(apply_pp) = 8.2125**（exp231 実測。CPU-PF 版 **8.1969** に対し **Δ+0.0156 = wash**）。
- **狙いは精度でなく速度**: exp230 の律速 = CB のテスト特徴生成(per-well CPU PF **90-135 分**)。
  GPU PF なら **200 井で ~2-3 分**。→ exp230 の CB アームをこの実現値に載せ替えれば **≈3.0-3.5h → ≈1.7h**。
- PF 実現差は [[exp186]] の RNG stream 差(standalone +0.09、CB では +0.016 に希釈)。**手法は同一**。
- 学習器・特徴セット・後処理(`apply_pp` α1/τ85/w_pf.09)・exp195・build_well・e70 は **exp218 と完全同一**。

## 🔌 アタッチするデータセット
| データ | Kaggle パス（🗂️ パス設定セルで指定） | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須** |
| **exp231_matrix_gpu.npz** | `/kaggle/input/<slug>/exp231_matrix_gpu.npz`（783MB, exp231 CV NB の出力） | **必須**（train 特徴＝**PF 列が GPU 版**。`pf_source="gpu"` を assert） |

- ⚠ **exp202_train_aug50.parquet は不要**（あれは PF 列が CPU 版なので**使ってはいけない**）。
- **★Accelerator = GPU 必須**（GPU PF＝numba.cuda / CatBoost `task_type='GPU'`）。**GPU が無ければ冒頭で即停止**する。
- **Internet**: Off 可 ／ **出力**: `submission.csv`
- **コスト**: build_well + e70 + exp195 は CPU（exp218 と同じ）、**PF だけ GPU で 2-3 分**。CatBoost 学習は GPU で数分。

## 読み方
- exp218(**LB 8.011**, CPU-PF)との **A/B**: 差は **PF 実現差のみ**。CV では +0.0156 だったので
  **LB も 8.01〜8.06 あたりに収まれば「GPU-PF 化はスコア中立」**が LB でも確認でき、exp230 の高速化が確定する。
""")


# ======================= (1) パス設定 =======================
CELL_PATHS = code(r'''# ========================== 🗂️ パス設定(ここだけ直せば全て済む) ==========================
import os
from pathlib import Path
# コンペデータ(train/ test/ sample_submission.csv を含むディレクトリ)
COMP_DIR   = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
# ★exp231 CV NB の出力。PF 列が **GPU 版**の学習行列(pf_source="gpu")。
#   ⚠ exp202_train_aug50.parquet(PF=CPU版)を使ってはいけない。
MATRIX_GPU = "/kaggle/input/exp231-matrix-gpu/exp231_matrix_gpu.npz"

# GPU PF の設定(exp231 の train 特徴生成と同一にすること)
PREC     = "f32"
RNG_SEED = 12345

for _lab, _p in [("COMP_DIR", COMP_DIR), ("MATRIX_GPU", MATRIX_GPU)]:
    print(("OK   " if os.path.exists(_p) else "⚠ MISSING ") + f"{_lab} = {_p}")
''')


# ======================= (+) GPU PF エンジン =======================
CELL_GPU_ENGINE = code(
    "# ========== ★GPU PF エンジン(EXP/exp231/pf_gpu_engine231.py を埋め込み) ==========\n"
    "# exp180 の fused kernel を verbatim 継承した exp219/gpu 版 + with_std。\n"
    "# ★prep_well / build_setup / combine / _build_grid は **上の PF エンジンセル(exp202 検証済)** をそのまま使う。\n"
    "#   (このセルは build_momentum_engine を足すだけ。build_setup は上書きしない)\n"
    + ENGINE_SRC
    + r'''

# ---- GPU preflight: 無ければ即停止(exp230 の教訓: 静かに CPU 劣化させない) ----
assert cuda.is_available(), "❌ CUDA が見えない。Accelerator=GPU にしてください(CPU では PF が別実現になる)"
try:                                   # デバイス名は表示だけ。numba の版/CUDASIM で bytes/str/未実装が分かれるので落とさない
    _dn = cuda.get_current_device().name
    _dn = _dn.decode() if isinstance(_dn, bytes) else str(_dn)
except Exception as _e:
    _dn = f"(name unavailable: {_e!r})"
print("[GPU PF] CUDA OK:", _dn, "| TPB =", TPB, "| prec =", PREC, "| rng_seed =", RNG_SEED)
'''
)


# ======================= (2) cfg_train: exp231_matrix_gpu.npz =======================
CFG_TRAIN = code(f'''# ===== aug_top50 特徴セット + CatBoost(exp218 tuned combo) / TRAIN = exp231_matrix_gpu.npz =====
AUG50 = {json.dumps(AUG50)}
NEW   = {json.dumps(NEW)}                    # exp202 追加: exp195 + PF(★GPU 版)
PAR   = {json.dumps(PAR)}                    # build_well 由来
E70C  = {json.dumps(E70C)}                   # e70_infer 由来
assert len(AUG50) == 50

# ★exp218 チューニング済 CatBoost combo(GPU): depth4 / lr0.03 / l2_leaf_reg=1 / border254
CB_KW = dict(loss_function="RMSE", depth=4, learning_rate=0.03, l2_leaf_reg=1.0,
             border_count=254, task_type="GPU", devices="0", random_seed=0,
             allow_writing_files=False, verbose=False)
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)

def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha

# ===== TRAIN 特徴: exp231_matrix_gpu.npz(PF 列が GPU 版。CV 8.2125 と厳密一致) =====
if not os.path.exists(MATRIX_GPU):
    raise FileNotFoundError(f"MATRIX_GPU が見つかりません: {{MATRIX_GPU}}  (🗂️ パス設定セルを確認)")
t0 = time.time()
Z = np.load(MATRIX_GPU, allow_pickle=True)
# ★CPU 版 matrix を掴んでいないことを保証(両者は同一スキーマで見分けがつかない)
assert "pf_source" in Z.files and str(Z["pf_source"]) == "gpu", \\
    "❌ PF 列が GPU 版でない matrix を掴んでいる(exp231_matrix_gpu.npz を指すこと)"
_feats = [str(c) for c in Z["feats"]]
_idx = Z["cfg_aug_top50"].astype(np.int64)
assert [_feats[i] for i in _idx] == AUG50, "aug_top50 の列順が matrix と一致しない"

Xtr = np.ascontiguousarray(Z["X"][:, _idx])                 # (3,783,989, 50) float32
y   = Z["target"].astype(np.float64)
wtr = Z["well"].astype(str)
md_since_tr = Xtr[:, AUG50.index("md_since")].astype(np.float64)
pf_ancc_tr  = Xtr[:, AUG50.index("pf_ancc_delta")].astype(np.float64)   # ★別系統PF(ANCC)。差替対象外
TRAIN_MED = {{c: float(np.nanmedian(Xtr[:, k])) for k, c in enumerate(AUG50)}}   # test の NaN fill 用
print(f"[TRAIN] {{MATRIX_GPU}}  X={{Xtr.shape}} wells={{len(np.unique(wtr))}} "
      f"persistence(ΔTVT rms)={{np.sqrt(np.mean(y**2)):.4f}} (期待 15.9099)  ({{time.time()-t0:.0f}}s)")
''')


# ======================= (3) cb_train =======================
CB_TRAIN = code(r'''# ===== CatBoost combo を全 train で学習(CV と同一の 10% well-holdout 早停止→best_iter→全train再fit)=====
ES_MAXCAP, OD_WAIT = 4000, 150
t0 = time.time()
rng = np.random.default_rng(0)                      # exp202/exp218 deploy と同一の抽選
uw = np.unique(wtr)
es_wells = set(rng.choice(uw, max(1, len(uw) // 10), replace=False))
es_mask = np.isin(wtr, np.array(list(es_wells)))
print(f"[ES] holdout wells={len(es_wells)}/{len(uw)}  points={int(es_mask.sum()):,}")

m_es = CatBoostRegressor(iterations=ES_MAXCAP, od_type="Iter", od_wait=OD_WAIT,
                         use_best_model=True, **CB_KW)
m_es.fit(Xtr[~es_mask], y[~es_mask], eval_set=(Xtr[es_mask], y[es_mask]))
best_it = int(m_es.get_best_iteration())
raw_es = float(np.sqrt(np.mean((m_es.predict(Xtr[es_mask]) - y[es_mask]) ** 2)))
print(f"[FIT] best_iter={best_it}  well-holdout raw-delta RMSE={raw_es:.4f}  (5-fold raw≈8.166)")
d_es = apply_pp(md_since_tr[es_mask], m_es.predict(Xtr[es_mask]), pf_ancc_tr[es_mask], **PP)
print(f"[SANITY] holdout apply_pp RMSE = {np.sqrt(np.mean((d_es - y[es_mask])**2)):.4f}  "
      f"(5-fold CV apply_pp = 8.2125, 単一 holdout は参考値)")

# 全 train で best_it 本 再学習(eval_set 無し = 100% train)
model = CatBoostRegressor(iterations=best_it, **CB_KW).fit(Xtr, y)
print(f"[FIT] refit on all train (iterations={best_it})  ({time.time()-t0:.0f}s)")
''')


# ======================= (4) TEST 特徴(PF を GPU batched に) =======================
TEST_FEAT = code(r'''# ===== TEST 特徴(★PF だけ GPU batched。build_well / e70 / exp195 は exp218 と同一) =====
t0 = time.time()
test_paths = sorted((CFG.dataset_path / "test").glob("*__horizontal_well.csv"))
test_wells = [p.name.split("__")[0] for p in test_paths]
print(f"[TEST] {len(test_paths)} wells")

# --- (1) parquet 特徴(build_well)---
test_par = build_dataset(test_paths, is_train=False, label="test")
print(f"[TEST] build_well: {test_par.shape} ({time.time()-t0:.0f}s)")

# --- (2) e70 特徴 ---
cloud = load_wells_e70(sorted((CFG.dataset_path / "train").glob("*__horizontal_well.csv")), is_train=True)
qtest = load_wells_e70(test_paths, is_train=False)
test_e70 = build_e70(qtest, cloud)
test = test_par.merge(test_e70[["id"] + E70C], on="id", how="left")
print(f"[TEST] e70: {test_e70.shape} ({time.time()-t0:.0f}s)")

# --- (3a) prep + 自ビルド参照(REF=1)。prep_well / build_setup は上の PF エンジンセル(exp202 検証済)---
t1 = time.time()
preps, wids = {}, []
for wid in test_wells:
    try:
        hw, tw = load_well(wid, TEST_DIR)
    except Exception as e:
        print("  load fail", wid, repr(e)); continue
    S = prep_well(hw, tw)
    if S is None:
        continue
    S.update(build_setup(hw))          # has_build / ggb / vminb / stepb / a0b / a1b / w_steps
    preps[wid] = S; wids.append(wid)
n_build = sum(bool(preps[w].get("has_build", False)) for w in wids)
print(f"[PF] prep {len(wids)} wells (has_build={n_build})  ({time.time()-t1:.0f}s)")

# --- (3b) ★GPU PF: base(→seedstd) と combined(→pf_combined_d)。train 特徴と同一エンジン/設定 ---
t1 = time.time()
E_base = build_momentum_engine("base", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)
B = E_base["run_batched"](preps, wids, n_seeds=N_SEEDS, scales=(SCALE,), with_std=True)
print(f"[PF] GPU base done ({time.time()-t1:.0f}s)")
t1 = time.time()
E_comb = build_momentum_engine("combined", pn_mult=1.0, prec=PREC, rng_seed=RNG_SEED)
C = E_comb["run_batched"](preps, wids, n_seeds=N_SEEDS, scales=(SCALE,))
print(f"[PF] GPU combined done ({time.time()-t1:.0f}s)")

# --- (3c) exp195_d + 行組み立て ---
new_rows = []
n_e195fail = 0
for wi, wid in enumerate(wids):
    S = preps[wid]
    ev_idx = S["ev_index"]; last = float(S["last_tvt"])
    seedstd = B[wid]["std"]
    pf_comb_d = C[wid][SCALE] - last
    assert len(seedstd) == len(ev_idx) == len(pf_comb_d), f"{wid}: PF 長さ不一致"
    hw, _tw = load_well(wid, TEST_DIR)
    e195_d = np.full(len(ev_idx), np.nan)
    try:
        u = exp195_eval(hw, ev_idx)
        if u is not None:
            e195_d = np.asarray(u, float)
        else:
            n_e195fail += 1
    except Exception:
        n_e195fail += 1
    for k, ridx in enumerate(ev_idx):
        new_rows.append({"id": f"{wid}_{int(ridx)}", "exp195_d": e195_d[k],
                         "pf_combined_d": pf_comb_d[k], "pf_seedstd": seedstd[k]})
    if (wi + 1) % 50 == 0:
        print(f"  new-feat {wi+1}/{len(wids)} wells  {time.time()-t0:.0f}s")

new_df = pd.DataFrame(new_rows)
n_match = int(test["id"].isin(set(new_df["id"])).sum())
print(f"[NEW] rows={new_df.shape} matched test ids={n_match}/{len(test)} e195_fail_wells={n_e195fail}")
assert n_match > 0, "id merge failed — abort"
test = test.merge(new_df, on="id", how="left")
# NaN fill を train 中央値で(CV と揃える)。TRAIN_MED は matrix から算出済
for c in NEW + E70C:
    test[c] = test[c].fillna(TRAIN_MED[c])
miss = [c for c in AUG50 if c not in test.columns]
assert not miss, f"test missing cols: {miss}"
Xte = test[AUG50].to_numpy(np.float32)
print(f"[TEST] X={Xte.shape} ({time.time()-t0:.0f}s)")
''')


# ---- exp218 提出NB を読み、対象セルだけ差し替え(他は byte 完全流用) ----
src = json.load(open(SRC_NB))
out_cells = []
rep = {"intro": 0, "paths": 0, "engine": 0, "cfg": 0, "train": 0, "test": 0}
for c in src["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "markdown" and "exp218 提出" in s:
        out_cells.append(INTRO); rep["intro"] += 1
    # ★行頭一致で厳格に。他セル(env / cfg_train)のコメント内にも「🗂️ パス設定」の語が出るため
    elif c["cell_type"] == "code" and s.startswith("# ========================== 🗂️ パス設定"):
        out_cells.append(CELL_PATHS); rep["paths"] += 1
    elif "VARIANTS = {'base'" in s:                      # PF エンジンセル → その **直後** に GPU エンジンを挿入
        out_cells.append(c)
        out_cells.append(CELL_GPU_ENGINE); rep["engine"] += 1
    elif "AUG50 = [" in s and "CB_KW" in s:
        out_cells.append(CFG_TRAIN); rep["cfg"] += 1
    elif "CatBoost combo を全 train で学習" in s:
        out_cells.append(CB_TRAIN); rep["train"] += 1
    elif s.startswith("# ===== TEST 特徴"):
        out_cells.append(TEST_FEAT); rep["test"] += 1
    else:
        out_cells.append(c)

assert all(v == 1 for v in rep.values()), f"cell replacement mismatch: {rep}"

nb = {"cells": out_cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)

# ---- 生成物の自己検査 ----
txt = json.dumps(nb, ensure_ascii=False)
code_src = "\n".join("".join(c["source"]) for c in out_cells if c["cell_type"] == "code")
assert code_src.count("/kaggle/input/") == 2, f"パスは 2 定義に集約すること: {code_src.count('/kaggle/input/')}"
# CPU-PF の parquet を **実際に読んでいない**こと(注意書きのコメントに文字列は出るのでコードで判定)
assert "TRAIN_PARQUET" not in code_src and "read_parquet" not in code_src, "CPU-PF の parquet を読んでいる"
assert "train_df" not in code_src, "parquet 由来の train_df 参照が残っている(TRAIN_MED に置換したはず)"
assert "__file__" not in code_src, "__file__ は NB セルで使えない"
assert 'str(Z["pf_source"]) == "gpu"' in code_src, "pf_source の assert が無い"
assert "run_store(S" not in TEST_FEAT["source"][0] and 'B[wid]["std"]' in code_src, "TEST が GPU PF になっていない"
print(f"wrote {OUT}")
print(f"  cells: {len(out_cells)} | replaced: {rep}")
print(f"  attach: コンペデータ + exp231_matrix_gpu.npz / Accelerator=GPU / 出力 submission.csv")
