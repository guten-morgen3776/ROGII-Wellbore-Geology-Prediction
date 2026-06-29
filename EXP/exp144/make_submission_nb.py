"""
exp144 — generate the standalone submission notebook for full64_lr5e3 (honest CV 8.579).

Self-contained, net-free. Cells:
  0 markdown : attach-required datasets + run settings
  1 code     : SCA-U2Net core (REUSED VERBATIM from exp137 submission NB cell1 = u2net_core port)
  2 code     : augment_feats.py (UK + exp116 dip + PF diag + C; deploy parity verified)
  3 code     : driver — build 56 feats (build_test_features) -> augment to 64 -> 5-fold ensemble -> submission.csv

Attach datasets (Kaggle):
  - rogii-wellbore-geology-prediction (comp)
  - sca-u2net-full64-lr5e3  = zip of retrain/full64_lr5e3/{fold0..4.pt, norm.pkl} + C_deploy_models.pkl

Run: EXP/exp008/.venv/bin/python EXP/exp144/make_submission_nb.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# --- cell1: reuse exp137 NB's u2net_core port verbatim ---
exp137_nb = json.load(open(ROOT / "EXP" / "exp137" / "submission_full56_retrained_nb.ipynb"))
CELL1 = "".join(exp137_nb["cells"][1]["source"])

# --- cell2: augment_feats.py source ---
CELL2 = (HERE / "augment_feats.py").read_text()

CELL0 = """\
# exp144 — standalone SCA-U2Net (full64, lr=5e-3) 提出 notebook

**全特徴入り(64ch)standalone U2Net** で `submission.csv` を生成（推論のみ・ネット不要）。
honest CV(TVT)=**8.5790**（exp137 refined31 9.30 から −0.72ft、blend 8.06-8.26/LB8.64 に肉薄）。
56特徴(公開SCA-U2Net) + 8追加ch: UK(exp029 K4) / exp116構造dip / PFアンサンブル診断(disagree/width/neff/loglik) / 較正confidence C。
追加chは全て **leak-free**・deploy parity 検証済（train井で訓練cache再現: 決定論ch max|Δ|≈0、C corr 0.9995）。

## ★アタッチが必要な外部データセット（必須）

| 用途 | データセット | Kaggle 絶対パス | 必須 |
|---|---|---|---|
| コンペデータ | rogii-wellbore-geology-prediction | `/kaggle/input/rogii-wellbore-geology-prediction/{train,test,sample_submission.csv}` | ✅ |
| モデル(full64_lr5e3 5fold)+norm+C models | 自作: `sca-u2net-full64-lr5e3` | `/kaggle/input/sca-u2net-full64-lr5e3/retrain/full64_lr5e3/{fold0..4.pt, norm.pkl}` + `/kaggle/input/sca-u2net-full64-lr5e3/C_deploy_models.pkl` | ✅ |

### データセットの作り方
`EXP/exp144/sca-u2net-full64-lr5e3.zip`（`retrain/full64_lr5e3/{fold0..4.pt, norm.pkl}` + `C_deploy_models.pkl`）を Kaggle Dataset 化。推奨 slug `sca-u2net-full64-lr5e3`。

### 実行設定
- **Accelerator: GPU 推奨**（CPU 可。特徴ビルド=numba/PFはCPU律速で test 数十井なら数分）。実行 ≤ 9h。
- **出力: `submission.csv`**。コード添付不要（本notebook内蔵）。ネット不要。
- ローカルは `input/` と `EXP/exp144/...` に自動フォールバック。`APPLY_SG=False`。
"""

CELL3 = '''\
# ======================================================================
#  full64_lr5e3 driver: 56 feats -> augment to 64 -> 5-fold ensemble -> submission.csv
# ======================================================================
import glob, time
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch

def _find(cands, globpat=None):
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    if globpat:
        hits = sorted(glob.glob(globpat, recursive=True))
        if hits:
            return Path(hits[0])
    return None

COMP = _find(["/kaggle/input/rogii-wellbore-geology-prediction",
              "/kaggle/input/competitions/rogii-wellbore-geology-prediction"], "/kaggle/input/*rogii*")
if COMP is None:
    COMP = Path("input")
train_dir = COMP / "train"; test_dir = COMP / "test"
CFG.dataset_path = COMP
print("COMP      :", COMP, "(exists)" if COMP.exists() else "(MISSING)")

MODELS_DIR = _find(["/kaggle/input/sca-u2net-full64-lr5e3/retrain/full64_lr5e3",
                    "/kaggle/input/sca-u2net-full64-lr5e3/full64_lr5e3",
                    "/kaggle/input/sca-u2net-full64-lr5e3"], "/kaggle/input/**/full64_lr5e3")
if MODELS_DIR is None:
    MODELS_DIR = Path("EXP/exp144/retrain/full64_lr5e3")
CMODELS = _find(["/kaggle/input/sca-u2net-full64-lr5e3/C_deploy_models.pkl"],
                "/kaggle/input/**/C_deploy_models.pkl")
if CMODELS is None:
    CMODELS = Path("EXP/exp144/C_deploy_models.pkl")
print("MODELS_DIR:", MODELS_DIR, "(exists)" if MODELS_DIR.exists() else "(MISSING)")
print("CMODELS   :", CMODELS, "(exists)" if Path(CMODELS).exists() else "(MISSING)")

norm = joblib.load(MODELS_DIR / "norm.pkl")
mean = np.asarray(norm["mean"], np.float32); std = np.asarray(norm["std"], np.float32)
keep_idx = np.asarray(norm["keep_idx"], int); K = len(keep_idx)
print(f"K={K} features (full64)")

models = []
for f in range(5):
    m = SCA_U2Net_Reg(UNetRegConfig(in_ch=K)).to(DEVICE)
    m.load_state_dict(torch.load(MODELS_DIR / f"fold{f}.pt", map_location=DEVICE, weights_only=True))
    m.eval(); models.append(m)
print(f"loaded {len(models)} fold models on {DEVICE}")

c_models = joblib.load(CMODELS)
APPLY_SG = False

# --- build augment context from TRAIN (UK reference + exp116 ctx; C models loaded) ---
_t = time.time()
train_files = sorted(glob.glob(str(train_dir / "*__horizontal_well.csv")))
train_wids = set(Path(p).stem.replace("__horizontal_well", "") for p in train_files)
ctx = build_ctx(train_files, c_models)
print(f"augment ctx built from {len(train_files)} train wells in {time.time()-_t:.0f}s")

# --- base 56 features for test ---
_t = time.time()
test_data = build_test_features(test_dir, train_dir)
print(f"built 56-feat for {len(test_data)} test wells in {time.time()-_t:.0f}s")

# --- augment each test well to 64 + predict (per-well guarded; persistence fallback) ---
preds = []; n_fallback = 0
for wd in test_data:
    wid = wd["wid"]
    try:
        # reconstruct hw EXACTLY as build_test_features did so md_since aligns (visible-well TVT_input patch)
        hw = pd.read_csv(test_dir / f"{wid}__horizontal_well.csv")
        twp = test_dir / f"{wid}__typewell.csv"
        if not twp.exists():
            twp = train_dir / f"{wid}__typewell.csv"
        if wid in train_wids:                       # visible well: match build_test_features known section
            hw["TVT_input"] = pd.read_csv(train_dir / f"{wid}__horizontal_well.csv")["TVT_input"].values
            twp = train_dir / f"{wid}__typewell.csv"
        tw = pd.read_csv(twp)
        ms_ref = np.asarray(wd["md_since"], np.float64)
        add = augment_well(hw, tw, wid, ms_ref, ctx, exclude_self=wid)   # no-op for genuine (disjoint) test wells
        feat64 = np.column_stack([wd["features"], add]).astype(np.float32)
        wd2 = dict(wd); wd2["features"] = np.ascontiguousarray(feat64[:, keep_idx])
        tvt, _ = predict_test_well(models, wd2, mean, std, DEVICE,
                                   TRCFG.window_size, TRCFG.stride, apply_sg=APPLY_SG)
    except Exception as e:
        n_fallback += 1
        print(f"  [WARN] {wid}: augment/predict failed ({type(e).__name__}: {e}); persistence fallback")
        tvt = np.full(int(wd["n_eval"]), float(wd["last_tvt"]), np.float32)
    preds.append(tvt)
print(f"predicted {len(preds)} wells (persistence fallback: {n_fallback})")

sub = generate_submission(test_data, preds, test_dir, output_path="submission.csv")
print("submission rows:", len(sub), "| NaN:", int(sub["tvt"].isna().sum()))
print(sub.head().to_string())
'''

cells = [("markdown", CELL0), ("code", CELL1), ("code", CELL2), ("code", CELL3)]
nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in cells
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
out = HERE / "submission_exp144_full64_lr5e3_nb.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, "cells:", len(cells), "(cell1 u2net_core chars:", len(CELL1), ")")
