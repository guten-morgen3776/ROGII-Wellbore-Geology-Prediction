"""
exp147 — generate the standalone submission notebook for the 5-stage SCA-U2Net (pool5_full64,
honest CV 8.5021; the deepest-pool-removed variant of exp144's full64).

Faithful adaptation of EXP/exp144/make_submission_nb.py — the ONLY changes are the 3 the design
required: (1) append SCA_U2Net_Reg_5 (read verbatim from model5.py) to the core cell, (2) the driver
instantiates SCA_U2Net_Reg_5 and (3) points MODELS_DIR at the exp147 pool5_full64 weights. The 64
test-time features (cell2 = exp144 augment_feats.py) and the C calibrator are UNCHANGED (exp147 uses the
identical 64-feature set), so feature parity is inherited from exp144's parity_test.

Self-contained, net-free. Cells:
  0 markdown : attach-required datasets + run settings
  1 code     : SCA-U2Net core (exp137 NB cell1 = u2net_core port) + SCA_U2Net_Reg_5 appended
  2 code     : augment_feats.py (UK + exp116 dip + PF diag + C; deploy parity verified in exp144)
  3 code     : driver — build 56 feats -> augment to 64 -> 5-stage 5-fold ensemble -> submission.csv

Run: EXP/exp008/.venv/bin/python EXP/exp147/make_submission_nb.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# --- cell1: exp137 NB u2net_core port + the 5-stage class (single source of truth = model5.py) ---
exp137_nb = json.load(open(ROOT / "EXP" / "exp137" / "submission_full56_retrained_nb.ipynb"))
CORE = "".join(exp137_nb["cells"][1]["source"])
m5 = (HERE / "model5.py").read_text()
CLASS5 = m5[m5.index("class SCA_U2Net_Reg_5"):]   # strip header imports; USAE/UCAE/RSU/_upsample_like/UNetRegConfig/nn/torch all defined in CORE
CELL1 = CORE + "\n\n# === exp147: 5-stage variant (deepest pool e6 + decoder d5 removed) ===\n" + CLASS5

# --- cell2: augment_feats.py source (identical 64-feature builders as exp144) ---
CELL2 = (ROOT / "EXP" / "exp144" / "augment_feats.py").read_text()

CELL0 = """\
# exp147 — SCA-U2Net **5段(最深pool削除)** standalone (pool5_full64) 提出 notebook

全特徴入り(64ch)standalone U2Net の **5段版**(最深pool段 e6+デコーダ d5 を削除, params 399k→331k=−17.1%)で
`submission.csv` を生成（推論のみ・ネット不要）。honest CV(TVT)=**8.5021**（exp144 6段 8.6005 と同一分割A/B、Δ−0.098ft=
統計的にzero=「−17%paramsでCV悪化せず」。過学習gapは不変=engineering的にfreeな単純化。詳細 EXP/exp147/README.md）。
特徴・confidence C は exp144 full64 と**同一**（56特徴(公開SCA-U2Net) + 8追加ch: UK(exp029 K4)/exp116構造dip/
PFアンサンブル診断/較正confidence C、全て leak-free・deploy parity 検証済[exp144]）。アーキだけ 5 段。

## ★アタッチが必要な外部データセット（必須）

| 用途 | データセット | Kaggle 絶対パス | 必須 |
|---|---|---|---|
| コンペデータ | rogii-wellbore-geology-prediction | `/kaggle/input/rogii-wellbore-geology-prediction/{train,test,sample_submission.csv}` | ✅ |
| モデル(pool5_full64 5fold)+norm+C models | 自作: `sca-u2net-exp147-pool5-full64` | `/kaggle/input/sca-u2net-exp147-pool5-full64/retrain/pool5_full64/{fold0..4.pt, norm.pkl}` + `/kaggle/input/sca-u2net-exp147-pool5-full64/C_deploy_models.pkl` | ✅ |

### データセットの作り方
`EXP/exp147/sca-u2net-exp147-pool5-full64.zip`（`retrain/pool5_full64/{fold0..4.pt, norm.pkl}` + `C_deploy_models.pkl`）を Kaggle Dataset 化。推奨 slug `sca-u2net-exp147-pool5-full64`。

### 実行設定
- **Accelerator: GPU 推奨**（CPU 可。特徴ビルド=numba/PFはCPU律速で test 数十井なら数分）。実行 ≤ 9h。
- **出力: `submission.csv`**。コード添付不要（本notebook内蔵）。ネット不要。
- ローカルは `input/` と `EXP/exp147/...`(モデル) / `EXP/exp144/...`(C models) に自動フォールバック。`APPLY_SG=False`。
- **5段モデル**: cell1 末尾に `SCA_U2Net_Reg_5`、driver はそれを 5-fold ロード（norm.pkl の keep_idx=0..63）。
"""

CELL3 = '''\
# ======================================================================
#  pool5_full64 driver (5-stage): 56 feats -> augment to 64 -> 5-fold ensemble -> submission.csv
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

MODELS_DIR = _find(["/kaggle/input/sca-u2net-exp147-pool5-full64/retrain/pool5_full64",
                    "/kaggle/input/sca-u2net-exp147-pool5-full64/pool5_full64",
                    "/kaggle/input/sca-u2net-exp147-pool5-full64"], "/kaggle/input/**/pool5_full64")
if MODELS_DIR is None:
    MODELS_DIR = Path("EXP/exp147/retrain/pool5_full64")
CMODELS = _find(["/kaggle/input/sca-u2net-exp147-pool5-full64/C_deploy_models.pkl"],
                "/kaggle/input/**/C_deploy_models.pkl")
if CMODELS is None:
    CMODELS = Path("EXP/exp144/C_deploy_models.pkl")
print("MODELS_DIR:", MODELS_DIR, "(exists)" if MODELS_DIR.exists() else "(MISSING)")
print("CMODELS   :", CMODELS, "(exists)" if Path(CMODELS).exists() else "(MISSING)")

norm = joblib.load(MODELS_DIR / "norm.pkl")
mean = np.asarray(norm["mean"], np.float32); std = np.asarray(norm["std"], np.float32)
keep_idx = np.asarray(norm.get("keep_idx", np.arange(len(mean))), int); K = len(keep_idx)
print(f"K={K} features (pool5_full64, 5-stage)")

models = []
for f in range(5):
    m = SCA_U2Net_Reg_5(UNetRegConfig(in_ch=K)).to(DEVICE)   # <-- 5-stage (deepest pool removed)
    m.load_state_dict(torch.load(MODELS_DIR / f"fold{f}.pt", map_location=DEVICE, weights_only=True))
    m.eval(); models.append(m)
print(f"loaded {len(models)} fold models (5-stage) on {DEVICE}, "
      f"params/fold={sum(p.numel() for p in models[0].parameters()):,}")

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
print(f"predicted {len(preds)} wells (5-stage, persistence fallback: {n_fallback})")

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
out = HERE / "submission_exp147_pool5_full64_nb.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
print(f"  cell1 core+5stage chars: {len(CELL1)} (5-stage class appended: {len(CLASS5)} chars)")
print(f"  cell2 augment chars: {len(CELL2)}  cell3 driver chars: {len(CELL3)}")
