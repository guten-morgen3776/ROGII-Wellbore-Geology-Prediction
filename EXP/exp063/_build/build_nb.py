"""Build the exp060 Kaggle notebook from exp044's, splicing in the cost-volume cells.

Base exp044 notebook cells:
  0 md(idea) 1 md(exp044) 2 md(exp043) 3 config.py 4 dataset.py 5 model.py
  6 train.py 7 !python train.py 8 plotting 9 infer.py

exp060 changes:
  - cell 1 markdown -> exp060 intro
  - 3,4,5 -> exp060 config/dataset/model
  - NEW cell (cost_volume_sdf.py) inserted before model.py (model imports it at train time)
  - 6 train.py, 9 infer.py -> exp060 versions (identical logic; rewritten for consistency)
  - 7 !python train.py, 8 plotting -> kept from base
  - typewell_groups.csv is NOT embedded; train.py reads it from an attached Kaggle dataset
    (EDA/typewell_groups.csv) via /kaggle/input auto-discovery.
"""
import json, os

ROOT  = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP"
BASE  = f"{ROOT}/exp044/lb-cnn-sdf-train-exp044-refined.ipynb"
OUT   = f"{ROOT}/exp063/lb-cnn-sdf-train-exp063-sam.ipynb"
BUILD = f"{ROOT}/exp063/_build"

nb = json.load(open(BASE))
base = nb["cells"]

def writefile_cell(name):
    body = open(os.path.join(BUILD, name)).read()
    return {
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": f"%%writefile {name}\n" + body,
    }

CELL1 = r"""## exp063: exp061(dGRコストボリューム + 連鎖律損失) + SAM optimizer

ベース = [exp061](../EXP/exp061/README.md)（dGR cost + 連鎖律整合損失）。本NBの変更は2点:

**(1) 選択を best RMSE に戻す**：exp061 の soft-RMSE 代理 / MONITOR を**廃止**。best-ckpt と early-stop は
**単一epochの hard Viterbi RMSE** で（exp043/045 設計）。

**(2) ★SAM (Sharpness-Aware Minimization) 導入で汎化を狙う**：各ステップで
①勾配方向に半径 `SAM_RHO` だけ上って「近傍の最悪点 w+ε(w)」へ、②その点の勾配で base(AdamW) を更新。
**平坦な極小**に誘導し汎化を改善。**2回 forward/backward**・**fp32(AMPなし)**で正しい上昇ステップ・
BN running-stats は2回目で凍結（二重更新回避）。`USE_SAM=False` で従来 AdamW+AMP に戻せる。

- **`config.py`**: `USE_SAM=True / SAM_RHO=0.05 / SAM_ADAPTIVE=False`。exp061 の `MONITOR/SOFT_RMSE_*` は削除。
  exp061 の安定化(連鎖律標準化+CHAIN_W=0.1+warmup5ep)は**継続**。
- **`train.py`**: `SAM` クラス + `_bn_running_stats` + SAM2段ステップ。`evaluate_model` は (val_loss, val_rmse) に復帰。
- `STAGE` セレクタ・dGR cost・連鎖律損失・OOF dump・honest 54群CV は exp061 と同一。

**STAGE（`config.py` 一行）**: `"baseline"`(in_c21完全パリティ) / `"A"`(dGR cost+prior+aux+fine, in_c28) /
`"B"`(A+連鎖律損失, **本NB既定**, in_c28)。SAM の効果は USE_SAM=True/False を**同一STAGEで**比較。

> ⚠ SAM は 2 fwd/bwd × fp32 で **1 step ~3-4倍重い**。Kaggle 9h 内だが、まず `STAGE="A"` で USE_SAM の
> on/off 比較が安全。
> ★天井と判定軸：GR 相関ファミリーの天井 ≈ PF 11.08 / aliasing 壁。**採否は raw CV でなく honest OOF 残差の
> 対 lin2(8.57) 直交性**（[exp060] `oof_orthogonality.py`）。SAM は汎化(=held-out CV/OOF)で評価する。
"""
cell1 = {"cell_type": "markdown", "metadata": {}, "source": CELL1}

new_cells = [
    base[0],                                 # md: idea source
    cell1,                                   # md: exp060 intro (replaces exp044 md)
    base[2],                                 # md: exp043 history (kept)
    writefile_cell("config.py"),
    writefile_cell("dataset.py"),
    writefile_cell("cost_volume_sdf.py"),    # NEW — written before train runs (model imports it)
    writefile_cell("model.py"),
    writefile_cell("train.py"),
    base[7],                                 # !python train.py
    base[8],                                 # plotting (cv_curves_*.png from training_history.json)
    writefile_cell("infer.py"),
]

# clear any stray outputs / counts
for c in new_cells:
    if c.get("cell_type") == "code":
        c["outputs"] = []
        c["execution_count"] = None

nb["cells"] = new_cells
json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
print("wrote", OUT)
print("cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    first = (''.join(c["source"]).splitlines() or [""])[0]
    print(f"  cell {i} [{c['cell_type']}]: {first[:64]}")
