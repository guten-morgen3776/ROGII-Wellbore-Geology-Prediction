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
OUT   = f"{ROOT}/exp060/lb-cnn-sdf-train-exp060-costvolume.ipynb"
BUILD = f"{ROOT}/exp060/_build"

nb = json.load(open(BASE))
base = nb["cells"]

def writefile_cell(name):
    body = open(os.path.join(BUILD, name)).read()
    return {
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": f"%%writefile {name}\n" + body,
    }

CELL1 = r"""## exp060: コストボリューム化（GRマッチを「学習」から「計算」へ）

設計資料 = [COST_VOLUME_PROPOSAL.md](../EXP/exp060/COST_VOLUME_PROPOSAL.md)。ベース = exp043/exp044/exp045 の CNN-SDF。

**診断**：素の UNet-SDF が persistence 床に張り付くのは、1つのネットに
(1) ~54 井から「型井GR窓と水平GR窓が *合う* とはどういうことか」を学ばせ、かつ
(2) その照合からきれいな軌跡を作らせる、という **転移しない2役**を同時に背負わせているから。
(1) は held-out で条件付き平均＝平坦＝persistence に崩れる。exp045 の損失（SDF出力のランキング）が
効かなかったのは、**順位づける明示的なマッチが無い（影を順位づけている）**から。PF が学習ゼロで勝てるのは、
GRマッチを**計算**（ガウシアン類似）し、dip 動力学だけを prior にしているため。

**改修（本NB）**：GRマッチを *計算* へ移す。共有(Siamese) GR 記述子 + 明示的コサイン相関で
**コストボリューム**を作り、既存21chパネルに concat。UNet には**脱多義化（連続性・層順・平滑）だけ**を学ばせる。

- **`cost_volume_sdf.py`**（新規セル）＝ `GRDescriptor`（重み共有マルチスケール1Dエンコーダ）/
  `build_cost_volume`（コサイン相関 [B,S,T,W]）/ `dead_reckoning_prior_volume`（PF骨格＝dip継続 prior）/
  `column_match_ce`（コストボリューム上の列内競争を直接採点する補助損失）。
- **`config.py`** に `CV_*` フラグ + **`STAGE` セレクタ**。**`STAGE="baseline"`（or STAGE=None+CV_ENABLE=False）で
  in_c=21 ＝ exp043/exp044 完全パリティ**。**honest CV = 54-typewell-group**: `EDA/typewell_groups.csv` を **Kaggle
  dataset として添付**（train.py が `/kaggle/input` 配下の `typewell_groups.csv` を自動探索）。未添付なら警告して GR ハッシュへ。
- **`dataset.py`** に `h_tvt_pred`（リークフリー dip 外挿）+ **§7.1 `h_gr_fine`（生 ~1ft 水平GR・列整合・リークフリー）**。
- **`model.py`** が cost volume（+prior）をパネルに連結し、**fine GR を記述子に投入**・`CV_AUX_W>0` で補助マッチ損失。
- **`train.py`** が学習後に **OOF を dump**（`oof_predictions.parquet` / `oof_per_well_rmse.csv`）。

**段階実験（`config.py` の `STAGE` 一行で切替・§6）**：
- **`STAGE="baseline"`**（in_c=21）→ **`STAGE=0`（MVP, in_c=22）** で「val が 15 から動くか＝表現がボトルネックか」を**先に**確認。
- **`STAGE=1`（本番・本NBの既定, in_c=25）**：マルチスケール(3,9,27)+dead-reckoning prior+補助マッチ損失+**fine GR**。
  ⚠ STAGE=1 は4レバー同時投入なので、寄与の切り分けは STAGE=1 から1つずつ外す（例 `CV_FINE_HORIZ=False`）。

> ★天井と判定軸：コストボリュームは GR エイリアスの壁自体は破れない（exp031/036/037）。
> **採否は raw CV でなく honest 773-CV OOF 残差の 対 lin2(8.57) 直交性**（exp034/041 結合器不変性）。
> ローカルで `oof_orthogonality.py`（OOF を lin2 components に結合し増分採点）/ `quadrant_analysis.py`
> （wander×不安定 2x2）/ `window_clip_check.py`（§7.2 クロップ窓 ceiling）で判定する。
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
