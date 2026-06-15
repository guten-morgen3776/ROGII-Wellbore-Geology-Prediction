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
OUT   = f"{ROOT}/exp061/lb-cnn-sdf-train-exp061-dgr-chain.ipynb"
BUILD = f"{ROOT}/exp061/_build"

nb = json.load(open(BASE))
base = nb["cells"]

def writefile_cell(name):
    body = open(os.path.join(BUILD, name)).read()
    return {
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": f"%%writefile {name}\n" + body,
    }

CELL1 = r"""## exp061: コストボリューム改修 — dGR記述子 + 連鎖律(フルカーブ)整合損失

設計資料 = [REVISION_PLAN.md](../EXP/exp061/REVISION_PLAN.md)。ベース = [exp060](../EXP/exp060/README.md)（cost volume化）。

**exp060 の失敗**：Stage0/1 とも honest-CV ≈ 15（persistence 床）。核心は **cost を生 GR *値* のコサインで作った**こと。
GR の *値* はエイリアスで地質位置をほぼ決めない（[exp050](../EXP/exp050/README.md): `corr(GR値, 地質位置)=+0.06`）。
識別信号は **GR の *変化率*（適度に平滑化した勾配）**にある。

**修正A — dGR コストボリューム**：記述子を2系統に。**GR記述子 3ch ＋ dGR記述子 3ch = [6,T,W]** を別チャネルで投入
（値コサインと変化率コサインが別セル → 後段 UNet が別々に重み付け）。dGR = `grad(gaussian_smooth(GR, σ≈6-8ft))`
（exp050 平滑スイートスポット）。フリップ時 dGR は**符号反転**。リークフリー（GRのみ）。

**修正B — 連鎖律(フルカーブ積分)整合損失**：soft-argmin で微分可能に軌跡 `TVT_soft` をデコード →
`ΔGR_pred(p)=GR_tw(TVT(p+δ))−GR_tw(TVT(p))`（**フルカーブ積分**, exp050 corr 0.37 ＞ 局所接線 0.24）を
観測 `ΔGR_obs` に Huber で合わせる。**真TVT不使用＝leak-free self-consistency**（汎化壁を直接突く・逆問題の
向きコインフリップは踏まない順方向整合）。per-well スケール正規化・eval列のみ。

- **`config.py`** `CV_USE_VAL/CV_USE_DGR/CV_DGR_SMOOTH_SIGMA` + `CHAIN_W/CHAIN_TAU/CHAIN_DELTAS/CHAIN_SMOOTH_SIGMA/CHAIN_HUBER`。
  **`STAGE` セレクタ**: `"baseline"`(in_c21 完全パリティ) / `"A"`(修正A: 6ch cost+prior+aux+fine, in_c28) / `"B"`(A+連鎖律損失, in_c28)。
- **`dataset.py`** `t_dgr`/`h_dgr`(σ平滑→勾配・フリップ符号反転) + `t_gr_chain`/`h_gr_chain`(σ平滑 GR 曲線, chain用)。全 leak-free。
- **`cost_volume_sdf.py`** `desc_val`+`desc_dgr`(Siamese×2)→6ch cost / `chain_rule_consistency`(微分可能 soft-argmin + フルカーブ補間)。
- **`model.py`** 6ch cost をパネルに連結(in_c28) / `CHAIN_W>0` で連鎖律損失加算。**`train.py`** OOF dump。
- **honest CV = 54-typewell-group**: `EDA/typewell_groups.csv` を **Kaggle dataset として添付**（train.py が `/kaggle/input` 自動探索・未添付は警告→GRハッシュ）。

**段階実験（`config.py` の `STAGE` 一行・REVISION_PLAN §6）**：
- `"baseline"` → `"A"`（修正A単体: 変化率で val が 15 から動くか）→ `"B"`（+連鎖律損失, **本NB既定**）。
  ablation: `"A"` から `CV_USE_VAL=False`(dGR-only) / `CV_DGR_SMOOTH_SIGMA∈{4,6,8,12}` / `CV_SCALES`。

> ★天井と判定軸：GR 相関ファミリーの天井 ≈ PF 11.08 / aliasing 壁(AUC~0.70)。狙いは persistence 床→GR/PFティアで 8.57 突破でない。
> **採否は raw CV でなく honest 773-CV OOF 残差の 対 lin2(8.57) 直交性**（exp034/041 結合器不変性）。
> ローカルで [exp060] の `oof_orthogonality.py`（増分採点）/ `quadrant_analysis.py` / `window_clip_check.py` で判定する。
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
