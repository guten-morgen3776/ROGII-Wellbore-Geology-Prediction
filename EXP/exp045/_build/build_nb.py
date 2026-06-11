"""Build exp045 notebook from exp044's, swapping in the modified config/dataset/model cells."""
import json, os

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp044/lb-cnn-sdf-train-exp044-refined.ipynb"
OUT  = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp045/lb-cnn-sdf-train-exp045-rankloss.ipynb"
BUILD = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp045/_build"

nb = json.load(open(BASE))

def writefile_cell(name):
    body = open(os.path.join(BUILD, name)).read()
    return f"%%writefile {name}\n" + body

# cells 3,4,5 = config/dataset/model -> replace with modified _build versions (keep %%writefile)
nb["cells"][3]["source"] = writefile_cell("config.py")
nb["cells"][4]["source"] = writefile_cell("dataset.py")
nb["cells"][5]["source"] = writefile_cell("model.py")
# cell 6 train.py, 7 !python train.py, 8 plotting, 9 infer -> UNCHANGED

CELL1 = r"""## exp045: 列方向ランキング損失（"競争を採点する"損失の再設計）

ベース = [exp044](../EXP/exp044/lb-cnn-sdf-train-exp044-refined.ipynb)。**exp044 のデータ拡張は除外**
（有効性が示されていないため：PS-offset jitter / GR ノイズ×2 / GR-affine を削除。exp043 の水平フリップは baseline として温存）。
exp044 の損失レバー（evalzone 列重み・ガウシアン先鋭化）は直交なので温存。

**追加（[exp045 README](../EXP/exp045/README.md) §3-A の実装）= 列方向ランキング損失**

hengck23 / Tucker の指摘「SDF は1列内で全 typewell 行を *順位付け* している＝回帰に見えて実はランキング。
場を回帰する（=影を回帰する）のでなく、*列の競争*（どの行が勝つか）を採点せよ」を損失化したもの。
exp043 の early-stop 実行が示した「SDF-MSE↓でも val 軌跡 RMSE は persistence 床で頭打ち」＝
場の MSE 目的関数とデコード（per-column argmin）の構造的乖離を、損失側で直接埋める。

- **コア（`RANK_W>0` で常時）= 列ごとクロスエントロピー**：各列 j で行 i のロジット = −|sdf|/τ を行方向 softmax、
  真のゼロ交差行 `matched_idx[j]` 上の **狭ガウス soft ラベル**（±1ft, ラベル量子化に頑健）への CE。
  勾配 `p−q` が **decoy 谷を埋め真の谷を深める**（エイリアス下で「ブレ」でなく「commit」）。
- **判定対象の供給**：dataset が既に計算していた per-column 真行 `matched_idx` と有効性マスク `matched_mask`
  （真のゼロ交差が型井クロップ内 & 実列）を batch に export（teacher 信号＝SDF ターゲットと同格でリーク無し）。
- **add-on（既定 OFF・アブレーション用）**：`RANK_MARGIN_W>0`＝top-k 遠 decoy ヒンジ（decoy を能動抑制）/
  `RANK_SA_W>0`＝soft-argmin 期待 TVT(ft) Huber 校正（対称エイリアスで *幽霊解* を出すため既定 OFF）。
- **パリティ**：`RANK_W=0.0` で損失は呼ばれず **exp044 と完全一致**（smoke-test 確認）。

**安全性（smoke-test 済, exp042 venv）**：parity@0 / active@0.2 で損失変化＆勾配密度0.89 / padded 行は確率0 /
全列無効→有限0 / **等深 decoy の CE = 0.6932 ≈ ln2**（commit コストの理論値）/ full GeoSteerNet forward 通過。
全て fp32・log_softmax・有限 −1e4 マスク（fp16/autocast 安全）。

**設定（headline = CE-only, `config.py` の exp045 block）**：`RANK_W=0.2, RANK_TAU=0.2, RANK_LABEL_SIGMA=2.0`、
add-on は OFF。アブレーション ladder＝`RANK_W ∈ {0(parity), 0.1, 0.2, 1.0}` → +margin → +evalzone。
**クリーン比較は `ABLATION_FIXED_EPOCHS=12`**（underfit 交絡を施策効果から分離）。

> ★天井とゴール：ランキング損失は **GR エイリアスの壁を破れない**（exp031/036/037）。期待利得は控えめで、
> **判定軸は raw CV でなく honest 773-CV OOF 残差の 対 lin2(8.618) 直交性**（exp034/041 結合器不変性・exp038 taming↔diversity）。
> オフセット井 X,Y 空間融合は本スレッド外の別アイデアであり、ここには含めない（[exp045 README](../EXP/exp045/README.md) §3-B 訂正）。
"""
nb["cells"][1]["source"] = CELL1

# clear all code-cell outputs / execution counts for a clean notebook
for c in nb["cells"]:
    if c.get("cell_type") == "code":
        c["outputs"] = []
        c["execution_count"] = None

json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
print("wrote", OUT)
print("cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    first = (''.join(c["source"]).splitlines() or [""])[0]
    print(f"  cell {i} [{c['cell_type']}]: {first[:60]}")
