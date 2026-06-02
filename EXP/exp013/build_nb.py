"""exp013 ノートブック生成スクリプト。

exp007 の cloudplane ノートブックをベースに、**特徴量抽出は完全に据え置き**で
学習・検証を「CatBoost 1 本」に絞る。変更点は学習(§3)とアンサンブル(§4)のみ:
  - LightGBM×3 + CatBoost×3 の 6 モデル学習 → CatBoost×1 のみ
  - hill-climbing(アンサンブル重み探索)→ 単一モデルにつき pass-through
後処理(§5)・推論(§6)・結果(§7)・特徴量(§2)・import(§1)は一切変更しない。
"""
import json
from pathlib import Path

SRC = Path("../exp007/9-251-rogii-wellbore-geology-prediction-cloudplane.ipynb")
DST = Path("9-251-rogii-wellbore-geology-prediction-cb-single.ipynb")

nb = json.loads(SRC.read_text())
cells = nb["cells"]


def src_of(i):
    return "".join(cells[i]["source"])


# --- sanity: ベースが想定どおりか確認(取り違え防止) ---
assert src_of(7).startswith("lgb_params_base = dict("), "cell7 mismatch"
assert "## 3.1 LightGBM" in src_of(9), "cell9 mismatch"
assert src_of(10).startswith("def train_lightgbm"), "cell10 mismatch"
assert "## 3.2 CatBoost" in src_of(11), "cell11 mismatch"
assert src_of(12).startswith("def train_catboost"), "cell12 mismatch"
assert "Hill climbing" in src_of(13), "cell13 mismatch"
assert src_of(15).startswith("climber = Climber("), "cell15 mismatch"

# --- cell 2: artifacts_path を exp013 用にして強制 retrain を維持 ---
cells[2]["source"] = (
    'class CFG:\n'
    '    dataset_path = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")\n'
    '    artifacts_path = Path("/kaggle/input/__no_artifacts_exp013__")  # exp013: 存在しないパス=強制 rebuild+retrain\n'
    '    seed = 42\n'
    '    n_splits = 5\n'
    '    cv = GroupKFold(n_splits=n_splits)\n'
    '    metric = root_mean_squared_error\n'
)

# --- cell 7: params を CatBoost 単一に置換(lgb_params を削除) ---
cells[7]["source"] = (
    "# === exp013: 学習を CatBoost 1 本に集約 ===\n"
    "# exp007 は lgbm×3 + cb×3 の 6 モデルを毎回学習&CV していたが、コスパが悪い。\n"
    "# 特徴量抽出(§2)は据え置きのまま、ここでは cb を 1 本だけ学習・検証する。\n"
    "# (CPU なら lgbm が速いが、本番は GPU なので cb 単体でも CV は十分回せる。)\n"
    "cb_params_base = dict(\n"
    "    iterations=8000, depth=7, l2_leaf_reg=2.0,\n"
    "    min_data_in_leaf=15, border_count=254,\n"
    '    loss_function="RMSE", task_type="GPU", devices="0:1",\n'
    "    od_type=\"Iter\", od_wait=300, verbose=0,\n"
    ")\n"
    "\n"
    "cb_params = [\n"
    "    dict(learning_rate=0.025, random_seed=42, **cb_params_base),\n"
    "]\n"
)

# --- cell 11: 見出しを 3.1 単一 CatBoost に ---
cells[11]["source"] = "## 3.1 CatBoost(単一モデル)"

# --- cell 12: 学習ループを cb_params の本数ぶん(=1)に。関数本体は不変 ---
old12 = src_of(12)
old_loop = "for i in range(3):\n"
assert old_loop in old12, "cell12 loop not found"
cells[12]["source"] = old12.replace(old_loop, "for i in range(len(cb_params)):\n")

# --- cell 13: 見出しを ensemble(pass-through)に ---
cells[13]["source"] = "# 4. Ensemble(単一モデルにつき pass-through)"

# --- cell 15: hill-climbing を pass-through に置換 ---
cells[15]["source"] = (
    "# 単一 CatBoost のため hill-climbing(アンサンブル重み探索)は不要。\n"
    "# cb 1 本の OOF / test 予測をそのまま後段(後処理§5・推論§6)へ渡す(weight=1 と等価)。\n"
    'hc_oof_preds = oof_preds["catboost-1"].values\n'
    'hc_test_preds = test_preds["catboost-1"].values\n'
)

# --- LightGBM の見出し(9)と学習(10)セルを削除 ---
# 後ろから消してインデックスずれを回避
for i in sorted([9, 10], reverse=True):
    del cells[i]

DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", DST, "cells:", len(nb["cells"]))
