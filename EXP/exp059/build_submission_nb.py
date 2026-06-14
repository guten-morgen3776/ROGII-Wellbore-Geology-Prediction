"""
exp059 — 提出用NB を生成。検証済みコードを verbatim 再利用:
  - sub_1   = dual-pipeline NB の Pipeline A cells 3..28(fast-load=artifacts同梱学習済モデル)
  - exp041  = EXP/exp041/predict_gated.py(__main__ 除去 → exp041_df 取得)
  - blend   = 0.9*exp041 + 0.1*sub_1  → submission.csv
出力: EXP/exp059/submission_blend_nb.ipynb
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_NB = os.path.join(ROOT, "pub_nb", "rogii-dual-pipeline-self-verifying.ipynb")
PG = os.path.join(ROOT, "EXP", "exp041", "predict_gated.py")
OUT = os.path.join(HERE, "submission_blend_nb.ipynb")

def md(text):  return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
def code(text): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}

src = json.load(open(SRC_NB))
pipeA = src["cells"][3:29]   # cells 3..28 = Pipeline A through sub_1 (verbatim)

# predict_gated.py without the __main__ guard; inject __file__ shim (notebook cells lack __file__)
pg = open(PG).read()
marker = '\nif __name__ == "__main__":'
pg_body = pg[:pg.index(marker)] if marker in pg else pg
shim = ('# notebook shim: predict_gated.py references __file__ (paths fall back to /kaggle/input glob)\n'
        'try:\n    __file__\nexcept NameError:\n    __file__ = "/kaggle/working/predict_gated.py"\n\n')
pg_body = shim + pg_body

intro = md(
"""# 🛢️ ROGII — exp059 提出: `0.9 · exp041(gated) + 0.1 · ridge-sp45 sub_1(GBDT)`

honest tw-fold 773CV: exp041 単体 **8.349** → blend(w=0.90) **8.305**(Δ−0.044, P(gain)0.91)。
sub_1 は GBDT 回帰でモデルクラスが exp041(gated 物理ブレンド)と異なり、**多様性ヘッジ**。

## 構成(検証済みコードを verbatim 再利用)
1. **Part 1** = 公開NB `dual-pipeline-self-verifying` の **Pipeline A → sub_1**(GBDT スタック)。
   `data/train.csv`(特徴) + 学習済 LGB×3/CB×2 を**fast-load**(再学習なし)→ test 特徴を build → Ridge メタ → apply_pp + SavGol。
2. **Part 2** = exp041 `predict_gated.py`(selector-PF ⊥ offset-UK の per-well gated ブレンド)。
3. **Part 3** = `0.9·exp041 + 0.1·sub_1` → `submission.csv`。

## ★アタッチするデータセット & パス(あとで修正してください)
- コンペデータ → `CFG.dataset_path`(Part1 の Config セル)/ predict_gated は `/kaggle/input/**` を自動探索。
- **ridge-sp45 artifacts**(`data/train.csv` + `models/lightgbm-*` + `models/catboost-*`)→ `CFG.artifacts_path`。
- **koolbox wheel**(`koolbox-offline`)→ Part1 先頭セル(`kb_dir`)。学習済 Trainer の unpickle に必須。
- **exp041 artifact**(`exp041_train_table.csv`)→ predict_gated が `/kaggle/input/**` を自動探索。

> Accelerator は **fast-load なら CPU で可**(学習済モデルを読むだけ・再学習しない)。
""")

part2_md = md(
"""---
# Part 2 · exp041 — selector-PF ⊥ offset-UK の per-well GATED ブレンド

`predict_gated.py` を verbatim インライン(`__main__` のみ除去)。`train_gbdt()` で整合性ゲートを学習し、
`run_predictions(...)` で test を予測 → **`exp041_df`**(id, tvt)。
""")

part2_driver = code(
"""# --- exp041 を実行して予測 df を得る(submission.csv は書かない) ---
_ma, _mb, _med = train_gbdt()
print(f"[exp041] gate trained on {len(pd.read_csv(find_train_table()))} train wells", flush=True)
exp041_df = run_predictions(find_input_dir(), _ma, _mb, _med, force_hidden=False)
exp041_df = exp041_df.rename(columns={"tvt": "tvt"})[["id", "tvt"]].copy()
print("exp041_df:", exp041_df.shape)
exp041_df.head()
""")

part3_md = md(
"""---
# Part 3 · ブレンド `0.9 · exp041 + 0.1 · sub_1` → submission.csv

honest tw-fold 最適 w(exp041)=0.90。w=0.85〜0.92 はほぼフラットなので 0.90 を採用。
""")

blend = code(
"""W_EXP041 = 0.90   # exp059 honest tw-fold 最適(sub_1 weight = 0.10)

_e = exp041_df.rename(columns={"tvt": "tvt_exp041"}).copy()
_s = sub_1.rename(columns={"tvt": "tvt_sub1"})[["id", "tvt_sub1"]].copy()
_m = _e.merge(_s, on="id", how="inner")
assert len(_m) == len(_e) == len(_s), f"id mismatch e={len(_e)} s={len(_s)} m={len(_m)}"

_m["tvt"] = W_EXP041 * _m["tvt_exp041"].astype(float) + (1.0 - W_EXP041) * _m["tvt_sub1"].astype(float)
assert np.isfinite(_m["tvt"].to_numpy(dtype=float)).all(), "non-finite blend value"

# sample_submission の id 順・完全性を保証して書き出し
_sample = pd.read_csv(CFG.dataset_path / "sample_submission.csv")[["id"]]
submission = _sample.merge(_m[["id", "tvt"]], on="id", how="left")
assert submission["tvt"].notna().all(), "some ids missing after blend"
submission.to_csv("submission.csv", index=False)
print("wrote submission.csv", submission.shape,
      "| mean blend vs exp041:",
      float((_m["tvt"] - _m["tvt_exp041"]).abs().mean()))
submission.head()
""")

cells = [intro] + pipeA + [part2_md, code(pg_body), part2_driver, part3_md, blend]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT, "| cells:", len(cells))
