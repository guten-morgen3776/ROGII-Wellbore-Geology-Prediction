"""
exp210 提出NB生成: exp176 の提出NB(submission_exp176_r31_pf160_nb.ipynb)を土台に、
**重み(fold{f}_{arm}.pt)に差し替えるだけ**。PF エンジン / 5段モデル / refined31 keep_idx /
driver は exp176 と bit 同一(engine parity 保証)。差分は (1)重みロード先 (2)fold ファイル名 (3)cell0 のみ。

ARM=ema  … EMA 重み版(fold*_ema.pt, dataset sca-u2net-r31-ema)  ※既定
ARM=raw  … raw(full-50ep, early-stop OFF, best-over-50)版(fold*_raw.pt, dataset sca-u2net-r31-raw)
           = exp176 と同一 model/features・同一学習軌道だが checkpoint 選択が best-over-50。honest CV 9.1905
           (exp176 patience7 の 9.2589 より −0.068、fold1@ep29/fold3@ep31 の遅い最小を取りこぼさない実効果)。

Run: EXP/exp008/.venv/bin/python EXP/exp210/make_submission_ema_nb.py            # ema
     EXP210_ARM=raw EXP/exp008/.venv/bin/python EXP/exp210/make_submission_ema_nb.py  # raw
"""
import json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DECAY = float(os.environ.get("EXP210_DECAY", "0.999"))
SEED = int(os.environ.get("EXP210_SEED", "49"))
SUF = "" if SEED == 49 else f"_s{SEED}"   # trainer と同一のタグ規則(非既定seedでも一致)
TAG = f"r31_ema{DECAY:g}{SUF}"            # 重みが格納されている retrain サブフォルダ(raw/ema 共通)
ARM = os.environ.get("EXP210_ARM", "ema")
assert ARM in ("ema", "raw"), ARM
DS = f"sca-u2net-r31-{ARM}"               # Kaggle dataset 名(raw/ema で分離)

src_nb = json.load(open(ROOT / "EXP" / "exp176" / "submission_exp176_r31_pf160_nb.ipynb"))
cells = src_nb["cells"]
cell1, cell2 = cells[1]["source"], cells[2]["source"]

# --- CV 値(summary から) ---
cvv = None
sp = HERE / "retrain" / TAG / "summary.json"
if sp.exists():
    cvv = json.load(open(sp)).get(f"cv_{ARM}")
cv_txt = f"{cvv:.4f}" if cvv else "（train_ema_r31.py 実行後に確定）"

# --- cell2(driver)を {arm} 重みへ差し替え ---
c2 = "".join(cell2)
c2 = c2.replace(
    '''MODELS_DIR = _find([
    "/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160",
    "/kaggle/input/sca-u2net-r31-pf160/r31_pf160",
    "/kaggle/input/sca-u2net-r31-pf160",
], "/kaggle/input/**/r31_pf160")
if MODELS_DIR is None:
    MODELS_DIR = Path("EXP/exp176/retrain/r31_pf160")   # local fallback''',
    f'''MODELS_DIR = _find([
    "/kaggle/input/{DS}/retrain/{TAG}",
    "/kaggle/input/{DS}/{TAG}",
    "/kaggle/input/{DS}",
], "/kaggle/input/**/{TAG}")
if MODELS_DIR is None:
    MODELS_DIR = Path("EXP/exp210/retrain/{TAG}")   # local fallback''')
c2 = c2.replace('MODELS_DIR / f"fold{f}.pt"', f'MODELS_DIR / f"fold{{f}}_{ARM}.pt"')
c2 = c2.replace("loaded {len(models)} r31_pf160 5-stage", f"loaded {{len(models)}} r31_{ARM} 5-stage")
c2 = c2.replace("# --- exp176 r31_pf160 models + norm ---", f"# --- exp210 {ARM}({TAG}) models + norm ---")
assert f"fold{{f}}_{ARM}.pt" in c2 and TAG in c2 and DS in c2, "driver patch failed"
assert "fold{f}.pt" not in c2.replace(f"fold{{f}}_{ARM}.pt", ""), "bare fold{f}.pt leftover"
assert "r31_pf160" not in c2, "r31_pf160 leftover in driver"

# --- cell0(markdown) ---
if ARM == "ema":
    head = "SCA-U2Net **refined31 (5段/exp160-likpf) + EMA** inference"
    note = f"exp176(honest CV 9.2589 / LB 9.107)に **EMA(重み指数移動平均, decay={DECAY:g})のみ追加**（model/features 不変）。"
    diff = "**差分は重みが EMA(fold*_ema.pt)である点のみ**。"
else:
    head = "SCA-U2Net **refined31 (5段/exp160-likpf) raw (full-50ep / early-stop OFF)** inference"
    note = ("exp176 と **model/features・学習軌道すべて同一**だが、checkpoint 選択を **best-over-50ep(early-stop OFF)** に"
            "した版。honest CV=**9.1905**（exp176 の patience7 早期終了 9.2589 より **−0.068**＝fold1@ep29/fold3@ep31 の"
            "遅い val 最小を取りこぼさない**再現性ある実効果**、run-noise ではない）。")
    diff = "**差分は重みが raw best-over-50(fold*_raw.pt)である点のみ**（PFエンジン/モデル/keep_idx は exp176 と bit 同一）。"

CELL0 = f"""# exp210 提出NB — {head}

{note}
honest CV(TVT, 773 leak-free 5fold)=**{cv_txt}**。**推論のみ・ネット不要**。出力 `submission.csv`。

## アタッチが必要な外部データセット
| データ | Kaggle 上の絶対パス | 必須/任意 |
|---|---|---|
| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`（`train/`, `test/`, `sample_submission.csv`） | **必須** |
| exp210 {ARM} 重み | `/kaggle/input/{DS}/retrain/{TAG}/`（`fold0..4_{ARM}.pt` + `norm.pkl`, `EXP/exp210/{DS}.zip` を dataset 化） | **必須** |

- Accelerator = **CPU**（MPS/CUDA/CPU 自動選択）。出力 = `submission.csv`。コード添付不要（自己完結）。
- 構成は exp176 提出NB と bit 同一（cell1=SCA-U2Net core / cell2=exp160正準PF + lik_pf override + 5段モデル
  + refined31 keep_idx + 5fold ensemble）。{diff}
"""

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": CELL0.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell1},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c2.splitlines(keepends=True)},
    ],
    "metadata": src_nb.get("metadata", {}),
    "nbformat": 4, "nbformat_minor": 5,
}
out = HERE / f"submission_exp210_r31_{ARM}_nb.ipynb"
json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
print(f"wrote {out}  ({out.stat().st_size} bytes, 3 cells)  cv_{ARM}={cv_txt}  weights=fold*_{ARM}.pt @ {TAG}  ds={DS}")
