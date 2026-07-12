"""
exp223: HMM smoother standalone の提出NB生成。

- HMM 実装は hmm2.py を単一ソースとして流用し、Kaggle ノート用に njit の cache=True を除去
  (ノートセルは source locator を持たず @njit(cache=True) は `no locator available` で失敗, CLAUDE.md)。
- パスは冒頭「🗂️ パス設定」1セルに集約(COMP_DIR デフォルト=コンペ標準パス, glob自動探索なし)。
- blend/PF なし、HMM 単体。出力 submission.csv (id,tvt)。

  python build_submission_nb.py   -> submission_exp223_hmm_nb.ipynb
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- CELL 2: HMM 実装(hmm2.py を単一ソースに流用, cache=True だけ除去) ----
with open(os.path.join(HERE, "hmm2.py")) as f:
    hmm_src = f.read()
assert "@njit(cache=True, nogil=True, parallel=True)" in hmm_src, "decorator not found"
hmm_src = hmm_src.replace(
    "@njit(cache=True, nogil=True, parallel=True)",
    "# ★Kaggleノートは source locator 不在のため njit の disk cache を無効化(CLAUDE.md)\n@njit(nogil=True, parallel=True)")
assert "cache=True" not in hmm_src, "cache=True remains -> Kaggle で no locator エラーになる"

MD0 = """# exp223 — HMM smoother **standalone** submission

厳密2次 HMM forward-backward スムーサー(状態 = TVT位置 × dip-rate)**単体**の提出。
公開NB `rogii-hmm-smoother-grandmaster` の HMM を移植したもので、**PF もブレンドも無い standalone**。
773フル honest CV = **11.0444**(exp223)。LB を見るための単体提出。

## 🗂️ アタッチが必要なデータセット
| 用途 | Kaggle パス | 必須 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ 必須 |

- 外部モデル/重みのアタッチ: **不要**(HMM は各 well 内で自己完結、学習済み重みなし)
- Accelerator: **CPU**(numba `prange`。GPU 不要)
- 出力: `submission.csv`(列 `id,tvt`)
- 想定実行時間: test ≈200本で **~3-4h**(Kaggle CPU 4コア, step=0.20 の HMM prange)。≤9h に余裕。
- 全パスは次の「🗂️ パス設定」セル1つに集約。**書き換えはそこだけ**。
- 提出は **id 照合で map**(公開NB の「順序貼り付け」バグは不採用)。全 eval 行を被覆できないと assert で停止。
"""

CELL_PATH = '''import os
# =========================================================
# 🗂️ パス設定  ここだけ直せば全て済む(自動探索なし)
# デフォルト = Kaggle コンペ標準パス。ローカル実行時のみ input/ にフォールバック。
# =========================================================
COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
if not os.path.isdir(COMP_DIR):
    for _c in ("input", os.path.join(os.getcwd(), "input"),
               "/kaggle/input/rogii-wellbore-geology-prediction"):
        if os.path.isfile(os.path.join(_c, "sample_submission.csv")):
            COMP_DIR = _c
            break

TEST_DIR   = os.path.join(COMP_DIR, "test")
SAMPLE_SUB = os.path.join(COMP_DIR, "sample_submission.csv")

for _name, _p in [("COMP_DIR", COMP_DIR), ("TEST_DIR", TEST_DIR), ("SAMPLE_SUB", SAMPLE_SUB)]:
    print(("OK  " if os.path.exists(_p) else "⚠ MISSING ") + f"{_name} = {_p}")
'''

CELL_INFER = '''import glob, time
import numpy as np
import pandas as pd

# HMM ハイパラ = exp223 submission 設定(honest CV 11.0444 を出した構成)
HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")


def load_well(wid, base):
    hw = pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(base, f"{wid}__typewell.csv"))
    return hw, tw


test_wells = sorted(os.path.basename(f).split("__")[0]
                    for f in glob.glob(os.path.join(TEST_DIR, "*__horizontal_well.csv")))
print("test wells:", len(test_wells))

pred_map = {}
t0 = time.time()
for k, w in enumerate(test_wells):
    hw, tw = load_well(w, TEST_DIR)
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        continue
    kn = hw[hw["TVT_input"].notna()]
    last_tvt = float(kn["TVT_input"].iloc[-1]) if len(kn) else 0.0
    try:
        res = run_hmm2(hw, tw, **HMM_CFG)
        pred_ev = res["pred"][ev.index.values]
        if not np.all(np.isfinite(pred_ev)):
            raise ValueError("non-finite pred")
    except Exception as e:
        print("  fallback persistence for", w, "->", e)
        pred_ev = np.full(len(ev), last_tvt)   # HMM 失敗時のみ persistence で保険
    for idx, val in zip(ev.index.values, pred_ev):
        pred_map[f"{w}_{int(idx)}"] = float(val)
    if (k + 1) % 20 == 0:
        print(f"{k+1}/{len(test_wells)}  {time.time()-t0:.0f}s")

print(f"done {len(test_wells)} wells in {time.time()-t0:.0f}s, preds={len(pred_map)}")

# ---- 提出: sample_submission の id 順に map(順序貼り付けはしない=id照合) ----
ss = pd.read_csv(SAMPLE_SUB)
ss["tvt"] = ss["id"].map(pred_map)
n_missing = int(ss["tvt"].isna().sum())
print("missing after map:", n_missing, "/", len(ss))
assert n_missing == 0, f"{n_missing} ids unmatched -> id構成を確認"
ss.to_csv("submission.csv", index=False)
print("saved submission.csv", ss.shape)
print(ss.head())
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {
    "cells": [md(MD0), code(CELL_PATH), code(hmm_src), code(CELL_INFER)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = os.path.join(HERE, "submission_exp223_hmm_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)

# --- 生成物の健全性スキャン ---
txt = json.dumps(nb)
assert "cache=True" not in txt, "cache=True が残存"
assert "run_hmm2" in hmm_src and "def run_hmm2" in hmm_src
print("wrote", out, "| cells", len(nb["cells"]), "| cache=True removed:", "cache=True" not in txt)
