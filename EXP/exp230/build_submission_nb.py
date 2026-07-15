"""
exp230 — 提出NB生成: **exp226(team 最良 LB 6.897/7.115/7.160)の推論高速化版**。

チームマージを見据えた推論高速化(ユーザ依頼 2026-07-13)。★変更は **1 点だけ**:

  **PF アーム: exp219 CPU numba 版(3-4h)→ exp219 GPU 版**(`EXP/exp219/gpu/`, numba.cuda batched, λ=0.40,
  実測 20分, standalone public LB 8.143)= `submission_exp219_gpu_cseg_anchor_nb.ipynb` の 9 セルを丸ごと差替
  (patch は `INPUT_DIR = find_input_dir()` → `INPUT_DIR = COMP_DIR` の 1 行のみ)。

★他は一切変えない: **CB(exp218)は exp226 どおり NB 内でその場で学習**(= TRAIN_PARQUET アタッチ必要)/
  HMM(exp224 GPU)/ CNN(exp176)/ WARP(exp207)/ persistence / delta ブレンド重み / exp094 projection。
  → CB アーム・blend セルは exp226 と **byte 一致**(生成後に verify230.py で検証)。

  ※初版では CB を「学習済みモデルをアタッチして推論のみ」にしたが、**CB の律速は学習ではなくテスト特徴生成の CPU PF**
    (exp218 cell14 の base/combined 128-seed PF ≈90-100分)で、事前学習化の利得は 4-10 分しかない一方、
    モデル書き出し→Dataset 化→attach の**運用管理コストが増える**ため、**ユーザ判断でその場学習に戻した**(2026-07-13)。

推論時間(200井, Kaggle T4): exp226 ~5-6h → **exp230 ~3.0-3.5h 見込み**。
  内訳: HMM 8-15分 / CB ~90-135分(★律速: テスト特徴の CPU PF 2本) / PF(GPU)20分 / CNN ~60分 / WARP ~5分 / blend 2分。

Run: EXP/exp008/.venv/bin/python EXP/exp230/build_submission_nb.py
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PF_GPU_NB = os.path.join(ROOT, 'EXP', 'exp219', 'gpu', 'submission_exp219_gpu_cseg_anchor_nb.ipynb')


def _load(name, path):
    """exp226 builder を一意な名前でロード(B226 が内部で exp222 を 'build_submission_nb' として import するため)。"""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


B226 = _load('b226_bs', os.path.join(ROOT, 'EXP', 'exp226', 'build_submission_nb.py'))
B222 = B226.B222                      # patch_cb/patch_cnn/patch_warp/patch_pf/_repl_line/CAP_*/md/code
md, code = B222.md, B222.code

VARIANTS = B226.VARIANTS              # ★重みは exp226 から不変(safe/private/balanced)
nb_pf_gpu = json.load(open(PF_GPU_NB))     # ★exp219 GPU 版(B222.nb_pf は numba 版なので使わない)


# ============ 🗂️ パス一括管理セル(exp226 と同じ4パス + preflight)============
# ★exp226 の CONFIG_CELL に「起動時 preflight(アタッチ漏れ / GPU 有無)」の assert を足しただけ。パスの意味は同一。
CONFIG_CELL = code(
    "# ================= 🗂️ exp230 データセットパス一括管理 =================\n"
    "# ★ここの4パスだけを実際のアタッチ先に書き換えれば全アーム(HMM/CB/PF/CNN/WARP)に反映される。\n"
    "#   自動探索は無し。⚠ が出たら該当パスを直すこと。\n"
    "#   ※他アームセル内に残る '/kaggle/input...' 文字列は未使用の旧探索関数の名残(dead code, 編集不要)。\n"
    "COMP_DIR        = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'  # コンペ本体: train/ test/ sample_submission.csv\n"
    "TRAIN_PARQUET   = '/kaggle/input/exp202-train-aug50/exp202_train_aug50.parquet'   # exp218 CB train特徴(=exp202 と同一, ~594MB)\n"
    "CNN_WEIGHTS_DIR = '/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160'           # exp176 U2Net: fold0..4.pt + norm.pkl\n"
    "WARP_DEPLOY_DIR = '/kaggle/input/exp207-warp'                                     # exp207 WARP: deploy_warp.py + warp_raw_bundle.pt\n"
    "import os as _os\n"
    "print('=== exp230 paths ===')\n"
    "_missing = []\n"
    "for _n, _p in [('COMP_DIR', COMP_DIR), ('TRAIN_PARQUET', TRAIN_PARQUET),\n"
    "               ('CNN_WEIGHTS_DIR', CNN_WEIGHTS_DIR), ('WARP_DEPLOY_DIR', WARP_DEPLOY_DIR)]:\n"
    "    _ok = _os.path.exists(_p)\n"
    "    print(('  OK        ' if _ok else '  ⚠ MISSING ') + _n + ' = ' + _p)\n"
    "    if not _ok:\n"
    "        _missing.append(_n)\n"
    "\n"
    "# ---- preflight: GPU(T4)の有無をここで確認 ----\n"
    "#   PF(numba.cuda)/ HMM(numba.cuda)/ CB(CatBoost task_type='GPU')/ U2Net・WARP(torch)いずれも GPU 前提。\n"
    "#   GPU 無しだと HMM は persistence にフォールバック、PF は CPU numba(3-4h)に落ちるため、ここで即座に止める\n"
    "#   (3時間走ってから気付く事故の防止)。\n"
    "_gpu = {}\n"
    "try:\n"
    "    from numba import cuda as _numba_cuda\n"
    "    _gpu['numba.cuda'] = bool(_numba_cuda.is_available())\n"
    "except Exception:\n"
    "    _gpu['numba.cuda'] = False\n"
    "try:\n"
    "    import torch as _torch\n"
    "    _gpu['torch.cuda'] = bool(_torch.cuda.is_available())\n"
    "except Exception:\n"
    "    _gpu['torch.cuda'] = False\n"
    "print('  GPU:', _gpu)\n"
    "\n"
    "assert not _missing, f'アタッチが足りない: {_missing} — 冒頭 CONFIG のパスを実アタッチ先に直すこと'\n"
    "assert all(_gpu.values()), '★Accelerator=GPU(T4) を有効化して再実行(HMM/PF/CB/CNN/WARP すべて GPU 前提)'\n"
    "print('=== exp230 preflight OK ===')\n")


# ============ GPU 衛生セル(numba.cuda アーム間 / torch アーム後)============
def gpu_hygiene(tag):
    return code(f'''# === exp230: GPU 衛生({tag})— numba.cuda の遅延解放を flush して空き容量を表示(失敗しても続行)===
import gc
gc.collect()
try:
    from numba import cuda as _c
    if _c.is_available():
        _c.synchronize()
        _ctx = _c.current_context()
        # ★device 確保の解放キューは context ではなく **memory manager** 側にある(context 側はほぼ常に空)。
        for _q in (getattr(getattr(_ctx, "memory_manager", None), "deallocations", None),
                   getattr(_ctx, "deallocations", None)):
            if _q is not None:
                _q.clear()
        _fr, _tt = _ctx.get_memory_info()
        print(f"[gpu] {tag}: numba free={{_fr/2**30:.2f}} / total={{_tt/2**30:.2f}} GiB")
except Exception as _e:
    print("[gpu] hygiene skip:", repr(_e))
''')


TORCH_HYGIENE = code('''# === exp230: torch CUDA キャッシュ解放(次アームのため)===
try:
    import torch as _t
    if _t.cuda.is_available():
        _t.cuda.empty_cache()
        print(f"[gpu] torch cache freed | allocated={_t.cuda.memory_allocated()/2**30:.2f} GiB")
except Exception as _e:
    print("[gpu] torch hygiene skip:", repr(_e))
''')


def cell0(name, v):
    W = v['w']; H = v['hmm']
    return md(f"""# 🛢️ exp230 — **exp226 の高速化版**(推論 ~5-6h → **~3.0-3.5h**)`{name}`: HMM(exp224) ⊕ PF(exp219 **GPU**) ⊕ CB(exp218) ⊕ CNN(exp176) ⊕ WARP(exp207)

**モデル・ブレンド数式・重みは [exp226](../exp226/) と同一**(public LB: balanced **6.897** / safe 7.115 / private 7.160 = team 最良)。
チームマージを見据えた **推論高速化のみ** の版(ユーザ依頼 2026-07-13)。★変更は **1 点だけ**:

| アーム | exp226 | **exp230** | 効果 |
|---|---|---|---|
| **PF(exp219)** | CPU numba 4本(**3-4h**)| **GPU 版**(`EXP/exp219/gpu`, numba.cuda batched, λ=0.40)| **20分**(実測)= **−2.7〜3.7h** |
| CB(exp218)| NB 内で学習(GPU 数分)| **据置(NB 内で学習)** | — |
| HMM / CNN / WARP / blend | | **据置(byte 一致)** | — |

> ★**CB は exp226 どおり NB 内で学習**する(= `TRAIN_PARQUET` のアタッチが必要)。CB アームの律速は**学習ではなく
> テスト特徴生成の CPU PF**(cell14 の base/combined 128-seed PF, ~90-100分)であり、学習を事前化しても 4-10 分しか
> 変わらない一方で「モデルを書き出して Dataset 化して attach」という**運用管理が増える**ため、その場学習を維持。
>
> ★PF GPU 版は **RNG が xoroshiro128p**(CPU numba は MT)ゆえ PF アームの実現値が変わる([[exp186]] の ±0.09 帯)。
> standalone 実測 LB は CPU 8.098 / **GPU 8.143**(+0.045 = 制御不能な seed draw, GPU 化自体はスコア非影響)。
> λ も GPU 実現 CV の argmin **0.40**(numba 版は 0.35, plateau 重複)。**PF アームは exp226 と同一ではなく「同一手法の別実現」**。
> ブレンド内の PF 重み {W[0]:.4f} ゆえ影響は希釈される。honest CV(=private 期待)は exp226 と同値として扱う。

**重み(delta空間, exp226 verbatim)**: `{W[0]:.4f}·PF + {W[1]:.4f}·CB + {W[2]:.4f}·CNN + {W[3]:.4f}·WARP + {H:.4f}·HMM`(和={sum(W)+H:.3f}=1−pers, pers={v['pers']:+.3f})
→ exp094 robust projection(deg4/raw_w={v['raw_w']})。**CV(in-sample proj)= {v['cv_hmm']}**(exp226 と同一)。

**{v['note']}**

## アタッチ必須データセット(★exp226 と完全に同じ)
| データ | Kaggle パス(冒頭 CONFIG セル)| 要否 |
|---|---|---|
| コンペデータ | `COMP_DIR`(train/ test/ sample_submission.csv)| **必須**(全アーム)|
| exp202_train_aug50.parquet | `TRAIN_PARQUET`(~594MB)| **必須**(CB arm が学習に使う)|
| exp176 U2Net 重み | `CNN_WEIGHTS_DIR`(fold0..4.pt + norm.pkl)| **必須**(CNN arm)|
| exp207 WARP bundle | `WARP_DEPLOY_DIR`(deploy_warp.py + warp_raw_bundle.pt)| **必須**(WARP arm)|

- **Accelerator: GPU(T4)必須**(HMM numba.cuda / **PF numba.cuda** / CatBoost GPU 学習 / U2Net / WARP)・**Internet**: Off 可・**出力**: `submission.csv`
- ★冒頭 CONFIG セルが **preflight**(4パスのアタッチ + GPU の有無)を assert する。ここで落ちたら設定を直すこと(3時間走ってから気付く事故の防止)。
- 構成: **Part1**=HMM(GPU, 8-15分)→ **Part2**=CB(学習+テスト特徴, ~90-135分 ← 律速)→ **Part3**=PF(**GPU**, 20分)
  → **Part4**=CNN(~60分)→ **Part5**=WARP(~5分)→ **Part6**=5アーム delta ブレンド + projection(2分)。
""")


def build(name, v):
    cells = [cell0(name, v)]
    cells.append(md("---\n## 🗂️ パス設定(★このセルの4パスだけ書き換える) — 全アームがここを参照(自動探索なし)"))
    cells.append(CONFIG_CELL)

    # ---- Part 1: HMM(exp224 numba.cuda)= exp226 verbatim ----
    cells.append(md("---\n# Part 1 · HMM(exp224 numba.cuda, 厳密FBスムーサー)→ `hmm_df` ★clean GPU で先行実行"))
    cells.append(B226.HMM_CODE_CELL)
    cells.append(B226.HMM_DRIVER_CELL)
    cells.append(gpu_hygiene("after HMM"))

    # ---- Part 2: CB(exp218)= exp226 verbatim(NB 内で学習)----
    cells.append(md("---\n# Part 2 · exp218 tuned CatBoost(GPU, aug_top50)→ `hgb_df`(CV 8.225 / LB 8.011)"
                    "\n\n> exp226 verbatim(NB 内で学習)。律速はここのテスト特徴生成(cell 内 per-well の CPU PF 2本)。"))
    cells += B222.patch_cb(B222.nb_cb["cells"][2:])
    cells.append(B222.CAP_CB)

    # ---- Part 3: PF(exp219 ★GPU 版)= ★唯一の変更点 ----
    cells.append(md("---\n# Part 3 · ★exp219 cseg-anchor PF(**GPU 版**: base/stiff/combined/cseg を numba.cuda batched, λ=0.40)"
                    "→ `pf_df`(GPU standalone LB 8.143 / CPU 版 8.098, 実測 **20分**)"))
    cells += B222.patch_pf(nb_pf_gpu["cells"][1:])      # skip title md。INPUT_DIR = find_input_dir() → COMP_DIR
    cells.append(B222.CAP_PF)
    cells.append(gpu_hygiene("after PF(GPU)"))          # ← 最後の numba.cuda。この後 torch アームへ

    # ---- Part 4/5: CNN / WARP(exp226 verbatim)----
    cells.append(md("---\n# Part 4 · exp176 refined31 U2Net → `cnn_df`(CV 9.259 / LB 9.107)"))
    cells += B222.patch_cnn(B222.nb_cnn["cells"][1:])
    cells.append(B222.CAP_CNN)
    cells.append(TORCH_HYGIENE)
    cells.append(md("---\n# Part 5 · exp207_raw 純GR WARP 5-fold → `warp_df`(CV 11.31 / LB 9.422)"))
    cells += B222.patch_warp(B222.nb_warp["cells"][1:])
    cells.append(B222.CAP_WARP)
    cells.append(TORCH_HYGIENE)

    # ---- Part 6: blend(★exp226 verbatim = 数式・重み一致)----
    cells.append(md(f"---\n# Part 6 · 5モデルアーム delta ブレンド + projection → `submission.csv`(variant `{name}`, **exp226 と同一**)"))
    cells.append(B226.blend6_cell(v))

    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_exp230_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)

    # ---- 健全性チェック ----
    txt = json.dumps(nb)
    assert "GPU_ENGINES" in txt and "build_seg_engine" in txt, "GPU PF エンジンが入っていない"
    assert "run_batch_cuda" in txt and "tvt_hmm" in txt and "W_HMM" in txt, "HMM が入っていない"
    assert "TRAIN_PARQUET" in txt and "read_parquet" in txt, "CB のその場学習(parquet 読み)が消えている"
    assert "CatBoostRegressor(iterations=best_it" in txt, "CB の学習セルが消えている"
    assert "from hmm2_gpu import" not in txt, "HMM cross-import 残存"
    print(f"wrote {out} | cells={len(cells)} | w={v['w']}+hmm{v['hmm']} pers={v['pers']} cv={v['cv_hmm']}")


if __name__ == '__main__':
    for name, v in VARIANTS.items():
        build(name, v)
