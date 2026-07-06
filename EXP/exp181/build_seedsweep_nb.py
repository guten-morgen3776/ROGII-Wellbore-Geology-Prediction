"""exp181: cuda_f32 batched の **seed 数スイープ**(粒子=512 据え置き、N_SEEDS=128/256/512)で
honest CV を算出する自己完結ノートを生成。カーネルは exp180 の検証済み batched/per-well を
**そのまま再利用**(n_seeds 引数を振るだけ=改変なし)。実 T4 での安全網に batched parity gate を入れる。

方針(faithfulness): exp180 の batched エンジンを1ビットも変えず、seed 数だけ 128/256/512 に振る。
各 seed 数は独立 draw(井ごとの substream オフセット wk*n_seeds が n_seeds 依存で変わる)。
→ seed 数の効果は seed 実現分散(exp160 実測 ±0.2〜0.35ft)の draw ノイズと畳み込まれる点に注意。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E180 = os.path.join(HERE, "..", "exp180", "submission_exp180_gpu_pf_bench.ipynb")


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": list(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": list(lines)}


# ---- exp180 の検証済みセルを取り込む ----
e180 = [c for c in json.load(open(E180))["cells"] if c["cell_type"] == "code"]
prep_cell = e180[1]                       # prep(exp011 数値一致)
perwell_cell = e180[3]                     # CUDA per-well kernel + run_cuda(gate 参照用)
batched_full = "".join(e180[7]["source"])  # batched def + gate + run
# batched DEF 部分だけ切り出し(warmup 以降の gate/run tail を除去)し try/except を閉じる
_cut = batched_full.index("    _ = run_cuda_batched({WIDS[0]:")
batched_def_src = batched_full[:_cut] + (
    "    print('batched kernel / run_cuda_batched 定義 OK')\n"
    "  except Exception as e:\n"
    "    import traceback; CUDA_PF_OK = False\n"
    "    print(f'[cuda batched def] 失敗: {e!r}'); traceback.print_exc()\n"
)

cells = []

# ---------- cell 0: アタッチ表 ----------
cells.append(md(
    "# exp181 — cuda_f32 batched の seed 数スイープ(honest CV)\n",
    "\n",
    "[exp180](../exp180/) の **GPU(CUDA)batched PF**(1 seed=1 block / 1 particle=1 thread、時間ループを\n",
    "カーネル内に1回起動)を**そのまま**使い、**粒子=512 据え置きで seed 数だけ 128 / 256 / 512** に振って\n",
    "773井 honest CV(pooled ΔTVT RMSE)を算出する。狙い: seed 数を増やすと seed 実現分散が縮み CV が\n",
    "安定/改善するか([[exp160]]/[[exp180]] で CV を ±0.2〜0.35ft 揺らしている主因の低減)。\n",
    "\n",
    "## アタッチが必要な外部データセット\n",
    "| 種別 | 名称 / Kaggle 上の絶対パス | 必須/任意 |\n",
    "|---|---|---|\n",
    "| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`(または `/kaggle/input/competitions/rogii-wellbore-geology-prediction/`) | **必須** |\n",
    "| モデル/コード添付 | 不要(PF はこのノートに**インライン**) | 不要 |\n",
    "\n",
    "- **Accelerator**: **GPU T4 x2**(CUDA 必須)。**Internet**: Off 可。\n",
    "- **出力**: 比較表(stdout)+ `exp181_seed_sweep.csv` / `exp181_seed_sweep.png` / `exp181_perwell_sse_*.csv`。\n",
    "- **注意**: batched は各 seed 数で**独立 draw**(seed 実現分散と畳み込み)。目安時間 ≈ 128→4分 / 256→8分 / 512→16分\n",
    "  (合計 ~30分, 9h 制限内)。`SEEDS` を絞れば短縮可。\n",
    "- 安全網: 実 T4 で batched が誤ると **parity gate** が per-well と照合して自動 skip(garbage CV を出さない)。\n"
))

# ---------- cell 1: env / consts(seed sweep 用)----------
cells.append(code(
    "import os, glob, time, json, warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "\n",
    "HAS_CUDA = False\n",
    "try:\n",
    "    from numba import cuda, float32, float64\n",
    "    from numba.cuda.random import (create_xoroshiro128p_states,\n",
    "        xoroshiro128p_normal_float32, xoroshiro128p_normal_float64, xoroshiro128p_uniform_float32)\n",
    "    HAS_CUDA = bool(cuda.is_available())\n",
    "    if HAS_CUDA:\n",
    "        print(f'[cuda] is_available=True  n_gpus={len(cuda.gpus)}')\n",
    "        for gi, gpu in enumerate(cuda.gpus):\n",
    "            with gpu:\n",
    "                nm = gpu.name.decode() if isinstance(gpu.name, bytes) else gpu.name\n",
    "            print(f'   GPU{gi}: {nm}  CC={gpu.compute_capability}')\n",
    "    else:\n",
    "        print('[cuda] is_available=False -> GPU 無しでは本ノートは実行不可(T4 を割り当てて再実行)')\n",
    "except Exception as e:\n",
    "    print(f'[cuda] 検出失敗: {e!r}')\n",
    "\n",
    "# ハイパラ(exp011/exp160/exp180 と同一)\n",
    "MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5\n",
    "TPB = 512        # threads/block = 粒子数(据え置き)\n",
    "SCALE = 5.0\n",
    "RNG_SEED = 12345\n",
    "N_SEEDS = 128    # 互換のためのデフォルト(per-well gate 参照で使用)\n",
    "\n",
    "# ★スイープする seed 数(粒子は TPB=512 固定)\n",
    "SEEDS = [128, 256, 512]\n",
    "N_WELLS_LIMIT = 0     # 0=full 773。素早い確認は 40 等\n",
    "GATE_WELLS = 40       # batched vs per-well parity gate に使う先頭井数\n",
    "GATE_SEEDS = 128      # gate 照合の seed 数(sweep 最小点に合わせる。CUDASIM テストのみ小さく)\n",
    "\n",
    "def find_input_dir():\n",
    "    cands = ['/kaggle/input/rogii-wellbore-geology-prediction',\n",
    "             '/kaggle/input/competitions/rogii-wellbore-geology-prediction',\n",
    "             os.path.join(os.getcwd(), 'input'),\n",
    "             os.path.abspath(os.path.join(os.getcwd(), '..', '..', 'input'))]\n",
    "    for c in cands:\n",
    "        if os.path.isfile(os.path.join(c, 'sample_submission.csv')):\n",
    "            print('INPUT_DIR =', c); return c\n",
    "    hits = glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)\n",
    "    if hits:\n",
    "        d = os.path.dirname(hits[0]); print('INPUT_DIR(glob) =', d); return d\n",
    "    raise FileNotFoundError('competition data not found')\n",
    "\n",
    "INPUT_DIR = find_input_dir()\n",
    "TRAIN_DIR = os.path.join(INPUT_DIR, 'train')\n",
    "CUDA_PF_OK = HAS_CUDA   # cell で kernel 定義できたら維持\n"
))

# ---------- cell 2: prep(exp180 検証済みを再利用)----------
cells.append(prep_cell)

# ---------- cell 3: CUDA per-well kernel + run_cuda(exp180 検証済みを再利用, gate 参照用)----------
cells.append(perwell_cell)

# ---------- cell 4: CUDA batched def(exp180 検証済み・def のみ再利用)----------
cells.append(code(batched_def_src))

# ---------- cell 5: 全 well prep ----------
cells.append(code(
    "# ===== train 全 well を prep =====\n",
    "all_wells = sorted(os.path.basename(f).split('__')[0]\n",
    "                   for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n",
    "if N_WELLS_LIMIT: all_wells = all_wells[:N_WELLS_LIMIT]\n",
    "preps = {}\n",
    "t0 = time.perf_counter()\n",
    "for wid in all_wells:\n",
    "    S = prep_well(wid, TRAIN_DIR)\n",
    "    if S is not None and S['true'] is not None:\n",
    "        preps[wid] = S\n",
    "WIDS = list(preps.keys())\n",
    "npts = sum(len(S['true']) for S in preps.values())\n",
    "print(f'prep 完了: {len(WIDS)} wells  eval_pts={npts}  ({time.perf_counter()-t0:.0f}s)')\n",
    "print(f'flat persistence pooled = {pooled_persist(preps):.4f}  (full773 なら 15.9099 と一致で集計健全)')\n"
))

# ---------- cell 6: parity gate(batched vs per-well, N_SEEDS=128, 実 T4 安全網)----------
cells.append(code(
    "# ===== parity gate: batched(128 seed)を per-well(128 seed)と直接照合 =====\n",
    "# batched は per-well と別 substream だが同井予測は数ft内(scramble は数百ft)。median で頑健化。\n",
    "assert CUDA_PF_OK, 'CUDA が使えません(T4 を割り当てて再実行)'\n",
    "w0 = WIDS[0]\n",
    "_ = run_cuda(preps[w0], n_seeds=GATE_SEEDS, prec='f32'); cuda.synchronize()               # per-well 暖機\n",
    "_ = run_cuda_batched({w0: preps[w0]}, [w0], n_seeds=GATE_SEEDS, prec='f32'); cuda.synchronize()  # batched 暖機\n",
    "chk = WIDS[:min(GATE_WELLS, len(WIDS))]\n",
    "pw_chk = {w: run_cuda(preps[w], n_seeds=GATE_SEEDS, prec='f32') for w in chk}; cuda.synchronize()\n",
    "bt_chk = run_cuda_batched({w: preps[w] for w in chk}, chk, n_seeds=GATE_SEEDS, prec='f32'); cuda.synchronize()\n",
    "finite = all(np.isfinite(bt_chk[w]).all() for w in chk)\n",
    "diffs = [float(np.sqrt(np.mean((bt_chk[w] - pw_chk[w])**2))) for w in chk]\n",
    "med_diff = float(np.median(diffs))\n",
    "BATCHED_OK = finite and med_diff < 30.0\n",
    "r_bt = pooled_rmse(bt_chk, preps)[0]; r_pw = pooled_rmse(pw_chk, preps)[0]\n",
    "print(f'[gate] {len(chk)}井: median|batched-perwell|={med_diff:.2f}ft | pooled batched={r_bt:.3f} perwell={r_pw:.3f} -> {\"OK\" if BATCHED_OK else \"FAIL\"}')\n",
    "if not BATCHED_OK:\n",
    "    print('  注: ローカル CUDASIM では既知アーティファクトで FAIL。実 T4 では PASS するはず。')\n",
    "    print('  FAIL 時は per-well でスイープにフォールバックする(下セル)。')\n"
))

# ---------- cell 7: seed 数スイープ本体 ----------
cells.append(code(
    "# ===== seed 数スイープ: 128 / 256 / 512 で 773井 honest CV(粒子=512 固定)=====\n",
    "SWEEP = []\n",
    "USE_BATCHED = bool(BATCHED_OK)\n",
    "engine_name = 'batched' if USE_BATCHED else 'per-well(gate FAIL fallback)'\n",
    "print(f'sweep engine = cuda_f32 {engine_name}\\n')\n",
    "for K in SEEDS:\n",
    "    t0 = time.perf_counter()\n",
    "    if USE_BATCHED:\n",
    "        preds = run_cuda_batched(preps, WIDS, n_seeds=K, prec='f32'); cuda.synchronize()\n",
    "    else:\n",
    "        preds = {w: run_cuda(preps[w], n_seeds=K, prec='f32') for w in WIDS}; cuda.synchronize()\n",
    "    dt = time.perf_counter() - t0\n",
    "    rmse, n = pooled_rmse(preds, preps)\n",
    "    SWEEP.append(dict(n_seeds=K, n_particles=TPB, engine=engine_name, wells=len(preds),\n",
    "                      eval_pts=n, pooled_rmse=rmse, time_s=dt, per_well_ms=1e3*dt/len(preds)))\n",
    "    # per-well SSE を保存(後の bootstrap 用)\n",
    "    rows = [(w, len(preps[w]['true']), float(np.sum((preps[w]['true']-preds[w])**2)),\n",
    "             float(np.sum((preps[w]['true']-preps[w]['last_tvt'])**2))) for w in WIDS]\n",
    "    pd.DataFrame(rows, columns=['wid','n','sse','per_sse']).to_csv(f'exp181_perwell_sse_K{K}.csv', index=False)\n",
    "    print(f'[K={K:4d} seeds] honest CV = {rmse:.4f}   {dt:7.1f}s ({1e3*dt/len(preds):.0f} ms/well)')\n",
    "\n",
    "df = pd.DataFrame(SWEEP)\n",
    "df.to_csv('exp181_seed_sweep.csv', index=False)\n",
    "print('\\n=== seed sweep 結果(honest CV, 粒子=512 固定)===')\n",
    "print(df[['n_seeds','pooled_rmse','time_s','per_well_ms']].to_string(index=False))\n",
    "if len(df) >= 2:\n",
    "    d = df.pooled_rmse.iloc[-1] - df.pooled_rmse.iloc[0]\n",
    "    print(f'\\nΔCV(512 - 128) = {d:+.4f} ft  (|Δ|が seed 実現帯 ±0.2〜0.35ft を超えるかで判断)')\n"
))

# ---------- cell 8: プロット ----------
cells.append(code(
    "# ===== グラフ: CV vs seed 数 / 時間 vs seed 数 =====\n",
    "import matplotlib\n",
    "matplotlib.use('Agg')\n",
    "import matplotlib.pyplot as plt\n",
    "try:\n",
    "    import japanize_matplotlib  # noqa\n",
    "    JP = True\n",
    "except Exception:\n",
    "    JP = False\n",
    "\n",
    "fig, ax = plt.subplots(1, 2, figsize=(13, 5))\n",
    "ks = df.n_seeds.values; cv = df.pooled_rmse.values; ts = df.time_s.values\n",
    "ax[0].plot(ks, cv, 'o-', color='#F58518', lw=2, ms=9)\n",
    "for k, v in zip(ks, cv):\n",
    "    ax[0].annotate(f'{v:.4f}', (k, v), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=10)\n",
    "# seed 実現帯(exp160 実測 ±0.2〜0.35ft)を CV 中央値まわりに参考帯として表示\n",
    "c0 = float(np.median(cv))\n",
    "ax[0].axhspan(c0-0.35, c0+0.35, color='#4C78A8', alpha=0.10,\n",
    "              label=('seed 実現帯 ±0.35ft(参考)' if JP else 'seed realization band'))\n",
    "ax[0].set_xscale('log', base=2); ax[0].set_xticks(ks); ax[0].set_xticklabels(ks)\n",
    "ax[0].set_xlabel('N_SEEDS(粒子=512 固定)' if JP else 'N_SEEDS (particles=512)')\n",
    "ax[0].set_ylabel('773井 honest CV [ft]')\n",
    "ax[0].set_title(('honest CV vs seed 数(batched)' if JP else 'honest CV vs seeds') + f'  engine={df.engine.iloc[0]}')\n",
    "ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)\n",
    "ax[1].plot(ks, ts, 's-', color='#54A24B', lw=2, ms=9)\n",
    "for k, v in zip(ks, ts):\n",
    "    ax[1].annotate(f'{v:.0f}s', (k, v), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=10)\n",
    "ax[1].set_xscale('log', base=2); ax[1].set_xticks(ks); ax[1].set_xticklabels(ks)\n",
    "ax[1].set_xlabel('N_SEEDS' if JP else 'N_SEEDS')\n",
    "ax[1].set_ylabel('773井 総推論時間 [s]' if JP else 'total time [s]')\n",
    "ax[1].set_title('推論時間 vs seed 数' if JP else 'time vs seeds'); ax[1].grid(alpha=0.3)\n",
    "plt.tight_layout(); plt.savefig('exp181_seed_sweep.png', dpi=115)\n",
    "print('saved: exp181_seed_sweep.csv / exp181_seed_sweep.png / exp181_perwell_sse_K*.csv')\n"
))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = os.path.join(HERE, "submission_exp181_seed_sweep_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "cells:", len(cells))
