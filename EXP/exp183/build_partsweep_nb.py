"""exp183: 粒子数(=TPB)スイープ(256/512/1024)で honest CV を測る自己完結ノートを生成。
粒子数はカーネルに焼き込まれる(shared array 形・block reduction・scan・二分探索が TPB 前提)ので、
**TPB を 2の冪に限り**、TPB ごとにカーネルを再ビルドする `build_engine(TPB)` 方式。
exp180 の検証済み per-well / batched カーネルを **TPB だけ closure 化して verbatim 再利用**(他は不変)。
N_SEEDS=128 / scale=5 / prec=f32 / RNG=固定。安全網=exp180 と同じ batched parity gate(FAIL→per-well)。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E180 = os.path.join(HERE, "..", "exp180", "submission_exp180_gpu_pf_bench.ipynb")


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": list(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": list(lines)}


e180 = [c for c in json.load(open(E180))["cells"] if c["cell_type"] == "code"]
prep_cell = e180[1]                          # prep + _build_grid + pooled helpers
pw = "".join(e180[3]["source"])              # per-well kernel + run_cuda
bt = "".join(e180[7]["source"])              # batched kernel + run_cuda_batched
# def 部分だけ抜き出し(TPB は build_engine の引数=closure に変わる)
pw_def = pw[pw.index("    import math\n"): pw.index("    CUDA_PF_OK = True\n")]
bt_def = bt[bt.index("    _BATCHED = {}\n"): bt.index("    _ = run_cuda_batched({WIDS[0]:")]
build_engine_src = (
    "# ===== build_engine(TPB): TPB(=粒子数, 2の冪)を焼き込んだ per-well/batched エンジンを生成 =====\n"
    "# exp180 の検証済みカーネルを TPB だけ closure 化して verbatim 再利用(他は不変)。\n"
    "def build_engine(TPB):\n"
    + pw_def
    + bt_def
    + "    return dict(run_cuda=run_cuda, run_cuda_batched=run_cuda_batched, TPB=TPB)\n"
    "print('build_engine 定義 OK')\n"
)

cells = []

# ---------- cell 0: アタッチ表 ----------
cells.append(md(
    "# exp183 — 粒子数(=TPB)スイープ(256/512/1024)honest CV\n",
    "\n",
    "[exp180](../exp180/) の GPU batched PF を使い、**粒子数(=TPB)を 256 / 512 / 1024** に振って 773井 honest CV を測る。\n",
    "他([[exp181]] で確定の N_SEEDS=128・scale=5・prec=f32・RNG・デプロイ)は**固定**。\n",
    "\n",
    "**なぜ 256/512/1024 の3点?** GPU カーネルの block内 tree reduction(`k=TPB//2` を半分ずつ)・Hillis–Steele scan・\n",
    "二分探索がすべて **TPB=2の冪** 前提(500 等だと reduction が要素を取りこぼす)。よって 256〜1024 の 2の冪 = 3点のみ。\n",
    "\n",
    "**seed でなく粒子を振る意味**: [[exp181]] で seed 増は CV 非改善(重テール draw)だった。粒子数は seed(独立PFの平均)\n",
    "と違い **1本の PF の中の分解能**。粒子を増やすと 1本の PF の事後分布・多峰の表現が細かくなり、発散井で真経路を保ちやすく\n",
    "なる可能性がある(seed 平均とは別軸)。効くか実測する。\n",
    "\n",
    "## アタッチが必要な外部データセット\n",
    "| 種別 | 名称 / Kaggle 上の絶対パス | 必須/任意 |\n",
    "|---|---|---|\n",
    "| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`(または `/kaggle/input/competitions/rogii-wellbore-geology-prediction/`) | **必須** |\n",
    "| モデル/コード添付 | 不要(PF はインライン) | 不要 |\n",
    "\n",
    "- **Accelerator**: **GPU T4 x2**(CUDA 必須)。**Internet**: Off 可。出力: `exp183_particle_sweep.csv/png` + `exp183_perwell_sse_P*.csv`。\n",
    "- **注意**: TPB ごとに独立 draw(substream 配置が TPB 依存)。判断軸=**ΔCV が seed 実現帯 ±0.2〜0.35ft を超えるか**。\n",
    "  目安時間 ≈ 256→2分 / 512→4分 / 1024→8分(合計 ~15分)。TPB=1024 は shared 32KB/block(f32)で occupancy 低下も可。\n",
    "- 安全網: batched が実 T4 で誤れば **parity gate** が per-well にフォールバック(誤値を出さない)。\n"
))

# ---------- cell 1: env ----------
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
    "        print('[cuda] is_available=False -> GPU 必須(T4 を割り当てて再実行)')\n",
    "except Exception as e:\n",
    "    print(f'[cuda] 検出失敗: {e!r}')\n",
    "\n",
    "# ハイパラ(exp011/exp160/exp180/exp181 と同一。粒子数以外は固定)\n",
    "MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5\n",
    "N_SEEDS = 128          # 固定\n",
    "SCALE = 5.0            # 固定\n",
    "RNG_SEED = 12345       # 固定\n",
    "\n",
    "# ★スイープする粒子数(=TPB, 2の冪のみ)\n",
    "PARTICLES = [256, 512, 1024]\n",
    "N_WELLS_LIMIT = 0      # 0=full 773\n",
    "GATE_WELLS = 40        # batched⇔per-well gate に使う先頭井数\n",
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
    "CUDA_PF_OK = HAS_CUDA\n"
))

# ---------- cell 2: prep(exp180 検証済みを再利用)----------
cells.append(prep_cell)

# ---------- cell 3: build_engine(TPB) ----------
cells.append(code(build_engine_src))

# ---------- cell 4: 全 well prep ----------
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

# ---------- cell 5: 粒子数スイープ ----------
cells.append(code(
    "# ===== 粒子数(=TPB)スイープ: 256/512/1024 で 773井 honest CV(seed=128 固定)=====\n",
    "assert CUDA_PF_OK, 'CUDA が使えません(T4 を割り当てて再実行)'\n",
    "SWEEP = []\n",
    "for P in PARTICLES:\n",
    "    assert (P & (P - 1)) == 0, f'粒子数は2の冪のみ: {P}'\n",
    "    eng = build_engine(P)\n",
    "    run_cuda = eng['run_cuda']; run_cuda_batched = eng['run_cuda_batched']\n",
    "    # gate: batched(128) を per-well(128) と直接照合(compile 込み=計測外)\n",
    "    chk = WIDS[:min(GATE_WELLS, len(WIDS))]\n",
    "    pw = {w: run_cuda(preps[w], n_seeds=N_SEEDS, prec='f32') for w in chk}; cuda.synchronize()\n",
    "    bt = run_cuda_batched({w: preps[w] for w in chk}, chk, n_seeds=N_SEEDS, prec='f32'); cuda.synchronize()\n",
    "    finite = all(np.isfinite(bt[w]).all() for w in chk)\n",
    "    med = float(np.median([np.sqrt(np.mean((bt[w]-pw[w])**2)) for w in chk])) if chk else 0.0\n",
    "    use_b = finite and med < 30.0\n",
    "    print(f'[TPB={P:5d}] gate median|batched-perwell|={med:.2f}ft -> engine={\"batched\" if use_b else \"per-well\"}')\n",
    "    t0 = time.perf_counter()\n",
    "    if use_b:\n",
    "        preds = run_cuda_batched(preps, WIDS, n_seeds=N_SEEDS, prec='f32'); cuda.synchronize()\n",
    "    else:\n",
    "        preds = {w: run_cuda(preps[w], n_seeds=N_SEEDS, prec='f32') for w in WIDS}; cuda.synchronize()\n",
    "    dt = time.perf_counter() - t0\n",
    "    rmse, n = pooled_rmse(preds, preps)\n",
    "    SWEEP.append(dict(n_particles=P, n_seeds=N_SEEDS, engine='batched' if use_b else 'per-well',\n",
    "                      wells=len(preds), eval_pts=n, pooled_rmse=rmse, time_s=dt, per_well_ms=1e3*dt/len(preds)))\n",
    "    rows = [(w, len(preps[w]['true']), float(np.sum((preps[w]['true']-preds[w])**2))) for w in WIDS]\n",
    "    pd.DataFrame(rows, columns=['wid','n','sse']).to_csv(f'exp183_perwell_sse_P{P}.csv', index=False)\n",
    "    print(f'[particles={P:5d}] honest CV = {rmse:.4f}   {dt:7.1f}s ({1e3*dt/len(preds):.0f} ms/well)')\n",
    "\n",
    "df = pd.DataFrame(SWEEP)\n",
    "df.to_csv('exp183_particle_sweep.csv', index=False)\n",
    "print('\\n=== 粒子数 sweep 結果(honest CV, seed=128 固定)===')\n",
    "print(df[['n_particles','pooled_rmse','time_s','per_well_ms']].to_string(index=False))\n",
    "if len(df) >= 2:\n",
    "    base = df[df.n_particles == 512]['pooled_rmse']\n",
    "    b = float(base.iloc[0]) if len(base) else float(df.pooled_rmse.iloc[0])\n",
    "    print(f'\\n各点の 512 比 ΔCV: ' + ', '.join(f'{int(r.n_particles)}={r.pooled_rmse-b:+.4f}' for _, r in df.iterrows()))\n",
    "    print('(|Δ| が seed 実現帯 ±0.2〜0.35ft を超えれば粒子増が効く、帯内なら分解能は十分)')\n"
))

# ---------- cell 6: プロット ----------
cells.append(code(
    "# ===== グラフ: CV vs 粒子数 / 時間 vs 粒子数 =====\n",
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
    "ps = df.n_particles.values; cv = df.pooled_rmse.values; ts = df.time_s.values\n",
    "ax[0].plot(ps, cv, 'o-', color='#F58518', lw=2, ms=9)\n",
    "for p, v in zip(ps, cv):\n",
    "    ax[0].annotate(f'{v:.4f}', (p, v), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=10)\n",
    "c0 = float(np.median(cv))\n",
    "ax[0].axhspan(c0-0.35, c0+0.35, color='#4C78A8', alpha=0.10, label=('seed 実現帯 ±0.35ft' if JP else 'realization band'))\n",
    "ax[0].axhspan(c0-0.20, c0+0.20, color='#4C78A8', alpha=0.10)\n",
    "ax[0].set_xscale('log', base=2); ax[0].set_xticks(ps); ax[0].set_xticklabels(ps)\n",
    "ax[0].set_xlabel('粒子数 = TPB(seed=128 固定)' if JP else 'particles=TPB (seed=128)')\n",
    "ax[0].set_ylabel('773井 honest CV [ft]')\n",
    "ax[0].set_title('honest CV vs 粒子数' if JP else 'honest CV vs particles')\n",
    "ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)\n",
    "ax[1].plot(ps, ts, 's-', color='#54A24B', lw=2, ms=9)\n",
    "for p, v in zip(ps, ts):\n",
    "    ax[1].annotate(f'{v:.0f}s', (p, v), textcoords='offset points', xytext=(0, 10), ha='center', fontsize=10)\n",
    "ax[1].set_xscale('log', base=2); ax[1].set_xticks(ps); ax[1].set_xticklabels(ps)\n",
    "ax[1].set_xlabel('粒子数 = TPB' if JP else 'particles=TPB')\n",
    "ax[1].set_ylabel('773井 総推論時間 [s]' if JP else 'total time [s]')\n",
    "ax[1].set_title('推論時間 vs 粒子数' if JP else 'time vs particles'); ax[1].grid(alpha=0.3)\n",
    "plt.tight_layout(); plt.savefig('exp183_particle_sweep.png', dpi=115)\n",
    "print('saved: exp183_particle_sweep.csv / exp183_particle_sweep.png / exp183_perwell_sse_P*.csv')\n"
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
out = os.path.join(HERE, "submission_exp183_particle_sweep_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "cells:", len(cells))
