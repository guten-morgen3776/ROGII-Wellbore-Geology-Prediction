"""exp184: PF 亜種(base/t8/combined/kde)の GPU batched CV ノートを生成(自己完結)。
base=exp180 GPU batched。3軸(kernel/ref/prop)を build_variant_engine に焼き込む。
prep(combined build_setup / kde bank)は exp166/exp149 と BIT-MATCH 検証済(validate_prep.py)。
seed=128 / particle=512 固定。gate(batched⇔per-well)で誤値を出さない安全網。
注: 亜種 GPU カーネルはローカル CUDASIM で検証不可(runtime-built kernel の simulator artifact=exp180 batched と同種、
    実 T4 では無害)。検証は prep bit-match + base の exp180 byte一致 + Kaggle CV vs exp166 実測値で行う。
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))


def md(*l): return {"cell_type": "markdown", "metadata": {}, "source": list(l)}
def code(*l): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": list(l)}
def code_str(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)}


# ---- 検証済み .py から関数本体を抽出(imports/path を除いた本体)----
gpu_src = open(os.path.join(HERE, "pf_variants_gpu.py")).read()
gpu_body = gpu_src[gpu_src.index("VARIANTS = {"):]           # VARIANTS + device fns + _build_grid + build_variant_engine
prep_src = open(os.path.join(HERE, "pf_variants_prep.py")).read()
prep_body = prep_src[prep_src.index("NFOLD = 5"):]            # params + build_setup + kde bank 関数

cells = []

# ---------- cell 0 ----------
cells.append(md(
    "# exp184 — PF 亜種(base/t8/combined/kde)GPU batched CV(seed128 / particle512)\n",
    "\n",
    "[exp160]/[exp166] で扱った PF 亜種3種を **[exp180](../exp180/) の GPU batched base** で honest 773 CV 計測:\n",
    "\n",
    "| 亜種 | 変える軸 | 内容 | exp166 numba CV(500粒子) |\n",
    "|---|---|---|---|\n",
    "| **base** | — | gaussian 尤度・型井参照・gauss-momentum 提案 | 10.7248 |\n",
    "| **t8** | 尤度 kernel | Student-t `(1+d²/8)^(-4.5)` | 10.6324 |\n",
    "| **combined** | 尤度 参照 | 自ビルド×型井 ramp `eg=w·GR_build+(1-w)·GR_tw`(w=clip(1-d/2400)) | 10.5195 |\n",
    "| **kde** | 提案分布 | データ学習 heavy-tail dip innovation(fold-excluded bank) | 10.6930 |\n",
    "\n",
    "seed=128 / particle=512 / scale=5 固定。base 以外は各1軸のみ変更(exp166 と同枠組み)。\n",
    "**GPU 512粒子は exp166 numba 500粒子と seed 実現帯(±0.2〜0.35ft)内で一致するはず** → その照合で移植を検証。\n",
    "\n",
    "## アタッチが必要な外部データセット\n",
    "| 種別 | パス | 必須/任意 |\n",
    "|---|---|---|\n",
    "| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`(または `.../competitions/...`) | **必須** |\n",
    "| モデル/コード | 不要(PF・prep すべてインライン、kde bank も train から再構築=自己完結) | 不要 |\n",
    "\n",
    "- **Accelerator**: **GPU T4 x2**(CUDA 必須)。**Internet**: Off 可。出力: `exp184_variants.csv/png`。\n",
    "- combined build grid・kde bank は **train から leak-free(自ビルドは known-only / kde は leave-one-fold-out)** に構築。\n",
    "- 安全網: 各亜種で batched⇔per-well gate。乖離>30ft なら per-well fallback(誤値を出さない)。\n"
))

# ---------- cell 1: env ----------
cells.append(code(
    "import os, sys, glob, time, json, math, warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "from scipy.stats import gaussian_kde\n",
    "from scipy.ndimage import uniform_filter1d\n",
    "\n",
    "from numba import cuda, float32, float64\n",
    "from numba.cuda.random import (create_xoroshiro128p_states,\n",
    "    xoroshiro128p_normal_float32, xoroshiro128p_normal_float64, xoroshiro128p_uniform_float32)\n",
    "HAS_CUDA = bool(cuda.is_available())\n",
    "print('[cuda] is_available =', HAS_CUDA)\n",
    "if HAS_CUDA:\n",
    "    try:\n",
    "        for gi, gpu in enumerate(cuda.gpus):\n",
    "            with gpu:\n",
    "                nm = gpu.name.decode() if isinstance(gpu.name, bytes) else gpu.name\n",
    "            print(f'   GPU{gi}: {nm}  CC={gpu.compute_capability}')\n",
    "    except Exception as e:\n",
    "        print(f'   (GPU 名取得 skip: {e!r})')\n",
    "assert HAS_CUDA, 'GPU 必須(T4 を割り当てて再実行)'\n",
    "\n",
    "# exp011/exp160 と同一ハイパラ(粒子以外固定)\n",
    "MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5\n",
    "TPB = 512          # 粒子数(exp181/183 で確定)\n",
    "N_SEEDS = 128; SCALE = 5.0; RNG_SEED = 12345\n",
    "VARIANT_LIST = ['base', 't8', 'combined', 'kde']\n",
    "EXP166_CV = {'base': 10.7248, 't8': 10.6324, 'combined': 10.5195, 'kde': 10.6930}  # 照合用(numba 500粒子)\n",
    "N_WELLS_LIMIT = 0; GATE_WELLS = 40\n",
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
    "INPUT_DIR = find_input_dir(); TRAIN_DIR = os.path.join(INPUT_DIR, 'train')\n"
))

# ---------- cell 2: prep(prep_well + pooled)----------
cells.append(code(
    "# ===== prep(exp011/exp160 と数値一致。ev の X/Y も返す=combined 用)=====\n",
    "def load_well(wid, base):\n",
    "    return (pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv')),\n",
    "            pd.read_csv(os.path.join(base, f'{wid}__typewell.csv')))\n",
    "def prep_well(wid, base):\n",
    "    hw, tw = load_well(wid, base)\n",
    "    tw_s = tw.sort_values('TVT'); tw_tvt = tw_s['TVT'].values.astype(np.float64)\n",
    "    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(np.float64)\n",
    "    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]\n",
    "    if len(ev) == 0 or len(kn) < 5: return None\n",
    "    last = kn.iloc[-1]; last_tvt, last_Z, last_MD = float(last['TVT_input']), float(last['Z']), float(last['MD'])\n",
    "    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)\n",
    "    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))\n",
    "    tail = kn.tail(30); dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)\n",
    "    m = dm > 0; ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0\n",
    "    md_v = ev['MD'].values.astype(np.float64); z_v = ev['Z'].values.astype(np.float64)\n",
    "    gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(np.float64)[ev.index]\n",
    "    true = ev['TVT'].values.astype(np.float64) if 'TVT' in hw.columns else None\n",
    "    return dict(wid=wid, md_v=md_v, z_v=z_v, gr_v=gr_v, true=true, tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs,\n",
    "                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,\n",
    "                lo=float(tw_tvt[0]-100), hi=float(tw_tvt[-1]+100), n=len(ev),\n",
    "                ev_X=hw['X'].values[hw['TVT_input'].isna().values], ev_Y=hw['Y'].values[hw['TVT_input'].isna().values], hw=hw)\n",
    "def pooled_rmse(preds, preps):\n",
    "    sse=nn=0.0\n",
    "    for w,p in preds.items(): t=preps[w]['true']; sse+=float(np.sum((t-p)**2)); nn+=len(t)\n",
    "    return float(np.sqrt(sse/nn)), int(nn)\n",
    "def pooled_persist(preps):\n",
    "    sse=nn=0.0\n",
    "    for w,S in preps.items(): t=S['true']; sse+=float(np.sum((t-S['last_tvt'])**2)); nn+=len(t)\n",
    "    return float(np.sqrt(sse/nn))\n",
    "print('prep OK')\n"
))

# ---------- cell 3: combined build_setup + kde bank(検証済みを埋め込み)----------
cells.append(code_str("# ===== combined build_setup / kde bank(exp166/exp149 と BIT-MATCH 検証済)=====\n" + prep_body + "\nprint('prep helpers (build_setup / build_kde_banks) OK')\n"))

# ---------- cell 4: GPU 亜種エンジン(検証済みを埋め込み)----------
cells.append(code_str("# ===== GPU 亜種エンジン(build_variant_engine: 3軸 kernel/ref/prop)=====\n"
                      "# base は exp180 GPU batched と byte 一致。t8/combined/kde 軸は exp166 pf_engine の忠実移植。\n"
                      + gpu_body + "\nprint('build_variant_engine OK')\n"))

# ---------- cell 5: prep all 773 + kde bank + build_setup ----------
cells.append(code(
    "# ===== train 全 well prep + combined build_setup + kde bank(leave-one-fold-out)=====\n",
    "all_wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n",
    "if N_WELLS_LIMIT: all_wells = all_wells[:N_WELLS_LIMIT]\n",
    "t0 = time.time()\n",
    "print('building kde banks (leave-one-fold-out) ...')\n",
    "banks, fold_of = build_kde_banks(TRAIN_DIR, wells=all_wells, verbose=True)\n",
    "print(f'  kde banks done ({time.time()-t0:.0f}s)')\n",
    "preps = {}\n",
    "for wid in all_wells:\n",
    "    S = prep_well(wid, TRAIN_DIR)\n",
    "    if S is None or S['true'] is None: continue\n",
    "    bs = build_setup(S['hw'], S['n'], S['ev_X'], S['ev_Y'])\n",
    "    S.update({k: bs[k] for k in bs})\n",
    "    kd = kde_for(banks, fold_of, wid)\n",
    "    S.update({'innov': kd['innov'], 'mom_kde': kd['mom_kde'], 'rlo': kd['rlo'], 'rhi': kd['rhi']})\n",
    "    del S['hw']\n",
    "    preps[wid] = S\n",
    "WIDS = list(preps.keys()); npts = sum(len(S['true']) for S in preps.values())\n",
    "print(f'prep 完了: {len(WIDS)} wells  eval_pts={npts}  ({time.time()-t0:.0f}s)')\n",
    "print(f'flat persistence pooled = {pooled_persist(preps):.4f}  (full773 なら 15.9099 で集計健全)')\n"
))

# ---------- cell 6: 亜種 CV ドライバ ----------
cells.append(code(
    "# ===== 各亜種 GPU batched CV(seed128/particle512)+ gate 安全網 =====\n",
    "RES = []\n",
    "for var in VARIANT_LIST:\n",
    "    eng = build_variant_engine(var, prec='f32', rng_seed=RNG_SEED)\n",
    "    run_pw = eng['run_cuda']; run_bt = eng['run_cuda_batched']\n",
    "    # gate: batched vs per-well を先頭 GATE_WELLS 井で照合\n",
    "    chk = WIDS[:min(GATE_WELLS, len(WIDS))]\n",
    "    pw = {w: run_pw(preps[w], n_seeds=N_SEEDS) for w in chk}; cuda.synchronize()\n",
    "    bt = run_bt({w: preps[w] for w in chk}, chk, n_seeds=N_SEEDS); cuda.synchronize()\n",
    "    finite = all(np.isfinite(bt[w]).all() for w in chk)\n",
    "    med = float(np.median([np.sqrt(np.mean((bt[w]-pw[w])**2)) for w in chk])) if chk else 0.0\n",
    "    use_b = finite and med < 30.0\n",
    "    print(f'[{var:9s}] gate median|batched-perwell|={med:.2f}ft -> {\"batched\" if use_b else \"per-well\"}')\n",
    "    t0 = time.time()\n",
    "    if use_b: preds = run_bt(preps, WIDS, n_seeds=N_SEEDS); cuda.synchronize()\n",
    "    else:     preds = {w: run_pw(preps[w], n_seeds=N_SEEDS) for w in WIDS}; cuda.synchronize()\n",
    "    dt = time.time() - t0\n",
    "    rmse, n = pooled_rmse(preds, preps)\n",
    "    rows = [(w, len(preps[w]['true']), float(np.sum((preps[w]['true']-preds[w])**2))) for w in WIDS]\n",
    "    pd.DataFrame(rows, columns=['wid','n','sse']).to_csv(f'exp184_perwell_sse_{var}.csv', index=False)\n",
    "    e166 = EXP166_CV[var]\n",
    "    RES.append(dict(variant=var, engine='batched' if use_b else 'per-well', pooled_rmse=rmse,\n",
    "                    exp166_numba=e166, delta_vs_exp166=rmse-e166, time_s=dt, per_well_ms=1e3*dt/len(preds)))\n",
    "    print(f'[{var:9s}] honest CV = {rmse:.4f}   (exp166 numba {e166:.4f}, Δ={rmse-e166:+.4f})   {dt:.1f}s\\n')\n",
    "\n",
    "df = pd.DataFrame(RES); df.to_csv('exp184_variants.csv', index=False)\n",
    "print('=== 亜種 CV(GPU batched, seed128/particle512)===')\n",
    "print(df[['variant','pooled_rmse','exp166_numba','delta_vs_exp166','time_s']].to_string(index=False))\n",
    "print('\\n★照合: Δ が seed 実現帯 ±0.2〜0.35ft(+512 vs 500 粒子差)内なら GPU 移植が正しい(exp166 numba を再現)。')\n"
))

# ---------- cell 7: plot ----------
cells.append(code(
    "# ===== グラフ: 亜種別 CV(GPU vs exp166 numba)=====\n",
    "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n",
    "try:\n",
    "    import japanize_matplotlib; JP=True\n",
    "except Exception: JP=False\n",
    "x = np.arange(len(df)); wdt = 0.38\n",
    "fig, ax = plt.subplots(figsize=(9,5))\n",
    "ax.bar(x-wdt/2, df.pooled_rmse, wdt, label='GPU batched (512粒子)', color='#F58518')\n",
    "ax.bar(x+wdt/2, df.exp166_numba, wdt, label='exp166 numba (500粒子)', color='#4C78A8')\n",
    "for i,(a,b) in enumerate(zip(df.pooled_rmse, df.exp166_numba)):\n",
    "    ax.text(i-wdt/2, a, f'{a:.3f}', ha='center', va='bottom', fontsize=9)\n",
    "    ax.text(i+wdt/2, b, f'{b:.3f}', ha='center', va='bottom', fontsize=9)\n",
    "ax.set_xticks(x); ax.set_xticklabels(df.variant)\n",
    "ax.set_ylabel('773井 honest CV [ft]'); ax.set_ylim(10.2, 11.1)\n",
    "ax.set_title('PF 亜種 CV: GPU batched vs exp166 numba(seed128, particle512)' if JP else 'variant CV: GPU vs exp166')\n",
    "ax.legend(); ax.grid(axis='y', alpha=0.3)\n",
    "plt.tight_layout(); plt.savefig('exp184_variants.png', dpi=115)\n",
    "print('saved exp184_variants.csv / exp184_variants.png / exp184_perwell_sse_*.csv')\n"
))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "submission_exp184_variants_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "cells:", len(cells))
