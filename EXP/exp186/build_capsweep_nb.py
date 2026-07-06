"""exp186: PF base の (precision, cap) 掃引で honest 773 CV を測るノートを生成(自己完結)。
numba↔GPU-f32 の +0.09ft を cap / precision / RNG に分解する。
base=exp180/exp184 base カーネル(cap を prec から独立にパラメータ化)。seed=128 / particle=512 固定。
anchor: (f32, cap=120) は exp181/184 base = 10.8123 を再現するはず(engine 健全性チェック)。
★f64 は P100 が速い(T4 は f64=1/32 で遅い)。CV 値自体は精度が同一なのでどちらでも同じ。
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(*l): return {"cell_type": "markdown", "metadata": {}, "source": list(l)}
def code(*l): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": list(l)}
def code_str(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)}


gpu_src = open(os.path.join(HERE, "pf_cap_gpu.py")).read()
gpu_body = gpu_src[gpu_src.index("def default_cap"):]   # default_cap + device fns + _build_grid + build_cap_engine

cells = []

# ---------- cell 0 ----------
cells.append(md(
    "# exp186 — PF base の precision(f32/f64)× 尤度クリップ cap 掃引 CV\n",
    "\n",
    "numba↔GPU-f32 の pooled CV 差(+0.09ft: numba 10.72 → GPU f32 10.81)を **cap / precision / RNG** に分解する。\n",
    "尤度は `dd=d²; if dd>cap: dd=cap; lk=exp(-0.5·dd)`。cap は「予測GRを大外しした粒子への罰の上限」。\n",
    "\n",
    "| 効果 | 比較 | 分離できるもの |\n",
    "|---|---|---|\n",
    "| **cap(f32内)** | (f32,60) vs (f32,120) vs (f32,138) | 同 prec・同 RNG で cap のみ(f32 は exp が dd≳138 で 0 に潰れ高 cap 無効) |\n",
    "| **cap(f64内)** | (f64,120) vs (f64,300) vs (f64,600) vs (f64,1200) | 同 prec・同 RNG で cap のみ(f64 は高 cap が効く) |\n",
    "| **precision** | (f32,60) vs (f64,60) / (f32,120) vs (f64,120) | 同 cap で f32↔f64(演算精度 + RNG 種類) |\n",
    "| **RNG 残差** | (f64,600) vs numba(f64,cap600,MT)=10.72 | 演算/cap を揃えた後に残る RNG アルゴリズム差 |\n",
    "\n",
    "**anchor**: `(f32, cap=120)` は exp181/184 base = **10.8123** を再現するはず(engine 健全性チェック)。\n",
    "seed=128 / particle=512 / scale=5 固定。base(gaussian 尤度・型井参照・gauss-momentum 提案)のみ。\n",
    "\n",
    "## アタッチが必要な外部データセット\n",
    "| 種別 | パス | 必須/任意 |\n",
    "|---|---|---|\n",
    "| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`(または `.../competitions/...`) | **必須** |\n",
    "| モデル/コード | 不要(PF・prep すべてインライン=自己完結) | 不要 |\n",
    "\n",
    "- **Accelerator**: **GPU P100 推奨**(f64 を測るため。T4 でも動くが f64 条件が ~1/32 で遅い。**CV 値は精度が同一なので P100/T4 で同じ**)。\n",
    "- **Internet**: Off 可。出力: `exp186_capsweep.csv` / `exp186_capsweep.png`。\n",
    "- **桁数(精度)は GPU 種別で変わらない**(IEEE-754: f32≈7桁 / f64≈16桁)。変わるのは f64 の**速度**のみ。\n"
))

# ---------- cell 1: env ----------
cells.append(code(
    "import os, sys, glob, time, json, math, warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "import numpy as np\n",
    "import pandas as pd\n",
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
    "assert HAS_CUDA, 'GPU 必須(P100 推奨 / T4 可。割り当てて再実行)'\n",
    "\n",
    "# exp011/exp160/exp180 と同一ハイパラ(粒子以外固定)\n",
    "MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5\n",
    "TPB = 512          # 粒子数(exp181/183 で確定)\n",
    "N_SEEDS = 128; SCALE = 5.0; RNG_SEED = 12345\n",
    "N_WELLS_LIMIT = 0; GATE_WELLS = 40\n",
    "\n",
    "# 掃引する (precision, cap)。f32 は exp が dd≳138 で underflow するので高 cap は無意味(限界を示すため 138 まで)。\n",
    "CONFIGS = [('f32', 60.0), ('f32', 120.0), ('f32', 138.0),\n",
    "           ('f64', 60.0), ('f64', 120.0), ('f64', 300.0), ('f64', 600.0), ('f64', 1200.0)]\n",
    "ANCHOR = ('f32', 120.0); ANCHOR_CV = 10.8123      # exp181/184 base(健全性チェック)\n",
    "NUMBA_REF = 10.7248                                 # exp160/exp166 numba(f64・cap600・MT・grid): RNG 残差の相手\n",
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

# ---------- cell 2: prep ----------
cells.append(code(
    "# ===== prep(exp011/exp160/exp180 と数値一致。base PF に必要な項目のみ)=====\n",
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
    "                lo=float(tw_tvt[0]-100), hi=float(tw_tvt[-1]+100), n=len(ev))\n",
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

# ---------- cell 3: GPU cap engine(検証済みを埋め込み)----------
cells.append(code_str(
    "# ===== GPU base エンジン(build_cap_engine: prec × cap をパラメータ化)=====\n"
    "# (f32,cap=120) は exp180/184 base と byte 一致(anchor=10.8123)。lk の 1e-30 フロアは付けない(pf_cuda base 忠実)。\n"
    + gpu_body + "\nprint('build_cap_engine OK')\n"))

# ---------- cell 4: prep all 773 ----------
cells.append(code(
    "# ===== train 全 well prep =====\n",
    "all_wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n",
    "if N_WELLS_LIMIT: all_wells = all_wells[:N_WELLS_LIMIT]\n",
    "t0 = time.time(); preps = {}\n",
    "for wid in all_wells:\n",
    "    S = prep_well(wid, TRAIN_DIR)\n",
    "    if S is None or S['true'] is None: continue\n",
    "    preps[wid] = S\n",
    "WIDS = list(preps.keys()); npts = sum(len(S['true']) for S in preps.values())\n",
    "print(f'prep 完了: {len(WIDS)} wells  eval_pts={npts}  ({time.time()-t0:.0f}s)')\n",
    "print(f'flat persistence pooled = {pooled_persist(preps):.4f}  (full773 なら 15.9099 で集計健全)')\n"
))

# ---------- cell 5: 掃引ドライバ ----------
cells.append(code(
    "# ===== (prec, cap) 掃引 CV(seed128/particle512)+ gate 安全網 =====\n",
    "RES = []\n",
    "for prec, cap in CONFIGS:\n",
    "    tag = f'{prec}/cap{cap:g}'\n",
    "    eng = build_cap_engine(prec=prec, cap=cap, rng_seed=RNG_SEED)\n",
    "    run_pw = eng['run_cuda']; run_bt = eng['run_cuda_batched']\n",
    "    # gate: batched vs per-well を先頭 GATE_WELLS 井で照合(誤値を出さない安全網)\n",
    "    chk = WIDS[:min(GATE_WELLS, len(WIDS))]\n",
    "    pw = {w: run_pw(preps[w], n_seeds=N_SEEDS) for w in chk}; cuda.synchronize()\n",
    "    bt = run_bt({w: preps[w] for w in chk}, chk, n_seeds=N_SEEDS); cuda.synchronize()\n",
    "    finite = all(np.isfinite(bt[w]).all() for w in chk)\n",
    "    med = float(np.median([np.sqrt(np.mean((bt[w]-pw[w])**2)) for w in chk])) if chk else 0.0\n",
    "    use_b = finite and med < 30.0\n",
    "    print(f'[{tag:11s}] gate median|batched-perwell|={med:.2f}ft -> {\"batched\" if use_b else \"per-well\"}')\n",
    "    t0 = time.time()\n",
    "    if use_b: preds = run_bt(preps, WIDS, n_seeds=N_SEEDS); cuda.synchronize()\n",
    "    else:     preds = {w: run_pw(preps[w], n_seeds=N_SEEDS) for w in WIDS}; cuda.synchronize()\n",
    "    dt = time.time() - t0\n",
    "    rmse, n = pooled_rmse(preds, preps)\n",
    "    RES.append(dict(prec=prec, cap=cap, engine='batched' if use_b else 'per-well',\n",
    "                    pooled_rmse=rmse, time_s=dt))\n",
    "    note = ''\n",
    "    if (prec, cap) == ANCHOR:\n",
    "        note = f'  <- ANCHOR(exp181/184={ANCHOR_CV:.4f}, Δ={rmse-ANCHOR_CV:+.4f}) ' + ('OK' if abs(rmse-ANCHOR_CV)<0.05 else '⚠要確認')\n",
    "    print(f'[{tag:11s}] honest CV = {rmse:.4f}   {dt:.1f}s{note}\\n')\n",
    "\n",
    "df = pd.DataFrame(RES); df.to_csv('exp186_capsweep.csv', index=False)\n",
    "print('=== (prec, cap) 掃引 CV(GPU batched, seed128/particle512)===')\n",
    "print(df.to_string(index=False))\n",
    "print(f'\\n参考: numba(f64/cap600/MT/grid) = {NUMBA_REF:.4f}  (f64/cap600 GPU との差 = RNG アルゴリズム残差)')\n",
    "# 分解の要約\n",
    "def cv_of(p,c):\n",
    "    for r in RES:\n",
    "        if r['prec']==p and r['cap']==c: return r['pooled_rmse']\n",
    "    return None\n",
    "print('--- 効果分解 ---')\n",
    "if cv_of('f64',120.0) and cv_of('f64',600.0): print(f\"cap(f64 120→600): {cv_of('f64',600.0)-cv_of('f64',120.0):+.4f}\")\n",
    "if cv_of('f32',120.0) and cv_of('f64',120.0): print(f\"precision(f32→f64 @cap120): {cv_of('f64',120.0)-cv_of('f32',120.0):+.4f}\")\n",
    "if cv_of('f64',600.0): print(f\"RNG 残差(GPU f64/cap600 − numba {NUMBA_REF}): {cv_of('f64',600.0)-NUMBA_REF:+.4f}\")\n"
))

# ---------- cell 6: plot ----------
cells.append(code(
    "# ===== グラフ: cap 掃引 CV(f32 / f64 別曲線)=====\n",
    "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n",
    "try:\n",
    "    import japanize_matplotlib; JP=True\n",
    "except Exception: JP=False\n",
    "fig, ax = plt.subplots(figsize=(9,5.5))\n",
    "for prec, col, mk in [('f32','#F58518','o'), ('f64','#4C78A8','s')]:\n",
    "    sub = df[df.prec==prec].sort_values('cap')\n",
    "    if len(sub): ax.plot(sub.cap, sub.pooled_rmse, marker=mk, color=col, label=f'{prec} (GPU 512粒子)')\n",
    "    for _,r in sub.iterrows(): ax.text(r.cap, r.pooled_rmse, f'{r.pooled_rmse:.3f}', fontsize=8, ha='left', va='bottom')\n",
    "ax.axhline(NUMBA_REF, ls='--', color='#54A24B', label=f'numba f64/cap600 = {NUMBA_REF:.3f}')\n",
    "ax.axhline(ANCHOR_CV, ls=':', color='#888', label=f'anchor f32/cap120 = {ANCHOR_CV:.3f}')\n",
    "ax.axvline(138, ls=':', color='#F58518', alpha=0.5)\n",
    "ax.text(138, ax.get_ylim()[1], ' f32 underflow 限界≈138', fontsize=8, color='#F58518', va='top')\n",
    "ax.set_xlabel('尤度クリップ cap (dd の上限)' if JP else 'likelihood clip cap'); ax.set_ylabel('773井 honest CV [ft]')\n",
    "ax.set_title('PF base CV: precision(f32/f64)× cap 掃引' if JP else 'PF base CV: precision x cap')\n",
    "ax.set_xscale('log'); ax.legend(); ax.grid(alpha=0.3)\n",
    "plt.tight_layout(); plt.savefig('exp186_capsweep.png', dpi=115)\n",
    "print('saved exp186_capsweep.csv / exp186_capsweep.png')\n"
))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "submission_exp186_capsweep_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "cells:", len(cells))
