"""exp181: 128-seed cuda_f32 batched PF の**提出用** .ipynb を生成(submission.csv)。
デプロイは exp011/exp160 と同一(可視井=物理 tvt_from_contacts / 隠し井=PF、本番 test は全隠し井→全 PF)。
PF エンジンだけ [[exp180]] の GPU batched(128 seed)に差替。提出の誤値は致命的なので多段安全網:
  gate(batched⇔per-well median|Δ|<30ft)で batched 採否 → FAIL なら per-well → CUDA 無ければ numba CPU → 最後は persistence。
exp180 の検証済みセル(numba / per-well / batched)を verbatim 再利用。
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
numba_cell = e180[2]        # numba CPU PF(run_numba_grid)= CPU フォールバック
perwell_cell = e180[3]      # CUDA per-well kernel + run_cuda
batched_full = "".join(e180[7]["source"])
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
    "# exp181 — 128-seed cuda_f32 batched PF 提出ノート(submission.csv)\n",
    "\n",
    "[exp180](../exp180/) の **GPU(CUDA)batched PF**(1 seed=1 block / 1 particle=1 thread、時間ループを\n",
    "カーネル内に1回起動、**128 seed / 512 粒子**)で test を推論し `submission.csv` を生成する。\n",
    "デプロイは **exp011/exp160 と同一**(可視井=物理 `tvt_from_contacts` / 隠し井=PF、本番 test は全隠し井→全 PF)。\n",
    "PF エンジンだけ numba→GPU batched に差替(答えの分布は seed 実現帯内で不変=[[exp160]] と同論理、CV≈10.81)。\n",
    "\n",
    "## アタッチが必要な外部データセット\n",
    "| 種別 | 名称 / Kaggle 上の絶対パス | 必須/任意 |\n",
    "|---|---|---|\n",
    "| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`(または `/kaggle/input/competitions/rogii-wellbore-geology-prediction/`) | **必須** |\n",
    "| モデル/コード添付 | 不要(PF はこのノートに**インライン**) | 不要 |\n",
    "\n",
    "- **Accelerator**: **GPU T4 x2**(CUDA 推奨)。**Internet**: Off 可。**出力**: `submission.csv`(`id,tvt`)。\n",
    "- **多段安全網**(提出の誤値を防ぐ): gate で batched⇔per-well を照合(median|Δ|<30ft)→ batched 採否。\n",
    "  batched NG → per-well、CUDA 無し → numba CPU、PF 不能 → persistence 充填。**必ず有限値の submission を出す**。\n"
))

# ---------- cell 1: env ----------
cells.append(code(
    "import os, glob, time, json, warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "\n",
    "NUMBA_OK = False\n",
    "try:\n",
    "    import numba\n",
    "    from numba import njit, prange\n",
    "    NUMBA_OK = True\n",
    "    print(f'[numba] version={numba.__version__}  threads={numba.get_num_threads()}')\n",
    "except Exception as e:\n",
    "    print(f'[numba] import 失敗: {e!r}')\n",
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
    "        print('[cuda] is_available=False -> numba CPU にフォールバック')\n",
    "except Exception as e:\n",
    "    print(f'[cuda] 検出失敗: {e!r} -> numba CPU にフォールバック')\n",
    "\n",
    "# ハイパラ(exp011/exp160/exp180 と同一)\n",
    "MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5\n",
    "N_SEEDS = 128    # ★提出は 128 seed\n",
    "N_PART  = 500    # numba(CPU fallback)粒子数\n",
    "TPB     = 512    # GPU threads/block = 粒子数\n",
    "SCALE   = 5.0\n",
    "RNG_SEED = 12345\n",
    "GATE_WELLS = 40  # batched⇔per-well gate に使う先頭隠し井数\n",
    "GATE_SEEDS = 128\n",
    "FORCE_HIDDEN = False  # True で全 test 井を隠し井扱い(PF)にする(検証用フック。本番は False)\n",
    "TEST_LIMIT = 0        # >0 で先頭 N 井のみ(検証用フック。本番は 0=全井)\n",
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
    "TEST_DIR  = os.path.join(INPUT_DIR, 'test')\n",
    "CUDA_PF_OK = HAS_CUDA\n"
))

# ---------- cell 2: prep(ev_index 付き)+ 物理モデル + _build_grid ----------
cells.append(code(
    "# ===== prep(exp011 数値一致 + ev_index)/ 物理モデル(exp011 tvt_from_contacts)=====\n",
    "def load_well(wid, base):\n",
    "    return (pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv')),\n",
    "            pd.read_csv(os.path.join(base, f'{wid}__typewell.csv')))\n",
    "\n",
    "def prep_well(wid, base):\n",
    "    hw, tw = load_well(wid, base)\n",
    "    tw_s = tw.sort_values('TVT')\n",
    "    tw_tvt = tw_s['TVT'].values.astype(np.float64)\n",
    "    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(np.float64)\n",
    "    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]\n",
    "    if len(ev) == 0 or len(kn) < 5:\n",
    "        return None\n",
    "    last = kn.iloc[-1]\n",
    "    last_tvt, last_Z, last_MD = float(last['TVT_input']), float(last['Z']), float(last['MD'])\n",
    "    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)\n",
    "    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))\n",
    "    tail = kn.tail(30)\n",
    "    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)\n",
    "    m = dm > 0\n",
    "    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0\n",
    "    md_v = ev['MD'].values.astype(np.float64); z_v = ev['Z'].values.astype(np.float64)\n",
    "    gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(np.float64)[ev.index]\n",
    "    return dict(wid=wid, md_v=md_v, z_v=z_v, gr_v=gr_v, tw_tvt=tw_tvt, tw_gr=tw_gr,\n",
    "                gs=gs, last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,\n",
    "                lo=float(tw_tvt[0]-100), hi=float(tw_tvt[-1]+100), n=len(ev),\n",
    "                ev_index=ev.index.values)\n",
    "\n",
    "def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):\n",
    "    tw_g = tw_tr.dropna(subset=['Geology'])\n",
    "    ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()\n",
    "    if np.isnan(ref_tvt):\n",
    "        ref_col = tw_g['Geology'].iloc[0]\n",
    "        ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()\n",
    "    offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()\n",
    "    return (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset).values.astype(float)\n",
    "\n",
    "def _build_grid(tw_tvt, tw_gr, step=0.1):\n",
    "    vmin = float(tw_tvt[0]); vmax = float(tw_tvt[-1])\n",
    "    xs = np.arange(vmin, vmax + step, step)\n",
    "    return np.interp(xs, tw_tvt, tw_gr).astype(np.float64), vmin, step\n",
    "print('prep / 物理モデル / _build_grid 定義 OK')\n"
))

# ---------- cell 3: numba CPU PF(exp180 検証済み・CPU フォールバック)----------
cells.append(numba_cell)

# ---------- cell 4: CUDA per-well(exp180 検証済み)----------
cells.append(perwell_cell)

# ---------- cell 5: CUDA batched def(exp180 検証済み・def のみ)----------
cells.append(code(batched_def_src))

# ---------- cell 6: 隠し井 PF 予測関数(engine 選択 + gate)----------
cells.append(code(
    "# ===== 隠し井 PF: batched(gate OK)> per-well > numba CPU > persistence =====\n",
    "def pf_predict_hidden(preps_h, hids):\n",
    "    '''{wid: eval ゾーン予測}。多段フォールバックで必ず有限値を返す。'''\n",
    "    if not hids:\n",
    "        return {}\n",
    "    if CUDA_PF_OK:\n",
    "        # gate: batched(128) を per-well(128) と直接照合(median|Δ|>30ft=異常)\n",
    "        chk = hids[:min(GATE_WELLS, len(hids))]\n",
    "        pw = {w: run_cuda(preps_h[w], n_seeds=GATE_SEEDS, prec='f32') for w in chk}; cuda.synchronize()\n",
    "        bt = run_cuda_batched({w: preps_h[w] for w in chk}, chk, n_seeds=GATE_SEEDS, prec='f32'); cuda.synchronize()\n",
    "        finite = all(np.isfinite(bt[w]).all() for w in chk)\n",
    "        med = float(np.median([np.sqrt(np.mean((bt[w]-pw[w])**2)) for w in chk])) if chk else 0.0\n",
    "        use_b = finite and med < 30.0\n",
    "        print(f'[gate] {len(chk)}井 median|batched-perwell|={med:.2f}ft finite={finite} -> engine={\"batched\" if use_b else \"per-well\"}')\n",
    "        if use_b:\n",
    "            out = run_cuda_batched(preps_h, hids, n_seeds=N_SEEDS, prec='f32'); cuda.synchronize()\n",
    "        else:\n",
    "            out = {w: run_cuda(preps_h[w], n_seeds=N_SEEDS, prec='f32') for w in hids}; cuda.synchronize()\n",
    "        # 念のため非有限井は per-well で作り直し(それでも駄目なら persistence)\n",
    "        for w in hids:\n",
    "            if w not in out or not np.isfinite(out[w]).all():\n",
    "                try:\n",
    "                    p = run_cuda(preps_h[w], n_seeds=N_SEEDS, prec='f32')\n",
    "                    out[w] = p if np.isfinite(p).all() else np.full(preps_h[w]['n'], preps_h[w]['last_tvt'])\n",
    "                except Exception:\n",
    "                    out[w] = np.full(preps_h[w]['n'], preps_h[w]['last_tvt'])\n",
    "        return out\n",
    "    if NUMBA_OK:\n",
    "        print('[engine] CUDA 無し -> numba CPU PF フォールバック(exp160 相当)')\n",
    "        out = {}\n",
    "        for i, w in enumerate(hids):\n",
    "            try:\n",
    "                p = run_numba_grid(preps_h[w], n_seeds=N_SEEDS, n_particles=N_PART)\n",
    "                out[w] = p if np.isfinite(p).all() else np.full(preps_h[w]['n'], preps_h[w]['last_tvt'])\n",
    "            except Exception:\n",
    "                out[w] = np.full(preps_h[w]['n'], preps_h[w]['last_tvt'])\n",
    "            if (i+1) % 50 == 0: print(f'  numba {i+1}/{len(hids)}')\n",
    "        return out\n",
    "    print('[engine] PF エンジン無し -> persistence 充填')\n",
    "    return {w: np.full(preps_h[w]['n'], preps_h[w]['last_tvt']) for w in hids}\n",
    "print('pf_predict_hidden 定義 OK')\n"
))

# ---------- cell 7: submission 生成 ----------
cells.append(code(
    "# ===== submission.csv 生成(可視井=物理 / 隠し井=PF、exp011/exp160 と同一代入)=====\n",
    "hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))\n",
    "test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]\n",
    "sample = pd.read_csv(os.path.join(INPUT_DIR, 'sample_submission.csv'))\n",
    "sp = sample['id'].str.rsplit('_', n=1)\n",
    "sample['well'] = sp.str[0]; sample['row_idx'] = sp.str[1].astype(int)\n",
    "train_wids = set(os.path.basename(f).split('__')[0]\n",
    "                 for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n",
    "if TEST_LIMIT: test_wells = test_wells[:TEST_LIMIT]        # 検証用フック(本番 0=無効)\n",
    "if FORCE_HIDDEN: train_wids = set()                        # 検証用フック(全井を PF 扱い)\n",
    "print(f'test wells={len(test_wells)}  submission rows={len(sample)}')\n",
    "\n",
    "hw_cache = {}; phys = {}; preps_h = {}\n",
    "for wid in test_wells:\n",
    "    hw_te, tw_te = load_well(wid, TEST_DIR); hw_cache[wid] = hw_te\n",
    "    if wid in train_wids:                       # 可視井: 物理モデル(train 版から)\n",
    "        try:\n",
    "            hw_tr, tw_tr = load_well(wid, TRAIN_DIR)\n",
    "            p = tvt_from_contacts(hw_tr, tw_tr)\n",
    "            if len(p) == len(hw_te) and np.isfinite(p).all():\n",
    "                phys[wid] = p\n",
    "        except Exception:\n",
    "            pass\n",
    "    if wid not in phys:                         # 隠し井: PF\n",
    "        S = prep_well(wid, TEST_DIR)\n",
    "        if S is not None:\n",
    "            preps_h[wid] = S\n",
    "\n",
    "hids = list(preps_h.keys())\n",
    "t0 = time.time()\n",
    "pf_preds = pf_predict_hidden(preps_h, hids)\n",
    "print(f'PF(隠し井) {len(pf_preds)} 井  {time.time()-t0:.0f}s  |  物理(可視井) {len(phys)} 井')\n",
    "\n",
    "# 各 well の full-length tvt を組み立て\n",
    "out = {}\n",
    "for wid in test_wells:\n",
    "    hw_te = hw_cache[wid]\n",
    "    full = hw_te['TVT_input'].values.astype(float).copy()\n",
    "    if wid in phys:\n",
    "        full = phys[wid].copy()\n",
    "    elif wid in pf_preds:\n",
    "        full[preps_h[wid]['ev_index']] = pf_preds[wid]\n",
    "    else:                                        # prep None 等 -> 末尾 known を横引き\n",
    "        kn = hw_te['TVT_input'].dropna(); fill = float(kn.iloc[-1]) if len(kn) else 0.0\n",
    "        full = hw_te['TVT_input'].fillna(fill).values.astype(float)\n",
    "    full = np.where(np.isfinite(full), full, 0.0)\n",
    "    out[wid] = full\n",
    "\n",
    "# sample_submission 順に代入\n",
    "rows = []\n",
    "for _, r in sample.iterrows():\n",
    "    wid = r['well']; ridx = int(r['row_idx'])\n",
    "    v = float(out[wid][ridx]) if (wid in out and ridx < len(out[wid])) else 0.0\n",
    "    rows.append((r['id'], v))\n",
    "sub = pd.DataFrame(rows, columns=['id', 'tvt'])\n",
    "sub.to_csv('submission.csv', index=False)\n",
    "assert len(sub) == len(sample), f'row 数不一致 {len(sub)} vs {len(sample)}'\n",
    "assert np.isfinite(sub['tvt'].values).all(), 'submission に非有限値'\n",
    "print(f'\\nDONE: submission.csv {len(sub)} 行(全有限)。PF井={len(pf_preds)} 物理井={len(phys)}')\n",
    "print(sub.head())\n"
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
out = os.path.join(HERE, "submission_exp181_gpu_pf128_submit.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "cells:", len(cells))
