"""
exp219 GPU 提出 NB 生成 — exp219 winner(anchor=(1-λ)·selector_decorr+λ·cseg + gate + UK 救済)を
PF系統 GPU 化(base/stiff/combined/cseg = numba.cuda batched, exp180/184 + 新 cseg kernel)で deploy。

blend 機構は numba 版 submission_exp219_cseg_anchor_nb.ipynb と **完全に同一**(λ=0.35, gate=dis(decorr,combined),
UK 救済)。PF エンジンだけ GPU batched に差替 → 隠し井 PF 4 本を数分で(exp181: 128seed batched=773 井 4 分)。

★RNG が xoroshiro128p ゆえ CV は numba 版から ~+0.09 シフト(exp186)。GPU 化自体はスコア非影響。
  λ は GPU 実現の 773 honest CV で確認(build_cv_nb)。ここでは numba CV の λ=0.35 を既定に deploy。

多段安全網(提出の誤値防止): GPU batched⇔per-well parity gate は本 exp では簡略化し、
  **GPU 例外時は numba CPU(exp219 numba NB と同一エンジン)に全面フォールバック**。必ず有限値の submission。

cells: env(+cuda) / engine(numba prep+combine+build_setup+run_store) / stiff(numba) / seg(numba) /
       vp(combined GPU prep) / gpu_engine / selector / uk / gpu_deploy。
  EXP/exp008/.venv/bin/python EXP/exp219/gpu/build_submit_nb.py
"""
import os
import sys
import json
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXP211 = os.path.join(ROOT, "EXP", "exp211")
EXP219 = os.path.join(ROOT, "EXP", "exp219")
EXP184 = os.path.join(ROOT, "EXP", "exp184")


def _load(name, path):
    sys.path.insert(0, os.path.join(ROOT, "EXP", "exp169"))
    sys.path.insert(0, EXP211)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B211 = _load("b211_bs", os.path.join(EXP211, "build_submission.py"))
B219 = _load("b219_bs", os.path.join(EXP219, "build_submission.py"))
B169 = _load("b169_bs", os.path.join(ROOT, "EXP", "exp169", "build_submission.py"))

make_nb = B211.make_nb
CELL_ENV = B211.CELL_ENV
CELL_ENGINE = B211.CELL_ENGINE
CELL_STIFF = B211.CELL_STIFF
SEG_CELL = B219.SEG_CELL             # numba cseg(fallback)
SEL_MACHINERY = B169.SEL_MACHINERY
UK_CELL = B169.UK_CELL
P = B211.P
GC = B211.GATE_CONST["decorr"]
LAM_CSEG = 0.40   # ★GPU 実現 773 CV の argmin(anchor-only & rescue-OOF とも 0.40, plateau 0.375-0.425)。
#                  numba は 0.35 だが GPU cseg(10.5511<numba 10.6820)が強く最適混合比が僅かに上昇。0.35 でも plateau 内。
PN_STIFF = 0.7
DECORR_R = 0.35

# ---- pf_variants_prep(combined build_setup, GPU 形式)source をセル化 ----
VP_SRC = open(os.path.join(EXP184, "pf_variants_prep.py")).read()
# import 行(pf_common 等)は NB では不要 → build_setup / _make_ref / _incl_deg / _build_grid のみ抽出
VP_CELL = ("# ===== combined build_setup(exp166/exp184 BIT-MATCH, GPU combined 用 ggb/w_steps)=====\n"
           "def _incl_deg(hw):\n"
           "    dZ = hw.Z.diff(); dXY = np.hypot(hw.X.diff(), hw.Y.diff())\n"
           "    return np.degrees(np.arctan2(dXY, -dZ))\n"
           "def _make_ref_vp(tvt, gr):\n"
           "    m = np.isfinite(tvt) & np.isfinite(gr); tvt, gr = tvt[m], gr[m]\n"
           "    if len(tvt) < 2: return None, None\n"
           "    o = np.argsort(tvt); tvt, gr = tvt[o], gr[o]\n"
           "    u, idx = np.unique(tvt, return_inverse=True)\n"
           "    g = np.zeros_like(u); c = np.zeros_like(u)\n"
           "    np.add.at(g, idx, gr); np.add.at(c, idx, 1.0)\n"
           "    return u, g / c\n"
           "def _grid_vp(tvt, gr, step=0.1):\n"
           "    vmin=float(tvt[0]); vmax=float(tvt[-1]); xs=np.arange(vmin, vmax+step, step)\n"
           "    return np.interp(xs, tvt, gr).astype(np.float64), vmin, step\n"
           "def build_setup_gpu(hw, n_eval, ev_X, ev_Y):\n"
           "    hw = hw.copy(); hw['incl'] = _incl_deg(hw); hor = hw.incl.values >= 85\n"
           "    il = int(np.argmax(hor)) if hor.any() else len(hw); build = hw.iloc[:il]\n"
           "    Ta, Ga = _make_ref_vp(build.TVT_input.values, build.GR.values)\n"
           "    if Ta is None or len(Ta) < 2: return dict(has_build=False)\n"
           "    ggb, vminb, stepb = _grid_vp(Ta, Ga); bx, by = build.X.values, build.Y.values\n"
           "    if len(bx) > 0:\n"
           "        d_ev = np.sqrt((ev_X[:,None]-bx[None,:])**2 + (ev_Y[:,None]-by[None,:])**2).min(axis=1)\n"
           "    else:\n"
           "        d_ev = np.full(n_eval, 1e9)\n"
           "    w_steps = np.clip(1.0 - d_ev/2400.0, 0.0, 1.0).astype(np.float64)\n"
           "    return dict(has_build=True, ggb=ggb, vminb=vminb, stepb=stepb,\n"
           "                a0b=float(Ta[0]), a1b=float(Ta[-1]), w_steps=w_steps)\n"
           "print('build_setup_gpu (combined GPU prep) OK')\n")

# ---- GPU engine cell(pf_gpu_engine source を CUDA 検出下でインライン)----
GPU_SRC = open(os.path.join(HERE, "pf_gpu_engine.py")).read()
# モジュール依存(pf_common import / sys.path)を除去し NB globals(MOM..RESAMP, TPB, cuda, xoroshiro)を使う
_g0 = GPU_SRC.index("MU_L = math.log(40.0)")
GPU_BODY = GPU_SRC[_g0:]  # 定数 + device helpers + build_momentum_engine + build_seg_engine
GPU_CELL = ("# ===== GPU PF エンジン(base/stiff/combined = exp180/184 + cseg = 新 segment kernel)=====\n"
            "# CUDA 有効時のみ build。TPB/cuda/xoroshiro/MOM..RESAMP は env セルで定義済み。\n"
            "GPU_ENGINES = None\n"
            "if HAS_CUDA:\n"
            "  try:\n"
            "    import math\n"
            + "".join("    " + ln + "\n" for ln in GPU_BODY.splitlines()) +
            "    GPU_ENGINES = dict(\n"
            "        base=build_momentum_engine('base', pn_mult=1.0, rng_seed=RNG_SEED),\n"
            "        stiff=build_momentum_engine('base', pn_mult=PN_STIFF, rng_seed=RNG_SEED),\n"
            "        combined=build_momentum_engine('combined', pn_mult=1.0, rng_seed=RNG_SEED),\n"
            "        cseg=build_seg_engine(rng_seed=RNG_SEED))\n"
            "    print('[gpu] 4 engines built (base/stiff/combined/cseg)')\n"
            "  except Exception as e:\n"
            "    import traceback; GPU_ENGINES = None\n"
            "    print(f'[gpu] engine build 失敗 -> numba fallback: {e!r}'); traceback.print_exc()\n"
            "else:\n"
            "    print('[gpu] HAS_CUDA=False -> numba CPU で PF を回す')\n")

# ---- env に GPU 定数を追加 ----
ENV_EXTRA = (
    "\n# ---- パス設定(コンペデータ)----\n"
    "INPUT_DIR = find_input_dir()\n"
    "TRAIN_DIR = os.path.join(INPUT_DIR, 'train')\n"
    "TEST_DIR  = os.path.join(INPUT_DIR, 'test')\n"
    "\n# ---- exp219 GPU 追加設定 ----\n"
    f"LAM_CSEG = {LAM_CSEG}   # anchor 内 cseg 混合比(GPU 773 CV argmin 0.40; numba は 0.35, 共に plateau)\n"
    f"PN_STIFF = {PN_STIFF}\nDECORR_R = {DECORR_R}\nRNG_SEED = 12345\nTPB = 512\n"
    f"SEL_SCALES = (3.0, 5.0, 8.0, 12.0)\n"
    f"GATE_MU, GATE_SD = {GC['mu']:.6f}, {GC['sigma']:.6f}\nRESCUE_ALPHA, GATE_TAU = {P['alpha']:.4f}, {P['tau']:.4f}\n"
    "HAS_CUDA = False\n"
    "try:\n"
    "    from numba import cuda, float32, float64\n"
    "    from numba.cuda.random import (create_xoroshiro128p_states,\n"
    "        xoroshiro128p_normal_float32, xoroshiro128p_normal_float64, xoroshiro128p_uniform_float32)\n"
    "    HAS_CUDA = bool(cuda.is_available())\n"
    "    print(f'[cuda] is_available={HAS_CUDA}')\n"
    "except Exception as e:\n"
    "    print(f'[cuda] 検出失敗 -> numba CPU: {e!r}')\n"
)

# ---- GPU deploy(precompute batched 4 arms → exp219 blend 組立)----
GPU_DEPLOY = r'''# ===== exp219 GPU deploy: 隠し井 PF 4本を batched precompute → anchor=(1-λ)·selector_decorr+λ·cseg + UK 救済 =====
REF = None; CLOUD = None; GPROF = None
def setup_globals():
    global REF, CLOUD, GPROF
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    REF, CLOUD = build_reference(files)
    GPROF = build_group_profiles(files)
    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')
setup_globals()   # UK reference/group profiles(UK_CELL)

def _combine_np(preds, liks, scale):
    w = np.exp((liks - liks.max()) / scale); w /= w.sum(); return (w[:, None] * preds).sum(0)

def gpu_precompute(preps_h, hids):
    """{wid: dict(base={s:pred}, stiff={s:pred}, comb=pred, cseg=pred)}。GPU 例外時は numba。"""
    cache = {}
    if GPU_ENGINES is not None:
        try:
            preps_b = {w: dict(preps_h[w]) for w in hids}   # combined 用 build_setup を付与
            for w in hids:
                S = preps_b[w]
                bs = build_setup_gpu(S['_hw'], S['n'], S['_evX'], S['_evY'])
                if bs.get('has_build'): S.update(bs)
            base_p = GPU_ENGINES['base']['run_batched'](preps_b, hids, n_seeds=N_SEEDS, scales=SEL_SCALES)
            stiff_p = GPU_ENGINES['stiff']['run_batched'](preps_b, hids, n_seeds=N_SEEDS, scales=SEL_SCALES)
            comb_p = GPU_ENGINES['combined']['run_batched'](preps_b, hids, n_seeds=N_SEEDS, scales=(5.0,))
            cseg_p = GPU_ENGINES['cseg']['run_batched'](preps_b, hids, n_seeds=N_SEEDS, scales=(5.0,))
            cuda.synchronize()
            for w in hids:
                cache[w] = dict(base=base_p[w], stiff=stiff_p[w], comb=comb_p[w][5.0], cseg=cseg_p[w][5.0])
            ok = all(np.isfinite(cache[w]['base'][5.0]).all() and np.isfinite(cache[w]['cseg']).all() for w in hids)
            if ok:
                print(f'[gpu] batched precompute OK: {len(hids)} 井 × 4 arm')
                return cache
            print('[gpu] 非有限検出 -> numba fallback')
        except Exception as e:
            import traceback; print(f'[gpu] batched 失敗 -> numba fallback: {e!r}'); traceback.print_exc()
    # ---- numba CPU fallback(exp219 numba NB と同一エンジン)----
    cache = {}
    for i, w in enumerate(hids):
        S = preps_h[w]
        pb, lb = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
        base = {s: combine(pb, lb, s) for s in SEL_SCALES}
        ps, ls = run_store_stiff(S, PN_STIFF, n_seeds=N_SEEDS)
        stiff = {s: combine(ps, ls, s) for s in SEL_SCALES}
        bs = build_setup(S['_hw'])
        pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
        comb = combine(pc, lc, SCALE)
        cseg = run_seg_pf(S)
        cache[w] = dict(base=base, stiff=stiff, comb=comb, cseg=cseg)
        if (i + 1) % 50 == 0: print(f'  numba PF {i+1}/{len(hids)}')
    return cache

def exp219_blend(wid, hw, tw, S, c):
    """cache c(4 arm)から exp219 winner blend を組む(numba pf_predict と同一式)。"""
    beam_ev = run_beam_ensemble(hw, tw)[S['ev_index']]
    pers = S['last_tvt']
    code, variant = selector_well_code(hw); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    key = float(round(scale_v))
    base_s = c['base'].get(key, c['base'][5.0]); stiff_s = c['stiff'].get(key, c['stiff'][5.0])
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    selector_decorr = (1.0 - hold_w) * ((1.0 - beam_w) * base_dc_s + beam_w * beam_ev) + hold_w * pers
    anchor = (1.0 - LAM_CSEG) * selector_decorr + LAM_CSEG * c['cseg']
    p_decorr = (1.0 - DECORR_R) * c['base'][5.0] + DECORR_R * c['stiff'][5.0]
    dis = float(np.sqrt(np.mean((p_decorr - c['comb']) ** 2)))
    z = (dis - GATE_MU) / GATE_SD; g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    blend = anchor
    if g_r > 0.0 and REF is not None:
        try:
            p_uk = uk_eval(hw, tw, wid, S['ev_index'], REF, CLOUD, GPROF)
            if p_uk is not None: blend = (1.0 - g_r) * anchor + g_r * p_uk
        except Exception as e:
            print('  UK rescue failed', wid, repr(e))
    return blend

# ---- submission 生成(可視井=物理 / 隠し井=exp219 GPU blend)----
hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))
test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
sample = pd.read_csv(os.path.join(INPUT_DIR, 'sample_submission.csv'))
sp = sample['id'].str.rsplit('_', n=1); sample['well'] = sp.str[0]; sample['row_idx'] = sp.str[1].astype(int)
train_wids = set(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
if 'TEST_LIMIT' in dir() and TEST_LIMIT: test_wells = test_wells[:TEST_LIMIT]
if 'FORCE_HIDDEN' in dir() and FORCE_HIDDEN: train_wids = set()
print(f'test wells={len(test_wells)}  rows={len(sample)}')

hw_cache = {}; tw_cache = {}; phys = {}; preps_h = {}
for wid in test_wells:
    hw_te, tw_te = load_well(wid, TEST_DIR); hw_cache[wid] = hw_te; tw_cache[wid] = tw_te
    if wid in train_wids:
        try:
            hw_tr, tw_tr = load_well(wid, TRAIN_DIR); p = tvt_from_contacts(hw_tr, tw_tr)
            if len(p) == len(hw_te) and np.isfinite(p).all(): phys[wid] = p
        except Exception: pass
    if wid not in phys:
        S = prep_well(hw_te, tw_te)
        if S is not None:
            ev = hw_te[hw_te['TVT_input'].isna()]
            S['_hw'] = hw_te; S['_evX'] = ev['X'].values; S['_evY'] = ev['Y'].values
            preps_h[wid] = S

hids = list(preps_h.keys())
t0 = time.time(); cache = gpu_precompute(preps_h, hids)
print(f'PF precompute {len(cache)} 井  {time.time()-t0:.0f}s')
blends = {}
for i, wid in enumerate(hids):
    try:
        blends[wid] = exp219_blend(wid, hw_cache[wid], tw_cache[wid], preps_h[wid], cache[wid])
    except Exception as e:
        blends[wid] = np.full(preps_h[wid]['n'], preps_h[wid]['last_tvt']); print('  blend fail', wid, repr(e))
    if (i + 1) % 100 == 0: print(f'  blend {i+1}/{len(hids)}')

out = {}
for wid in test_wells:
    hw_te = hw_cache[wid]; full = hw_te['TVT_input'].values.astype(float).copy()
    if wid in phys: full = phys[wid].copy()
    elif wid in blends: full[preps_h[wid]['ev_index']] = blends[wid]
    else:
        kn = hw_te['TVT_input'].dropna(); fill = float(kn.iloc[-1]) if len(kn) else 0.0
        full = hw_te['TVT_input'].fillna(fill).values.astype(float)
    out[wid] = np.where(np.isfinite(full), full, 0.0)

rows = []
for _, r in sample.iterrows():
    wid = r['well']; ridx = int(r['row_idx'])
    rows.append((r['id'], float(out[wid][ridx]) if (wid in out and ridx < len(out[wid])) else 0.0))
sub = pd.DataFrame(rows, columns=['id', 'tvt']); sub.to_csv('submission.csv', index=False)
assert len(sub) == len(sample) and np.isfinite(sub['tvt'].values).all(), 'submission 異常'
eng_used = 'GPU batched' if GPU_ENGINES is not None else 'numba CPU'
print(f'\nDONE: submission.csv {len(sub)} 行(全有限)。隠し井={len(blends)} 物理井={len(phys)} engine={eng_used}  {time.time()-t0:.0f}s')
print(sub.head())
'''


def md_cell():
    return (
        "# ROGII Wellbore — 提出: **exp219 GPU** = exp219 winner(cseg anchor blend)を PF系統 GPU 化\n\n"
        "exp219 winner `anchor=(1−0.35)·selector_decorr + 0.35·cseg` + 崩壊井 UK 救済(numba honest 773 CV **9.3519**, "
        "exp211 winner 9.5710 → −0.219)を、**PF 4本(base/stiff/combined/cseg)を numba.cuda batched**(exp180/184 + 新 cseg kernel, "
        "128 seed/512 粒子, xoroshiro128p f32)で deploy。blend 機構は numba 版と完全同一・**PF エンジンだけ GPU 化**。\n\n"
        "★RNG が xoroshiro128p ゆえ CV は numba から ~+0.09 シフト(exp186, GPU 化自体はスコア非影響)。λ は "
        "`submission_exp219_gpu_cv_nb.ipynb` で GPU 実現 773 CV を測り確認。\n\n"
        "## アタッチが必要な外部データセット\n"
        "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
        "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/` | **必須**(自動マウント) |\n"
        "| 外部モデル/コード | — | **不要**(PF/GPU/UK すべてインライン) |\n\n"
        "- **Accelerator**: **GPU T4 x2**(CUDA)。無ければ numba CPU に全面フォールバック(必ず有限 submission)。\n"
        "- **Internet**: Off 可 ・ **出力**: `submission.csv`。**コスト**: 隠し井 PF 4本 batched ≈ 数分(exp181: 128seed=4分/1本)。\n"
        "- gate 定数(exp211/exp219 と同一): MU=%.6f SD=%.6f α=%s τ=%s。λ=%.2f。\n" % (GC['mu'], GC['sigma'], P['alpha'], P['tau'], LAM_CSEG)
    )


def main():
    cells = [CELL_ENV + ENV_EXTRA, CELL_ENGINE, CELL_STIFF, SEG_CELL, VP_CELL,
             GPU_CELL, SEL_MACHINERY, UK_CELL, GPU_DEPLOY]
    nb = make_nb(md_cell(), cells)
    nb["metadata"]["accelerator"] = "GPU"
    path = os.path.join(HERE, "submission_exp219_gpu_cseg_anchor_nb.ipynb")
    json.dump(nb, open(path, "w"), ensure_ascii=False, indent=1)
    print("wrote", path, "cells:", len(nb["cells"]))


if __name__ == "__main__":
    main()
