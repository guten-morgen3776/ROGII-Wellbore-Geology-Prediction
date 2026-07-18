"""exp254 — GPU K=259(full249 249 + e221系10)の **提出NB** と **K=259 学習NB** を生成。

背景: sweep(NB-B)は全 K のモデルを一旦保存後、上位2つ(K=25/K=60)だけ残して **K=259 モデルを削除**した。
K=259 提出には ①K=259 モデルの再生成 ②GPU deploy でその特徴を再現、が要る。

出力2本:
  A. train_k259_cpu_nb.ipynb  … CPU/~30分。NB-A の `e221_feats_gpu.parquet` + `Xy.parquet` から
     259特徴 5fold LGB を学習・保存(fold{1..5}.txt + feature_columns.json)。メモリ節約(NB-B と同型)。
     → データセット `rogii-exp254-k259-lgb5fold` として上げる。
  B. submission_exp254_gpu_k259_nb.ipynb … GPU。exp219/gpu の GPU PF エンジンで **test 井**の
     e221系10特徴を生成(NB-A と同一式・narrow uk/k16)+ full249 の 249特徴を online build +
     K=259 5fold LGB で drift 予測 → submission.csv。deploy PF が GPU なので exp250 の 3-4h → 短縮。

★train/test 整合の要点:
  - 特徴式は **NB-A(build_sweep_nb FEATBUILD)と厳密同一**。特に **LAM_CSEG=0.35**(exp219/gpu の deploy 既定 0.40 ではない)。
  - uk/k16 は **narrow**(gate 発火井のみ)。`f221=(1-g)·anchor+g·k16` は g=0 で救済項が恒等的に消えるので、
    NB-A(全井 precompute uk/k16)と数学的に一致([[exp250]] で実証済)。
  - GPU は numba から CV が ~+0.09 シフト([[exp186]] RNG)。**モデルは GPU-PF 特徴で学習**(NB-A 出力)し、
    **deploy も GPU-PF**なので分布整合。

  EXP/exp008/.venv/bin/python EXP/exp254/build_gpu_k259_nb.py
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GPU_DIR = os.path.join(ROOT, "EXP", "exp219", "gpu")
for p in ["EXP/exp166", "EXP/exp169", "EXP/exp184", "EXP/exp211", "EXP/exp219", "EXP/exp221"]:
    sys.path.insert(0, os.path.join(ROOT, p))

_sb = importlib.util.spec_from_file_location("b219gpu_submit", os.path.join(GPU_DIR, "build_submit_nb.py"))
BS = importlib.util.module_from_spec(_sb); _sb.loader.exec_module(BS)
_s2 = importlib.util.spec_from_file_location("b248_build", os.path.join(ROOT, "EXP", "exp248", "build_submission_nb.py"))
B248 = importlib.util.module_from_spec(_s2); _s2.loader.exec_module(B248)
K16_CELL = B248.K16_CELL          # exp221 の exp195 rescue(exp248 経由)

KEEP = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "winner211_d",
        "combined_d", "stiff_d", "f221_gate", "f221_level", "anchor_level"]   # = exp250 / K=259 の e221系10


# ======================================================================== A. 学習 NB(CPU)
TRAIN_CONFIG = r'''# ===== 🗂️ パス設定(K=259 学習, CPU)=====
import os, json, gc, time
import numpy as np, pandas as pd
XY_PATH    = '/kaggle/input/rogii-full249-xy/Xy.parquet'                          # exp242(773井 249特徴 + target/well/id)
FEATS_PATH = '/kaggle/input/rogii-exp254-e221-feats-gpu/e221_feats_gpu.parquet'   # ★NB-A(GPU)の出力
OUT_DIR    = 'models_k259'
for _n,_p in [('XY_PATH',XY_PATH),('FEATS_PATH',FEATS_PATH)]:
    print(f"{'OK ' if os.path.exists(_p) else '⚠ MISSING'} {_n:11s} {_p}")
def _ram():
    import psutil; return psutil.Process(os.getpid()).memory_info().rss/1e9
def ram(t=''):
    try: print(f'  [RAM] {_ram():5.2f} GB  {t}',flush=True)
    except Exception: pass
'''

TRAIN_CELL = r'''# ===== full249 249 + e221系10 = 259特徴 で 5fold LGB を学習・保存 =====
# メモリ節約(NB-B と同型): merge を使わず pyarrow 列チャンク読み → X を単一 numpy → fold スライス都度 del。
import pyarrow.parquet as pq, lightgbm as lgb
from sklearn.model_selection import GroupKFold

KEEP = ['f221_d','f221_anchor_d','sel_dc_d','cseg_d','winner211_d',
        'combined_d','stiff_d','f221_gate','f221_level','anchor_level']
_names = pq.ParquetFile(XY_PATH).schema_arrow.names
base_feats = [c for c in _names if c not in ('target','well','id')]
assert len(base_feats)==249, len(base_feats)
FEATS = base_feats + KEEP

_meta = pq.read_table(XY_PATH, columns=['target','well','id'])
ids = np.asarray(_meta['id'].to_pylist(),dtype=object).astype(str)
y   = _meta['target'].to_numpy().astype(np.float32)
well= np.asarray(_meta['well'].to_pylist(),dtype=object).astype(str)
del _meta; gc.collect(); ram('meta')

E = pd.read_parquet(FEATS_PATH).set_index('id').reindex(ids)
assert E.notna().all().all(), f'e221特徴に欠損: {int(E.isna().any(axis=1).sum())}'
X = np.empty((len(ids), len(FEATS)), np.float32)
CH=32
for s in range(0,len(base_feats),CH):
    cols=base_feats[s:s+CH]; tb=pq.read_table(XY_PATH,columns=cols)
    for j,c in enumerate(cols): X[:,s+j]=tb[c].to_numpy().astype(np.float32,copy=False)
    del tb; gc.collect()
for j,c in enumerate(KEEP): X[:,249+j]=E[c].to_numpy(np.float32)
del E; gc.collect(); X[~np.isfinite(X)]=np.nan; ram(f'X {X.shape}')

BASE_PARAMS = dict(objective='regression', metric='rmse', learning_rate=0.02, n_estimators=8000,
                   num_leaves=127, min_child_samples=80, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0, max_bin=256, n_jobs=-1, verbosity=-1)
def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))

os.makedirs(OUT_DIR, exist_ok=True)
oof=np.full(len(y),np.nan,np.float32); iters=[]
for fold,(tr,va) in enumerate(GroupKFold(n_splits=5).split(X,y,well),1):
    xtr=X[tr]; xva=X[va]
    m=lgb.LGBMRegressor(random_state=42+fold, **BASE_PARAMS)
    m.fit(xtr,y[tr],eval_set=[(xva,y[va])],eval_metric='rmse',
          callbacks=[lgb.early_stopping(200,verbose=False)])
    oof[va]=m.predict(xva,num_iteration=m.best_iteration_).astype(np.float32)
    iters.append(int(m.best_iteration_ or 0))
    m.booster_.save_model(os.path.join(OUT_DIR,f'fold{fold}.txt'),num_iteration=m.best_iteration_)
    del xtr,xva,m; gc.collect(); print(f'  fold{fold} iters={iters[-1]}',flush=True); ram(f'fold{fold}')
r=rmse(y,oof)
print(f'\n★ K=259 OOF rmse={r:.6f}  (NB-B sweep K=259 = 7.6726 参照, GPU RNG で ±0.09)')
json.dump(FEATS, open(os.path.join(OUT_DIR,'feature_columns.json'),'w'), indent=1)
json.dump({'recipe':'exp254 GPU-PF K=259: full249 249 + e221系10','n_features':259,
           'cv_rmse':r,'best_iterations':iters,'lam_cseg_feat':0.35,'lgb_params':BASE_PARAMS,
           'note':'PF系は GPU 由来(NB-A e221_feats_gpu.parquet)。uk/exp195 は既存 leak-free。'},
          open(os.path.join(OUT_DIR,'manifest.json'),'w'), indent=1, ensure_ascii=False)
print(f'[saved] {OUT_DIR}/  → データセット rogii-exp254-k259-lgb5fold として上げる')
'''

MD_TRAIN = (
    "# exp254 — **K=259 学習NB(CPU)**: full249 249 + e221系10 の 5fold LGB を学習・保存\n\n"
    "sweep(NB-B)が K=259 モデルを削除したため再生成する。NB-A(GPU)の `e221_feats_gpu.parquet` と\n"
    "`Xy.parquet` から 259特徴で学習 → `models_k259/`(`fold{1..5}.txt` + `feature_columns.json`)。\n\n"
    "**Accelerator: なし(CPU)** / Internet: Off / ~30分。メモリ節約済(pyarrow 列チャンク, [[exp254]] の OOM 対策と同じ)。\n\n"
    "| アタッチ | パス |\n|---|---|\n"
    "| full249 Xy | `/kaggle/input/rogii-full249-xy/Xy.parquet` |\n"
    "| e221特徴(NB-A 出力)| `/kaggle/input/rogii-exp254-e221-feats-gpu/e221_feats_gpu.parquet` |\n\n"
    "→ 出力 `models_k259/` をデータセット **`rogii-exp254-k259-lgb5fold`** として上げ、提出NB から使う。\n"
)


# ======================================================================== B. 提出 NB(GPU)
SUB_CONFIG = r'''# ===== 🗂️ パス設定(GPU K=259 提出)— ★ここだけ直せば全て済む =====
import os, json
COMP_DIR    = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'   # コンペデータ(train/ test/ sample_submission.csv)
FULL249_DIR = '/kaggle/input/rogii-public-train19-lgb5fold-assets'             # yiyu full249: source.py + feature_columns.json
K259_DIR    = '/kaggle/input/rogii-exp254-k259-lgb5fold/models_k259'           # ★K=259 学習NB の出力(fold{1..5}.txt + feature_columns.json)
for _n,_p in [('COMP_DIR',COMP_DIR),('FULL249_DIR',FULL249_DIR),('K259_DIR',K259_DIR)]:
    print(f"{'OK ' if os.path.exists(_p) else '⚠ MISSING'} {_n:12s} {_p}")
def find_input_dir():
    return COMP_DIR
'''

# gpu_precompute(test 4arm) は exp219/gpu の GPU_DEPLOY 冒頭を再利用。ここでは
# exp219_blend を **gpu_pf_arms(NB-A と同一式で e221系10 を返す narrow 版)** に差し替える。
GPU_ARMS_DEPLOY = '''# ===== GPU deploy: test 井の PF 4本を batched precompute → e221系10特徴(NB-A と同一式) =====
LAM_CSEG_FEAT = 0.35   # ★NB-A(学習)と同一。exp219/gpu deploy 既定 0.40 では **ない**(train/test 不整合になる)
REF = None; CLOUD = None; GPROF = None
def setup_globals():
    global REF, CLOUD, GPROF, K16_FIELD, K16_KAPPA
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    REF, CLOUD = build_reference(files); GPROF = build_group_profiles(files)
    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')
    K16_FIELD, K16_KAPPA = k16_build_field_kappa(files)      # 発火井の f221 救済(exp195)に必要
    print(f'  [k16] field wells={0 if K16_FIELD is None else len(K16_FIELD)}  kappa={K16_KAPPA}')

def gpu_precompute(preps_h, hids):
    """{wid: dict(base={s:pred}, stiff={s:pred}, comb=pred, cseg=pred)}。GPU 例外時は numba(exp219 gpu 同一)。"""
    cache = {}
    if GPU_ENGINES is not None:
        try:
            preps_b = {w: dict(preps_h[w]) for w in hids}
            for w in hids:
                S = preps_b[w]; bs = build_setup_gpu(S['_hw'], S['n'], S['_evX'], S['_evY'])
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
                print(f'[gpu] batched precompute OK: {len(hids)} 井 × 4 arm'); return cache
            print('[gpu] 非有限検出 -> numba fallback')
        except Exception as e:
            import traceback; print(f'[gpu] batched 失敗 -> numba fallback: {e!r}'); traceback.print_exc()
    cache = {}
    for i, w in enumerate(hids):
        S = preps_h[w]
        pb, lb = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
        base = {s: combine(pb, lb, s) for s in SEL_SCALES}
        ps, ls = run_store_stiff(S, PN_STIFF, n_seeds=N_SEEDS)
        stiff = {s: combine(ps, ls, s) for s in SEL_SCALES}
        bs = build_setup(S['_hw'])
        pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
        cache[w] = dict(base=base, stiff=stiff, comb=combine(pc, lc, SCALE), cseg=run_seg_pf(S))
        if (i + 1) % 50 == 0: print(f'  numba PF {i+1}/{len(hids)}')
    return cache

def gpu_pf_arms(wid, hw, tw, S, c):
    """★NB-A(build_sweep_nb FEATBUILD)と厳密同一式で e221系10特徴を返す(narrow uk/k16)。返り値は drift 空間。"""
    ev = S['ev_index']; lt = float(S['last_tvt']); n = S['n']
    base, stiff = c['base'], c['stiff']
    p_comb = np.asarray(c['comb'], float); cseg = np.asarray(c['cseg'], float)
    beam_ev = run_beam_ensemble(hw, tw)[ev]
    pers = S['last_known']
    code, variant = selector_well_code(hw); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    base_s = base.get(scale_v, base[5.0]); stiff_s = stiff.get(scale_v, stiff[5.0])
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    sel_dc = np.asarray((1.0 - hold_w) * ((1.0 - beam_w) * base_dc_s + beam_w * beam_ev) + hold_w * pers, float)
    anchor = (1.0 - LAM_CSEG_FEAT) * sel_dc + LAM_CSEG_FEAT * cseg
    p_decorr = (1.0 - DECORR_R) * base[5.0] + DECORR_R * stiff[5.0]
    dis = float(np.sqrt(np.mean((p_decorr - p_comb) ** 2)))
    z = (dis - GATE_MU) / GATE_SD
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    d = lambda a: np.asarray(a, float) - lt
    sel_dc_d = d(sel_dc); anchor_d = d(anchor)
    # ---- narrow uk/k16: g=0 なら救済項が消えるので発火井のみ計算(NB-A の全井 precompute と数学的に一致)----
    f221_d = anchor_d.copy(); winner211_d = sel_dc_d.copy()
    if g_r > 0.0:
        try:
            p_uk = uk_eval(hw, tw, wid, ev, REF, CLOUD, GPROF)
            if p_uk is not None and len(np.asarray(p_uk)) == len(ev):
                winner211_d = (1.0 - g_r) * sel_dc_d + g_r * (np.asarray(p_uk, float) - lt)
        except Exception as e:
            print('  uk_eval failed', wid, repr(e))
        try:
            if K16_FIELD is not None:
                p_k16 = k16_eval(hw, ev)
                if p_k16 is not None and len(np.asarray(p_k16)) == len(ev):
                    f221_d = (1.0 - g_r) * anchor_d + g_r * (np.asarray(p_k16, float) - lt)
        except Exception as e:
            print('  k16_eval failed', wid, repr(e))
    return dict(ev=ev, f221_d=f221_d, f221_anchor_d=anchor_d, sel_dc_d=sel_dc_d, cseg_d=d(cseg),
                winner211_d=winner211_d, combined_d=d(p_comb), stiff_d=d(stiff[5.0]), gate=float(g_r))
'''

FULL249_SUB = B248.FULL249_CELL          # test の 249特徴 online build(exp243/exp250 と同一)

ASSEMBLE_SUB = r'''# ===== test 井の PF 4本 → e221系10特徴 → 259特徴 → K=259 5fold LGB → submission.csv =====
import lightgbm as lgb
TRAIN_DIR = os.path.join(COMP_DIR, 'train'); TEST_DIR = os.path.join(COMP_DIR, 'test')
setup_globals()      # UK 参照 + k16 field/κ

hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))
test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
HWc={}; TWc={}; preps_h={}
for wid in test_wells:
    hw_te, tw_te = load_well(wid, TEST_DIR)
    S = prep_well(hw_te, tw_te)
    if S is None: continue
    ev = hw_te[hw_te['TVT_input'].isna()]
    S['_hw']=hw_te; S['_evX']=ev['X'].values; S['_evY']=ev['Y'].values
    HWc[wid]=hw_te; TWc[wid]=tw_te; preps_h[wid]=S
hids=list(preps_h.keys()); print(f'test wells={len(test_wells)}  PF井={len(hids)}')

_t0=time.time(); cache = gpu_precompute(preps_h, hids)
print(f'PF precompute {len(cache)} 井  {time.time()-_t0:.0f}s')

recs=[]; n_fire=0
for wi,wid in enumerate(hids):
    A = gpu_pf_arms(wid, HWc[wid], TWc[wid], preps_h[wid], cache[wid])
    ev=A['ev']; nn=len(ev); f221=A['f221_d']; anchor=A['f221_anchor_d']
    if A['gate']>0: n_fire+=1
    recs.append(pd.DataFrame({
        'id':[f'{wid}_{int(i)}' for i in ev],
        'f221_d':f221,'f221_anchor_d':anchor,'sel_dc_d':A['sel_dc_d'],'cseg_d':A['cseg_d'],
        'winner211_d':A['winner211_d'],'combined_d':A['combined_d'],'stiff_d':A['stiff_d'],
        'f221_gate':np.full(nn,A['gate']),'f221_level':np.full(nn,f221.mean()),'anchor_level':np.full(nn,anchor.mean()),
    }))
    if (wi+1)%20==0: print(f'  arms {wi+1}/{len(hids)}  {time.time()-_t0:.0f}s (gate発火={n_fire})',flush=True)
E = pd.concat(recs, ignore_index=True)
print(f'[e221 feats] {E.shape}  gate発火={n_fire}/{len(hids)} ({n_fire/max(len(hids),1):.1%}, 学習時 8%)')

work = df_test.merge(E, on='id', how='left')
assert len(work)==len(df_test)
_miss=work['f221_d'].isna().sum(); print(f'[merge] {work.shape}  arms欠損={_miss} ({_miss/len(work):.2%}) ※0%が正常')

FEATS = json.load(open(os.path.join(K259_DIR,'feature_columns.json')))
assert len(FEATS)==259, len(FEATS)
for _c in ['uk_d','exp195_d','uk_level','exp195_level']:
    assert _c not in FEATS, f'生UK族 {_c} が K259 特徴に混入(exp250 で public 毒と実証済)'
X = work[FEATS].replace([np.inf,-np.inf],np.nan).astype(np.float32)
boosters=[lgb.Booster(model_file=os.path.join(K259_DIR,f'fold{k}.txt')) for k in range(1,6)]
# ★train_k259_cpu_nb は numpy で学習=特徴名が Column_0.. の汎用名。b.feature_name() では並べ替えられない。
#   X は既に FEATS 順(= 学習時の列順 base_feats + KEEP = feature_columns.json)なので numpy をそのまま渡す。
for b in boosters:
    assert b.num_feature()==len(FEATS)==259, (b.num_feature(), len(FEATS))
_Xnp = X.to_numpy(np.float32)
drift=np.mean([b.predict(_Xnp) for b in boosters],axis=0)
tvt=work['last_tvt'].to_numpy(float)+drift
print(f'[K259] drift mean/std={drift.mean():+.3f}/{drift.std():.3f}  tvt mean/std={tvt.mean():.1f}/{tvt.std():.1f}')

pred_map=dict(zip(work['id'].astype(str).values, tvt))
sample=pd.read_csv(os.path.join(COMP_DIR,'sample_submission.csv'))
well_lt=work.groupby(work['id'].str[:8])['last_tvt'].first().to_dict()
vals=[]
for i in sample['id'].astype(str).values:
    v=pred_map.get(i)
    if v is None or not np.isfinite(v): v=well_lt.get(i[:8],0.0)
    vals.append(float(v))
sub=pd.DataFrame({'id':sample['id'].values,'tvt':vals}); sub.to_csv('submission.csv',index=False)
assert sub['tvt'].notna().all() and np.isfinite(sub['tvt'].values).all(),'NaN/inf in submission!'
print(f'\nDONE: {len(sub)} rows  {time.time()-_t0:.0f}s'); print(sub.head())
'''

MD_SUB = (
    "# ROGII Wellbore — 提出: **exp254 GPU K=259** = full249(249) + e221系10 = 259特徴 5fold LGB(PF系=GPU)\n\n"
    "honest 773 CV(GPU-PF)= **7.6726**([[exp244]] full249 249 の 7.9231 から −0.25, 過半数の井で改善・bootstrap 有意)。\n"
    "参考: CPU-PF 版 [[exp250]] は同 259特徴で **LB 7.048**(full249 raw 7.093 に転移)。\n\n"
    "## 構成\n\n"
    "```text\n"
    "test 井の PF 4本(base/stiff/combined/cseg)を **GPU batched** で precompute … exp219/gpu, 隠し井 ≈数分\n"
    " + e221系10特徴を組む(NB-A と同一式・narrow uk/k16)\n"
    " + full249 の 249特徴を online build(is_train=False)\n"
    " = 259特徴 -> K=259 5fold LGB(drift回帰) -> TVT = last_tvt + mean(5fold drift)\n"
    "```\n\n"
    "★**PF が GPU なので [[exp250]] の deploy(CPU-PF 3-4h)より大幅に速い**(exp219/gpu: numba 4 PF ≈6h → GPU ≈20分)。\n"
    "★**train/test 整合**: 特徴式は NB-A(学習)と厳密同一、特に `LAM_CSEG_FEAT=0.35`(exp219/gpu deploy 既定 0.40 ではない)。\n"
    "uk/k16 は narrow(gate 発火井のみ)= `f221=(1-g)·anchor+g·k16` が g=0 で消えるので NB-A と数学的に一致([[exp250]] 実証)。\n\n"
    "## 🗂️ アタッチ\n\n"
    "| データセット | パス | 要否 |\n|---|---|---|\n"
    "| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須(自動)|\n"
    "| yiyu full249 assets | `/kaggle/input/rogii-public-train19-lgb5fold-assets` | 必須(source.py + feature_columns.json。booster 不要)|\n"
    "| ★K=259 models | `/kaggle/input/rogii-exp254-k259-lgb5fold/models_k259` | 必須(**train_k259_cpu_nb.ipynb** の出力)|\n\n"
    "**Accelerator: GPU T4x2** / Internet: Off / 出力 `submission.csv`\n\n"
    "⚠ 実行時間: full249 特徴 build ≈4h(200井, [[exp248]] 実測)+ GPU PF(隠し井 ≈数分)。9h 内。\n"
    "⚠ GPU 例外時は numba CPU に自動フォールバック(engine は exp219 numba と同一)。健全性: `base pooled≈10.81`(exp181)。\n"
)


def make_nb(md, cells): return BS.make_nb(md, cells)


def main():
    # ---- 共通: env(LAM_CSEG を 0.35 に上書き = NB-A と整合 + find_input_dir を CONFIG 集約)----
    env = BS.CELL_ENV + BS.ENV_EXTRA.replace(f"LAM_CSEG = {BS.LAM_CSEG}", "LAM_CSEG = 0.35")
    env = B248.patch_env_paths(env)   # find_input_dir 本体のみ return COMP_DIR に(load_well 等は保持)
    assert "LAM_CSEG = 0.35" in env and f"LAM_CSEG = {BS.LAM_CSEG}\n" not in env, "LAM_CSEG 上書き失敗"
    assert "def load_well" in env and "def tvt_from_contacts" in env, "env から load_well/tvt_from_contacts が消えた"

    # ---- A: 学習 NB(CPU)----
    nb_train = make_nb(MD_TRAIN, [TRAIN_CONFIG, TRAIN_CELL])

    # ---- B: 提出 NB(GPU)----
    # UK_CELL の直後に K16_CELL を挿す(発火井 rescue に exp195 も要る)
    uk_plus_k16 = BS.UK_CELL + "\n\n" + K16_CELL
    cells_sub = [SUB_CONFIG, env, BS.CELL_ENGINE, BS.CELL_STIFF, BS.SEG_CELL, BS.VP_CELL,
                 BS.GPU_CELL, BS.SEL_MACHINERY, uk_plus_k16, GPU_ARMS_DEPLOY,
                 FULL249_SUB.replace("E221_DIR", "K259_DIR"), ASSEMBLE_SUB]
    nb_sub = make_nb(MD_SUB, cells_sub)

    # ---- ガード ----
    for c in ("'uk_d':", "'exp195_d':", "'uk_level':", "'exp195_level':"):
        assert c not in ASSEMBLE_SUB, f"生UK族 {c} が提出の特徴に混入"
    assert "LAM_CSEG_FEAT = 0.35" in GPU_ARMS_DEPLOY
    assert "def gpu_pf_arms" in GPU_ARMS_DEPLOY and "k16_build_field_kappa(files)" in GPU_ARMS_DEPLOY
    for nm, cells in [("train", [TRAIN_CONFIG, TRAIN_CELL]), ("sub", cells_sub)]:
        probs = B248.check_imports(cells)
        assert not probs, f"[{nm}] import: {probs}"
        stray = [ln.strip() for ln in "\n".join(cells[1:]).splitlines()
                 if "/kaggle/input" in ln and not ln.strip().startswith("#")]
        assert not stray, f"[{nm}] stray path: {stray[:3]}"
    print("[ok] import / パス集約 / 生UK族除外 / LAM_CSEG=0.35")

    for path, nb in [("train_k259_cpu_nb.ipynb", nb_train), ("submission_exp254_gpu_k259_nb.ipynb", nb_sub)]:
        out = os.path.join(HERE, path)
        json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
        print(f"[saved] {out}  cells={len(nb['cells'])}")


if __name__ == "__main__":
    main()
