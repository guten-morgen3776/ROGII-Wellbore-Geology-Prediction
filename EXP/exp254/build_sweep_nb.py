"""exp254 — e221系 PF 特徴を **GPU 版**で再生成 → 重要度算出 → **特徴量削減 sweep** する Kaggle NB を生成。

> ユーザ依頼: exp250 は特徴量生成が遅すぎる(PF 3-4h)ので **e221系の PF 特徴を全て GPU 高速化版
> ([[exp219]]/gpu)に差し替え**、その上で **重要度を算出し特徴量削減を sweep** する。Kaggle 実行なので ipynb 出力。

## 設計

1. **PF系(base/stiff/combined/cseg)を GPU batched で 773 train 井分 precompute**([[exp219]]/gpu の
   `pf_gpu_engine.py` + `cv_precompute` を verbatim 再利用)。**実測 773井 = 1039s ≈ 17分**(numba なら ~6h)。
2. **uk / exp195(k16) は GPU 化せず既存の leak-free 成果物を使う**(`make_asset.py` → `uk_k16_drift.npz`)。
   理由: ①PF ではない ②exp219/gpu の CV harness UK(fold 除外)は **deploy より弱い**と README が明記
   ③既存 uk は per-well LOO = deploy 相当。→ **PF だけ engine 差替**が deploy 整合かつ最速。
3. **full249 の 249特徴は再生成しない**(Kaggle で 773 井 build は ~16h で不可能)。
   [[exp242]] の `Xy.parquet` をデータセットとして上げて読む。
4. 259特徴(249 + e221系10)で **5fold LGB → gain 重要度 → 上位 K sweep**([[exp244]] と同型。
   exp244 は full249 で **K≈40-60 が CV 最良(7.832, K=249 の 7.877 から −0.045)** = 剪定は効く)。

## ★特徴セットは exp250 の 10列(生UK族は入れない)

[[exp250]] で **生の `uk_d`/`exp195_d` は public 毒**と実証済(入れると LB 7.048→7.727、gap −0.66→+0.39)。
**CV ベースの sweep は「CV が強い特徴」を選ぶので、候補に入れれば必ず再選択されてしまう**
(生UK族は e221 の CV 利得の 69% を稼いでいた)。→ **候補プールから最初から除外**する。
gate 越し 8% の `f221_d`/`winner211_d` は無害と実証済なので残す。

  EXP/exp008/.venv/bin/python EXP/exp254/build_sweep_nb.py
出力: sweep_exp254_gpu_e221_nb.ipynb
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GPU_DIR = os.path.join(ROOT, "EXP", "exp219", "gpu")
for p in ["EXP/exp166", "EXP/exp169", "EXP/exp184", "EXP/exp211", "EXP/exp219"]:
    sys.path.insert(0, os.path.join(ROOT, p))

_s = importlib.util.spec_from_file_location("b219gpu_submit", os.path.join(GPU_DIR, "build_submit_nb.py"))
BS = importlib.util.module_from_spec(_s)
_s.loader.exec_module(BS)

KEEP = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "winner211_d",
        "combined_d", "stiff_d", "f221_gate", "f221_level", "anchor_level"]   # = exp250 の 10列


# =============================================================== CONFIG
CONFIG_A = r'''# ===== 🗂️ パス設定(NB-A: GPU 特徴生成)— ★ここだけ直せば全て済む =====
import os, json
COMP_DIR   = '/kaggle/input/competitions/rogii-wellbore-geology-prediction'   # コンペデータ(train/)
UKK16_PATH = '/kaggle/input/rogii-exp254-uk-k16-drift/uk_k16_drift.npz'       # exp254 make_asset.py の出力(~36MB)

for _n, _p in [('COMP_DIR', COMP_DIR), ('UKK16_PATH', UKK16_PATH)]:
    print(f"{'OK ' if os.path.exists(_p) else '⚠ MISSING'} {_n:11s} {_p}")

def find_input_dir():
    return COMP_DIR

LAM_CSEG_FEAT = 0.35   # ★anchor の cseg 混合比。exp250(LB7.048)の特徴定義に合わせ 0.35。
                       #   参考: exp219/gpu の GPU 実現 CV の argmin は 0.40(plateau 0.375-0.425)。
CV_LIMIT = 0           # >0 で先頭 N 井のみ(smoke)。本番 0 = 773 全井
'''


CONFIG_B = r'''# ===== 🗂️ パス設定(NB-B: 重要度 + K sweep)— ★ここだけ直せば全て済む =====
import os, json, gc, time
import numpy as np, pandas as pd
XY_PATH    = '/kaggle/input/rogii-full249-xy/Xy.parquet'                  # exp242 の 773井 249特徴 + target/well/id(~3GB)
FEATS_PATH = '/kaggle/input/rogii-exp254-e221-feats-gpu/e221_feats_gpu.parquet'  # ★NB-A の出力(~150MB)

for _n, _p in [('XY_PATH', XY_PATH), ('FEATS_PATH', FEATS_PATH)]:
    print(f"{'OK ' if os.path.exists(_p) else '⚠ MISSING'} {_n:11s} {_p}")

K_LIST = [259, 200, 160, 120, 90, 60, 40, 25]   # 重要度 gain 上位 K の sweep

def _ram():
    import psutil, os as _o
    return psutil.Process(_o.getpid()).memory_info().rss / 1e9
def ram(tag=''):
    try: print(f'  [RAM] {_ram():5.2f} GB  {tag}', flush=True)
    except Exception: pass
ram('start')
'''


# =============================================================== 特徴生成(GPU PF + 既存 uk/k16)
FEATBUILD_CELL = r'''# ===== 773 train 井: GPU で PF 4本 precompute → e221系 level特徴10(drift 空間)=====
import glob, time
import numpy as np, pandas as pd

TRAIN_DIR = os.path.join(COMP_DIR, 'train')

def _combine_np(preds, liks, scale):
    w = np.exp((liks - liks.max()) / scale); w /= w.sum(); return (w[:, None] * preds).sum(0)

def cv_precompute(preps, wids):
    """{wid: dict(base={s:pred}, stiff={s:pred}, comb=pred, cseg=pred)}。GPU→numba fallback。
    exp219/gpu/build_cv_nb.py の cv_precompute を verbatim 再利用。"""
    cache = {}
    if GPU_ENGINES is not None:
        try:
            for w in wids:
                S = preps[w]
                bs = build_setup_gpu(S['_hw'], S['n'], S['_evX'], S['_evY'])
                if bs.get('has_build'): S.update(bs)
            base_p = GPU_ENGINES['base']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=SEL_SCALES)
            stiff_p = GPU_ENGINES['stiff']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=SEL_SCALES)
            comb_p = GPU_ENGINES['combined']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=(5.0,))
            cseg_p = GPU_ENGINES['cseg']['run_batched'](preps, wids, n_seeds=N_SEEDS, scales=(5.0,))
            cuda.synchronize()
            for w in wids:
                cache[w] = dict(base=base_p[w], stiff=stiff_p[w], comb=comb_p[w][5.0], cseg=cseg_p[w][5.0])
            print(f'[gpu] PF precompute OK: {len(wids)} 井 × 4 arm')
            return cache
        except Exception as e:
            import traceback; print(f'[gpu] 失敗 -> numba fallback(激遅): {e!r}'); traceback.print_exc()
    for i, w in enumerate(wids):
        S = preps[w]
        pb, lb = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
        base = {s: combine(pb, lb, s) for s in SEL_SCALES}
        ps, ls = run_store_stiff(S, PN_STIFF, n_seeds=N_SEEDS)
        stiff = {s: combine(ps, ls, s) for s in SEL_SCALES}
        bs = build_setup(S['_hw'])
        pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
        cache[w] = dict(base=base, stiff=stiff, comb=combine(pc, lc, SCALE), cseg=run_seg_pf(S))
        if (i + 1) % 50 == 0: print(f'  numba PF {i+1}/{len(wids)}')
    return cache

# ---- 773 train prep ----
train_files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
train_wells = [os.path.basename(f).split('__')[0] for f in train_files]
if CV_LIMIT: train_wells = train_wells[:CV_LIMIT]
preps = {}; HW = {}; TW = {}
for wid in train_wells:
    hw, tw = load_well(wid, TRAIN_DIR)
    S = prep_well(hw, tw)
    if S is None: continue
    ev = hw[hw['TVT_input'].isna()]
    S['_hw'] = hw; S['_evX'] = ev['X'].values; S['_evY'] = ev['Y'].values
    preps[wid] = S; HW[wid] = hw; TW[wid] = tw
wids = list(preps); print(f'train wells = {len(wids)}', flush=True)

_t0 = time.time(); cache = cv_precompute(preps, wids)
print(f'PF precompute {len(cache)} 井  {time.time()-_t0:.0f}s  (exp219 実測: 773井 ≈ 1039s)', flush=True)

# ---- 既存 leak-free uk / exp195(drift 空間, canonical 順)----
_z = np.load(UKK16_PATH, allow_pickle=True)
UKK = pd.DataFrame({'id': _z['id'].astype(str), 'uk_d': _z['uk_d'].astype(np.float64),
                    'exp195_d': _z['exp195_d'].astype(np.float64)})
UKK = UKK.set_index('id')
print(f'[uk/k16] {UKK.shape} 読込(leak-free: uk=per-well LOO / exp195=nested-LOO κ)', flush=True)

# ---- e221系 level特徴10 を組む(exp250 と同一の式。PF だけ GPU 由来)----
_t1 = time.time(); recs = []; n_fire = 0
for wi, wid in enumerate(wids):
    S = preps[wid]; c = cache[wid]; lt = float(S['last_tvt']); ev = S['ev_index']; n = S['n']
    base, stiff = c['base'], c['stiff']
    p_comb = np.asarray(c['comb'], float); cseg = np.asarray(c['cseg'], float)
    beam_ev = run_beam_ensemble(HW[wid], TW[wid])[ev]
    pers = S['last_known']
    code, variant = selector_well_code(HW[wid]); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    base_s = base.get(scale_v, base[5.0]); stiff_s = stiff.get(scale_v, stiff[5.0])
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    sel_dc = np.asarray((1.0 - hold_w) * ((1.0 - beam_w) * base_dc_s + beam_w * beam_ev) + hold_w * pers, float)
    anchor = (1.0 - LAM_CSEG_FEAT) * sel_dc + LAM_CSEG_FEAT * cseg
    p_decorr = (1.0 - DECORR_R) * base[5.0] + DECORR_R * stiff[5.0]
    dis = float(np.sqrt(np.mean((p_decorr - p_comb) ** 2)))
    z = (dis - GATE_MU) / GATE_SD
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    if g_r > 0: n_fire += 1
    d = lambda a: np.asarray(a, float) - lt                  # ★drift 空間(学習 target と同じ)
    sel_dc_d = d(sel_dc); anchor_d = d(anchor)
    ids = [f'{wid}_{int(i)}' for i in ev]
    uk_d = UKK.loc[ids, 'uk_d'].to_numpy()                   # 既存 leak-free(drift)
    k16_d = UKK.loc[ids, 'exp195_d'].to_numpy()
    f221_d = (1.0 - g_r) * anchor_d + g_r * k16_d            # exp221 winner
    winner211_d = (1.0 - g_r) * sel_dc_d + g_r * uk_d        # exp211 winner
    recs.append(pd.DataFrame({
        'id': ids,
        'f221_d': f221_d, 'f221_anchor_d': anchor_d, 'sel_dc_d': sel_dc_d, 'cseg_d': d(cseg),
        'winner211_d': winner211_d, 'combined_d': d(p_comb), 'stiff_d': d(stiff[5.0]),
        'f221_gate': np.full(n, g_r),
        'f221_level': np.full(n, f221_d.mean()), 'anchor_level': np.full(n, anchor_d.mean()),
    }))
    if (wi + 1) % 100 == 0:
        print(f'  feats {wi+1}/{len(wids)}  {time.time()-_t1:.0f}s (gate発火={n_fire})', flush=True)

E = pd.concat(recs, ignore_index=True)
print(f'[e221 feats] {E.shape}  gate発火={n_fire}/{len(wids)} ({n_fire/len(wids):.1%}, CPU版 62/773=8%)  {time.time()-_t1:.0f}s')
E.to_parquet('e221_feats_gpu.parquet', index=False)
print('\n★ この e221_feats_gpu.parquet を Kaggle データセット `rogii-exp254-e221-feats-gpu` として上げ、')
print('  NB-B(sweep_exp254b_sweep_cpu_nb.ipynb, **CPU セッション**)から読む。')
print('  ※NB-B は LightGBM=CPU なので GPU 不要。GPU セッションは RAM が少なく sweep が OOM するため分離した。')
'''


# =============================================================== 重要度 + K sweep
SWEEP_CELL = r'''# ===== 259特徴 → 5fold LGB → gain 重要度 → 上位 K sweep → 上位2モデルを保存 =====
# ★メモリ節約が要点: 素直に書くと XY(4.17GB) + merge コピー(4.32GB) + X コピー(3.92GB) = **12.6GB** で OOM する
#   (Kaggle GPU セッションは CPU セッションより RAM が少ない)。ここでは
#   ①merge を使わず ②X を単一 numpy に列ごとに詰め ③元フレームを即 del + gc、で X(3.9GB) 主体に抑える。
import shutil
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

KEEP = ['f221_d', 'f221_anchor_d', 'sel_dc_d', 'cseg_d', 'winner211_d',
        'combined_d', 'stiff_d', 'f221_gate', 'f221_level', 'anchor_level']

# ★XY を丸ごと read_parquet すると XY(4.17GB) と X(3.92GB) を同時に持つ瞬間(=8.1GB)が出る。
#   pyarrow で **列チャンク読み**にして X + 1チャンク(~0.5GB)だけに抑える。
import pyarrow.parquet as pq

_names = pq.ParquetFile(XY_PATH).schema_arrow.names
base_feats = [c for c in _names if c not in ('target', 'well', 'id')]
assert len(base_feats) == 249, len(base_feats)
FEATS = base_feats + KEEP
FIDX = {f: j for j, f in enumerate(FEATS)}

_meta = pq.read_table(XY_PATH, columns=['target', 'well', 'id'])
ids = np.asarray(_meta['id'].to_pylist(), dtype=object).astype(str)
y = _meta['target'].to_numpy().astype(np.float32)
well = np.asarray(_meta['well'].to_pylist(), dtype=object).astype(str)
del _meta; gc.collect(); ram('meta(target/well/id) 読込')

E = pd.read_parquet(FEATS_PATH)
E = E.set_index('id').reindex(ids)                 # id で厳密整合(順序前提にしない)
assert E.notna().all().all(), f'e221特徴に欠損: {int(E.isna().any(axis=1).sum())} 行'
print(f'[align] E を XY の id 順に整合 OK  {E.shape}')

# ---- X を単一 numpy に(merge を作らない + 列チャンク読み)----
X = np.empty((len(ids), len(FEATS)), np.float32)
CH = 32
for s in range(0, len(base_feats), CH):
    cols = base_feats[s:s + CH]
    tb = pq.read_table(XY_PATH, columns=cols)
    for j, c in enumerate(cols):
        X[:, s + j] = tb[c].to_numpy().astype(np.float32, copy=False)
    del tb; gc.collect()
    print(f'  [X] base {min(s+CH, len(base_feats))}/{len(base_feats)} 列', flush=True)
ram('base249 詰め終わり')
for j, c in enumerate(KEEP):
    X[:, 249 + j] = E[c].to_numpy(np.float32)
del E; gc.collect()
X[~np.isfinite(X)] = np.nan          # inf -> nan(exp248/250 の .replace([inf,-inf], nan) 相当)
ram(f'X 構築後 {X.shape}')

BASE_PARAMS = dict(objective='regression', metric='rmse',      # full249 出荷レシピ(exp248/exp250 と bit 同一)
                   learning_rate=0.02, n_estimators=8000, num_leaves=127,
                   min_child_samples=80, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0,
                   max_bin=256, n_jobs=-1, verbosity=-1)

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def level_swing(w, p, t):
    df = pd.DataFrame({'w': w, 'p': p, 't': t})
    m = df.groupby('w', sort=False)[['p', 't']].transform('mean')
    return (rmse(m['p'].to_numpy(), m['t'].to_numpy()),
            rmse(df['p'].to_numpy() - m['p'].to_numpy(), df['t'].to_numpy() - m['t'].to_numpy()))

def train_oof(feat_names, want_imp=False, save_dir=None):
    """5fold GroupKFold 学習 → OOF。save_dir を渡すと fold{1..5}.txt を保存。
    ★列は numpy インデックスで切る(pandas の X[feats] コピーを避ける)。fold スライスは都度 del。"""
    cols = np.array([FIDX[f] for f in feat_names])
    oof = np.full(len(y), np.nan, np.float32); imps = []; iters = []
    if save_dir: os.makedirs(save_dir, exist_ok=True)
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(X, y, well), 1):
        xtr = X[np.ix_(tr, cols)]; xva = X[np.ix_(va, cols)]
        m = lgb.LGBMRegressor(random_state=42 + fold, **BASE_PARAMS)
        m.fit(xtr, y[tr], eval_set=[(xva, y[va])], eval_metric='rmse',
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va] = m.predict(xva, num_iteration=m.best_iteration_).astype(np.float32)
        iters.append(int(m.best_iteration_ or 0))
        if save_dir:
            m.booster_.save_model(os.path.join(save_dir, f'fold{fold}.txt'), num_iteration=m.best_iteration_)
        if want_imp:
            g = m.booster_.feature_importance('gain').astype(np.float64)
            imps.append(g / max(g.sum(), 1e-12))       # fold ごとに正規化して平均(exp244 と同型)
        del xtr, xva, m; gc.collect()
        print(f'    fold{fold} iters={iters[-1]}', flush=True)
    if save_dir:
        json.dump(list(feat_names), open(os.path.join(save_dir, 'feature_columns.json'), 'w'), indent=1)
    return oof, (np.mean(imps, axis=0) if want_imp else None), iters

# ---- ① 全 259特徴で学習 → gain 重要度 ----
_t = time.time()
print(f'\n=== [K=259] 全特徴で学習 + 重要度算出 ===', flush=True)
oof_full, imp, it0 = train_oof(FEATS, want_imp=True, save_dir='_models_K259')
r0 = rmse(y, oof_full); lv0, sw0 = level_swing(well, oof_full, y)
ram('K=259 学習後')
print(f'[K=259] rmse={r0:.6f} level={lv0:.4f} swing={sw0:.4f}  ({time.time()-_t:.0f}s)', flush=True)
print(f'  参考: exp250(CPU-PF, 259特徴)= 7.7123 / full249 = 7.8770。')
print(f'  ⚠ GPU-PF は numba から CV が ~+0.09 シフト(exp186 RNG)。絶対値を exp250 と直接比較しないこと。')

IMP = pd.DataFrame({'feature': FEATS, 'gain_mean': imp}).sort_values('gain_mean', ascending=False)
IMP['rank'] = np.arange(1, len(IMP) + 1)
IMP['is_e221'] = IMP['feature'].isin(KEEP)
IMP.to_csv('exp254_importance.csv', index=False)
print('\n=== gain 上位25 ===')
print(IMP.head(25).to_string(index=False))
print(f"\n=== e221系10列の順位(全{len(FEATS)}中)===")
print(IMP[IMP.is_e221][['feature', 'rank', 'gain_mean']].to_string(index=False))
ranked = IMP['feature'].tolist()

# ---- ② 上位 K sweep ----
rows = [{'K': 259, 'rmse': r0, 'level': lv0, 'swing': sw0, 'n_e221': len(KEEP),
         'iters': str(it0), 'sec': round(time.time() - _t, 1)}]
oofs = {'oof_K259': oof_full}
for K in [k for k in K_LIST if k != 259]:
    tk = time.time(); fk = ranked[:K]
    print(f'\n=== [K={K}] ===', flush=True)
    ok, _, itk = train_oof(fk, save_dir=f'_models_K{K}')      # ★全 K のモデルを一旦保存(上位2つは最後に確定)
    r = rmse(y, ok); lv, sw = level_swing(well, ok, y)
    ne = sum(f in KEEP for f in fk)
    rows.append({'K': K, 'rmse': r, 'level': lv, 'swing': sw, 'n_e221': ne,
                 'iters': str(itk), 'sec': round(time.time() - tk, 1)})
    oofs[f'oof_K{K}'] = ok
    print(f'[K={K}] rmse={r:.6f} level={lv:.4f} swing={sw:.4f} (Δ vs K259 = {r-r0:+.4f}) e221残={ne}/10 ({time.time()-tk:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv('exp254_sweep.csv', index=False)   # 逐次保存
    np.savez_compressed('exp254_oof.npz', well=well, id=ids, target=y, **oofs)
    ram(f'K={K} 後')

S = pd.DataFrame(rows).sort_values('K', ascending=False)
S['delta_vs_259'] = S['rmse'] - r0
print('\n=== ★ K sweep 結果(773 honest CV)===')
print(S.to_string(index=False))
best = S.loc[S['rmse'].idxmin()]
print(f"\n★最良: K={int(best['K'])}  rmse={best['rmse']:.6f}  (Δ vs K=259 = {best['rmse']-r0:+.4f})")
print(f"  ⚠ CV の差が小さい時は noise の可能性(exp244 では K=80-200 の微改善が P0.67-0.88 = noise だった)")
S.to_csv('exp254_sweep.csv', index=False)
(pd.Series(ranked[:int(best['K'])])).to_csv('exp254_best_features.csv', index=False, header=['feature'])

# ---- ③ ★CV 上位2つのモデルを fold{1..5}.txt として保存(提出NB でそのまま使える形)----
top2 = S.nsmallest(2, 'rmse')
print('\n=== ★CV 上位2モデルを保存 ===')
for rank, (_, row) in enumerate(top2.iterrows(), 1):
    K = int(row['K']); src = f'_models_K{K}'; dst = f'models_top{rank}_K{K}'
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(src, dst)
    feats_K = ranked[:K]
    json.dump(feats_K, open(os.path.join(dst, 'feature_columns.json'), 'w'), indent=1)
    json.dump({
        'recipe': f'exp254 GPU-PF e221 top-{rank}: full249 249 + e221系10 の gain 上位 K={K}',
        'rank_by_cv': rank, 'K': K, 'n_features': K,
        'n_e221_features': int(sum(f in KEEP for f in feats_K)),
        'cv_rmse': float(row['rmse']), 'cv_level': float(row['level']), 'cv_swing': float(row['swing']),
        'best_iterations': row['iters'], 'lgb_params': {k: v for k, v in BASE_PARAMS.items()},
        'note': 'PF系(base/stiff/combined/cseg)は GPU 由来(NB-A)。uk/exp195 は既存 leak-free 成果物。'
                'GPU は numba から CV が ~+0.09 シフト(exp186 RNG)。',
    }, open(os.path.join(dst, 'manifest.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'  top{rank}: K={K}  rmse={row["rmse"]:.6f}  -> {dst}/  {sorted(os.listdir(dst))}')
for K in K_LIST:
    d = f'_models_K{K}'
    if os.path.exists(d): shutil.rmtree(d)
print('  (一時モデル _models_K* は削除済)')

# ---- 図 ----
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(S['K'], S['rmse'], marker='o'); ax[0].axhline(r0, color='gray', ls=':', label=f'K=259 ({r0:.4f})')
ax[0].invert_xaxis(); ax[0].set_xlabel('top-K features (gain)'); ax[0].set_ylabel('honest CV RMSE')
ax[0].set_title('exp254: feature pruning sweep (GPU-PF e221)'); ax[0].grid(alpha=.3)
for rank, (_, row) in enumerate(top2.iterrows(), 1):
    ax[0].scatter([row['K']], [row['rmse']], s=140, marker='*', zorder=5,
                  color='crimson' if rank == 1 else 'darkorange',
                  label=f"top{rank}: K={int(row['K'])} ({row['rmse']:.4f}) → 保存")
ax[0].legend(fontsize=8)
top = IMP.head(30)[::-1]
ax[1].barh(range(len(top)), top['gain_mean'], color=['#C44E52' if e else '#4C72B0' for e in top['is_e221']])
ax[1].set_yticks(range(len(top))); ax[1].set_yticklabels(top['feature'], fontsize=7)
ax[1].set_xlabel('gain (fold-mean, normalized)'); ax[1].set_title('top-30 importance (red = e221系)')
plt.tight_layout(); plt.savefig('exp254_sweep.png', dpi=110)
print('\nsaved: exp254_importance.csv / exp254_sweep.csv / exp254_best_features.csv / exp254_oof.npz'
      ' / exp254_sweep.png / models_top1_K*/ / models_top2_K*/')
'''


MD_A = (
    "# exp254-A — e221系 PF 特徴を **GPU** で 773 train 井分生成(**GPU セッション / ~20-30分**)\n\n"
    "```text\n"
    "① PF系(base/stiff/combined/cseg)を GPU batched で 773 train 井 precompute … exp219/gpu, 実測 ≈17分(numba なら ~6h)\n"
    "② uk/exp195 は GPU 化せず既存 leak-free 成果物を読む(uk_k16_drift.npz)\n"
    "③ e221系 level特徴10 を組む(exp250 と同一の式。PF だけ GPU 由来)→ **e221_feats_gpu.parquet**(~150MB)\n"
    "```\n\n"
    "## ★NB を2つに分けた理由(OOM 対策)\n\n"
    "1本にまとめた初版は **`Your notebook tried to allocate more memory than is available`** で落ちた。\n"
    "原因は **VRAM ではなく system RAM**: sweep 側が `XY(4.17GB)` + `merge コピー(4.32GB)` + `X コピー(3.92GB)`\n"
    "= **ピーク 12.6GB** を踏んでいた(実測)。しかも **Kaggle は GPU セッションの方が CPU セッションより RAM が少ない**。\n"
    "★**そして sweep は LightGBM=CPU なので GPU を全く使わない** → GPU セッションで回すのは RAM を削るだけの損。\n"
    "→ **A(GPU, 特徴生成)/ B(CPU, sweep)に分割**。exp219 の CV NB が通っていたのは Xy.parquet を一切読まないから。\n\n"
    "## 🗂️ アタッチ\n\n"
    "| データセット | パス |\n|---|---|\n"
    "| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` |\n"
    "| ★uk/k16 | `/kaggle/input/rogii-exp254-uk-k16-drift/uk_k16_drift.npz`(`make_asset.py` の出力, 36MB)|\n\n"
    "**Accelerator: GPU T4x2(必須)** / Internet: Off\n\n"
    "## 出力 → 次の NB-B へ\n\n"
    "`e221_feats_gpu.parquet` を Kaggle データセット **`rogii-exp254-e221-feats-gpu`** として上げ、\n"
    "**NB-B(`sweep_exp254b_sweep_cpu_nb.ipynb`)を CPU セッションで実行**する。\n\n"
    "健全性: `base pooled ≈ 10.81`(exp181 一致)相当の PF が出ているか、gate 発火率が ~8%(CPU版 62/773)近傍かを確認。\n"
)

MD_B = (
    "# exp254-B — 重要度 + **特徴量削減 sweep** + **上位2モデルを fold{1..5}.txt で保存**(**CPU セッション**)\n\n"
    "NB-A(GPU)が出した `e221_feats_gpu.parquet` と full249 の `Xy.parquet` を結合し、\n"
    "**259特徴(249 + e221系10)→ 5fold LGB → gain 重要度 → 上位 K sweep**([[exp244]] と同型)。\n\n"
    "## ★CPU セッションで回すこと(GPU 不可)\n\n"
    "- **LightGBM は CPU なので GPU は一切使わない**。\n"
    "- **Kaggle は GPU セッションの方が RAM が少ない** → GPU で回すと OOM する(初版の失敗)。\n"
    "- 本 NB はメモリ節約済(merge を使わず X を単一 numpy に構築、元フレームは即 `del`+`gc`、\n"
    "  fold スライスは都度解放)。各段で `[RAM] x.xx GB` を print するので監視できる。\n\n"
    "## ★特徴セット = [[exp250]] の 10列(生UK族は入れない)\n\n"
    "[[exp250]] で **生の `uk_d`/`exp195_d` は public 毒**と実証済(入れると LB 7.048→7.727、gap −0.66→+0.39)。\n"
    "**CV ベースの sweep は CV が強い特徴を選ぶので、候補に入れれば必ず再選択される**\n"
    "(生UK族は e221 の CV 利得の 69% を稼いでいた)→ **候補プールから最初から除外**。\n\n"
    "## 🗂️ アタッチ\n\n"
    "| データセット | パス |\n|---|---|\n"
    "| ★full249 Xy | `/kaggle/input/rogii-full249-xy/Xy.parquet`(`EXP/exp242/artifacts/full/Xy.parquet`, ~3GB)|\n"
    "| ★e221特徴(NB-A の出力)| `/kaggle/input/rogii-exp254-e221-feats-gpu/e221_feats_gpu.parquet`(~150MB)|\n\n"
    "**Accelerator: なし(CPU)** / Internet: Off\n\n"
    "## 出力\n\n"
    "`exp254_importance.csv` / `exp254_sweep.csv` / `exp254_best_features.csv` / `exp254_oof.npz` / `exp254_sweep.png` /\n"
    "★**`models_top1_K{K}/` `models_top2_K{K}/`**(`fold{1..5}.txt` + `feature_columns.json` + `manifest.json`\n"
    "= [[exp250]] の `models/` と同規約 → そのままデータセット化して提出NB から使える)\n\n"
    "⚠ **GPU-PF は numba から CV が ~+0.09 シフト**([[exp186]] RNG)。**絶対値を exp250(7.7123)と直接比較しない**。\n"
    "判断軸は **K 依存の形状/argmin**。CV 差が小さい時は noise を疑う([[exp244]]: K=80-200 の微改善は P0.67-0.88)。\n"
)


def main():
    env = BS.CELL_ENV + BS.ENV_EXTRA
    # CONFIG より後に来る CELL_ENV の自動探索が CONFIG を上書きするので潰す(exp248 と同じ罠)
    i = env.find("def find_input_dir():")
    assert i > 0, "find_input_dir not found in CELL_ENV"
    j = env.find("\ndef ", i + 1)
    env = env[:i] + ("def find_input_dir():\n    return COMP_DIR   # exp254: CONFIG に集約\n") + (env[j:] if j > 0 else "")

    # ---- NB-A: GPU 特徴生成 ----
    cells_a = [CONFIG_A, env, BS.CELL_ENGINE, BS.CELL_STIFF, BS.SEG_CELL, BS.VP_CELL,
               BS.GPU_CELL, BS.SEL_MACHINERY, FEATBUILD_CELL]
    nb_a = BS.make_nb(MD_A, cells_a)

    # ---- NB-B: CPU sweep(exp219 セル不要 = 単独完結)----
    cells_b = [CONFIG_B, SWEEP_CELL]
    nb_b = BS.make_nb(MD_B, cells_b)

    # ---- ビルド時ガード ----
    for nm, cells in [("A", cells_a), ("B", cells_b)]:
        stray = [ln.strip() for ln in "\n".join(cells[1:]).splitlines()
                 if "/kaggle/input" in ln and not ln.strip().startswith("#")]
        print(f"[{nm}] " + ("ok /kaggle/input は CONFIG のみ" if not stray else f"⚠ stray: {stray[:3]}"))
    for c in ("'uk_d':", "'exp195_d':", "'uk_level':", "'exp195_level':"):
        assert c not in SWEEP_CELL, f"生UK族 {c} が特徴に入っている"
    assert "KEEP = ['f221_d'" in SWEEP_CELL and "cv_precompute" in FEATBUILD_CELL
    assert "GPU_ENGINES" in "\n".join(cells_a), "GPU エンジンセルが無い"
    assert ".merge(" not in SWEEP_CELL, "sweep に .merge( が残存(OOM 要因)"  # コメント内の語には誤ヒットさせない
    assert "lightgbm" not in "\n".join(cells_a), "NB-A に LightGBM は不要"
    print(f"[ok] 生UK族は候補プールに無い / KEEP={len(KEEP)}列 / sweep に merge 無し")

    for path, nb in [("exp254a_featbuild_gpu_nb.ipynb", nb_a), ("exp254b_sweep_cpu_nb.ipynb", nb_b)]:
        out = os.path.join(HERE, path)
        json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
        print(f"[saved] {out}  cells={len(nb['cells'])}")


if __name__ == "__main__":
    main()
