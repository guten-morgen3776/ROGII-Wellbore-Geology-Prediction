"""
exp174 — online training(cal-zone augmentation)を exp170 HGB(aug_top50)へ移植するための
augmented cal-zone 特徴ビルダー。

各 train 井を cal zone の途中 k 点で打ち切り(TVT_input[k:]=NaN)、打ち切り末尾(cal-zone tail,
index k..n_cal-1)を合成 eval とみなして exp170 の 50 特徴(33 build_well + 14 e70 + 3 NEW)を再計算し、
target = 既知 cal TVT − last_known(truncated) を付けて学習サンプルを生成する。

構成(全て verbatim 再利用; truncation は temp-dir CSV 材料化で path-based builder を流用):
  PAR(33) = 公開NB dual-pipeline cell10 `build_well`(is_train=True, self_wid=LOO)
  e70(14) = exp075 e70_infer(近傍 train 雲, sid 自己除外で LOO)
  NEW(3)  = uk117_d(exp117 augment_k4_a1 UK, ref.drop(index=w) LOO)
            pf_combined_d, pf_seedstd(exp160 128-seed PF, SeedSequence(12345), bit一致)

PF(build_well 600粒子 / exp160 128seed)は確率的 → base(exp059 data/train.csv 由来 parquet)と
realization が異なるが、これは exp170 提出の train(parquet)/test(cell10)不一致と同一で許容内。

モード:
  --parity N : 打ち切り無し(実 eval zone 全体)で 50特徴を組み exp170_train_aug50.parquet と照合
               (決定的特徴は一致・確率的PF特徴は corr で確認 → ビルダー正当性のゲート)
  --limit N  : augmented サンプルを N 井生成(smoke)。整合チェック + smoke npz。
  (無指定)  : full 773。per-chunk cache(wf_aug/)で resumable。

  EXP/exp008/.venv/bin/python EXP/exp174/build_aug_feats.py --parity 5
  EXP/exp008/.venv/bin/python EXP/exp174/build_aug_feats.py --limit 8
  EXP/exp008/.venv/bin/python EXP/exp174/build_aug_feats.py            # full 773
"""
import os, sys, time, json, argparse, warnings, shutil, glob
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')       # numba prange が seed 並列を持つので BLAS は 1
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter          # noqa (cell10 が参照する可能性)
from joblib import Parallel, delayed
import multiprocessing
warnings.filterwarnings('ignore')

import numba
from numba import njit, prange                  # noqa (cell10 が使う)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EXP160 = os.path.join(ROOT, 'EXP', 'exp160')
EXP166 = os.path.join(ROOT, 'EXP', 'exp166')
EXP023 = os.path.join(ROOT, 'EXP', 'exp023')
EXP117 = os.path.join(ROOT, 'EXP', 'exp117')
EXP075 = os.path.join(ROOT, 'EXP', 'exp075')
EXP170 = os.path.join(ROOT, 'EXP', 'exp170')
SRC_NB = os.path.join(ROOT, 'pub_nb', 'rogii-dual-pipeline-self-verifying.ipynb')
PARQUET = os.path.join(EXP170, 'exp170_train_aug50.parquet')

# build_gram6 と同一の import 順(同一モジュール解決)
sys.path.insert(0, EXP166); sys.path.insert(0, EXP160); sys.path.insert(0, EXP023)
sys.path.insert(0, EXP117); sys.path.insert(0, EXP075)

import pf_engine as eng
from pf_common import prep_well as pf_prep, load_well, list_train_wells, find_input_dir
import group_uk as guk
import e70_infer as e70m


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- constants ----
N_SEEDS = int(os.environ.get('NSEEDS', '128'))
N_PART  = int(os.environ.get('NPART', '500'))
SPREAD  = 2.0
SCALE   = 5.0
ENTROPY = 12345
SEEDS   = np.random.SeedSequence(ENTROPY).generate_state(N_SEEDS).astype(np.int64)

FEAT50 = json.load(open(os.path.join(EXP170, 'feature_sets_exp170.json')))['aug_topK']['50']
NEW    = ['uk117_d', 'pf_combined_d', 'pf_seedstd']
E70C   = [c for c in FEAT50 if c.startswith('e70_')]
PAR    = [c for c in FEAT50 if (not c.startswith('e70_')) and (c not in NEW)]
assert len(FEAT50) == 50 and len(NEW) == 3 and len(E70C) == 14 and len(PAR) == 33
META   = ['well', 'id', 'target', 'last_known_tvt']     # md_since / pf_ancc_delta は PAR に含まれる
E70_RAW = [c[len('e70_'):] for c in E70C]

INPUT_DIR = find_input_dir()
TRAIN_DIR = os.path.join(INPUT_DIR, 'train')


# ---------------------------------------------------------------- cell10 (build_well) ----
# 公開NB dual-pipeline cell10 を exec して build_well / _FI / _DI / FORMATIONS を得る。
# cell10 は CFG.dataset_path / multiprocessing / njit / cKDTree / Parallel / delayed / Path / time を参照。
class CFG:
    dataset_path = Path(INPUT_DIR)

def _load_cell10():
    nb = json.load(open(SRC_NB))
    src = ''.join(nb['cells'][10]['source']).replace('cache=True', 'cache=False')  # exec from <string> → cache 不可
    ns = dict(np=np, pd=pd, Path=Path, cKDTree=cKDTree, njit=njit, prange=prange,
              multiprocessing=multiprocessing, Parallel=Parallel, delayed=delayed,
              time=time, CFG=CFG, savgol_filter=savgol_filter, os=os, glob=glob)
    log('[cell10] compiling build_well (numba JIT, once) ...')
    t0 = time.time()
    exec(src, ns)
    log(f'[cell10] ready  ({time.time()-t0:.0f}s)  FI wells={len(ns["FI"].df)}  DI pts={len(ns["DI"].ancc):,}')
    return ns

_C10 = _load_cell10()
build_well  = _C10['build_well']
FORMATIONS  = _C10['FORMATIONS']


# ---------------------------------------------------------------- exp117 UK setup (build_gram6 と同一) ----
_UK_FILES = sorted(glob.glob(os.path.join(guk.INPUT, 'train', '*__horizontal_well.csv')))
log(f'[UK] exp117 reference/variogram/groups from {len(_UK_FILES)} wells ...')
_REF, _CLOUD, _CLOUDS = guk.build_reference(_UK_FILES)
_VGM = guk.fit_global_variograms(_REF, _CLOUDS, verbose=False)
_GRPS = guk.load_groups()
_REF['grp'] = _REF.index.map(lambda w: _GRPS.get(w, -999))
_SP_AUG = dict(name='augment_k4_a1', mode='augment', k=4, n_aug=1)


# ---------------------------------------------------------------- combined-ref build (exp132 ramp) ----
def incl_deg(df):
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))

def make_ref(tvt, gr):
    m = np.isfinite(tvt) & np.isfinite(gr); tvt, gr = tvt[m], gr[m]
    if len(tvt) < 2:
        return None, None
    o = np.argsort(tvt); tvt, gr = tvt[o], gr[o]
    u, idx = np.unique(tvt, return_inverse=True)
    g = np.zeros_like(u); c = np.zeros_like(u)
    np.add.at(g, idx, gr); np.add.at(c, idx, 1.0)
    return u, g / c

def build_setup(hw, n_eval, ev_X, ev_Y):
    hw = hw.copy(); hw['incl'] = incl_deg(hw)
    hor = hw.incl.values >= 85
    il = int(np.argmax(hor)) if hor.any() else len(hw)
    build = hw.iloc[:il]
    Ta, Ga = make_ref(build.TVT_input.values, build.GR.values)
    if Ta is None or len(Ta) < 2:
        return dict(has_build=False)
    ggb, vminb, stepb = eng._build_grid(Ta, Ga)
    bx, by = build.X.values, build.Y.values
    if len(bx) > 0:
        d_ev = np.sqrt((ev_X[:, None] - bx[None, :]) ** 2 + (ev_Y[:, None] - by[None, :]) ** 2).min(axis=1)
    else:
        d_ev = np.full(n_eval, 1e9)
    w_steps = np.clip(1.0 - d_ev / 2400.0, 0.0, 1.0).astype(np.float64)
    return dict(has_build=True, ggb=ggb, vminb=vminb, stepb=stepb,
                a0b=float(Ta[0]), a1b=float(Ta[-1]), w_steps=w_steps)


# ---------------------------------------------------------------- NEW features (exp160 PF + exp117 UK) ----
def new_feats_for_well(wid, base_dir, hw_trunc):
    """base_dir の {wid}__* を読み exp160 base/combined PF + exp117 UK を eval 順で計算。
    返り: dict(ev_index, last, uk117_d, pf_combined_d, pf_seedstd)  (長さ = n_ev(truncated))。"""
    S = pf_prep(wid, base=base_dir)
    if S is None:
        return None
    ev_mask = hw_trunc['TVT_input'].isna().values
    ev_idx = np.where(ev_mask)[0]
    n = len(ev_idx)
    if n == 0 or S['n'] != n:
        return None
    last = float(S['last_tvt'])
    S['gg'], S['vmin'], S['step'] = eng._build_grid(S['tw_tvt'], S['tw_gr'])
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    seedstd = pb.std(axis=0)
    bs = build_setup(hw_trunc, n, hw_trunc['X'].values[ev_mask], hw_trunc['Y'].values[ev_mask])
    pc, lc = eng.run_store(S, 'combined', SEEDS, n_particles=N_PART, init_spread=SPREAD, build=bs)
    combined = eng.combine(pc, lc, SCALE)
    # exp117 augment UK
    df = hw_trunc.dropna(subset=['TVT', 'Z', 'X', 'Y']).reset_index(drop=True)
    uk = np.full(n, np.nan)
    try:
        res = guk.predict_well_grp(df, wid, _REF, _CLOUD, _VGM, _SP_AUG)
        if res is not None:
            p_full, anchor, kn = res
            p_ev = np.asarray(p_full, float)[~kn]
            if len(p_ev) == n:
                uk = p_ev
    except Exception:
        pass
    return dict(ev_index=ev_idx, last=last,
                uk117_d=(uk - last), pf_combined_d=(combined - last), pf_seedstd=seedstd)


# ---------------------------------------------------------------- e70 cloud (train, once) ----
log('[e70] loading cloud (train wells) ...')
_t0 = time.time()
_CLOUD_E70 = e70m.load_wells_e70(_UK_FILES, is_train=True)
log(f'[e70] cloud wells={len(_CLOUD_E70)}  ({time.time()-_t0:.0f}s)')


# ---------------------------------------------------------------- truncation / per-well ----
def cal_indices(hw):
    """cal zone(TVT_input notna)の行 index(昇順)。評価ゾーンは NaN。"""
    return np.where(hw['TVT_input'].notna().values)[0]

def split_ks(n_cal, n_splits, min_known):
    if n_cal < min_known + 5:
        return []
    ks = np.unique(np.linspace(min_known, n_cal - 2, n_splits).astype(int))
    return [int(k) for k in ks if min_known <= k <= n_cal - 2]


def lateral_split_ks(hw, cal, n_cal, n_splits, min_known):
    """★lateral モード: cal zone の **lateral 部分(incl>=85, ビルド後)** でのみ打ち切る。
    build 区間で切ると synthetic-eval が TVT 数百ft 変化(実 eval=lateral の ~10ft と乖離)→
    lateral で切れば cal-tail は実 eval と同レジーム(小 delta・realistic anchor)。"""
    if n_cal < min_known + 5:
        return []
    incl = incl_deg(hw).values                          # ~0°=垂直, ~90°=水平
    hor = incl >= 85.0
    il = int(np.argmax(hor)) if hor.any() else n_cal    # 最初の lateral 行 index
    lat_start = int(np.searchsorted(cal, il))           # lateral 開始の cal-position
    lat_len = n_cal - lat_start
    if lat_len < 40:                                    # lateral cal が短すぎる井は skip
        return []
    lo = max(min_known, lat_start + max(20, lat_len // 3))   # 既知に lateral 較正を残す
    hi = n_cal - 2
    if lo > hi:
        return []
    ks = np.unique(np.linspace(lo, hi, n_splits).astype(int))
    return [int(k) for k in ks if lo <= k <= hi]

def write_trunc(base_dir, wid, hw_trunc, tw_src_path):
    hp = os.path.join(base_dir, f'{wid}__horizontal_well.csv')
    tp = os.path.join(base_dir, f'{wid}__typewell.csv')
    hw_trunc.to_csv(hp, index=False)
    if not os.path.exists(tp):
        try:
            os.symlink(tw_src_path, tp)
        except Exception:
            shutil.copy(tw_src_path, tp)
    return hp, tp


def build_chunk(wids, k_of, base_dir, keep_range):
    """wids を base_dir に truncated 材料化 → PAR(build_well) + e70(batch) + NEW(per-well) を組み,
    keep_range(id -> (lo,hi) rowidx で cal-tail 抽出 or None=全 eval)で絞って結合 DataFrame を返す。"""
    hp_list = []
    trunc = {}
    for wid in wids:
        hw, tw = load_well(wid, TRAIN_DIR)
        cal = cal_indices(hw)
        n_cal = len(cal)
        k = k_of[wid]
        hw_t = hw.copy()
        if k is not None:                       # truncate: cal[k:] を NaN(cal は先頭連続想定でも index で厳密に)
            drop_idx = cal[k:]
            hw_t.loc[hw_t.index.isin(drop_idx), 'TVT_input'] = np.nan
        tw_src = os.path.join(TRAIN_DIR, f'{wid}__typewell.csv')
        hp, _ = write_trunc(base_dir, wid, hw_t, tw_src)
        hp_list.append(Path(hp))
        trunc[wid] = (hw_t, n_cal, k)

    # PAR: build_well parallel(cell10 build_dataset を使わず直接呼ぶ=メモリ制御)
    par_parts = []
    for wid in wids:
        hp = os.path.join(base_dir, f'{wid}__horizontal_well.csv')
        tp = os.path.join(base_dir, f'{wid}__typewell.csv')
        r = build_well(hp, tp, True)
        if r is not None:
            par_parts.append(r)
    if not par_parts:
        return pd.DataFrame()
    par = pd.concat(par_parts, ignore_index=True)
    keep_cols = ['well', 'id', 'last_known_tvt', 'target'] + PAR
    par = par[[c for c in keep_cols if c in par.columns]].copy()

    # e70: batch(query=truncated wells, cloud=train)
    q = e70m.load_wells_e70(hp_list, is_train=True)
    e70df = e70m.build_e70(q, _CLOUD_E70) if q else pd.DataFrame(columns=['id'] + E70C)
    e70df = e70df[['id'] + [c for c in E70C if c in e70df.columns]].copy()

    # NEW: per-well
    new_rows = []
    for wid in wids:
        hw_t, n_cal, k = trunc[wid]
        nf = new_feats_for_well(wid, base_dir, hw_t)
        if nf is None:
            continue
        for j, ridx in enumerate(nf['ev_index']):
            new_rows.append({'id': f'{wid}_{int(ridx)}', 'uk117_d': nf['uk117_d'][j],
                             'pf_combined_d': nf['pf_combined_d'][j], 'pf_seedstd': nf['pf_seedstd'][j]})
    newdf = pd.DataFrame(new_rows) if new_rows else pd.DataFrame(columns=['id'] + NEW)

    # merge on id
    out = par.merge(e70df, on='id', how='left').merge(newdf, on='id', how='left')

    # keep_range: cal-tail 抽出(augment) / 全 eval(parity)
    if keep_range is not None:
        ridx = out['id'].str.split('_').str[1].astype(int).values
        wid_of = out['id'].str.slice(0, 8).values     # wid は 8 桁
        lo = np.array([keep_range[w][0] for w in wid_of]); hi = np.array([keep_range[w][1] for w in wid_of])
        out = out[(ridx >= lo) & (ridx < hi)].reset_index(drop=True)
    return out


# ---------------------------------------------------------------- parity mode ----
def run_parity(n):
    wells = list_train_wells()[:n]
    tmp = os.path.join(HERE, '_tmp_parity')
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    k_of = {w: None for w in wells}             # 打ち切り無し = 実 eval zone
    log(f'[parity] building real-eval features for {len(wells)} wells (no truncation) ...')
    out = build_chunk(wells, k_of, tmp, keep_range=None)
    log(f'[parity] built rows={len(out)}')
    par = pd.read_parquet(PARQUET)
    par = par[par['well'].isin(set(wells))]
    m = par.merge(out, on='id', suffixes=('_ref', '_new'))
    log(f'[parity] matched {len(m)}/{len(par)} rows (ref parquet vs rebuilt)')
    stoch = {'pf_ancc_delta', 'pf_z_delta', 'pf_vs_z', 'tdpf15', 'tdpf-4', 'tdpf-8'}
    rows = []
    for c in FEAT50:
        a = m[c + '_ref'].values.astype(float); b = m[c + '_new'].values.astype(float)
        ok = np.isfinite(a) & np.isfinite(b)
        d = float(np.nanmax(np.abs(a[ok] - b[ok]))) if ok.any() else float('nan')
        cc = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 10 and np.std(a[ok]) > 1e-9 else float('nan')
        kind = 'STOCH-PF' if c in stoch else ('e70' if c.startswith('e70_') else ('NEW' if c in NEW else 'PAR'))
        rows.append((c, kind, d, cc))
    tab = pd.DataFrame(rows, columns=['feat', 'kind', 'maxabs', 'corr']).sort_values(['kind', 'maxabs'])
    print(tab.to_string(index=False))
    det = tab[~tab.feat.isin(stoch)]
    log(f"[parity] 決定的{len(det)}特徴: max|Δ| overall = {det.maxabs.max():.6g}  (≈0 なら PAR/e70/NEW 一致)")
    sp = tab.loc[tab.kind == 'STOCH-PF', 'corr']
    log(f"[parity] STOCH-PF({len(sp)}): corr {sp.min():.3f}..{sp.max():.3f}  (PF realization 差=cell10 vs data/train.csv, exp170 提出の train/test 不一致と同一で許容)")
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- augment mode ----
def run_augment(limit, n_splits, min_known, chunk_size, lateral=False):
    wells = list_train_wells()
    if limit:
        wells = wells[:limit]
    wf = os.path.join(HERE, 'wf_aug')
    os.makedirs(wf, exist_ok=True)
    tmp = os.path.join(HERE, '_tmp_aug')
    lat_tag = 'lat_' if lateral else ''

    # 各 split-index を順に処理(同一深さは 1 バッチ = e70 cloud 再構築を償却)
    all_rows = 0
    t0 = time.time()
    for si in range(n_splits):
        tag = f"{lat_tag}si{si}_ns{n_splits}_mk{min_known}" + (f"_lim{limit}" if limit else "")
        cache = os.path.join(wf, f'aug_{tag}.parquet')
        if os.path.exists(cache):
            df = pd.read_parquet(cache)
            all_rows += len(df)
            log(f'[aug] split {si}: cached {len(df):,} rows')
            continue
        # 各井の k(この split-index)
        k_of = {}; keep_range = {}
        for wid in wells:
            hw, _ = load_well(wid, TRAIN_DIR)
            cal = cal_indices(hw); n_cal = len(cal)
            ks = (lateral_split_ks(hw, cal, n_cal, n_splits, min_known) if lateral
                  else split_ks(n_cal, n_splits, min_known))
            if si >= len(ks):
                continue
            k = ks[si]
            k_of[wid] = k
            keep_range[wid] = (k, n_cal)          # cal-tail: rowidx in [k, n_cal)
        use = [w for w in wells if w in k_of]
        log(f'[aug] split {si}: {len(use)} wells (min_known={min_known}, lateral={lateral})')
        parts = []
        for ci in range(0, len(use), chunk_size):
            chunk = use[ci:ci + chunk_size]
            shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            kc = {w: k_of[w] for w in chunk}
            df = build_chunk(chunk, kc, tmp, keep_range={w: keep_range[w] for w in chunk})
            parts.append(df)
            log(f'    chunk {ci//chunk_size+1}/{(len(use)+chunk_size-1)//chunk_size}: '
                f'+{len(df):,} rows  ({time.time()-t0:.0f}s)')
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        # 50特徴 + META の列を保証(UK失敗等の NaN は保持=HGB は NaN 可)。列順は不問(下流は列名参照)。
        for c in FEAT50 + META:
            if c not in df.columns:
                df[c] = np.nan
        df.to_parquet(cache, index=False)
        all_rows += len(df)
        log(f'[aug] split {si}: saved {cache}  rows={len(df):,}')
        # integrity
        nn = {c: int(df[c].isna().sum()) for c in NEW}
        log(f'    NEW nan: {nn}  target nan={int(df["target"].isna().sum())}  wells={df["well"].nunique()}')
    shutil.rmtree(tmp, ignore_errors=True)
    log(f'[aug] DONE total rows={all_rows:,}  ({time.time()-t0:.0f}s)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parity', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--n_splits', type=int, default=1)
    ap.add_argument('--min_known', type=int, default=20)
    ap.add_argument('--chunk_size', type=int, default=40)
    ap.add_argument('--lateral', action='store_true', help='cal zone の lateral(incl>=85)部分のみで打ち切る')
    args = ap.parse_args()
    log(f'FEAT50: PAR {len(PAR)} + e70 {len(E70C)} + NEW {len(NEW)}  | N_SEEDS={N_SEEDS} N_PART={N_PART}  lateral={args.lateral}')
    if args.parity:
        run_parity(args.parity)
    else:
        run_augment(args.limit, args.n_splits, args.min_known, args.chunk_size, lateral=args.lateral)


if __name__ == '__main__':
    main()
