"""
exp170 — exp117版UK + exp160 128-seed PF の per-point 特徴を計算して exp034 点順で保存。

指定部品(勝手に替えない):
  UK = exp117 group_uk augment_k4_a1 (leave-one-well-out honest; pooled 10.6217)
  PF = exp160/exp166 pf_engine 128-seed lik-PF (N_PART=500, init_spread=2.0, SeedSequence(12345))

出力 exp170_feats.npz (well/target/last + 8特徴, 全て exp034 点順):
  uk117_d, pf_base_d, pf_lik_s3_d, pf_lik_s8_d, pf_lik_s12_d,
  pf_combined_d, pf_selector_d, pf_seedstd
  (delta = pred - last_known_tvt; leak-free。seedstd は 128 seed 予測の点別 std)

engine/seed/prep は exp169 build_gram6.py と bit 一致(検証は parity: base/combined/selector/uk の pooled)。
per-well npz を wf/ に保存して resumable。

  EXP/exp008/.venv/bin/python EXP/exp170/exp170_build_feats.py --limit 8   # smoke(parity+alignment)
  EXP/exp008/.venv/bin/python EXP/exp170/exp170_build_feats.py             # full 773(background ~1h)
"""
import os, sys, time, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # numba prange が seed 並列を持つので BLAS は 1
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EXP160 = os.path.join(ROOT, 'EXP', 'exp160')
EXP166 = os.path.join(ROOT, 'EXP', 'exp166')
EXP023 = os.path.join(ROOT, 'EXP', 'exp023')
EXP117 = os.path.join(ROOT, 'EXP', 'exp117')
EXP034 = os.path.join(ROOT, 'EXP', 'exp034', 'exp034_components.npz')
# build_gram6.py と同一の import 順(同一モジュール解決を保証)
sys.path.insert(0, EXP166); sys.path.insert(0, EXP160); sys.path.insert(0, EXP023)
sys.path.insert(0, EXP117)

import pf_engine as eng
from pf_common import prep_well, list_train_wells, load_well, train_dir
import exp023_cv as sel
import group_uk as guk   # exp117 offset-UK(group-aware); UK arm = augment_k4_a1(ユーザ指定)

N_SEEDS = int(os.environ.get('NSEEDS', '128'))
N_PART = int(os.environ.get('NPART', '500'))
SPREAD = 2.0
SCALE = 5.0
ENTROPY = 12345
SEL_SCALES = (3.0, 5.0, 8.0, 12.0)   # likpf 多スケール(5=base)
WF = os.path.join(HERE, 'wf')        # per-well cache
os.makedirs(WF, exist_ok=True)

# 保存する特徴列(delta 空間 / seedstd は spread)
FEAT_COLS = ['uk117_d', 'pf_base_d', 'pf_lik_s3_d', 'pf_lik_s8_d', 'pf_lik_s12_d',
             'pf_combined_d', 'pf_selector_d', 'pf_seedstd']

_TRAIN = train_dir()
SEEDS = np.random.SeedSequence(ENTROPY).generate_state(N_SEEDS).astype(np.int64)


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---- exp034 per-point target/well (canonical 点集合。alignment の基準) ----
_E34 = np.load(EXP034, allow_pickle=True)
_TGT = _E34['target'].astype(np.float64)        # true - last (method-independent anchor)
_W34 = _E34['well'].astype(str)
_SLICE = {}
_i = 0
while _i < len(_W34):
    w = _W34[_i]; j = _i
    while j < len(_W34) and _W34[j] == w:
        j += 1
    _SLICE[w] = (_i, j); _i = j

# ---- exp117 offset-UK setup (build_gram6.py と同一) ----
import glob as _glob
_UK_FILES = sorted(_glob.glob(os.path.join(guk.INPUT, 'train', '*__horizontal_well.csv')))
log(f'[UK] exp117 reference/variogram/groups from {len(_UK_FILES)} wells ...')
_REF, _CLOUD, _CLOUDS = guk.build_reference(_UK_FILES)
_VGM = guk.fit_global_variograms(_REF, _CLOUDS, verbose=True)
_GRPS = guk.load_groups()
_REF['grp'] = _REF.index.map(lambda w: _GRPS.get(w, -999))
_SP_AUG = dict(name='augment_k4_a1', mode='augment', k=4, n_aug=1)   # exp117 最良 config


def _uk_augment(hw, wid, true, n):
    """exp117 augment_k4_a1 UK を eval 点で計算し PF arm の ev 順へ整合(build_gram6.py と同一)。"""
    df = hw.dropna(subset=['TVT', 'Z', 'X', 'Y']).reset_index(drop=True)
    res = guk.predict_well_grp(df, wid, _REF, _CLOUD, _VGM, _SP_AUG)
    if res is None:
        return None
    p_full, anchor, kn = res
    ev = ~kn
    p_ev = np.asarray(p_full, float)[ev]
    true_ev = df['TVT'].values[ev]
    if len(p_ev) != n or float(np.max(np.abs(true_ev - true))) > 1e-4:
        return None
    return p_ev


# ---- combined-ref build (exp132 ramp) build_gram6.py verbatim ----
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


def build_setup(hw, n_eval, ev_index, ev_X, ev_Y):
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


def process_well(wid):
    """UK117 + PF160 特徴を eval 点で計算して dict を返す(per-point arrays 長さ n)。"""
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = load_well(wid, _TRAIN)
    ev_mask = hw['TVT_input'].isna().values
    ev_idx = np.where(ev_mask)[0]
    true = S["true"].astype(np.float64)
    n = len(true)
    if n != int(ev_mask.sum()):
        return None
    pers = float(S["last_tvt"])

    # alignment: method 非依存 target = true - last で exp034 と照合
    if wid not in _SLICE:
        return None
    a, b = _SLICE[wid]
    if (b - a) != n:
        return None
    if float(np.max(np.abs((true - pers) - _TGT[a:b]))) > 5e-2:
        return None

    # UK arm = exp117 augment_k4_a1
    p_uk = _uk_augment(hw, wid, true, n)
    if p_uk is None:
        return None

    # PF arms (exp166 engine, bit-identical to exp169)
    S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    sc = {s: eng.combine(pb, lb, s) for s in SEL_SCALES}      # likpf 多スケール
    base = sc[5.0]
    bs = build_setup(hw, n, ev_idx, hw['X'].values[ev_mask], hw['Y'].values[ev_mask])
    pc, lc = eng.run_store(S, 'combined', SEEDS, n_particles=N_PART, init_spread=SPREAD, build=bs)
    combined = eng.combine(pc, lc, SCALE)
    beam = sel.run_beam_ensemble(hw, tw)[ev_mask]
    code, variant, n_eval, z_span = sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = sel.parse_selector_variant(variant)
    base_s = sc[float(round(scale_v))] if float(round(scale_v)) in sc else sc[5.0]
    selector = (1 - hold_w) * ((1 - beam_w) * base_s + beam_w * beam) + hold_w * pers
    seedstd = pb.std(axis=0)                                  # 128 seed 点別 std(unweighted)

    feats = np.stack([
        p_uk - pers,          # uk117_d
        base - pers,          # pf_base_d (= lik s5)
        sc[3.0] - pers,       # pf_lik_s3_d
        sc[8.0] - pers,       # pf_lik_s8_d
        sc[12.0] - pers,      # pf_lik_s12_d
        combined - pers,      # pf_combined_d
        selector - pers,      # pf_selector_d
        seedstd,              # pf_seedstd
    ], axis=1).astype(np.float32)                             # (n, 8)

    # per-arm SSE for parity (pred vs true)
    sse = dict(base=float(np.sum((base - true) ** 2)),
               combined=float(np.sum((combined - true) ** 2)),
               selector=float(np.sum((selector - true) ** 2)),
               uk=float(np.sum((p_uk - true) ** 2)),
               pers=float(np.sum((pers - true) ** 2)))
    return dict(wid=wid, n=n, feats=feats, last=pers, target=(true - pers).astype(np.float64), sse=sse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--assemble_only', action='store_true')
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    t0 = time.time(); cnt = 0
    if not args.assemble_only:
        for wid in wells:
            cache = os.path.join(WF, f'{wid}.npz')
            if os.path.exists(cache):
                continue
            try:
                r = process_well(wid)
            except Exception as e:
                sys.stderr.write(f'[err] {wid}: {repr(e)}\n'); sys.stderr.flush(); continue
            if r is None:
                sys.stderr.write(f'[skip] {wid}: no result (align/UK/prep fail)\n'); sys.stderr.flush(); continue
            np.savez_compressed(cache, feats=r['feats'], n=r['n'], last=r['last'],
                                target=r['target'], sse_keys=list(r['sse'].keys()),
                                sse_vals=[r['sse'][k] for k in r['sse']])
            cnt += 1
            if cnt % 20 == 0:
                el = time.time() - t0
                log(f'{cnt} computed ({el:.0f}s, {el/cnt:.2f}s/well)')

    # ---- assemble: exp034 点順で全特徴配列を組む ----
    Ntot = len(_W34)
    F = np.full((Ntot, len(FEAT_COLS)), np.nan, np.float32)
    last_arr = np.full(Ntot, np.nan, np.float64)
    tgt_check = np.full(Ntot, np.nan, np.float64)
    produced = []
    sse_acc = {k: 0.0 for k in ['base', 'combined', 'selector', 'uk', 'pers']}
    npts = 0
    for wid in (list_train_wells() if not args.limit else wells):
        cache = os.path.join(WF, f'{wid}.npz')
        if not os.path.exists(cache) or wid not in _SLICE:
            continue
        z = np.load(cache, allow_pickle=True)
        a, b = _SLICE[wid]
        if (b - a) != int(z['n']):
            sys.stderr.write(f'[assemble-skip] {wid}: n mismatch\n'); continue
        F[a:b] = z['feats']
        last_arr[a:b] = float(z['last'])
        tgt_check[a:b] = z['target']
        produced.append(wid)
        keys = list(z['sse_keys']); vals = list(z['sse_vals'])
        for k, v in zip(keys, vals):
            sse_acc[k] += float(v)
        npts += (b - a)

    # alignment 検算(produced 点のみ)
    mask = np.isfinite(tgt_check)
    amax = float(np.max(np.abs(tgt_check[mask] - _TGT[mask]))) if mask.any() else float('nan')
    log(f'assembled: {len(produced)}/{len(_SLICE)} wells, {int(mask.sum()):,} pts, target max|Δ|={amax:.2e}')

    # parity(produced 点上の pooled RMSE)
    if npts > 0:
        log('=== parity (pooled RMSE over produced points) ===')
        for k in ['pers', 'base', 'combined', 'selector', 'uk']:
            log(f'  {k:>9} = {np.sqrt(sse_acc[k]/npts):.4f}')
        log('  expect(full773): pers 15.9099 / base 10.7248 / combined 10.5195 / '
            'selector 10.1683 / uk 10.6217')

    out = dict(well=_W34, target=_TGT, last=last_arr)
    for c in range(len(FEAT_COLS)):
        out[FEAT_COLS[c]] = F[:, c]
    outp = os.path.join(HERE, 'exp170_feats.npz' if not args.limit else 'exp170_feats_smoke.npz')
    np.savez_compressed(outp, **out)
    log(f'saved {outp}  cols={FEAT_COLS}')
    for c in FEAT_COLS:
        x = out[c]; m = np.isfinite(x) & np.isfinite(_TGT)
        cc = np.corrcoef(x[m], _TGT[m])[0, 1] if m.sum() > 1000 else float('nan')
        log(f'  {c:16} corr_target={cc:+.3f}  nan={int(np.isnan(x).sum()):,}')


if __name__ == '__main__':
    main()
