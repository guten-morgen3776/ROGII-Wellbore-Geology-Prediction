"""
exp169 — 6-arm honest-CV 残差 Gram を作る(exp041 の後継ブレンド解析の土台)。

目的: ユーザ依頼のブレンド {PF-blend, persistence, beam, UK} を「PF 再実行ゼロ」で
解析的に探索するための per-well 残差 Gram を用意する。exp166 は {base,t8,combined,kde,
beam,pers,selector} の Gram を持つが **UK が無い**。UK を足すには UK×PF-arm の cross 項が
要り、それには per-point PF 残差が必要(exp166 は Gram のみ保存で per-point を捨てている)。

本スクリプトは exp166 の pf_engine を **そのまま**(bit 一致)使い、必要な 6 arm の per-point
残差を well ごとに計算 → 6x6 Gram を保存する。UK と persistence は exp034_components.npz の
per-point 配列(uk_delta=offset-UK K=4=10.6414=exp117 の素 UK、target=true-last)から取り、
**method 非依存の target で per-well 点順を厳密照合**(alignment 保証)。

ARM 順(本 exp): 0 base, 1 combined, 2 beam, 3 selector, 4 pers, 5 uk

affine ブレンド(Σw=1, 実重み)の残差は Σ w_a r_a なので、この残差 Gram だけで
  - 任意 affine ブレンドの honest pooled RMSE = wᵀ G w
  - per-well oracle affine 重み(Σw=1 制約 QP)
  - exp041 型 学習 per-well combiner / exp168 型 rescue gate
が全て leak-free に計算できる(真値は Gram 内で相殺)。

  EXP/exp008/.venv/bin/python EXP/exp169/build_gram6.py --limit 8   # smoke(parity+alignment)
  EXP/exp008/.venv/bin/python EXP/exp169/build_gram6.py             # full 773(background ~1h)
"""
import os, sys, time, csv
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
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
SEL_SCALES = (3.0, 5.0, 8.0, 12.0)
ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk']
NA = len(ARMS)

_TRAIN = train_dir()
SEEDS = np.random.SeedSequence(ENTROPY).generate_state(N_SEEDS).astype(np.int64)

# ---- exp034 per-point UK/target (aligned to exp166 points; verified same well set/order) ----
_E34 = np.load(EXP034, allow_pickle=True)
_UKD = _E34['uk_delta'].astype(np.float64)      # UK delta from last (signed)
_TGT = _E34['target'].astype(np.float64)        # true - last (method-independent anchor)
_W34 = _E34['well'].astype(str)
# ---- exp117 offset-UK setup (UK arm = augment_k4_a1; ユーザ指定の exp117 UK) ----
import glob as _glob
_UK_FILES = sorted(_glob.glob(os.path.join(guk.INPUT, 'train', '*__horizontal_well.csv')))
print(f'[UK] exp117 reference/variogram/groups from {len(_UK_FILES)} wells ...', flush=True)
_REF, _CLOUD, _CLOUDS = guk.build_reference(_UK_FILES)
_VGM = guk.fit_global_variograms(_REF, _CLOUDS, verbose=True)
_GRPS = guk.load_groups()
_REF['grp'] = _REF.index.map(lambda w: _GRPS.get(w, -999))
_SP_AUG = dict(name='augment_k4_a1', mode='augment', k=4, n_aug=1)   # exp117 最良 config


def _uk_augment(hw, wid, true, n):
    """exp117 augment_k4_a1 UK を eval 点で計算し、build_gram6 の ev 順に整合させて返す (n,)。"""
    df = hw.dropna(subset=['TVT', 'Z', 'X', 'Y']).reset_index(drop=True)   # exp117 と同一前処理
    res = guk.predict_well_grp(df, wid, _REF, _CLOUD, _VGM, _SP_AUG)
    if res is None:
        return None
    p_full, anchor, kn = res
    ev = ~kn
    p_ev = np.asarray(p_full, float)[ev]
    true_ev = df['TVT'].values[ev]
    if len(p_ev) != n or float(np.max(np.abs(true_ev - true))) > 1e-4:
        return None                      # ev 集合/順が PF arm と不一致 → 井をスキップ(alignment guard)
    return p_ev


# per-well [start,end) contiguous slices (exp034 well array is grouped per well)
_SLICE = {}
_i = 0
W34n = len(_W34)
while _i < W34n:
    w = _W34[_i]
    j = _i
    while j < W34n and _W34[j] == w:
        j += 1
    _SLICE[w] = (_i, j)
    _i = j


# ---------- combined-ref build (exp132 ramp), copied verbatim from exp166 run_variants ----------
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
    hw = hw.copy()
    hw['incl'] = incl_deg(hw)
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

    # ---- alignment against exp034 via method-independent target = true - last ----
    if wid not in _SLICE:
        raise RuntimeError(f'{wid} not in exp034 slices')
    a, b = _SLICE[wid]
    if (b - a) != n:
        raise RuntimeError(f'{wid} n mismatch exp034={b - a} here={n}')
    tgt34 = _TGT[a:b]
    tgt_mine = true - pers
    amax = float(np.max(np.abs(tgt_mine - tgt34)))
    if amax > 5e-2:   # float32 cancellation in exp034 target ~1e-3; gross misalign would be many ft
        raise RuntimeError(f'{wid} target misaligned max|d|={amax:.3e}')
    # ---- UK arm = exp117 augment_k4_a1(ユーザ指定)を eval 点で計算(ev 順 = PF arm と整合) ----
    p_uk = _uk_augment(hw, wid, true, n)
    if p_uk is None:
        return None                      # UK alignment 失敗井はスキップ(=集計から除外, まず起きない)

    # ---- PF arms (exp166 engine, bit-identical) ----
    S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    base = eng.combine(pb, lb, SCALE)
    bs = build_setup(hw, n, ev_idx, hw['X'].values[ev_mask], hw['Y'].values[ev_mask])
    pc, lc = eng.run_store(S, 'combined', SEEDS, n_particles=N_PART, init_spread=SPREAD, build=bs)
    combined = eng.combine(pc, lc, SCALE)
    beam = sel.run_beam_ensemble(hw, tw)[ev_mask]
    # selector: scale-route base seeds + beam-mix + persistence-hold (exp023)
    sc = {s: eng.combine(pb, lb, s) for s in SEL_SCALES}
    code, variant, n_eval, z_span = sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = sel.parse_selector_variant(variant)
    base_s = sc[float(round(scale_v))] if float(round(scale_v)) in sc else sc[5.0]
    selector = (1 - hold_w) * ((1 - beam_w) * base_s + beam_w * beam) + hold_w * pers

    preds = np.stack([base, combined, beam, selector,
                      np.full(n, pers), p_uk], axis=0)         # (6, n) predictions; uk=exp117 augment
    R = preds - true                                          # (6, n) residuals
    gram = R @ R.T
    sumerr = R.sum(axis=1)
    # leak-free per-arm delta moments (delta = pred - last; no truth)
    delta = preds - pers                                      # (6, n)
    dmean = delta.mean(axis=1)
    dabsmean = np.abs(delta).mean(axis=1)
    dstd = delta.std(axis=1)
    return dict(wid=wid, n=n, code=int(code), z_span=float(z_span),
                fold=-1, gram=gram, sumerr=sumerr, uk_align=amax,
                dmean=dmean, dabsmean=dabsmean, dstd=dstd)


def _row_cols():
    cols = ['wid', 'n', 'code', 'z_span', 'fold', 'uk_align']
    cols += [f'se_{a}' for a in ARMS]
    cols += [f'dm_{a}' for a in ARMS]       # leak-free: mean(pred_a - last)
    cols += [f'dam_{a}' for a in ARMS]      # leak-free: mean|pred_a - last|
    cols += [f'ds_{a}' for a in ARMS]       # leak-free: std(pred_a - last)
    for i in range(NA):
        for j in range(i, NA):
            cols.append(f'g_{i}_{j}')
    return cols


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='per_well6.csv')
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    part = os.path.join(HERE, args.out)
    done = set()
    if os.path.exists(part) and os.path.getsize(part) > 0:
        try:
            done = set(pd.read_csv(part).wid.astype(str))
        except Exception:
            pass
    cols = _row_cols()
    new = not os.path.exists(part) or os.path.getsize(part) == 0
    f = open(part, 'a', newline='')
    wr = csv.writer(f)
    if new:
        wr.writerow(cols)

    t0 = time.time(); cnt = 0
    for wid in wells:
        if wid in done:
            continue
        try:
            r = process_well(wid)
        except Exception as e:
            sys.stderr.write(f'[err] {wid}: {repr(e)}\n'); sys.stderr.flush()
            continue
        if r is None:
            continue
        row = [r['wid'], r['n'], r['code'], f"{r['z_span']:.6f}", r['fold'], f"{r['uk_align']:.2e}"]
        row += [f"{x:.8e}" for x in r['sumerr']]
        row += [f"{x:.8e}" for x in r['dmean']]
        row += [f"{x:.8e}" for x in r['dabsmean']]
        row += [f"{x:.8e}" for x in r['dstd']]
        for i in range(NA):
            for j in range(i, NA):
                row.append(f"{r['gram'][i, j]:.8e}")
        wr.writerow(row); f.flush()
        cnt += 1
        if cnt % 25 == 0:
            el = time.time() - t0
            sys.stderr.write(f'{cnt} done ({el:.0f}s, {el / cnt:.2f}s/well)\n'); sys.stderr.flush()
    f.close()

    # summary parity (only meaningful on full run)
    df = pd.read_csv(part)
    N = int(df.n.sum())
    def pooled(idx):
        return float(np.sqrt(df[f'g_{idx}_{idx}'].sum() / N))
    print(f'\n=== exp169 gram6: {len(df)} wells, {N} pts, {time.time() - t0:.0f}s ===')
    print(f'max uk_align = {df.uk_align.max():.2e}  (target alignment; want <1e-3)')
    for i, a in enumerate(ARMS):
        print(f'  {a:>9} pooled = {pooled(i):.4f}')
    print('expect: base 10.7248 / combined 10.5195 / beam 15.6972 / selector 10.1683 / '
          'pers 15.9099 / uk 10.6217 (exp117 augment_k4_a1)')


if __name__ == '__main__':
    main()
