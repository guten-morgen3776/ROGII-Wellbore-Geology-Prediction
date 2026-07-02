"""
exp172 — PF-selector の init_spread スイープ(honest 773 CV)

base = exp166 高速化版 PF-selector。**init_spread だけ**を変えて selector arm の
honest 773 pooled RMSE を測る。exp166 の pf_engine / exp023 の selector を **そのまま再利用**
(PF ロジック/定数/seed 集合は完全同一。変えるのは run_store の init_spread のみ)。

効率: selector 予測のうち spread に依存するのは **base PF だけ**。beam(GR追従 DP)/persistence/
routing(selector_well_code)は spread 非依存なので 1 井 1 回計算して全 spread で再利用する。
→ PF 再実行コスト = base PF × (spread 数) のみ。

健全性: spread=2.0 の selector pooled が exp166 の 10.1683 を、persistence が 15.9099(exp001)を
再現すればハーネス忠実。

  python sweep_spread.py --limit 12          # smoke
  python sweep_spread.py                      # full 773 (background 推奨)
  python sweep_spread.py --spreads 2,3,4.5,5.5
"""
import os, sys, time, csv, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
EXP166 = os.path.abspath(os.path.join(HERE, '..', 'exp166'))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
EXP023 = os.path.abspath(os.path.join(HERE, '..', 'exp023'))
sys.path.insert(0, EXP166); sys.path.insert(0, EXP160); sys.path.insert(0, EXP023)

import pf_engine as eng                                   # exp166 統一 numba エンジン
from pf_common import prep_well, list_train_wells, load_well, train_dir
import exp023_cv as sel                                   # selector / beam(exp166 と同一を再利用)

N_SEEDS = int(os.environ.get('NSEEDS', '128'))
N_PART = int(os.environ.get('NPART', '500'))
SCALE = 5.0                       # base arm deploy scale(exp166 と同一)
ENTROPY = 12345                   # exp166 と同一 seed 集合(paired)
SEL_SCALES = (3.0, 5.0, 8.0, 12.0)
DEFAULT_SPREADS = [2.0, 3.0, 4.5, 5.5]

_TRAIN = train_dir()
SEEDS = np.random.SeedSequence(ENTROPY).generate_state(N_SEEDS).astype(np.int64)


def sp_tag(s):
    """spread 値 -> 安定した列名タグ(例 2.0->'2', 4.5->'4.5')。"""
    return f"{s:g}"


def process_well(wid, spreads):
    """1 井の selector/base SSE を spread 別に返す。beam/pers/routing は spread 非依存で 1 回だけ。"""
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = load_well(wid, _TRAIN)
    ev_mask = hw['TVT_input'].isna().values
    true = S["true"].astype(np.float64)
    n = len(true)
    if n != int(ev_mask.sum()):
        return None                                       # alignment guard
    pers_val = float(S["last_tvt"])
    pers = np.full(n, pers_val)

    # 共有 typewell grid(base/scale 共通)
    S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])

    # ---- spread 非依存の部品(1 回だけ) ----
    beam = sel.run_beam_ensemble(hw, tw)[ev_mask]         # GR 追従 DP, PF 無し
    code, variant, n_eval, z_span = sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = sel.parse_selector_variant(variant)
    round_scale = float(round(scale_v))

    sse_pers = float(np.sum((pers - true) ** 2))

    out = dict(wid=wid, n=n, code=int(code), z_span=float(z_span), sse_pers=sse_pers)

    # ---- spread 依存: base PF を各 spread で再走 ----
    for s in spreads:
        pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=float(s))
        sc = {k: eng.combine(pb, lb, k) for k in SEL_SCALES}
        base_pred = sc[5.0]                               # base arm = scale5(exp160/exp166 base)
        base_s = sc[round_scale] if round_scale in sc else sc[5.0]
        sel_pred = (1.0 - hold_w) * ((1.0 - beam_w) * base_s + beam_w * beam) + hold_w * pers
        out[f"sse_sel_{sp_tag(s)}"] = float(np.sum((sel_pred - true) ** 2))
        out[f"sse_base_{sp_tag(s)}"] = float(np.sum((base_pred - true) ** 2))
    return out


def _cols(spreads):
    cols = ['wid', 'n', 'code', 'z_span', 'sse_pers']
    for s in spreads:
        cols.append(f"sse_sel_{sp_tag(s)}")
        cols.append(f"sse_base_{sp_tag(s)}")
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--spreads', default=','.join(sp_tag(s) for s in DEFAULT_SPREADS),
                    help='カンマ区切りの init_spread 値(例 "2,3,4.5,5.5")')
    ap.add_argument('--out', default='per_well_spread.csv')
    args = ap.parse_args()
    spreads = [float(x) for x in args.spreads.split(',') if x.strip()]

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    cols = _cols(spreads)
    part = os.path.join(HERE, args.out)

    # resume(同一 spread 集合前提。列不一致なら中断)
    done = set()
    if os.path.exists(part) and os.path.getsize(part) > 0:
        try:
            prev = pd.read_csv(part)
            if list(prev.columns) != cols:
                sys.stderr.write('[abort] 既存 CSV の列が今回の spreads と不一致。--out を変えるか削除して。\n')
                sys.stderr.write(f'  既存 : {list(prev.columns)}\n  今回 : {cols}\n')
                sys.exit(1)
            done = set(prev.wid.astype(str))
        except Exception:
            pass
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
            r = process_well(wid, spreads)
        except Exception as e:
            sys.stderr.write(f'[err] {wid}: {repr(e)}\n'); sys.stderr.flush()
            continue
        if r is None:
            continue
        row = [r['wid'], r['n'], r['code'], f"{r['z_span']:.6f}", f"{r['sse_pers']:.8e}"]
        for s in spreads:
            row.append(f"{r[f'sse_sel_{sp_tag(s)}']:.8e}")
            row.append(f"{r[f'sse_base_{sp_tag(s)}']:.8e}")
        wr.writerow(row); f.flush(); os.fsync(f.fileno())
        cnt += 1
        if cnt % 25 == 0:
            el = time.time() - t0
            sys.stderr.write(f'{cnt} done ({el:.0f}s, {el/cnt:.2f}s/well)\n'); sys.stderr.flush()
    f.close()

    # ---- 集計(pooled RMSE per spread) ----
    df = pd.read_csv(part)
    NN = int(df.n.sum())
    per_pooled = float(np.sqrt(df['sse_pers'].sum() / NN))
    sys.stderr.write(f'\n=== exp172 done: {len(df)} wells, {NN} pts, {time.time()-t0:.0f}s ===\n')
    sys.stderr.write(f'persistence pooled = {per_pooled:.4f}  (expect 15.9099 @773)\n')
    sys.stderr.write(f'{"spread":>8} | {"selector":>10} | {"base":>10}\n')
    sys.stderr.write('-' * 34 + '\n')
    for s in spreads:
        sel_p = float(np.sqrt(df[f'sse_sel_{sp_tag(s)}'].sum() / NN))
        base_p = float(np.sqrt(df[f'sse_base_{sp_tag(s)}'].sum() / NN))
        note = ''
        if abs(s - 2.0) < 1e-9:
            note = '  <- expect selector~10.1683 / base~10.7248 @773 (exp166 parity)'
        sys.stderr.write(f'{s:8g} | {sel_p:10.4f} | {base_p:10.4f}{note}\n')


if __name__ == '__main__':
    main()
