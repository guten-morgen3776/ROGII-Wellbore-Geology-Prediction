"""
exp020 Rung 0.5 — 状態依存ロバストネス probe（heteroscedastic σ の手作り版・JAX不要）

目的（Rung0 の含意を安く検証）:
  Rung0 で global調整の利得は「重テール井に集中・易井は犠牲」= 一律 robust_thresh の
  状態依存トレードオフ壁、と判明。これは DPF の per-state σ が核心的に狙える壁。
  → JAX(数日)に入る前に、numpy で**状態依存の観測ノイズ s_t**を手作りで入れ、
     同一忠実度 honest OOF で global-best #56(~10.5) を割れるかを数時間で判定する。

機構（rung0_global_tune.pf_single に実装済の adapt_*）:
  GR と filter推定GR の食い違い(raw GR単位)の EMA mm が大きい所で s_t = gs·(1+inflation)。
  → GR を局所的に信頼せず motion 優位 → 重テール井の GR-lock 破綻を防ぐ。a_alpha=0 で無効=元PF bit恒等。

実験:
  base = #56(global-best, rung0_best_params.json) と default の2系統に、適応4パラメータ
  (adapt_alpha/ema/thresh/cap)を Sobol で振る。control(adapt off)も含め GroupKFold-OOF。
  判定 = control#56 pooled に対し adaptive-OOF が同一忠実度で有意に下回るか(paired bootstrap)。
  → 下回れば DPF の per-state σ に realizable な伸びしろ = Rung1/2 へ go。

使い方:
  python rung0_5_adaptive.py --evaluate [--n56 32 --ndef 8 --seeds 16 --particles 300 --proc 9]
  python rung0_5_adaptive.py --verify   [--verify-seeds 32 --verify-particles 500]
"""
import os, json, pickle, argparse, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

import rung0_global_tune as r0

HERE = os.path.dirname(os.path.abspath(__file__))
MATRIX_NPZ = os.path.join(HERE, 'rung0_5_matrix.npz')
META_PKL = os.path.join(HERE, 'rung0_5_meta.pkl')
RES_JSON = os.path.join(HERE, 'rung0_5_result.json')

# 適応パラメータ箱: name, lo, hi, log
ADAPT_SPEC = [
    ('adapt_alpha',  0.2,  6.0,  True),   # s_t 膨張の傾き(0=無効)
    ('adapt_ema',    0.02, 0.4,  True),   # mismatch EMA の減衰(小=長記憶)
    ('adapt_thresh', 0.3,  2.5,  False),  # gs 単位: mm/gs がこれを超えたら膨張
    ('adapt_cap',    1.0,  8.0,  True),   # s_t 追加倍率の上限
]


def _adapt_sample(n, seed):
    d = len(ADAPT_SPEC)
    try:
        from scipy.stats import qmc
        u = qmc.Sobol(d=d, scramble=True, seed=seed).random(n)
    except Exception:
        u = np.random.default_rng(seed).random((n, d))
    out = []
    for row in u:
        a = {}
        for i, (name, lo, hi, log) in enumerate(ADAPT_SPEC):
            a[name] = float(np.exp(np.log(lo) + row[i] * (np.log(hi) - np.log(lo)))) if log \
                else float(lo + row[i] * (hi - lo))
        out.append(a)
    return out


def make_cands(n56, ndef, seed=0):
    """0=control#56(adapt off), 1=control-default(adapt off), 以降=適応変種。"""
    sel = json.load(open(r0.BEST_JSON))
    base56 = sel['best_params']            # 12 base params, adapt キー無し→ p.get で off
    cands = [dict(base56), dict(r0.DEFAULTS)]
    tags = ['ctrl#56', 'ctrl-default']
    for a in _adapt_sample(n56, seed):
        c = dict(base56); c.update(a); cands.append(c); tags.append('adapt#56')
    for a in _adapt_sample(ndef, seed + 1):
        c = dict(r0.DEFAULTS); c.update(a); cands.append(c); tags.append('adapt-def')
    return cands, tags


def _eval_matrix(cands, n_seeds, n_particles, n_proc):
    cache = pickle.load(open(r0.CACHE_PKL, 'rb'))
    n_vec = np.array([cw['n'] for cw in cache], dtype=float)
    groups = np.array([cw['group'] for cw in cache])
    M = np.zeros((len(cands), len(cache)))
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(
            max_workers=n_proc, initializer=r0._eval_init,
            initargs=(r0.CACHE_PKL, r0.TRUTH_PKL, cands, n_seeds, n_particles)) as ex:
        for ci, sse in ex.map(r0._eval_candidate, range(len(cands))):
            M[ci] = sse
            done += 1
            el = time.time() - t0
            print(f'  cand {done}/{len(cands)} pooled={np.sqrt(sse.sum()/n_vec.sum()):.4f}'
                  f'  ({el:.0f}s, ~{el/done*(len(cands)-done):.0f}s left)', flush=True)
    return M, n_vec, groups


def _report(M, n_vec, groups, tags, n_seeds, n_particles):
    pooled = np.array([r0._pooled(M[c], n_vec) for c in range(M.shape[0])])
    tags = np.array(tags)
    ctrl56 = pooled[0]
    ctrldef = pooled[1]
    print(f'\n==================== Rung 0.5 結果 ({n_seeds}x{n_particles}) ====================')
    print(f'  control#56 (adapt off)     = {ctrl56:.4f}   ← 倒すべき global-best')
    print(f'  control-default (adapt off)= {ctrldef:.4f}')

    # 適応#56 のうち control#56 を含めた GroupKFold-OOF（fold毎に adapt有無/強度を選択）
    idx56 = [0] + list(np.where(tags == 'adapt#56')[0])     # control#56 + 適応#56
    M56 = M[idx56]
    oof_sse, assigned, winners = r0._groupkfold_oof(M56, n_vec, groups, K=5)
    oof56 = r0._pooled(oof_sse[assigned], n_vec[assigned])
    lo, hi = r0._bootstrap_ci(oof_sse, n_vec, assigned)
    # control#56 の per-well SSE = M[0]、同一忠実度で adaptive-OOF との paired Δ
    d_lo, d_hi, d_med = r0._bootstrap_paired_delta(M[0], oof_sse, n_vec, assigned)
    delta = ctrl56 - oof56
    best_adapt_c = idx56[int(np.argmin([r0._pooled(M[c], n_vec) for c in idx56]))]

    print(f'\n  適応#56 honest GroupKFold-OOF = {oof56:.4f}  [95% well-boot {lo:.3f}, {hi:.3f}]')
    print(f'  best-in-sample 適応#56        = {pooled[best_adapt_c]:.4f} (cand#{best_adapt_c})')
    # winners は M56(=idx56) 内の行番号。0 = control#56(適応不採用)。
    chose_adapt = sum(1 for w in winners if w != 0)
    print(f'  fold winners(adapt採用 {chose_adapt}/5): {winners}  (0=control#56=適応不採用)')
    print(f'\n  ★同一忠実度Δ = control#56 - 適応OOF = {delta:+.4f}ft  [95% paired {d_lo:+.3f}, {d_hi:+.3f}]')

    if d_lo > 0.05:
        print(f'  => Δ下限 {d_lo:+.3f} > 0: 状態依存ロバストネスが global-best を有意に改善 '
              f'→ DPF の per-state σ に realizable 伸びしろ = Rung1/2 へ go')
    elif delta > 0.05:
        print(f'  => 改善は点推定のみ(Δ下限 {d_lo:+.3f}<=0): 弱い。verify(32x500)で要確認')
    else:
        print(f'  => 手作り状態依存σは global-best を改善せず(Δ={delta:+.3f}) '
              f'→ この信号では per-state に realizable 伸びしろ薄い(留保: 信号選択次第)')

    # 適応-default が control#56 を超えるか（状態依存 > global調整 の直接対決）
    idxdef = list(np.where(tags == 'adapt-def')[0])
    if idxdef:
        best_def = min(r0._pooled(M[c], n_vec) for c in idxdef)
        print(f'\n  参考: 適応-default best-in-sample = {best_def:.4f} '
              f'(< control#56 {ctrl56:.4f} なら「状態依存 > global調整」)')
    return dict(ctrl56=ctrl56, ctrldef=ctrldef, oof56=oof56, oof_ci=[lo, hi],
                delta=delta, paired_ci=[d_lo, d_hi], best_adapt_cand=int(best_adapt_c),
                fold_winners=winners, n_seeds=n_seeds, n_particles=n_particles)


def evaluate(n56, ndef, n_seeds, n_particles, n_proc, seed=0):
    cands, tags = make_cands(n56, ndef, seed)
    print(f'[evaluate] {len(cands)} cands (ctrl2 + adapt#56 {n56} + adapt-def {ndef}) '
          f'@ {n_seeds}x{n_particles} proc={n_proc}', flush=True)
    M, n_vec, groups = _eval_matrix(cands, n_seeds, n_particles, n_proc)
    np.savez(MATRIX_NPZ, M=M, n=n_vec)
    pickle.dump(dict(cands=cands, tags=tags, groups=groups,
                     n_seeds=n_seeds, n_particles=n_particles), open(META_PKL, 'wb'))
    res = _report(M, n_vec, groups, tags, n_seeds, n_particles)
    res['best_adapt_params'] = cands[res['best_adapt_cand']]
    json.dump(res, open(RES_JSON, 'w'), indent=2, default=float)
    print(f'\nsaved -> {MATRIX_NPZ}, {RES_JSON}')
    print('best 適応#56 params:', {k: round(cands[res['best_adapt_cand']].get(k, 0), 4)
                                   for k in ['adapt_alpha', 'adapt_ema', 'adapt_thresh', 'adapt_cap']})


def verify(n_seeds=32, n_particles=500, n_proc=9):
    """control#56 と best適応#56 を高忠実度で再測し同一忠実度Δの転送を確認。"""
    meta = pickle.load(open(META_PKL, 'rb'))
    res = json.load(open(RES_JSON))
    cands = meta['cands']
    pool = [0, res['best_adapt_cand']]   # control#56, best適応#56
    sub = [cands[c] for c in pool]
    print(f'[verify] control#56 vs best適応#56 @ {n_seeds}x{n_particles}', flush=True)
    M, n_vec, groups = _eval_matrix(sub, n_seeds, n_particles, n_proc)
    c56 = r0._pooled(M[0], n_vec)
    cad = r0._pooled(M[1], n_vec)
    # well単位 paired delta（同一忠実度）
    d_lo, d_hi, d_med = r0._bootstrap_paired_delta(M[0], M[1], n_vec, np.ones(len(n_vec), bool))
    print(f'  control#56  = {c56:.4f}')
    print(f'  best適応#56 = {cad:.4f}')
    print(f'  ★同一忠実度Δ = {c56 - cad:+.4f}ft  [95% paired {d_lo:+.3f}, {d_hi:+.3f}]'
          f'  (探索16x300のΔ={res["delta"]:+.3f})')
    if d_lo > 0.05:
        print('  => 高忠実度でも有意改善 → 状態依存σの伸びしろ確定 → Rung1/2 go')
    else:
        print('  => 高忠実度でΔ消失/非有意 → 手作りσでは伸びしろ薄い')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--n56', type=int, default=32)
    ap.add_argument('--ndef', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=16)
    ap.add_argument('--particles', type=int, default=300)
    ap.add_argument('--verify-seeds', type=int, default=32)
    ap.add_argument('--verify-particles', type=int, default=500)
    ap.add_argument('--proc', type=int, default=9)
    args = ap.parse_args()
    if args.evaluate:
        evaluate(args.n56, args.ndef, args.seeds, args.particles, args.proc)
    if args.verify:
        verify(args.verify_seeds, args.verify_particles, args.proc)
    if not (args.evaluate or args.verify):
        ap.print_help()


if __name__ == '__main__':
    main()
