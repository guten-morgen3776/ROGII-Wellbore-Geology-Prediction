"""
exp020 Rung 0 — numpy PF の全域ハイパラ探索（JAX不要 / de-riskラダー第0段）

目的（EXP/exp020/README.md §2）:
  生PF(773フル honest CV=11.08)をグローバルなスカラ・ハイパラだけで調整したとき、
  どこまで下がるか＝「globalの天井」を 773フルで誠実に測る。→ Gate A の判定材料。

設計（READMEの "CMA-ES" からの意図的な変更とその理由）:
  CMA-ES は逐次評価(=全773 PF を1評価ごと)で、1評価70-80分(@128x500)では局所反復が重い。
  代わりに **Sobol設計 + キャッシュ行列 + GroupKFold-OOF選択** を採る:
    (1) 773井の leak-free 配列を一度だけキャッシュ（CSV再パース除去）。
    (2) パラメータ箱を Sobol で N_CAND 点サンプリング（完全並列・逐次依存なし）。
    (3) 候補×全井の SSE 行列 M[cand, well] を並列計算（一度きり）。
    (4) selection は行列上で軽量に: typewell-GroupKFold で「学習foldで最良の
        グローバル候補を選び held-out fold に適用」→ pooled OOF = honest な天井。
  グローバルスカラは少数なので「評価(高コスト)」と「fold選択(軽量)」を分離でき、
  honest OOF が候補行列の上で安価に得られる。これが行列アーキの主眼。

評価規律（CLAUDE.md ★必読 / dedup メモリ）:
  - スコアは必ず 773フル。集計検算 = flat persistence pooled が 15.9099 に一致（一致しなければ集計バグ）。
  - CV主軸 = typewell-GroupKFold（NNではないが手続きを揃える。global選択の過学習を測る）。
  - リーク規律: 真 TVT は **スコアリングのみ**。PF には一切渡さない（truth キャッシュを別管理）。

正しさのアンカー（--selftest）:
  デフォルトパラメータ + n_particles=500 で、exp009 の本物 run_particle_filter と
  **RNG列まで一致**(bit恒等, exp014規律)させる。これが通って初めて 11.08 再現を保証でき、
  探索の土台が信用できる。

使い方:
  # 0) 依存: numpy/pandas/scipy(qmc)/sklearn。venv: EXP/exp008/.venv
  python rung0_global_tune.py --selftest                 # bit恒等チェック（数井, 数十秒）
  python rung0_global_tune.py --probe                    # 小規模タイミング計測
  python rung0_global_tune.py --build-cache              # 773井キャッシュ生成（1回）
  python rung0_global_tune.py --evaluate                 # SSE行列を計算（重い・並列）
  python rung0_global_tune.py --select                   # 行列から OOF天井を算出（軽い）
  python rung0_global_tune.py --verify                   # baseline+上位候補を128x500で再測
  python rung0_global_tune.py --all                      # build→evaluate→select を順に
"""
import os, sys, glob, json, pickle, argparse, warnings, time
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN_DIR = os.path.join(ROOT, 'input', 'train')
GROUPS_CSV = os.path.join(ROOT, 'EDA', 'typewell_groups.csv')

CACHE_PKL = os.path.join(HERE, 'rung0_cache.pkl')     # leak-free predictor arrays（PFに渡す）
TRUTH_PKL = os.path.join(HERE, 'rung0_truth.pkl')     # 真TVT（スコアリング専用・PFに渡さない）
MATRIX_NPZ = os.path.join(HERE, 'rung0_matrix.npz')   # SSE行列 M[cand,well], n[well]
META_PKL = os.path.join(HERE, 'rung0_meta.pkl')       # candidates, wids, groups
BEST_JSON = os.path.join(HERE, 'rung0_best_params.json')

PERSIST_ANCHOR = 15.9099   # exp001 773フル flat persistence pooled（集計検算用）
RAW_PF_CV = 11.08          # exp012 生PF 773フル honest CV（Gate A の比較基準）

# ----------------------------------------------------------------------------
# パラメータ箱: name -> (default, lo, hi, log)
#   default は元PF(predict_min.py / pf_only_cv.py)の定数と厳密一致（bit恒等の土台）
# ----------------------------------------------------------------------------
PARAM_SPEC = [
    # name              default     lo        hi       log
    ('MOM',             0.998,      0.990,    1.000,   False),  # rate momentum
    ('VN',              0.002,      0.0005,   0.010,   True),   # rate process noise
    ('PN',              0.005,      0.001,    0.020,   True),   # pos process noise
    ('RP',              0.1,        0.0,      0.5,     False),  # resample pos jitter
    ('RR',              0.001,      0.0,      0.005,   False),  # resample rate jitter
    ('RESAMP',          0.5,        0.2,      0.8,     False),  # n_eff threshold frac
    ('gs_scale',        1.0,        0.5,      2.0,     True),   # obs-noise multiplier
    ('init_spread',     2.0,        0.5,      5.0,     True),   # pos init std
    ('rate_init_noise', 0.01,       0.001,    0.05,    True),   # rate init noise
    ('robust_thresh',   600.0,      50.0,     1000.0,  True),   # d^2 robust clip
    ('clip_margin',     100.0,      20.0,     300.0,   True),   # tvt clip beyond typewell range
    ('ens_scale',       5.0,        1.0,      20.0,    True),   # seed lik-ensemble temperature
]
PARAM_NAMES = [s[0] for s in PARAM_SPEC]
DEFAULTS = {s[0]: s[1] for s in PARAM_SPEC}


def vec_to_params(vec):
    """Sobol正規ベクトル[0,1]^d -> パラメータdict（log軸は対数一様）。"""
    p = {}
    for i, (name, default, lo, hi, log) in enumerate(PARAM_SPEC):
        u = float(vec[i])
        if log:
            p[name] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
        else:
            p[name] = float(lo + u * (hi - lo))
    return p


# ============================================================================
# 1) キャッシュ生成: 773井の leak-free 配列 + 真TVT(別管理) + typewell_group
# ============================================================================
def _typewell_group_map():
    m = {}
    if os.path.isfile(GROUPS_CSV):
        g = pd.read_csv(GROUPS_CSV)
        for _, r in g.iterrows():
            m[str(r['case'])] = int(r['typewell_group'])
    return m


def _build_well_cache(wid, gmap):
    """元PF(run_particle_filter)が参照する全量を leak-free に事前計算。"""
    hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__typewell.csv'))

    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev_mask = hw['TVT_input'].isna().values
    ev_pos = np.where(ev_mask)[0]
    n = int(ev_mask.sum())

    if n == 0 or len(kn) == 0:
        return None, None

    last = kn.iloc[-1]
    last_tvt = float(last['TVT_input'])
    last_Z = float(last['Z'])
    last_MD = float(last['MD'])

    # 観測ノイズ尺度 gs（データ由来・元コード厳密一致: fillna(0), nanstd, clip10-60）
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    # 初期レート ir（last 30 known）
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values)
    dz = np.diff(tail['Z'].values)
    dm = np.diff(tail['MD'].values)
    msk = dm > 0
    ir = float(np.median((dt + dz)[msk] / dm[msk])) if msk.sum() >= 3 else 0.0

    # 評価行の GR（full hw を補間 → eval 位置を抽出, 元コード厳密一致）
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev_pos]
    md_v = hw['MD'].values.astype(float)[ev_pos]
    z_v = hw['Z'].values.astype(float)[ev_pos]

    cw = dict(
        wid=wid, n=n,
        tw_tvt=tw_tvt, tw_gr=tw_gr,
        md_v=md_v, z_v=z_v, gr_v=gr_v,
        last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD,
        ls=last_tvt + last_Z, ir=ir, gs=gs,
        group=gmap.get(wid, -1),
    )
    # 真TVT は別管理（スコアリング専用・PFに渡さない）
    truth = hw['TVT'].values.astype(float)[ev_pos]
    return cw, truth


def build_cache(n_proc=8):
    # 逐次でよい: 773井の CSV パースは I/O bound で数十秒。spawn の pickle 制約も回避。
    wids = sorted(os.path.basename(f).split('__')[0]
                  for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    gmap = _typewell_group_map()
    print(f'[cache] building for {len(wids)} wells ...', flush=True)

    cache, truth = [], []
    for i, wid in enumerate(wids, 1):
        cw, tr = _build_well_cache(wid, gmap)
        if cw is not None:
            cache.append(cw)
            truth.append(tr)
        if i % 100 == 0:
            print(f'  ...{i}/{len(wids)}', flush=True)

    # singleton group の補完（未登録井は固有グループ）
    next_g = max([cw['group'] for cw in cache if cw['group'] >= 0], default=-1) + 1000
    for cw in cache:
        if cw['group'] < 0:
            cw['group'] = next_g
            next_g += 1

    pickle.dump(cache, open(CACHE_PKL, 'wb'))
    pickle.dump(truth, open(TRUTH_PKL, 'wb'))
    tot_n = sum(cw['n'] for cw in cache)
    ng = len(set(cw['group'] for cw in cache))
    print(f'[cache] saved {len(cache)} wells, {tot_n} eval pts, {ng} typewell groups')
    print(f'        -> {CACHE_PKL}\n        -> {TRUTH_PKL}')
    return cache, truth


# ============================================================================
# 2) パラメトライズPF（キャッシュ上で動く）— デフォルトで元PFと bit恒等
# ============================================================================
def pf_single(cw, p, seed, n_particles):
    """単一seed PF。p=DEFAULTS かつ n_particles=500 で元 run_particle_filter と
    RNG列・演算が厳密一致するよう、乱数の引く順序まで元コードを踏襲。"""
    tw_tvt, tw_gr = cw['tw_tvt'], cw['tw_gr']
    md_v, z_v, gr_v = cw['md_v'], cw['z_v'], cw['gr_v']
    n = cw['n']
    N = n_particles
    rng = np.random.default_rng(seed)

    pos = cw['ls'] + p['init_spread'] * rng.standard_normal(N)
    rate = cw['ir'] + p['rate_init_noise'] * rng.standard_normal(N)
    w = np.ones(N) / N
    gs = cw['gs'] * p['gs_scale']

    MOM, VN, PN = p['MOM'], p['VN'], p['PN']
    RP, RR, RESAMP = p['RP'], p['RR'], p['RESAMP']
    rthr, cmar = p['robust_thresh'], p['clip_margin']
    clip_lo, clip_hi = tw_tvt[0] - cmar, tw_tvt[-1] + cmar

    # --- 状態依存ロバストネス (Rung0.5: heteroscedastic σ の手作り版) ---
    # GR と filter推定GR の食い違い(raw GR単位)の EMA mm が大きい所で観測ノイズ s_t を膨らます
    # → GR を局所的に信頼せず motion 優位に → 重テール井の GR-lock 破綻を防ぐ。
    # a_alpha==0 で完全に無効=元PFと bit恒等(RNG列も不変, s_t=gs)。mm は遅延参照(循環なし)。
    a_alpha = p.get('adapt_alpha', 0.0)
    a_ema = p.get('adapt_ema', 0.1)
    a_thr = p.get('adapt_thresh', 1.0)
    a_cap = p.get('adapt_cap', 4.0)
    mm = 0.0

    res = np.empty(n)
    prev_MD = cw['last_MD']
    log_lik = 0.0

    for i in range(n):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], clip_lo, clip_hi)
        pos = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        if a_alpha > 0.0:
            s_t = gs * (1.0 + min(a_alpha * max(mm / gs - a_thr, 0.0), a_cap))  # 前ステップmm由来(遅延)
        else:
            s_t = gs
        d = (gr_v[i] - eg) / s_t
        lk = np.exp(-0.5 * np.minimum(d ** 2, rthr))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        if a_alpha > 0.0:   # 重み付き推定GRとの残差で mm を更新(RNG不使用=alpha=0で無影響)
            mm = (1.0 - a_ema) * mm + a_ema * abs(gr_v[i] - float((w * eg).sum()))

        n_eff = 1.0 / (w ** 2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w)
            u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]

    return res, log_lik


def pf_ensemble(cw, p, n_seeds, n_particles):
    """seed lik-weighted ensemble（元 run_pf_lik_ensemble と同一の重み付け）。"""
    preds, liks = [], []
    for s in range(n_seeds):
        r, ll = pf_single(cw, p, s, n_particles)
        preds.append(r)
        liks.append(ll)
    liks = np.array(liks)
    liks_n = liks - liks.max()
    weights = np.exp(liks_n / p['ens_scale'])
    weights /= weights.sum()
    return (weights[:, None] * np.stack(preds, 0)).sum(0)


# ============================================================================
# 3) SSE行列の並列計算（候補 × 全井）
# ============================================================================
_G = {}


def _eval_init(cache_path, truth_path, candidates, n_seeds, n_particles):
    _G['cache'] = pickle.load(open(cache_path, 'rb'))
    _G['truth'] = pickle.load(open(truth_path, 'rb'))
    _G['cands'] = candidates
    _G['n_seeds'] = n_seeds
    _G['n_particles'] = n_particles


def _eval_candidate(ci):
    cache, truth = _G['cache'], _G['truth']
    p = _G['cands'][ci]
    ns, npart = _G['n_seeds'], _G['n_particles']
    sse = np.zeros(len(cache))
    for wi, cw in enumerate(cache):
        if cw['n'] == 0:
            continue
        pred = pf_ensemble(cw, p, ns, npart)
        d = pred - truth[wi]
        sse[wi] = float(d @ d)
    return ci, sse


def _sample_box(los, his, n, seed=0):
    """指定 [los,his] 箱内を Sobol（log軸は対数一様）でサンプル → param dict のリスト。"""
    d = len(PARAM_SPEC)
    try:
        from scipy.stats import qmc
        u = qmc.Sobol(d=d, scramble=True, seed=seed).random(n)
    except Exception:
        u = np.random.default_rng(seed).random((n, d))
    out = []
    for row in u:
        p = {}
        for i, (name, default, glo, ghi, log) in enumerate(PARAM_SPEC):
            lo, hi = los[i], his[i]
            if log:
                p[name] = float(np.exp(np.log(lo) + row[i] * (np.log(hi) - np.log(lo))))
            else:
                p[name] = float(lo + row[i] * (hi - lo))
        out.append(p)
    return out


def _coord_sweep():
    """各 param を default 周りで数段だけ振り、他は default 固定（単軸感度）。
    Rung0 の主目的（global調整がどの軸でどれだけ効くか）を高情報densityで測る。"""
    cands = []
    for (name, default, lo, hi, log) in PARAM_SPEC:
        if log:
            pts = [default * 0.5, default * 0.7, default * 1.4, default * 2.0]
        else:
            pts = [default - 0.5 * (default - lo), default - 0.25 * (default - lo),
                   default + 0.25 * (hi - default), default + 0.5 * (hi - default)]
        for v in pts:
            v = float(np.clip(v, lo, hi))
            if abs(v - default) < 1e-12:
                continue
            p = dict(DEFAULTS)
            p[name] = v
            cands.append(p)
    return cands


def _tight_box():
    """default 近傍の狭い箱（log軸 ×[1/1.8,1.8]、線形軸 ±0.25*range, [lo,hi]クリップ）。"""
    los, his = [], []
    for (name, default, lo, hi, log) in PARAM_SPEC:
        if log:
            los.append(max(lo, default / 1.8))
            his.append(min(hi, default * 1.8))
        else:
            half = 0.25 * (hi - lo)
            los.append(max(lo, default - half))
            his.append(min(hi, default + half))
    return los, his


def make_candidates(design='coord', n_cand=64, seed=0):
    """候補0 = デフォルト（baseline / selftest / 同一忠実度比較の基準）。
    design:
      'coord'        : cand0 + 座標スイープ（48点, 単軸感度。最速の決定的スクリーン）
      'local'        : cand0 + default近傍タイト箱の Sobol（n_cand点, 相互作用）
      'coord+local'  : 両方
      'wide'         : cand0 + 全域 Sobol（n_cand点, 広い箱・破滅領域多め。診断用）
    n_cand は local/wide の Sobol 点数（coord は無関係）。"""
    cands = [dict(DEFAULTS)]
    if 'coord' in design:
        cands += _coord_sweep()
    if 'local' in design:
        los, his = _tight_box()
        cands += _sample_box(los, his, n_cand, seed)
    if design == 'wide':
        glo = [s[2] for s in PARAM_SPEC]
        ghi = [s[3] for s in PARAM_SPEC]
        cands += _sample_box(glo, ghi, n_cand, seed)
    return cands


def evaluate(n_cand, n_seeds, n_particles, n_proc, seed=0, design='coord'):
    from concurrent.futures import ProcessPoolExecutor
    if not os.path.isfile(CACHE_PKL):
        print('[evaluate] cache not found -> building'); build_cache(n_proc)
    cache = pickle.load(open(CACHE_PKL, 'rb'))
    n_wells = len(cache)
    n_vec = np.array([cw['n'] for cw in cache], dtype=float)
    groups = np.array([cw['group'] for cw in cache])
    wids = [cw['wid'] for cw in cache]

    cands = make_candidates(design=design, n_cand=n_cand, seed=seed)
    print(f'[evaluate] design={design} {len(cands)} candidates x {n_wells} wells | '
          f'seeds={n_seeds} particles={n_particles} proc={n_proc}', flush=True)

    M = np.zeros((len(cands), n_wells))
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(
            max_workers=n_proc, initializer=_eval_init,
            initargs=(CACHE_PKL, TRUTH_PKL, cands, n_seeds, n_particles)) as ex:
        for ci, sse in ex.map(_eval_candidate, range(len(cands))):
            M[ci] = sse
            done += 1
            el = time.time() - t0
            print(f'  cand {done}/{len(cands)} done  pooled={np.sqrt(sse.sum()/n_vec.sum()):.4f}'
                  f'  ({el:.0f}s, ~{el/done*(len(cands)-done):.0f}s left)', flush=True)

    np.savez(MATRIX_NPZ, M=M, n=n_vec)
    pickle.dump(dict(cands=cands, wids=wids, groups=groups, design=design,
                     n_seeds=n_seeds, n_particles=n_particles), open(META_PKL, 'wb'))
    print(f'[evaluate] saved -> {MATRIX_NPZ}, {META_PKL}')
    return M, n_vec, groups, cands, wids


# ============================================================================
# 4) selection: persistence検算 / baseline / best-in-sample / GroupKFold-OOF
# ============================================================================
def _pooled(sse_vec, n_vec):
    tn = n_vec.sum()
    return float(np.sqrt(sse_vec.sum() / tn)) if tn > 0 else float('nan')


def _persistence_sse():
    """flat persistence の per-well SSE（集計検算用）。truthは検算のみ使用。"""
    cache = pickle.load(open(CACHE_PKL, 'rb'))
    truth = pickle.load(open(TRUTH_PKL, 'rb'))
    sse = np.zeros(len(cache))
    n_vec = np.array([cw['n'] for cw in cache], dtype=float)
    for wi, cw in enumerate(cache):
        if cw['n'] == 0:
            continue
        d = cw['last_tvt'] - truth[wi]
        sse[wi] = float(d @ d)
    return sse, n_vec


def _groupkfold_oof(M, n_vec, groups, K=5, seed=0):
    """typewell-GroupKFold: 学習foldで最良グローバル候補を選び held-out に適用。
    グローバル候補なので「評価」は行列で済み、ここは選択のみ（軽量）。"""
    n_wells = M.shape[1]
    oof_sse = np.zeros(n_wells)
    assigned = np.zeros(n_wells, dtype=bool)
    fold_winners = []
    try:
        from sklearn.model_selection import GroupKFold
        splitter = GroupKFold(n_splits=K).split(np.arange(n_wells), groups=groups)
    except Exception:
        # 手動: ユニークgroupをサイズ降順で最小fold束へ貪欲割当（均衡）
        uq = sorted(set(groups))
        gsize = {g: n_vec[groups == g].sum() for g in uq}
        order = sorted(uq, key=lambda g: -gsize[g])
        fold_of = {}
        load = np.zeros(K)
        for g in order:
            f = int(np.argmin(load)); fold_of[g] = f; load[f] += gsize[g]
        gf = np.array([fold_of[g] for g in groups])
        splitter = [(np.where(gf != f)[0], np.where(gf == f)[0]) for f in range(K)]

    for train_idx, val_idx in splitter:
        train_sse = M[:, train_idx].sum(1)          # (n_cand,) pooled SSE on train
        best_c = int(np.argmin(train_sse))          # train_n 固定 → SSE和の argmin
        oof_sse[val_idx] = M[best_c, val_idx]
        assigned[val_idx] = True
        fold_winners.append(best_c)
    return oof_sse, assigned, fold_winners


def _bootstrap_ci(sse_vec, n_vec, mask, n_boot=2000, seed=1):
    idx_all = np.where(mask)[0]
    rng = np.random.default_rng(seed)
    s, nn = sse_vec[idx_all], n_vec[idx_all]
    boots = []
    for _ in range(n_boot):
        b = rng.integers(0, len(idx_all), len(idx_all))
        tn = nn[b].sum()
        boots.append(np.sqrt(s[b].sum() / tn) if tn > 0 else np.nan)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _bootstrap_paired_delta(base_sse, oof_sse, n_vec, mask, n_boot=2000, seed=2):
    """同一忠実度の baseline(M[0]) と OOF の pooled-RMSE 差を well クラスタ・ブートストラップ。
    探索忠実度のペナルティは baseline/OOF 双方に乗るので差を取ると相殺 → 11.08 直接比較の歪みを回避。"""
    idx_all = np.where(mask)[0]
    rng = np.random.default_rng(seed)
    bs, os_, nn = base_sse[idx_all], oof_sse[idx_all], n_vec[idx_all]
    deltas = []
    for _ in range(n_boot):
        b = rng.integers(0, len(idx_all), len(idx_all))
        tn = nn[b].sum()
        if tn <= 0:
            continue
        deltas.append(np.sqrt(bs[b].sum() / tn) - np.sqrt(os_[b].sum() / tn))
    return (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)),
            float(np.median(deltas)))


def select(K=5):
    d = np.load(MATRIX_NPZ)
    M, n_vec = d['M'], d['n']
    meta = pickle.load(open(META_PKL, 'rb'))
    cands, groups = meta['cands'], meta['groups']

    # --- 集計検算: persistence pooled == 15.9099 か ---
    ps_sse, ps_n = _persistence_sse()
    ps_pooled = _pooled(ps_sse, ps_n)
    ok = abs(ps_pooled - PERSIST_ANCHOR) < 0.05
    print('\n==================== Rung 0 selection ====================')
    print(f'persistence pooled = {ps_pooled:.4f}  (anchor {PERSIST_ANCHOR}; '
          f'{"OK 集計一致" if ok else "MISMATCH! 集計バグの疑い"})')

    # --- baseline (cand 0 = defaults) ---
    base_pooled = _pooled(M[0], n_vec)
    print(f'baseline PF (defaults, search-fidelity) pooled = {base_pooled:.4f}  '
          f'(参考: 128x500フルでの公式値 11.08)')

    # --- best-in-sample（楽観天井 = well単位選択の上限相当）---
    per_cand_pooled = np.array([_pooled(M[c], n_vec) for c in range(M.shape[0])])
    best_c = int(np.argmin(per_cand_pooled))
    print(f'best-in-sample pooled = {per_cand_pooled[best_c]:.4f}  (cand #{best_c}; 楽観・過学習込み)')

    # --- honest GroupKFold-OOF（本指標）---
    oof_sse, assigned, winners = _groupkfold_oof(M, n_vec, groups, K=K)
    oof_pooled = _pooled(oof_sse[assigned], n_vec[assigned])
    lo, hi = _bootstrap_ci(oof_sse, n_vec, assigned)
    print(f'GroupKFold-OOF pooled = {oof_pooled:.4f}  [95% well-boot {lo:.3f}, {hi:.3f}]  '
          f'(K={K}, typewell-group holdout = ★honest天井)')
    print(f'  fold winners (cand idx): {winners}')

    # --- Gate A 判定（忠実度整合）---
    # 重要: M は探索忠実度(seeds/particles 軽め)で測られ、baseline(M[0]) は公式 128x500 の
    # 11.08 より系統的に上振れする(忠実度ペナルティ)。よって OOF を 11.08 と直接比較しない。
    # 主指標 = 同一忠実度 baseline(M[0]) に対する相対改善 Δ。絶対 11.08 ゲートは verify(128x500)で確定。
    d_lo, d_hi, d_med = _bootstrap_paired_delta(M[0], oof_sse, n_vec, assigned)
    delta = base_pooled - oof_pooled
    proj = RAW_PF_CV - delta   # フル忠実度への投影（改善が忠実度間で転送される仮定 → verify で要確認）
    print('\n---------------- Gate A (忠実度整合) ----------------')
    print(f'同一忠実度 baseline(M[0]) = {base_pooled:.4f}   honest OOF = {oof_pooled:.4f}')
    print(f'相対改善 Δ = baseline - OOF = {delta:+.4f}ft  [95% well-boot {d_lo:+.3f}, {d_hi:+.3f}]')
    print(f'→ フル忠実度への投影天井 ≈ 11.08 - Δ = {proj:.3f}ft（拘束力なし; verify 128x500 で確定）')
    if d_lo > 0.05:
        print(f'  => Δ下限 {d_lo:+.3f} > 0 : global調整は同一忠実度baselineを有意に改善 '
              f'→ verify(128x500)で 11.08 比を確定し Rung1/2 前進')
    elif delta > 0:
        print(f'  => 改善は点推定のみ (Δ下限 {d_lo:+.3f} <= 0) : 有意性弱い → verify で要確認・慎重に')
    else:
        print(f'  => global調整は baseline を改善せず → per-state(Rung2)の上乗せに全賭け。期待値を下方修正')
    print('  注: 絶対 11.08 の go/no-go は verify(128x500) の full-fidelity OOF が拘束力を持つ'
          '（本値は探索忠実度の相対指標）')

    # --- 最良候補の保存（verify用に複数）---
    top_by_insample = list(np.argsort(per_cand_pooled)[:5])
    cand_pool = sorted(set([0, best_c] + [int(c) for c in top_by_insample] + [int(c) for c in winners]))
    out = dict(
        persistence_pooled=ps_pooled, baseline_pooled=base_pooled,
        best_in_sample_pooled=float(per_cand_pooled[best_c]), best_in_sample_cand=best_c,
        groupkfold_oof_pooled=oof_pooled, oof_ci=[lo, hi], fold_winners=winners,
        verify_cand_pool=cand_pool,
        best_params=cands[best_c],
        oof_best_params_per_fold=[cands[w] for w in winners],
    )
    json.dump(out, open(BEST_JSON, 'w'), indent=2)
    print(f'\nsaved -> {BEST_JSON}')
    print('best-in-sample params:')
    for k in PARAM_NAMES:
        print(f'    {k:16s} {cands[best_c][k]:.5g}   (default {DEFAULTS[k]:.5g})')
    return out


# ============================================================================
# 5) verify: baseline + 上位候補を 128x500 フル忠実度で再測（11.08検算込み）
# ============================================================================
def verify(n_seeds=128, n_particles=500, n_proc=8):
    from concurrent.futures import ProcessPoolExecutor
    if not os.path.isfile(BEST_JSON):
        print('[verify] run --select first'); return
    sel = json.load(open(BEST_JSON))
    meta = pickle.load(open(META_PKL, 'rb'))
    cands = meta['cands']
    pool = sel['verify_cand_pool']
    sub_cands = [cands[c] for c in pool]
    print(f'[verify] re-eval {len(sub_cands)} candidates @ {n_seeds}x{n_particles} (full 773)', flush=True)

    cache = pickle.load(open(CACHE_PKL, 'rb'))
    n_vec = np.array([cw['n'] for cw in cache], dtype=float)
    groups = np.array([cw['group'] for cw in cache])

    Mv = np.zeros((len(sub_cands), len(cache)))
    with ProcessPoolExecutor(
            max_workers=n_proc, initializer=_eval_init,
            initargs=(CACHE_PKL, TRUTH_PKL, sub_cands, n_seeds, n_particles)) as ex:
        for ci, sse in ex.map(_eval_candidate, range(len(sub_cands))):
            Mv[ci] = sse
            print(f'  cand pool#{pool[ci]} pooled={np.sqrt(sse.sum()/n_vec.sum()):.4f}', flush=True)

    full = (n_seeds >= 128 and n_particles >= 500)
    print(f'\n---------------- verify ({n_seeds}x{n_particles}) ----------------')
    for i, c in enumerate(pool):
        tag = ' <- baseline(=cand0)' if c == 0 else (' <- best-in-sample' if c == sel['best_in_sample_cand'] else '')
        print(f'  cand#{c:3d}: pooled={np.sqrt(Mv[i].sum()/n_vec.sum()):.4f}{tag}')

    # --- この忠実度の baseline / pool内 honest OOF ---
    base_i = pool.index(0) if 0 in pool else None
    base_v = float(np.sqrt(Mv[base_i].sum() / n_vec.sum())) if base_i is not None else float('nan')
    oof_sse, assigned, winners = _groupkfold_oof(Mv, n_vec, groups, K=5)
    oof_v = _pooled(oof_sse[assigned], n_vec[assigned])
    delta_v = base_v - oof_v
    d_lo, d_hi, d_med = _bootstrap_paired_delta(Mv[base_i], oof_sse, n_vec, assigned)

    # --- 転送分析: 探索忠実度(16x300)のΔと比較 ---
    s_base = sel.get('baseline_pooled', float('nan'))
    s_oof = sel.get('groupkfold_oof_pooled', float('nan'))
    s_delta = s_base - s_oof
    print(f'\n---------------- Gate A: 転送確認 ({n_seeds}x{n_particles}) ----------------')
    print(f'  baseline(cand#0)     = {base_v:.4f}   (探索16x300 baseline {s_base:.4f})')
    print(f'  pool内 honest OOF    = {oof_v:.4f}   (探索16x300 OOF {s_oof:.4f})')
    print(f'  同一忠実度Δ          = {delta_v:+.4f}ft  [95% well-boot {d_lo:+.3f}, {d_hi:+.3f}]')
    print(f'  探索忠実度Δ          = {s_delta:+.4f}ft  → 転送比 = {delta_v/s_delta if s_delta else float("nan"):.2f}')
    if full:
        integ = 'OK 集計が公式と整合' if abs(base_v - RAW_PF_CV) < 0.2 else '要確認(11.08から乖離)'
        print(f'  ※ baseline full {base_v:.4f} vs anchor {RAW_PF_CV}: {integ}')
    # 判定: 同一忠実度Δが有意(下限>0)かつ探索Δから大きく縮まなければ転送確定
    if d_lo > 0.05 and delta_v > 0.4:
        proj = RAW_PF_CV - delta_v
        print(f'  => 同一忠実度Δ下限 {d_lo:+.3f}>0 かつ Δ={delta_v:.3f} 維持: 転送確定。'
              f'フル投影天井 ≈ 11.08 - {delta_v:.3f} = {proj:.3f}ft → Rung1/2 前進')
    elif d_lo > 0.05:
        print(f'  => Δ下限 {d_lo:+.3f}>0 だが Δ={delta_v:.3f} は探索Δ{s_delta:.3f}から縮小: '
              f'改善は本物だが目減り。Rung2のper-state上乗せが本丸')
    else:
        print(f'  => Δ下限 {d_lo:+.3f}<=0: 高忠実度で改善が消失 → global調整は無効、'
              f'Rung2のper-state(heteroscedastic σ)へ')


# ============================================================================
# 6) selftest: デフォルトで exp009 の本物PFと bit恒等を確認
# ============================================================================
def selftest(n_wells=3, n_particles=500):
    import importlib.util
    ref_path = os.path.join(ROOT, 'EXP', 'exp009', 'pf_only_cv.py')
    spec = importlib.util.spec_from_file_location('exp009pf', ref_path)
    ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)

    wids = sorted(os.path.basename(f).split('__')[0]
                  for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))[:n_wells]
    gmap = _typewell_group_map()
    print(f'[selftest] bit恒等チェック: {len(wids)} wells, defaults, N={n_particles}, vs exp009/pf_only_cv.py')
    all_ok = True
    for wid in wids:
        cw, _ = _build_well_cache(wid, gmap)
        if cw is None:
            print(f'  {wid}: skip (no eval)'); continue
        hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
        tw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__typewell.csv'))
        for seed in (0, 1):
            mine, ll_mine = pf_single(cw, DEFAULTS, seed, n_particles)
            ref_full, ll_ref = ref.run_particle_filter(hw, tw, n_particles=n_particles, seed=seed)
            ev_mask = hw['TVT_input'].isna().values
            ref_ev = ref_full[ev_mask]
            ok = np.allclose(mine, ref_ev, atol=0, rtol=0) and abs(ll_mine - ll_ref) < 1e-9
            mad = float(np.max(np.abs(mine - ref_ev))) if len(mine) else 0.0
            print(f'  {wid} seed={seed}: {"OK" if ok else "DIFF"} maxabs={mad:.3e} dll={abs(ll_mine-ll_ref):.3e}')
            all_ok &= ok
    print(f'[selftest] {"ALL BIT-IDENTICAL ✓" if all_ok else "MISMATCH ✗ — 探索前に要修正"}')
    return all_ok


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--build-cache', action='store_true')
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--select', action='store_true')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--design', type=str, default='coord',
                    choices=['coord', 'local', 'coord+local', 'wide'])
    ap.add_argument('--n-cand', type=int, default=64)       # local/wide の Sobol 点数（coord は無関係）
    ap.add_argument('--seeds', type=int, default=16)        # 探索忠実度（軽め）
    ap.add_argument('--particles', type=int, default=300)   # 探索忠実度（軽め）
    ap.add_argument('--proc', type=int, default=9)
    ap.add_argument('--kfold', type=int, default=5)
    ap.add_argument('--verify-seeds', type=int, default=128)      # verify 忠実度（32で転送確認, 128で公式一致）
    ap.add_argument('--verify-particles', type=int, default=500)
    args = ap.parse_args()

    if args.selftest:
        selftest(); return
    if args.probe:
        t0 = time.time(); build_cache(args.proc)
        print(f'[probe] cache build {time.time()-t0:.0f}s')
        t0 = time.time()
        evaluate(n_cand=4, n_seeds=8, n_particles=200, n_proc=args.proc, design='wide')
        print(f'[probe] 4-cand evaluate {time.time()-t0:.0f}s')
        return
    if args.build_cache or args.all:
        build_cache(args.proc)
    if args.evaluate or args.all:
        evaluate(args.n_cand, args.seeds, args.particles, args.proc, design=args.design)
    if args.select or args.all:
        select(K=args.kfold)
    if args.verify:
        verify(n_seeds=args.verify_seeds, n_particles=args.verify_particles, n_proc=args.proc)
    if not any([args.build_cache, args.evaluate, args.select, args.verify, args.all]):
        ap.print_help()


if __name__ == '__main__':
    main()
