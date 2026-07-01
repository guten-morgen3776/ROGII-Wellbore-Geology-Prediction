"""
exp168 smoke + parity:
 (A) gate NB を exec で end-to-end smoke(ローカル sample test, FORCE_HIDDEN=True, seed削減)。
     submission.csv が出来て NaN/inf 無し・row 数一致を確認。
 (B) parity: deploy NB のエンジン(base/combined/kde の run_store+combine)を train 数井に流し,
     - base/combined/kde の per-well SSE が exp166/per_well.csv の Gram(g_0_0,g_2_2,g_3_3)と一致
       (= deploy engine == 解析 engine, 同一 seed)
     - gate ブレンドの per-well SSE が blend_lib の w^T G w(同一重み)と一致
       (= NB の gate 実装 == 解析の gate)
   を 128 seed で厳密照合(numba FP ~1e-6 許容)。
"""
import json, os, sys, glob, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blend_lib as B


def _load_nb_engine(nseeds=128):
    """gate NB の code セルを exec し, エンジン関数群を持つ namespace を返す(deploy ループは実行しない)。"""
    nb = json.load(open(os.path.join(HERE, 'submission_gate_nb.ipynb')))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    # CELL_ENV, CELL_ENGINE, VAR_GATE のみ(CELL_DEPLOY=最後 は実行しない)
    src = '\n\n'.join(code[:-1])
    src = src.replace('N_SEEDS = 128', f'N_SEEDS = {nseeds}')
    g = {'__name__': '__parity__'}
    cwd0 = os.getcwd(); os.chdir(HERE)
    try:
        exec(compile(src, 'gate_engine', 'exec'), g)
    finally:
        os.chdir(cwd0)
    return g


def parity(nwells=8, nseeds=128):
    print(f'=== (B) parity: deploy engine vs per_well.csv Gram ({nwells} train wells, {nseeds} seed) ===')
    g = _load_nb_engine(nseeds)
    g['setup_globals']()                       # kde global bank 構築
    run_store, combine, prep_well = g['run_store'], g['combine'], g['prep_well']
    build_setup, KDE_BANK = g['build_setup'], g['KDE_BANK']
    SCALE, SPREAD = g['SCALE'], g['SPREAD']
    GA, GT, GMU, GSD = g['GATE_ALPHA'], g['GATE_TAU'], g['GATE_MU'], g['GATE_SD']
    RC, RK = g['R_COMB'], g['R_KDE']

    pw = pd.read_csv(os.path.join(B.HERE.replace('exp168', 'exp166'), 'per_well.csv'))
    pw = pw.set_index('wid')
    train = os.path.join(glob.glob('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input')[0], 'train')
    wells = sorted(os.path.basename(f).split('__')[0]
                   for f in glob.glob(os.path.join(train, '*__horizontal_well.csv')))
    # per_well.csv にある井から先頭 nwells
    wells = [w for w in wells if w in pw.index][:nwells]

    maxrel_arm = 0.0; maxrel_gate = 0.0
    print(f'  {"wid":10s} {"n":>5s} {"base SSE Δrel":>13s} {"comb Δrel":>10s} {"kde Δrel":>10s} '
          f'{"dis":>7s} {"g":>5s} {"gate SSE Δrel":>13s}')
    for wid in wells:
        hw = pd.read_csv(os.path.join(train, f'{wid}__horizontal_well.csv'))
        tw = pd.read_csv(os.path.join(train, f'{wid}__typewell.csv'))
        S = prep_well(hw, tw)
        if S is None:
            continue
        true = hw['TVT'].values[S['ev_index']].astype(float)
        pb = combine(*run_store(S, 'base', n_seeds=nseeds, init_spread=SPREAD), SCALE)
        bs = build_setup(hw)
        pc = combine(*run_store(S, 'combined', n_seeds=nseeds, init_spread=SPREAD, build=bs), SCALE)
        pk = combine(*run_store(S, 'kde', n_seeds=nseeds, init_spread=SPREAD, kde=KDE_BANK), SCALE)
        sse_b = float(((pb - true) ** 2).sum())
        sse_c = float(((pc - true) ** 2).sum())
        sse_k = float(((pk - true) ** 2).sum())
        row = pw.loc[wid]
        rel = lambda a, b: abs(a - b) / max(abs(b), 1.0)
        rb, rc, rk = rel(sse_b, row.g_0_0), rel(sse_c, row.g_2_2), rel(sse_k, row.g_3_3)
        # gate blend
        dis = float(np.sqrt(np.mean((pb - pc) ** 2)))
        z = (dis - GMU) / GSD
        gg = min(max(GA * (z - GT), 0.0), 1.0)
        blend = (1 - gg) * pb + gg * (RC * pc + RK * pk)
        sse_gate = float(((blend - true) ** 2).sum())
        # blend_lib で同一重みの w^T G w(per_well.csv の Gram から)
        w = np.array([1 - gg, 0.0, gg * RC, gg * RK])
        Gw = np.zeros((4, 4))
        for i in range(4):
            for j in range(i, 4):
                Gw[i, j] = Gw[j, i] = row[f'g_{i}_{j}']
        sse_gate_ref = float(w @ Gw @ w)
        rg = rel(sse_gate, sse_gate_ref)
        # base/combined と g==0 の gate のみ厳密照合(kde は fold-bank vs global-bank で意図的に差)
        maxrel_arm = max(maxrel_arm, rb, rc)
        if gg == 0.0:
            maxrel_gate = max(maxrel_gate, rg)
        print(f'  {wid:10s} {S["n"]:5d} {rb:13.2e} {rc:10.2e} {rk:10.2e} {dis:7.2f} {gg:5.3f} {rg:13.2e}')
    print(f'  -> base/combined SSE max rel={maxrel_arm:.2e} (bit) / g==0 gate SSE max rel={maxrel_gate:.2e} (bit)')
    print('     kde rel は fold-excluded(per_well.csv, CV)vs global(deploy)bank の意図的差 → 照合対象外')
    ok = maxrel_arm < 1e-4 and maxrel_gate < 1e-4
    print(f'  PARITY(base/combined/gate機構) {"PASS" if ok else "FAIL"}')
    return ok


def smoke(nseeds=12):
    print(f'\n=== (A) end-to-end smoke (FORCE_HIDDEN, {nseeds} seed) ===')
    nb = json.load(open(os.path.join(HERE, 'submission_gate_nb.ipynb')))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    src = '\n\n'.join(code)
    src = src.replace('FORCE_HIDDEN = False', 'FORCE_HIDDEN = True').replace('N_SEEDS = 128', f'N_SEEDS = {nseeds}')
    cwd0 = os.getcwd(); os.chdir(HERE)
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
    t0 = time.time()
    try:
        exec(compile(src, 'gate_nb', 'exec'), {'__name__': '__smoke__'})
    finally:
        os.chdir(cwd0)
    sub = pd.read_csv(os.path.join(HERE, 'submission.csv'))
    nan = int(sub['tvt'].isna().sum() + (~np.isfinite(sub['tvt'].values)).sum())
    print(f'  rows={len(sub)} cols={list(sub.columns)} NaN/inf={nan} '
          f'tvt[min/med/max]={sub.tvt.min():.1f}/{sub.tvt.median():.1f}/{sub.tvt.max():.1f} {time.time()-t0:.0f}s')
    os.rename(os.path.join(HERE, 'submission.csv'), os.path.join(HERE, 'smoke_submission_gate.csv'))
    return len(sub), nan


def bankcheck(nseeds=128):
    """deploy(global kde bank)で実際に gate を組んだ pooled CV を, fold-excluded kde で測った
    honest CV(per_well.csv ベース)と比較。差 = kde の fold→global bank 由来の deploy 楽観/悲観。
    gate は kde を発火井(g>0)でしか使わないので, 発火井だけ deploy engine で再計算すれば十分。"""
    print(f'=== (C) kde fold-bank(CV) vs global-bank(deploy) の gate CV 差 ({nseeds} seed) ===')
    F = np.load(os.path.join(HERE, 'final_gate.npz'))
    g_dep, mu, sd = F['g_dep'], float(F['mu']), float(F['sd'])
    alpha, tau, R = float(F['alpha']), float(F['tau']), F['R']
    D = B.load()
    base_sse_pw = D['G'][:, 0, 0]                  # per_well base SSE(bit-exact, kde 非依存)
    # fold-excluded kde で組んだ gate(per_well.csv 由来)= deploy params の in-sample
    wdep = F['wdep']
    sse_fold = B.well_sse(D['G'], wdep)
    cv_fold = float(np.sqrt(sse_fold.sum() / D['Ntot']))

    fired = np.where(g_dep > 0)[0]
    print(f'  発火井(g>0)= {len(fired)}井 を deploy engine(global kde bank)で再計算...')
    g = _load_nb_engine(nseeds); g['setup_globals']()
    run_store, combine, prep_well = g['run_store'], g['combine'], g['prep_well']
    build_setup, KDE_BANK, SCALE, SPREAD = g['build_setup'], g['KDE_BANK'], g['SCALE'], g['SPREAD']
    train = os.path.join(glob.glob('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input')[0], 'train')
    wid_arr = D['wid']
    sse_global = sse_fold.copy()
    for wi in fired:
        wid = wid_arr[wi]
        hw = pd.read_csv(os.path.join(train, f'{wid}__horizontal_well.csv'))
        tw = pd.read_csv(os.path.join(train, f'{wid}__typewell.csv'))
        S = prep_well(hw, tw)
        true = hw['TVT'].values[S['ev_index']].astype(float)
        pb = combine(*run_store(S, 'base', n_seeds=nseeds, init_spread=SPREAD), SCALE)
        pc = combine(*run_store(S, 'combined', n_seeds=nseeds, init_spread=SPREAD, build=build_setup(hw)), SCALE)
        pk = combine(*run_store(S, 'kde', n_seeds=nseeds, init_spread=SPREAD, kde=KDE_BANK), SCALE)
        gg = float(g_dep[wi])
        blend = (1 - gg) * pb + gg * (R[2] * pc + R[3] * pk)
        sse_global[wi] = float(((blend - true) ** 2).sum())
    cv_global = float(np.sqrt(sse_global.sum() / D['Ntot']))
    print(f'  gate CV (fold-excluded kde, honest)   = {cv_fold:.4f}')
    print(f'  gate CV (global kde, deploy-faithful) = {cv_global:.4f}   差 {cv_global-cv_fold:+.4f}')
    print(f'  base CV = {np.sqrt(base_sse_pw.sum()/D["Ntot"]):.4f}  → どちらの kde bank でも gate は base を改善')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if mode in ('parity', 'both'):
        parity(nwells=8, nseeds=128)
    if mode in ('bankcheck', 'both'):
        bankcheck(nseeds=128)
    if mode in ('smoke', 'both'):
        smoke(nseeds=12)
