"""
exp015 — coarseness_master.csv の決定論的中核解析。
これは「正確であること」が最優先の数値基盤。workflow の発掘エージェントはここの
gate_sim / pooled / split を import して同一ヤードスティックで候補指標を測る。

出す核:
  1. オラクル上限     : pf-loses 井を全て persistence に回した時の pooled RMSE(=任意ゲートの天井)
  2. 単一特徴ゲート   : 観測可能特徴ごとに閾値スイープ→ pooled RMSE 回復量(test時に使える指標のみ)
  3. honest 検証     : wid ハッシュで2分割、片側で閾値学習→他側で適用(in-sample楽観の確認)
  4. 偏相関          : 粗さ指標 vs degradation を true_drift_max / seed_std_mean / n で統制
  5. 2特徴ゲート     : seed_std_mean × 粗さ特徴 の上乗せ
注意: eval_resid_std / drift_* / true_drift_* は真TVT(ラベル)を使うので「解析専用」。
      実ゲートに使えるのは known帯のみで計算できる観測量(seed_std_mean, gs_*, known_*, tw_*, avg_loglik 等)。
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(HERE, 'coarseness_master.csv')

# ---- column groups ----
OBSERVABLE = ['seed_std_mean', 'seed_std_max', 'gs_raw_nb', 'gs_clean', 'gs',
              'known_gr_nan_frac', 'known_oob_frac', 'tw_gr_range', 'tw_tvt_span',
              'avg_loglik', 'neff_mean', 'post_std_mean', 'dev_max', 'dev_mean',
              'n_known', 'n', 'ir_abs', 'known_resid_mean']
LABEL = ['eval_resid_std', 'eval_resid_mae', 'eval_resid_mean', 'drift_std',
         'drift_ratio', 'eval_bias_shift', 'true_drift_max', 'true_drift_final',
         'eval_oob_frac']


def pooled(sse, n):
    return float(np.sqrt(np.asarray(sse).sum() / np.asarray(n).sum()))


def gate_sim(df, score, direction='high', n_thresh=60, route_to='pers'):
    """
    score: per-well untrust score (np.array aligned to df). direction='high' => route wells
    with score >= threshold to persistence (i.e. high score = distrust PF).
    Returns best pooled RMSE over threshold sweep + details.
    route_to='pers' uses sse_pers for routed wells.
    """
    s = np.asarray(score, float)
    sse_pf, sse_pers, n = df['sse_pf'].values, df['sse_pers'].values, df['n'].values
    base = pooled(sse_pf, n)
    finite = np.isfinite(s)
    qs = np.unique(np.quantile(s[finite], np.linspace(0, 1, n_thresh)))
    best = dict(pooled=base, thr=None, n_routed=0)
    for thr in qs:
        if direction == 'high':
            route = finite & (s >= thr)
        else:
            route = finite & (s <= thr)
        sse_chosen = np.where(route, sse_pers, sse_pf)
        p = pooled(sse_chosen, n)
        if p < best['pooled']:
            best = dict(pooled=p, thr=float(thr), n_routed=int(route.sum()),
                        direction=direction)
    best['base'] = base
    best['gain'] = base - best['pooled']
    return best


def gate_apply(df, score, thr, direction='high'):
    s = np.asarray(score, float); finite = np.isfinite(s)
    route = (finite & (s >= thr)) if direction == 'high' else (finite & (s <= thr))
    sse_chosen = np.where(route, df['sse_pers'].values, df['sse_pf'].values)
    return pooled(sse_chosen, df['n'].values), int(route.sum())


def best_direction_gate(df, col, **kw):
    a = gate_sim(df, df[col].values, 'high', **kw)
    b = gate_sim(df, df[col].values, 'low', **kw)
    win = a if a['pooled'] <= b['pooled'] else b
    win['col'] = col
    return win


def half_split(df):
    # deterministic split by last hex digit of wid (no RNG -> reproducible)
    h = df['wid'].str[-1].apply(lambda c: int(c, 16))
    A = df[h < 8].reset_index(drop=True)
    B = df[h >= 8].reset_index(drop=True)
    return A, B


def partial_spearman(df, x, y, controls):
    """Spearman(resid(x~controls), resid(y~controls)) via rank-linear residualization."""
    sub = df[[x, y] + controls].dropna()
    if len(sub) < 20:
        return np.nan, len(sub)
    def rank(c): return pd.Series(c).rank().values
    import numpy.linalg as la
    R = np.column_stack([rank(sub[c]) for c in controls])
    R = np.column_stack([np.ones(len(sub)), R])
    def resid(v):
        vr = rank(v)
        beta, *_ = la.lstsq(R, vr, rcond=None)
        return vr - R @ beta
    rx, ry = resid(sub[x]), resid(sub[y])
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return np.nan, len(sub)
    return float(np.corrcoef(rx, ry)[0, 1]), len(sub)


def main():
    df = pd.read_csv(MASTER)
    n_tot = df['n'].sum()
    base = pooled(df['sse_pf'], df['n'])
    pers = pooled(df['sse_pers'], df['n'])
    print(f'== grounding ==  wells={len(df)}  pooled PF={base:.4f}  PERS={pers:.4f}')

    # ---------- 1. ORACLE ceiling ----------
    sse_oracle = np.minimum(df['sse_pf'].values, df['sse_pers'].values)
    oracle = pooled(sse_oracle, df['n'])
    n_route_oracle = int((df['sse_pers'].values < df['sse_pf'].values).sum())
    print(f'\n== 1. ORACLE gate ceiling ==')
    print(f'  route all {n_route_oracle} pf-loses wells -> pooled {oracle:.4f}  '
          f'(max recoverable from PF {base:.4f} = {base-oracle:.4f} ft)')
    # how is the recoverable error distributed? top wells by recoverable sse
    df['recoverable_sse'] = np.maximum(df['sse_pf'].values - df['sse_pers'].values, 0)
    top = df.nlargest(10, 'recoverable_sse')[['wid','n','rmse_pf','rmse_pers','recoverable_sse',
                                              'seed_std_mean','true_drift_max','eval_resid_std']]
    print('  top-10 recoverable wells:'); print(top.to_string(index=False))
    tot_rec = df['recoverable_sse'].sum()
    print(f'  top-10 hold {df.nlargest(10,"recoverable_sse").recoverable_sse.sum()/tot_rec*100:.1f}% '
          f'of all recoverable sse; top-50 hold '
          f'{df.nlargest(50,"recoverable_sse").recoverable_sse.sum()/tot_rec*100:.1f}%')

    # ---------- 2. single-feature observable gates ----------
    print(f'\n== 2. single-feature gate (OBSERVABLE only) — best pooled over threshold sweep ==')
    obs = [c for c in OBSERVABLE if c in df.columns and df[c].notna().sum() > 50
           and df[c].nunique() > 5]
    res = [best_direction_gate(df, c) for c in obs]
    res.sort(key=lambda r: r['pooled'])
    print(f'  {"feature":18s} {"dir":5s} {"pooled":>8s} {"gain":>7s} {"n_routed":>9s} {"thr":>10s}')
    for r in res:
        print(f'  {r["col"]:18s} {r.get("direction",""):5s} {r["pooled"]:8.4f} '
              f'{r["gain"]:7.4f} {r["n_routed"]:9d} {str(round(r["thr"],3)) if r["thr"] is not None else "-":>10s}')
    print(f'  [ref] oracle={oracle:.4f}  base={base:.4f}')

    # ---------- 3. honest half-sample validation (top observable feats) ----------
    print(f'\n== 3. honest half-sample (tune thr on A, apply to B) ==')
    A, B = half_split(df)
    print(f'  split: A={len(A)} (poolPF {pooled(A.sse_pf,A.n):.3f}) B={len(B)} (poolPF {pooled(B.sse_pf,B.n):.3f})')
    for r in res[:6]:
        c = r['col']; d = r.get('direction', 'high')
        ga = gate_sim(A, A[c].values, d)
        if ga['thr'] is None:
            print(f'  {c:18s} no in-sample gain on A'); continue
        pB, nB = gate_apply(B, B[c].values, ga['thr'], d)
        baseB = pooled(B.sse_pf, B.n)
        print(f'  {c:18s} dir={d:4s} thrA={ga["thr"]:.3f}  '
              f'A:{ga["pooled"]:.4f}(g{ga["gain"]:+.3f})  '
              f'B_honest:{pB:.4f}(g{baseB-pB:+.3f}, routed {nB})')

    # ---------- 4. partial correlations ----------
    print(f'\n== 4. partial Spearman: coarseness vs degradation, controlling confounds ==')
    targets = ['pf_loss', 'rmse_pf', 'delta_sse']
    feats = ['gs_raw_nb','gs_clean','eval_resid_std','eval_resid_mae','drift_std','drift_ratio',
             'seed_std_mean','avg_loglik','true_drift_max','known_gr_nan_frac','tw_gr_range']
    feats = [f for f in feats if f in df.columns]
    for tgt in targets:
        print(f'  --- target: {tgt} ---')
        for f in feats:
            raw, n1 = spearmanr(*df[[f, tgt]].dropna().values.T)
            p_td, _ = partial_spearman(df, f, tgt, ['true_drift_max']) if f != 'true_drift_max' else (np.nan, 0)
            p_ss, _ = partial_spearman(df, f, tgt, ['seed_std_mean']) if f != 'seed_std_mean' else (np.nan, 0)
            p_both, _ = partial_spearman(df, f, tgt, [c for c in ['true_drift_max','seed_std_mean','n'] if c != f])
            print(f'    {f:16s} raw={raw:+.3f}  |true_drift={p_td:+.3f}  |seed_std={p_ss:+.3f}  |all={p_both:+.3f}')

    # ---------- 5. 2-feature gate: seed_std_mean + coarseness ----------
    print(f'\n== 5. 2-feature gate (seed_std_mean high) AND/OR coarseness ==')
    sm = df['seed_std_mean'].values
    g1 = best_direction_gate(df, 'seed_std_mean')
    print(f'  seed_std_mean alone: pooled {g1["pooled"]:.4f} gain {g1["gain"]:.4f}')
    for c in ['gs_clean','eval_resid_std','drift_std','known_gr_nan_frac','avg_loglik']:
        if c not in df.columns: continue
        cc = df[c].values
        # grid over both thresholds, OR-route (distrust if either flags)
        best = dict(pooled=g1['pooled'], desc='(no improvement)')
        sm_q = np.quantile(sm[np.isfinite(sm)], np.linspace(.3,1,15))
        cc_f = cc[np.isfinite(cc)]
        cc_q = np.quantile(cc_f, np.linspace(.3,1,15))
        for ts in sm_q:
            for tc in cc_q:
                route = (sm >= ts) | (np.isfinite(cc) & (cc >= tc))
                p = pooled(np.where(route, df['sse_pers'], df['sse_pf']), df['n'])
                if p < best['pooled']:
                    best = dict(pooled=p, desc=f'seed>={ts:.2f} OR {c}>={tc:.2f}', n_routed=int(route.sum()))
        print(f'  + {c:16s} -> pooled {best["pooled"]:.4f}  {best.get("desc","")}'
              + (f' (routed {best.get("n_routed","")})' if 'n_routed' in best else ''))


if __name__ == '__main__':
    main()
