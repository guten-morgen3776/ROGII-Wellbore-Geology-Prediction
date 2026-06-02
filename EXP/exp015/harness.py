"""
exp015 — 新しい PF 信頼度指標を「同一の honest ヤードスティック」で測る共通ハーネス。
発掘エージェントはこれを import して evaluate_feature(df, 'mycol') を呼ぶだけ。

ゲート = untrust score が高い(または低い)井を persistence へ回す hard routing。
honest 評価 = wid を3通りの決定論分割でA/Bに割り、片側で閾値を学習→他側で適用(両方向平均)。
in-sample gain は楽観。honest_min(全分割の最小 honest gain)が頑健性の指標。
基準値: pooled PF=11.0791, PERS=15.9099, ORACLE=8.9808, seed_std_max の honest は ~0(in 0.20)。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(HERE, 'coarseness_master.csv')


def load_master():
    return pd.read_csv(MASTER)


def pooled(sse, n):
    return float(np.sqrt(np.asarray(sse, float).sum() / np.asarray(n, float).sum()))


def _gate_pooled(sub, score, thr, direction):
    s = np.asarray(score, float); fin = np.isfinite(s)
    route = (fin & (s >= thr)) if direction == 'high' else (fin & (s <= thr))
    return pooled(np.where(route, sub['sse_pers'].values, sub['sse_pf'].values), sub['n'].values), int(route.sum())


def gate_sim(sub, score, direction, n_thresh=80):
    """best pooled over threshold sweep on this subset (in-sample)."""
    s = np.asarray(score, float); fin = np.isfinite(s)
    base = pooled(sub['sse_pf'], sub['n'])
    if fin.sum() < 5:
        return dict(pooled=base, thr=None, gain=0.0, n_routed=0, direction=direction)
    qs = np.unique(np.quantile(s[fin], np.linspace(0, 1, n_thresh)))
    best = dict(pooled=base, thr=None, n_routed=0, direction=direction)
    for thr in qs:
        p, nr = _gate_pooled(sub, s, thr, direction)
        if p < best['pooled']:
            best = dict(pooled=p, thr=float(thr), n_routed=nr, direction=direction)
    best['base'] = base; best['gain'] = base - best['pooled']
    return best


def _splits(df):
    """3 deterministic A/B partitions (no RNG)."""
    out = []
    h = df['wid'].str[-1].apply(lambda c: int(c, 16))
    out.append(('hexlast', (h >= 8).values))
    h2 = df['wid'].str[0].apply(lambda c: int(c, 16))
    out.append(('hexfirst', (h2 >= 8).values))
    out.append(('parity', (np.arange(len(df)) % 2 == 0)))
    return out


def honest_gain(df, score, direction):
    """cross-applied honest gain averaged over 3 splits & both directions."""
    s = np.asarray(score, float)
    per = {}
    gains = []
    for name, mB in _splits(df):
        mA = ~mB
        A = df[mA].reset_index(drop=True); B = df[mB].reset_index(drop=True)
        sA = s[mA]; sB = s[mB]
        gA = gate_sim(A, sA, direction)
        gB = gate_sim(B, sB, direction)
        # tune on A -> eval B, and tune on B -> eval A
        hb = ha = 0.0
        if gA['thr'] is not None:
            pB, _ = _gate_pooled(B, sB, gA['thr'], direction); hb = pooled(B['sse_pf'], B['n']) - pB
        if gB['thr'] is not None:
            pA, _ = _gate_pooled(A, sA, gB['thr'], direction); ha = pooled(A['sse_pf'], A['n']) - pA
        g = 0.5 * (ha + hb)
        per[name] = round(g, 4); gains.append(g)
    return dict(honest_mean=float(np.mean(gains)), honest_min=float(np.min(gains)), per_split=per)


def evaluate_feature(df, col, direction='auto'):
    """
    Full yardstick for one candidate untrust feature column.
    direction='auto' tries both 'high'(big=distrust) and 'low', picks better in-sample.
    Returns dict with in_sample gain, honest_mean, honest_min, spearman vs pf_loss/rmse_pf.
    """
    from scipy.stats import spearmanr
    score = df[col].values.astype(float)
    if direction == 'auto':
        gh = gate_sim(df, score, 'high'); gl = gate_sim(df, score, 'low')
        g = gh if gh['pooled'] <= gl['pooled'] else gl
        direction = g['direction']
    else:
        g = gate_sim(df, score, direction)
    hon = honest_gain(df, score, direction)
    sub = df[[col, 'pf_loss', 'rmse_pf']].dropna()
    r_loss = spearmanr(sub[col], sub['pf_loss'])[0] if len(sub) > 20 else np.nan
    r_rmse = spearmanr(sub[col], sub['rmse_pf'])[0] if len(sub) > 20 else np.nan
    return dict(col=col, direction=direction, n_valid=int(np.isfinite(score).sum()),
                in_sample_gain=round(g['gain'], 4), in_sample_pooled=round(g['pooled'], 4),
                n_routed=g.get('n_routed', 0),
                honest_mean=round(hon['honest_mean'], 4), honest_min=round(hon['honest_min'], 4),
                per_split=hon['per_split'],
                spearman_pf_loss=round(float(r_loss), 3), spearman_rmse_pf=round(float(r_rmse), 3))


def _combo_pooled(sub, sA, tA, dA, sB, tB, dB):
    rA = (sA >= tA) if dA == 'high' else (sA <= tA)
    rB = (sB >= tB) if dB == 'high' else (sB <= tB)
    route = (np.isfinite(sA) & rA) | (np.isfinite(sB) & rB)
    return pooled(np.where(route, sub['sse_pers'].values, sub['sse_pf'].values), sub['n'].values), int(route.sum())


def _combo_best(sub, sA, dA, sB, dB, n_grid=18):
    base = pooled(sub['sse_pf'], sub['n'])
    qA = np.unique(np.quantile(sA[np.isfinite(sA)], np.linspace(.2, 1, n_grid)))
    qB = np.unique(np.quantile(sB[np.isfinite(sB)], np.linspace(.2, 1, n_grid)))
    best = (base, None, None)
    for tA in qA:
        for tB in qB:
            p, _ = _combo_pooled(sub, sA, tA, dA, sB, tB, dB)
            if p < best[0]:
                best = (p, tA, tB)
    return best  # (pooled, tA, tB)


def evaluate_combo(df, base_col, base_dir, new_col, new_dir):
    """honest 2-feature OR gate (distrust if base flags OR new flags). Cross-applied over 3 splits.
    Returns honest_mean/honest_min for the combo AND for base alone, so you see the increment."""
    sA_all = df[base_col].values.astype(float); sB_all = df[new_col].values.astype(float)
    combo_g, base_g = [], []
    for name, mB in _splits(df):
        mA = ~mB
        for fit, ev in [(mA, mB), (mB, mA)]:
            F = df[fit].reset_index(drop=True); E = df[ev].reset_index(drop=True)
            baseE = pooled(E['sse_pf'], E['n'])
            # combo
            p, tA, tB = _combo_best(F, sA_all[fit], base_dir, sB_all[fit], new_dir)
            if tA is not None:
                pe, _ = _combo_pooled(E, sA_all[ev], tA, base_dir, sB_all[ev], tB, new_dir)
                combo_g.append(baseE - pe)
            else:
                combo_g.append(0.0)
            # base alone
            gb = gate_sim(F, sA_all[fit], base_dir)
            if gb['thr'] is not None:
                pb, _ = _gate_pooled(E, sA_all[ev], gb['thr'], base_dir)
                base_g.append(baseE - pb)
            else:
                base_g.append(0.0)
    return dict(base_col=base_col, new_col=new_col,
                combo_honest_mean=round(float(np.mean(combo_g)), 4),
                combo_honest_min=round(float(np.min(combo_g)), 4),
                base_alone_honest_mean=round(float(np.mean(base_g)), 4),
                increment=round(float(np.mean(combo_g) - np.mean(base_g)), 4))


if __name__ == '__main__':
    df = load_master()
    print('grounding pooled PF', pooled(df.sse_pf, df.n), 'PERS', pooled(df.sse_pers, df.n))
    print('ORACLE', pooled(np.minimum(df.sse_pf, df.sse_pers), df.n))
    for c in ['seed_std_max', 'seed_std_mean', 'gs_clean', 'gs_raw_nb', 'avg_loglik',
              'eval_resid_std', 'true_drift_max']:
        print(c, evaluate_feature(df, c))
