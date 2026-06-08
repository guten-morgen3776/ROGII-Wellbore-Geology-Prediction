"""
exp031 step1 — 「PFにとって何が難ターゲットか」を per-well 診断量から特定し、
LB<CV(=public が楽観)となるための public 母集団の条件を定量化する。

入力: EXP/exp012/diagnostics_s128_full.csv (773井, leak-free PF 128-seed の per-well
      観測量 + 採点用 sse_pf/sse_pers)。本スクリプトは真値を使わず観測量だけで
      「難しさ」を説明できるかを検証し、最後に sse(採点)で答え合わせする。

出力(stdout + csv):
  1) 観測診断量 → rmse_pf の Spearman 相関(何が効くか / GR適合は効かないか)
  2) 2x2 象限: wander(=persistence難) x PF不安定(=seed_std) → PFが助ける/壊す
  3) toxic(top-SSE)井の本数で 52井 pooled が決まる(LB=9.15 → 壊滅井~1本)
  4) per-well ラベル付きテーブル well_hardness.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
DIAG = os.path.join(ROOT, 'EXP', 'exp012', 'diagnostics_s128_full.csv')


def main():
    df = pd.read_csv(DIAG).reset_index(drop=True)
    sse, ssep, n = df.sse_pf.values, df.sse_pers.values, df.n.values
    W = len(df)
    full = np.sqrt(sse.sum() / n.sum())
    df['gain'] = df.rmse_pers - df.rmse_pf          # >0: PF beats persistence
    df['pf_worse'] = df.rmse_pf > df.rmse_pers
    df['sse_excess'] = df.sse_pf - df.sse_pers      # >0: PF adds pooled error

    print('=' * 78)
    print(f'773-well PF: pooled={full:.4f}  persistence={np.sqrt(ssep.sum()/n.sum()):.4f}')
    print(f'per-well rmse_pf: median={df.rmse_pf.median():.3f}  mean={df.rmse_pf.mean():.3f}  max={df.rmse_pf.max():.3f}')
    print(f'pooled(11.08) >> per-well median(5.63): pooled is tail-dominated.')
    o = np.argsort(-sse)
    for k in (10, 20, 40, 80):
        print(f'  top{k:>2} worst wells = {100*sse[o[:k]].sum()/sse.sum():4.1f}% of total PF SSE')

    # ---------- (1) what observable predicts PF error? ----------
    print('\n' + '=' * 78)
    print('[1] Spearman corr (observable diagnostic -> per-well rmse_pf)')
    print('    "PFがどれだけ外すか" を真値なしで予測できる信号は何か')
    obs = ['seed_std_mean', 'seed_std_max', 'post_std_max', 'post_std_mean', 'eff_seeds',
           'dev_max', 'dev_mean', 'ir_abs', 'n', 'neff_mean',
           'avg_loglik', 'gs', 'gr_nan_frac', 'tw_gr_range']
    rows = []
    for c in obs:
        if df[c].nunique() <= 1:
            r = float('nan')
        else:
            r = df[[c, 'rmse_pf']].corr(method='spearman').iloc[0, 1]
        rows.append((c, r))
        tag = ''
        if c in ('avg_loglik', 'gs', 'gr_nan_frac', 'tw_gr_range'):
            tag = '   <- GR適合/データ量の信号'
        if c in ('seed_std_mean', 'seed_std_max', 'post_std_max', 'eff_seeds'):
            tag = '   <- PF内部の不安定さ(非識別性)'
        print(f'    {c:16s} rho={r:+.3f}{tag}')
    print('  => 効くのは「PF内部の自己不一致(seed_std/post_std/eff_seeds)」。')
    print('     「GRが合うか(avg_loglik)/GR欠損/typewellレンジ」はほぼ無相関 =')
    print('     PFの難しさは “GRが無い/汚い” ではなく “GR尤度が状態を一意に決められない(aliasing)”。')

    # ---------- (2) 2x2 quadrants ----------
    print('\n' + '=' * 78)
    print('[2] 2x2: 行=wander(persistence難 rmse_pers), 列=PF不安定(seed_std_mean)')
    wmed, smed = df.rmse_pers.median(), df.seed_std_mean.median()
    print(f'    分割: rmse_pers median={wmed:.2f}  seed_std_mean median={smed:.2f}')
    wm = df.rmse_pers > wmed
    um = df.seed_std_mean > smed
    df['quad'] = np.where(wm, 'wanderHI', 'wanderLO') + '_' + np.where(um, 'unstable', 'stable')
    print(f"\n    {'quadrant':22s} {'n':>4s} {'medGain':>8s} {'%PFworse':>9s} {'pooledPF':>9s} {'pooledPers':>11s}")
    for q in ['wanderLO_stable', 'wanderLO_unstable', 'wanderHI_stable', 'wanderHI_unstable']:
        c = df[df.quad == q]
        pf = np.sqrt(c.sse_pf.sum() / c.n.sum())
        pe = np.sqrt(c.sse_pers.sum() / c.n.sum())
        print(f'    {q:22s} {len(c):>4d} {c.gain.median():>+8.2f} {100*c.pf_worse.mean():>8.0f}% {pf:>9.2f} {pe:>11.2f}')
    print('  読み:')
    print('   - wanderLO_stable : TVT静か & PF確信 -> PF≒persistence(安全, 小勝ち)。easy。')
    print('   - wanderLO_unstable: TVT静かなのにPFが動きを捏造 -> 純損害(pers良いのにPFが壊す)。')
    print('   - wanderHI_stable : TVT動く & PF追従成功 -> PFの真骨頂(誤差を半減)。')
    print('   - wanderHI_unstable: TVT動く & 追従失敗(発散)-> 壊滅テール。pooled最悪。')
    print('  => seed_std(=PF自己不一致)が鍵。wanderが損害を増幅し、両者×で壊滅井になる。')

    # ---------- (3) toxic-count bootstrap: LB<CV condition ----------
    print('\n' + '=' * 78)
    print('[3] LB<CV の条件: 52井 pooled は「壊滅井(top-SSE)を何本引くか」で決まる')
    TOXK = 40
    tox = np.zeros(W, bool); tox[o[:TOXK]] = True
    exp_cnt = 52 * TOXK / W
    print(f'    toxic = top{TOXK} SSE井(全SSEの{100*sse[o[:TOXK]].sum()/sse.sum():.0f}%)。52井draw中の期待本数={exp_cnt:.2f}')
    rng = np.random.default_rng(0)
    M, B = 52, 40000
    pooled = np.empty(B); ntox = np.empty(B, int)
    for b in range(B):
        idx = rng.choice(W, size=M, replace=False)
        pooled[b] = np.sqrt(sse[idx].sum() / n[idx].sum())
        ntox[b] = tox[idx].sum()
    pct = 100 * np.mean(pooled <= 9.15)
    print(f'    52井 pooled分布: median={np.median(pooled):.2f}  p05={np.percentile(pooled,5):.2f}  p95={np.percentile(pooled,95):.2f}')
    print(f'    実測LB 9.15 は {pct:.0f} パーセンタイル(=やや恵まれた普通の引き)')
    print(f"\n    {'#toxic in draw':>14s} {'P(draw)':>8s} {'mean pooled':>12s}")
    for k in range(0, 7):
        m = ntox == k
        if m.sum() > 30:
            print(f'    {k:>14d} {100*m.mean():>7.1f}% {pooled[m].mean():>12.2f}')
    print(f'    {">=7":>14s} {100*np.mean(ntox>=7):>7.1f}% {pooled[ntox>=7].mean():>12.2f}')
    good = pooled <= 9.15
    print(f'\n  LB<=9.15 を出す draw は平均 #toxic={ntox[good].mean():.2f} 本(全体平均{ntox.mean():.2f}本)。')
    print(f'    そのうち {100*np.mean(ntox[good]<=1):.0f}% が toxic<=1本。')
    print(f'  => public 52井が LB<CV になる条件 = 「壊滅井(wanderHI×unstable級)を ~1本しか含まない」')
    print(f'     (期待~3本に対し)。private(~148井)は期待{148*TOXK/W:.1f}本でテールを取りこぼせず CV へ回帰。')

    # ---------- (4) save per-well labeled table ----------
    out = df[['wid', 'n', 'rmse_pf', 'rmse_pers', 'gain', 'sse_pf', 'sse_excess',
              'seed_std_mean', 'eff_seeds', 'post_std_max', 'avg_loglik',
              'gr_nan_frac', 'tw_gr_range', 'ir_abs', 'quad']].copy()
    out['toxic'] = tox
    out = out.sort_values('sse_pf', ascending=False)
    p = os.path.join(HERE, 'well_hardness.csv')
    out.to_csv(p, index=False)
    print(f'\nsaved -> {p}')


if __name__ == '__main__':
    main()
