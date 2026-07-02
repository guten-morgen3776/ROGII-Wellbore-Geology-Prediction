"""exp175 s7 — public gap は 2 直交軸か? を検証。
axis-1 (sampling, favorable): PF-divergence 井の過少代表。train subset で忠実に再現可。
axis-2 (unfavorable, UK): test 井が train に対し空間周縁 => UK CV楽観(exp005)。
  ★訂正(敵対検証): 軸2は train 高-mse_uk 井の過重み付けで **数値上は再現可**(uk 11.52 を厳密に出せる)。
  ただしその井は周縁性(ps_dist/lat_len)と無相関 => min-KL は spatial shift の **機序を捉えていない**。
  「原理的に再現不可」は誤り。正しくは「数値再現可・機序は spatial 分布シフトの公算(private でも継続)」。

決定実験: min-KL を部分 arm で fit → 残り arm を予測。
  - PF軸のみ {base,selector,pers} で fit → uk を予測。予測≈CV(favorable) vs 実 LB 11.52 なら
    UK gap は PF sampling draw では説明されない = 別軸(向きは頑健、"厳密CV" は共有pers由来で弱まる)。
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import load, ARMS, LB

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
df = load()
n = df['n'].values.astype(float)
q = n / n.sum()

def fit_klt(fit_arms):
    m = np.column_stack([df[f'mse_{a}'].values for a in fit_arms])
    t = np.array([LB[a]**2 for a in fit_arms])
    mu, sd = m.mean(0), m.std(0)
    ms, ts = (m-mu)/sd, (t-mu)/sd
    def negobj(th):
        z = ms@th; z -= z.max(); ew = q*np.exp(z); Z = ew.sum(); p = ew/Z
        return np.log(Z)+ (ms@th).max() - th@ts, (p[:,None]*ms).sum(0) - ts
    r = minimize(negobj, np.zeros(len(fit_arms)), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=5000, ftol=1e-15, gtol=1e-13))
    z = ms@r.x; z -= z.max(); w = np.exp(z)
    return w, r

def pooled_w(arm_sse, arm_n, w):
    return np.sqrt((arm_sse*w).sum()/(arm_n*w).sum())

# held-out method SSE
u = pd.read_csv(os.path.join(ROOT,'EXP','exp137','per_well_rmse.csv'))
usse = (u.set_index('wid').loc[df['wid'],'rmse_tvt'].values**2)*n
feats = np.load(os.path.join(ROOT,'EXP','exp170','exp170_feats.npz'), allow_pickle=True)
oof = np.load(os.path.join(ROOT,'EXP','exp170','oof_aug_top50.npz'), allow_pickle=True)
resid = feats['target'].astype(float) - oof['d_sub1'].astype(float)
hgb = pd.DataFrame({'wid':feats['well'],'s':resid**2}).groupby('wid',sort=False)['s'].sum()
hsse = hgb.loc[df['wid']].values

ALL = ['base','combined','selector','pers','uk']
scenarios = {
    'fit ALL 5':            ALL,
    'fit PF-axis {base,selector,pers}': ['base','selector','pers'],
    'fit UK-axis {uk,pers}':            ['uk','pers'],
    'fit pers only':        ['pers'],
}
report_arms = ['base','selector','combined','uk','pers']
cvv = {a: np.sqrt(df[f'sse_{a}'].sum()/n.sum()) for a in report_arms}
print('CV:', {a: round(cvv[a],3) for a in report_arms}, ' LB:', {a: LB[a] for a in report_arms})
print('held-out CV: U2Net=%.3f (LB9.130)  HGB=%.3f (LB8.853)\n'
      % (np.sqrt(usse.sum()/n.sum()), np.sqrt(hsse.sum()/n.sum())))

rows=[]
for name, fa in scenarios.items():
    w, r = fit_klt(fa)
    pred = {a: pooled_w(df[f'sse_{a}'].values, n, w) for a in report_arms}
    pu = pooled_w(usse, n, w); ph = pooled_w(hsse, n, w)
    ess = 1.0/((q*w/(q*w).sum())**2).sum()
    print(f'--- {name}  (ESS_pts={ess:.0f}/773) ---')
    for a in report_arms:
        tag = 'FIT' if a in fa else 'pred'
        obs = LB[a]
        print(f'   {a:9s}[{tag:4s}] pred={pred[a]:7.3f}  LB={obs:7.3f}  (CV={cvv[a]:6.3f})  pred-CV={pred[a]-cvv[a]:+.3f}')
    print(f'   U2Net  [pred] pred={pu:7.3f}  LB=  9.130  pred-CV={pu-np.sqrt(usse.sum()/n.sum()):+.3f}')
    print(f'   HGB    [pred] pred={ph:7.3f}  LB=  8.853  pred-CV={ph-np.sqrt(hsse.sum()/n.sum()):+.3f}')
    rows.append(dict(scenario=name, **{f'pred_{a}':pred[a] for a in report_arms},
                     pred_u2net=pu, pred_hgb=ph, ess=ess))
    print()
pd.DataFrame(rows).to_csv(os.path.join(HERE,'s7_scenarios.csv'), index=False)
print('saved s7_scenarios.csv')
