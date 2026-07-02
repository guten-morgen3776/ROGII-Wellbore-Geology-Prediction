"""exp175 s8 — 復元 public 集合の物理的肖像 + 図。
PF-div(過少代表) vs UK-fail(過剰代表) vs typical 井の物性を比較し,
「public test を train で再現した集合」の姿を描く。"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import ARMS, LB, TARGET_ARMS

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 's5_per_well.csv'))
_wk = pd.read_csv(os.path.join(HERE, 's2_per_well.csv'))[['wid', 'w_klt']]
df = df.merge(_wk, on='wid', how='left')
n = df['n'].values.astype(float)
q = n / n.sum()
w = df['w_klt'].values                       # min-KL per-well reweight
pub_share = q * w / (q * w).sum()            # public point-share

# ---- physical portrait by regime ----
props = ['seedstd_mean', 'seedstd_max', 'disagree_rms', 'alias_frac', 'ps_dist',
         'lat_len', 'md_eval_span', 'dip_deg', 'r2_full', 'var_ratio_lat',
         'tw_span', 'tw_covers_band', 'gr_std_eval', 'z_curv_eval', 'tortuosity',
         'rmse_pers', 'rmse_base', 'rmse_uk']
pfdiv = df['pf_div'].values.astype(bool)
ukfail = df['uk_fail'].values.astype(bool)
neither = ~(pfdiv | ukfail)
print('=== physical portrait (well-mean by regime) ===')
print(f'{"property":16s}{"PF-div(under)":>15s}{"UK-fail(over)":>15s}{"neither":>12s}{"train-all":>11s}')
rows = []
for p in props:
    if p not in df.columns:
        continue
    v = df[p].values.astype(float)
    def wm(mask):
        vv = v[mask]; return np.nanmean(vv)
    r = dict(prop=p, pf_div=wm(pfdiv), uk_fail=wm(ukfail), neither=wm(neither), all=np.nanmean(v))
    rows.append(r)
    print(f'{p:16s}{r["pf_div"]:15.3f}{r["uk_fail"]:15.3f}{r["neither"]:12.3f}{r["all"]:11.3f}')
pd.DataFrame(rows).to_csv(os.path.join(HERE, 's8_portrait.csv'), index=False)

# public vs train weighted means of key physical props
print('\n=== public-analog (min-KL) vs train: weighted mean of key props ===')
for p in ['seedstd_mean', 'rmse_base', 'rmse_uk', 'rmse_pers', 'ps_dist', 'lat_len', 'r2_full']:
    v = df[p].values.astype(float)
    ok = np.isfinite(v)
    tr = np.average(v[ok], weights=q[ok])
    pb = np.average(v[ok], weights=pub_share[ok])
    print(f'  {p:14s}: train={tr:8.3f}  public={pb:8.3f}  ({100*(pb-tr)/abs(tr):+.1f}%)')

# ===================== FIGURES =====================
fig = plt.figure(figsize=(16, 11))

# (1) per-arm 52-draw distribution + observed LB
ax = fig.add_subplot(2, 3, 1)
B = np.load(os.path.join(HERE, 's1_boot.npz'))
rmse_d = B['rmse_d']
cols = {'base': 'C0', 'selector': 'C1', 'uk': 'C3', 'pers': 'C2'}
for a, c in cols.items():
    j = ARMS.index(a)
    ax.hist(rmse_d[:, j], bins=80, density=True, alpha=0.35, color=c, label=f'{a}')
    ax.axvline(LB[a], color=c, lw=2, ls='--')
    cv = np.sqrt((pd.read_csv(os.path.join(HERE,'s5_per_well.csv'))[f'sse_{a}']).sum()/n.sum())
    ax.axvline(cv, color=c, lw=1, ls=':')
ax.set_title('52井ランダムdrawのpooled RMSE分布\n破線=観測LB, 点線=773CV', fontsize=10)
ax.set_xlabel('pooled RMSE (ft)'); ax.legend(fontsize=8); ax.set_xlim(6, 20)

# (2) LB percentile among random draws (the signature)
ax = fig.add_subplot(2, 3, 2)
s1 = pd.read_csv(os.path.join(HERE, 's1_arm_bootstrap.csv'))
s1 = s1[s1['lb_pctile'].notna()].sort_values('lb_pctile')
barc = ['C3' if p > 50 else 'C0' for p in s1['lb_pctile']]
ax.barh(s1['arm'], s1['lb_pctile'], color=barc)
ax.axvline(50, color='k', ls='--', lw=1)
for i, (a, p) in enumerate(zip(s1['arm'], s1['lb_pctile'])):
    ax.text(p + 1, i, f'{p:.0f}%', va='center', fontsize=9)
ax.set_title('観測LBの %ile(random 52-draw内)\n<50=favorable, >50=unfavorable', fontsize=10)
ax.set_xlabel('percentile'); ax.set_xlim(0, 100)

# (3) two-axis orthogonality: leave-one-axis-out predictions
ax = fig.add_subplot(2, 3, 3)
s7 = pd.read_csv(os.path.join(HERE, 's7_scenarios.csv'))
armr = ['base', 'uk']
cvv = {a: np.sqrt(df[f'sse_{a}'].sum()/n.sum()) for a in armr}
x = np.arange(len(armr)); wd = 0.26
scn = {'fit PF-axis {base,selector,pers}': ('PF軸fit', 'C0'),
       'fit UK-axis {uk,pers}': ('UK軸fit', 'C3')}
for k, (lab, c) in scn.items():
    row = s7[s7['scenario'] == k].iloc[0]
    ax.bar(x + (0.5 if c == 'C3' else -0.5)*wd, [row[f'pred_{a}'] for a in armr], wd, label=lab, color=c, alpha=0.8)
ax.plot(x, [cvv[a] for a in armr], 'ks', ms=9, label='773 CV')
ax.plot(x, [LB[a] for a in armr], 'r*', ms=15, label='観測LB')
ax.set_xticks(x); ax.set_xticklabels(armr)
ax.set_title('2軸の直交性:片軸fitは他軸を動かさない\n(PF軸fit→uk≈CV, UK軸fit→base≈CV)', fontsize=10)
ax.legend(fontsize=8); ax.set_ylabel('pooled RMSE')

# (4) propensity vs base per-well RMSE
ax = fig.add_subplot(2, 3, 4)
ax.scatter(df['rmse_base'], df['prop_klt'], s=8, alpha=0.4, c='C0')
ax.axhline(1, color='k', ls='--', lw=1)
ax.set_xscale('log'); ax.set_xlabel('井別 base(PF) RMSE (ft)')
ax.set_ylabel('min-KL propensity'); ax.set_title('PF失敗井ほど過少代表(propensity<1)', fontsize=10)

# (5) regime composition: public vs uniform
ax = fig.add_subplot(2, 3, 5)
s3 = pd.read_csv(os.path.join(HERE, 's3_per_well.csv'))
inc = s3['inc_prob'].values
base_inc = 52/773
cats = [('PF-catastrophic\n(=51% base SSE)', s3['is_pf_tail'].values.astype(bool)),
        ('UK-hard top20%', s3['is_uk_hard'].values.astype(bool)),
        ('easy-both', s3['is_easy'].values.astype(bool))]
pub = [inc[m].sum() for _, m in cats]
uni = [base_inc*m.sum() for _, m in cats]
x = np.arange(len(cats))
ax.bar(x-0.2, uni, 0.4, label='uniform 52-draw E[#]', color='gray')
ax.bar(x+0.2, pub, 0.4, label='public-analog E[#]', color='C0')
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cats], fontsize=8)
ax.set_title('復元 public 集合の regime 構成', fontsize=10); ax.legend(fontsize=8)
ax.set_ylabel('期待井数 (52井中)')

# (6) held-out out-of-sample validation
ax = fig.add_subplot(2, 3, 6)
s6 = None
labels = ['U2Net\n(exp137)', 'HGB\n(exp170)']
cv_h = [10.759, 8.427]; lb_h = [9.130, 8.853]
pk = [9.975, 8.128]  # full-5 min-KL pred (from s6)
# better: UK/PF axis-matched pred from s7
s7d = pd.read_csv(os.path.join(HERE, 's7_scenarios.csv')).set_index('scenario')
pf_ax = s7d.loc['fit PF-axis {base,selector,pers}']
uk_ax = s7d.loc['fit UK-axis {uk,pers}']
axis_pred = [pf_ax['pred_u2net'], uk_ax['pred_hgb']]
x = np.arange(2)
ax.bar(x-0.27, cv_h, 0.25, label='773 CV', color='gray')
ax.bar(x, axis_pred, 0.25, label='復元pred(支配軸)', color='C0')
ax.bar(x+0.27, lb_h, 0.25, label='観測LB', color='C3')
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_title('OUT-OF-SAMPLE: 未fit 2手法の LB 予測\n(支配軸で符号一致)', fontsize=10)
ax.legend(fontsize=8); ax.set_ylabel('pooled RMSE')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_exp175_public_reconstruction.png'), dpi=110)
print('\nsaved fig_exp175_public_reconstruction.png')
