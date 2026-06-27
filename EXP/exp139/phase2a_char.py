"""exp139 Phase2a-char — 実CNN-SDF(exp063 leak-free OOF, 全773)の decoded 誤差タイプを特徴づけ。

Phase1 の問い: 実CNN誤差は (i)真値中心の散らばり / (ii)persistence相関の系統バイアス /
(iii)over-active(静止点で移動捏造, exp063 README) のどれか。融合(PFデコード)の見込みを左右する。

decoded(tvt_pred)レベルの分析(PF不要・高速)。e_cnn=pred-true, e_per=persist-true。
- (ii)度合い: e_cnn を e_per で回帰 β,R²(β≈1&R²高→persistence相関 / β≈0→独立=(i)寄り)。
- (iii)度合い: 易井(persist小=静止)で CNN が persist を悪化させるか(=慣性背骨欠如→PF融合の救済余地)。
出力: コンソール要約 + phase2a_char.png。
"""
import os, sys, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
try: import japanize_matplotlib  # noqa
except Exception: pass
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pf_sdf_core as core

oof = pd.read_csv(os.path.join(HERE, 'cnn_oof_exp063.csv'))
oof_by_well = {w: dict(zip(g.row_idx.values, g.tvt_pred.values)) for w, g in oof.groupby('well')}
WELLS = sorted(oof_by_well.keys())

rows = []
pooled = dict(cnn=0., per=0., n=0)
e_cnn_all, e_per_all = [], []
for wid in WELLS:
    feat = core.load_features(wid)
    if feat is None: continue
    true = feat['true']; idx = feat['ev_index']; last = feat['last_tvt']
    m = oof_by_well[wid]
    pred = np.array([m.get(int(i), np.nan) for i in idx])
    ok = np.isfinite(pred)
    if ok.sum() < 5: continue
    true, pred = true[ok], pred[ok]
    e_cnn = pred - true; e_per = last - true
    n = len(true)
    pooled['cnn'] += np.sum(e_cnn**2); pooled['per'] += np.sum(e_per**2); pooled['n'] += n
    e_cnn_all.append(e_cnn); e_per_all.append(e_per)
    rows.append(dict(wid=wid, n=n,
                     cnn_rmse=np.sqrt(np.mean(e_cnn**2)),
                     per_rmse=np.sqrt(np.mean(e_per**2)),
                     cnn_bias=np.mean(e_cnn),
                     true_range=float(true.max()-true.min()),
                     cnn_move=float(np.std(pred-last)),   # CNNが PS から動いた量
                     corr_cnn_per=float(np.corrcoef(e_cnn, e_per)[0,1]) if np.std(e_cnn)>1e-6 else np.nan))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, 'phase2a_char_per_well.csv'), index=False)

ec = np.concatenate(e_cnn_all); ep = np.concatenate(e_per_all)
# (ii) 回帰 e_cnn ~ beta*e_per
beta = float(np.dot(ep, ec)/np.dot(ep, ep))
r2 = float(1 - np.sum((ec-beta*ep)**2)/np.sum((ec-ec.mean())**2))
corr_pool = float(np.corrcoef(ec, ep)[0,1])

print('=== exp139 Phase2a-char | exp063 leak-free OOF | %d wells ===' % len(df))
print('[sanity] pooled CNN %.4f / persist %.4f (expect 15.03 / ~15.9)'
      % (np.sqrt(pooled['cnn']/pooled['n']), np.sqrt(pooled['per']/pooled['n'])))
print('per-well median: CNN %.3f / persist %.3f' % (df.cnn_rmse.median(), df.per_rmse.median()))
print('CNN<persist wells: %.1f%%' % (100*np.mean(df.cnn_rmse < df.per_rmse)))
print()
print('--- (ii) e_cnn ~ beta*e_per : beta=%.3f R2=%.3f pooled corr=%.3f ---' % (beta, r2, corr_pool))
print('   beta≈1&R2高 => persistence相関の系統バイアス(ii) / beta≈0 => 独立=(i)寄り')
print('per-well |bias| median %.3f ft (系統オフセットの大きさ)' % df.cnn_bias.abs().median())
print()
# (iii) 難易度層別: 静止(易)井で CNN は persist を悪化させるか
q = pd.qcut(df.per_rmse, 5, labels=['Q1易','Q2','Q3','Q4','Q5難'])
print('--- (iii) 難易度5分位(persist_rmse)別 中央RMSE: CNN vs persist ---')
g = df.groupby(q, observed=True).agg(cnn=('cnn_rmse','median'), per=('per_rmse','median'),
                                     win=('wid', lambda s: 100*np.mean(df.loc[s.index,'cnn_rmse']<df.loc[s.index,'per_rmse'])))
for k, r in g.iterrows():
    print('  %-5s CNN %6.2f  persist %6.2f  Δ%+6.2f  CNN<per %4.1f%%' % (k, r.cnn, r.per, r.cnn-r.per, r.win))

# --- plot ---
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
a = ax[0,0]
a.scatter(ep, ec, s=2, alpha=0.05)
lim = 40; a.plot([-lim,lim],[-lim,lim],'r--',lw=1,label='y=x (=persistと同一誤差)')
a.plot([-lim,lim],[-beta*lim,beta*lim] if False else [beta*-lim,beta*lim],'g-',lw=1,label=f'β={beta:.2f} fit')
a.set_xlim(-lim,lim); a.set_ylim(-lim,lim); a.set_xlabel('e_persist (ft)'); a.set_ylabel('e_cnn (ft)')
a.set_title(f'(1) CNN誤差 vs persist誤差 (corr={corr_pool:.2f}, R²={r2:.2f})'); a.legend(fontsize=8); a.grid(alpha=0.3)
b = ax[0,1]
b.hist(np.clip(df.cnn_bias,-30,30), bins=50, alpha=0.7)
b.axvline(0,color='k',lw=1); b.set_xlabel('per-well CNN bias = mean(pred-true) (ft)'); b.set_ylabel('井数')
b.set_title(f'(2) 系統オフセット分布 (|median|={df.cnn_bias.abs().median():.1f}ft)'); b.grid(alpha=0.3)
c = ax[1,0]
c.scatter(df.per_rmse, df.cnn_rmse, s=8, alpha=0.4)
mx=df[['per_rmse','cnn_rmse']].values.max(); c.plot([0,mx],[0,mx],'r--',lw=1,label='y=x')
c.set_xlabel('persist RMSE (ft)'); c.set_ylabel('CNN RMSE (ft)')
c.set_title('(3) 井別 CNN vs persist (下=CNN勝ち)'); c.legend(fontsize=8); c.grid(alpha=0.3)
d = ax[1,1]
gg = df.groupby(q, observed=True).agg(cnn=('cnn_rmse','median'), per=('per_rmse','median'))
x=np.arange(len(gg)); d.bar(x-0.2, gg.per, 0.4, label='persist', color='k')
d.bar(x+0.2, gg.cnn, 0.4, label='CNN', color='tab:blue')
d.set_xticks(x); d.set_xticklabels(gg.index); d.set_ylabel('median RMSE (ft)')
d.set_title('(4) 難易度別 CNN vs persist (易井でCNN悪化=慣性欠如)'); d.legend(fontsize=8); d.grid(alpha=0.3,axis='y')
plt.suptitle('exp139 Phase2a: 実CNN-SDF(exp063 leak-free)decoded誤差タイプ', fontsize=13)
plt.tight_layout(); out=os.path.join(HERE,'phase2a_char.png'); plt.savefig(out,dpi=110,bbox_inches='tight')
print('\nsaved', out)
