import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
z=np.load('EXP/exp131/dual_ref.npz')
D,EB,ET,cov,edges,wstar=z['D'],z['EB'],z['ET'],z['cov'],z['edges'],z['wstar']
def rmse(x): return np.sqrt(np.nanmean(x**2))
cent=np.array([(edges[i]+min(edges[i+1],8000))/2 for i in range(len(edges)-1)])
eb_fill=np.where(cov,EB,0.0)
# per-distance-bin RMSE for tw / build / combo(opt)
bi=np.clip(np.digitize(D,edges)-1,0,len(wstar)-1)
tw_b=[];bd_b=[];co_b=[]
for b in range(len(wstar)):
    m=(bi==b)&cov
    if m.sum()<200: tw_b.append(np.nan);bd_b.append(np.nan);co_b.append(np.nan); continue
    eb,et=EB[m],ET[m]; w=wstar[b]
    tw_b.append(rmse(et)); bd_b.append(rmse(eb)); co_b.append(rmse(w*eb+(1-w)*et))
# overall rules
w_opt=np.where(cov,wstar[bi],0.0); combo_opt=w_opt*eb_fill+(1-w_opt)*ET
w_fix=np.where(cov,np.clip(1-D/2400.0,0,1),0.0); combo_fix=w_fix*eb_fill+(1-w_fix)*ET
w_h=np.where(cov,0.5,0.0); combo_half=w_h*eb_fill+(1-w_h)*ET
bars=[('型井のみ',rmse(ET)),('合体 固定1-d/2400',rmse(combo_fix)),
      ('合体 定数w=0.5',rmse(combo_half)),('合体 距離別最適w*',rmse(combo_opt))]
print('overall:', [(n,round(v,3)) for n,v in bars])

fig,ax=plt.subplots(1,3,figsize=(17,5.2))
# (a) RMSE vs distance
ax[0].plot(cent,tw_b,'o-',color='C1',label='型井のみ')
ax[0].plot(cent,bd_b,'s-',color='C0',label='自ビルドのみ')
ax[0].plot(cent,co_b,'^-',color='C2',lw=2.5,label='距離合体(最適w*)')
ax[0].set_xlabel('ヒールからの横方向距離 [ft]'); ax[0].set_ylabel('マッチRMSE [API]')
ax[0].set_title('(a) 合体は全距離帯で両参照を下回る\n=近さ+2参照平均の分散低減'); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_xscale('log')
# (b) weight curve
ax[1].plot(cent,wstar,'D-',color='C3',lw=2)
ax[1].axhline(0.5,color='gray',ls=':',label='0.5(半々=分散低減の底)')
ax[1].set_xlabel('ヒールからの横方向距離 [ft]'); ax[1].set_ylabel('自ビルドへの最適重み w*')
ax[1].set_title('(b) 最適重み: 近傍0.8(近さ)→遠方~0.47(半々)\n遠くでも0でない=2参照の多様性が効く')
ax[1].set_xscale('log'); ax[1].set_ylim(0,1); ax[1].legend(); ax[1].grid(alpha=.3)
# (c) overall bars
names=[b[0] for b in bars]; vals=[b[1] for b in bars]
col=['C1','C2','C2','C2']
bb=ax[2].bar(range(len(vals)),vals,color=col)
for i,v in enumerate(vals):
    ax[2].text(i,v+0.02,'%.3f'%v,ha='center',fontsize=10)
    if i>0: ax[2].text(i,v-0.5,'%+.2f'%(v-vals[0]),ha='center',fontsize=9,color='white')
ax[2].set_xticks(range(len(names))); ax[2].set_xticklabels(names,rotation=15,ha='right')
ax[2].set_ylim(10.5,12.0); ax[2].set_ylabel('全評価点 pooled マッチRMSE [API]')
ax[2].set_title('(c) 全体: 自ビルドカバー39.9%ゆえ希釈\nデプロイ可 −0.19〜−0.27 / 天井 −0.54')
fig.suptitle('② 自井×型井 距離合体 マッチ度比較 — ①(NO-GO)と違い実改善（leak-free）',fontsize=13)
plt.tight_layout(rect=[0,0,1,0.95]); plt.savefig('EXP/exp131/dual_ref.png',dpi=130)
print('saved EXP/exp131/dual_ref.png')
