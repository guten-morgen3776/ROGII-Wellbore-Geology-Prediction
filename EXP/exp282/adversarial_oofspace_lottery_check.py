"""exp282 敵対的検証: 「列削除の摂動は seed 摂動と統計的に区別できない(corr=0.5)」の反証チェック。

指摘の数値は全て再現する(PASS)。しかし corr≈0.5 という検定は検出力がほぼ無い。
同じ OOF 空間で powered な検定(shared-drop ペアの Gram / 加法性)を回すと
「純粋な抽選再ドロー」モデルは棄却される = 列削除には再現可能な決定論的成分がある。
それでも RMSE は動かない(主効果 |mean| <= 0.0085ft)ので exp282 の結論は不変。
"""
import numpy as np, csv, json
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
_FONT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp008/.venv/lib/python3.11/site-packages/japanize_matplotlib/fonts/ipaexg.ttf"
font_manager.fontManager.addfont(_FONT)
plt.rcParams["font.family"]="IPAexGothic"
plt.rcParams["axes.unicode_minus"]=False

EXP="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp282"
ROOT=f"{EXP}/artifacts/modelb"
y=np.asarray(pq.read_table("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp242/artifacts/full/Xy.parquet",
                           columns=['target'])['target'],dtype=np.float64)
oof=lambda t: np.load(f"{ROOT}/{t}/oof.npy").astype(np.float64)
base=oof('cell00_000000'); r_base=base-y; R=float(np.sqrt(np.mean(r_base**2)))
tags={'seed43':'cell00_000000_seed43','seed44':'cell00_000000_seed44','warporig':'cell32_100000',
 'dup':'cell16_010000','spread':'cell08_001000','membpath':'cell04_000100','smallclus':'cell02_000010',
 'unused':'cell01_000001','all139':'cell63_111111','spread+unused':'cell09_001001',
 'smallclus+unused':'cell03_000011','warporig+unused':'cell33_100001','dup+unused':'cell17_010001',
 'warporig+dup':'cell48_110000'}
P={k:oof(v)-base for k,v in tags.items()}
rms={k:float(np.sqrt(np.mean(p**2))) for k,p in P.items()}
G=lambda a,b: float(np.mean(P[a]*P[b]))

fig=plt.figure(figsize=(17,11))

# --- (A) 指摘の数値は再現するか ---
ax=fig.add_subplot(2,3,1)
claim=[('seed43-seed44',0.497),('spread-seed43',0.482),('unused-seed43',0.411),('warporig-seed43',0.388)]
meas=[G('seed43','seed44')/(rms['seed43']*rms['seed44']), G('spread','seed43')/(rms['spread']*rms['seed43']),
      G('unused','seed43')/(rms['unused']*rms['seed43']), G('warporig','seed43')/(rms['warporig']*rms['seed43'])]
x=np.arange(4); ax.bar(x-0.2,[c for _,c in claim],0.4,label='指摘の主張',color='#888')
ax.bar(x+0.2,meas,0.4,label='本検証の実測',color='#2b7bba')
ax.axhline(0.5,ls='--',c='r',label='独立ドロー理論値 0.5')
ax.set_xticks(x); ax.set_xticklabels([n for n,_ in claim],rotation=25,ha='right',fontsize=8)
ax.set_ylabel('Pearson corr'); ax.set_title('(A) 指摘の数値 = 完全に再現 (PASS)',fontsize=11); ax.legend(fontsize=8)

# --- (B) 純抽選モデルの検定: off-diag Gram は定数か ---
ax=fig.add_subplot(2,3,2)
pairs=[('seed43','seed44','seed'),('seed43','spread','disj'),('seed43','unused','disj'),
       ('seed43','warporig','disj'),('seed43','dup','disj'),('spread','unused','disj'),
       ('warporig','dup','disj'),('seed43','warporig+dup','disj'),
       ('spread','spread+unused','shared'),('unused','spread+unused','shared'),
       ('dup','warporig+dup','shared'),('warporig','warporig+unused','shared'),
       ('warporig','all139','shared'),('warporig','warporig+dup','shared')]
col={'seed':'#d62728','disj':'#7f7f7f','shared':'#2ca02c'}
vals=[G(a,b) for a,b,_ in pairs]
ax.barh(range(len(pairs)),vals,color=[col[t] for _,_,t in pairs])
ax.axvline(G('seed43','seed44'),ls='--',c='#d62728',label='seed-seed = var(e0) 推定 0.343')
ax.set_yticks(range(len(pairs))); ax.set_yticklabels([f"{a} × {b}" for a,b,_ in pairs],fontsize=7)
ax.set_xlabel('⟨p_i, p_j⟩  [ft²]')
ax.set_title('(B) ★純抽選モデル棄却\n全ペアで同一定数のはずが 0.26→0.57 (2.2倍)\n緑=削除列を共有 → 系統的に高い',fontsize=10)
ax.legend(fontsize=7)

# --- (C) 加法性 ---
ax=fig.add_subplot(2,3,3)
combos={'spread+unused':('spread','unused'),'smallclus+unused':('smallclus','unused'),
        'warporig+unused':('warporig','unused'),'dup+unused':('dup','unused'),'warporig+dup':('warporig','dup')}
v0=G('seed43','seed44'); obs=[];pred=[]
for c,(a,b) in combos.items():
    s=P[a]+P[b]; obs.append(float(np.corrcoef(P[c],s)[0,1]))
    pred.append(2*v0/(rms[c]*np.sqrt(np.mean(s**2))))
x=np.arange(len(combos))
ax.bar(x-0.2,pred,0.4,label='純抽選なら',color='#888'); ax.bar(x+0.2,obs,0.4,label='実測',color='#2ca02c')
ax.set_xticks(x); ax.set_xticklabels(list(combos),rotation=25,ha='right',fontsize=7)
ax.set_ylabel('corr(p_[A+B], p_A+p_B)')
ax.set_title('(C) 摂動は部分的に「足し算」される\n= 再現可能な決定論的成分あり',fontsize=10); ax.legend(fontsize=8)

# --- (D) だが RMSE は動かない: 主効果 ---
ax=fig.add_subplot(2,3,4)
rows=[r for r in csv.DictReader(open(f"{EXP}/results_full.csv")) if r['variant']=='main']
main={r['mask']:float(r['rmse']) for r in rows}
groups=['warporig','dup','spread','membpath','smallclus','unused']
mu=[];se=[]
for gi,g in enumerate(groups):
    d=np.array([v-main[m[:gi]+'0'+m[gi+1:]] for m,v in main.items() if m[gi]=='1'])
    mu.append(d.mean()); se.append(d.std(ddof=1)/np.sqrt(len(d)))
ax.axhspan(0,0.016457,color='#d62728',alpha=.15,label='seed 抽選の実測レンジ')
ax.errorbar(range(6),mu,yerr=1.96*np.array(se),fmt='o',capsize=4,color='#2b7bba')
ax.axhline(0,c='k',lw=.8)
ax.axhline(0.00870,ls=':',c='#2ca02c',label='411→272列 全削除 Δ=+0.0087')
ax.set_xticks(range(6)); ax.set_xticklabels(groups,rotation=25,ha='right',fontsize=8)
ax.set_ylabel('主効果 ΔRMSE [ft] (32対の平均)')
ax.set_title('(D) ★決定論的成分は RMSE を動かさない\n全主効果 |mean| ≤ 0.0085 ft = 0.13%',fontsize=10); ax.legend(fontsize=7)

# --- (E) Δ 分解 ---
ax=fig.add_subplot(2,3,5)
ks=['seed43','seed44','warporig','dup','spread','membpath','smallclus','unused','all139']
t1=[float(np.mean(P[k]**2)/(2*R)) for k in ks]; t2=[float(np.mean(P[k]*r_base)/R) for k in ks]
x=np.arange(len(ks))
ax.bar(x,t1,0.6,label='第1項 E[p²]/(2R)',color='#f0a04b')
ax.bar(x,t2,0.6,bottom=0,label='第2項 E[p·r]/R',color='#5aa9e6')
ax.plot(x,np.array(t1)+np.array(t2),'ko-',ms=5,label='Δ = 和')
ax.axhline(0,c='k',lw=.8); ax.set_xticks(x); ax.set_xticklabels(ks,rotation=35,ha='right',fontsize=7)
ax.set_ylabel('ΔRMSE 寄与 [ft]')
ax.set_title('(E) 指摘の Δ 分解も再現(PASS)\nただし seed 変種も全く同じ構造 = 判別力なし',fontsize=10); ax.legend(fontsize=7)

# --- (F) 判定 ---
ax=fig.add_subplot(2,3,6); ax.axis('off')
ax.text(0,1.0,"判定: REFUTED(結論を覆さない)",fontsize=13,fontweight='bold',va='top',color='#b30000')
ax.text(0,0.90,
"【事実】指摘の数値は全て bit 級で再現 → 事実は CONFIRMED\n"
"  corr 0.4968/0.4817/0.4101/0.3875、RMS 0.744/0.755/0.835/0.827/0.866、\n"
"  第1項 +0.041〜0.061 / 第2項 −0.006〜−0.050。全て一致。\n\n"
"【但し推論は誤り】corr≈0.5 は『独立ドローの証拠』ではない。\n"
"  同程度の大きさの摂動が2つあれば、情報損失が有ろうと無かろうと\n"
"  corr は 0.4〜0.5 に来る = この検定に検出力がほぼ無い。\n"
"  powered な検定を回すと純抽選モデルは (B)(C) で棄却される:\n"
"   ・off-diag Gram は定数のはずが 0.26→0.57 と 2.2倍ばらつく\n"
"   ・削除列を共有するペアだけ系統的に高い(warporig×all139=0.516\n"
"     vs seed-seed 0.343) = 列削除には再現可能な決定論的署名がある\n"
"   ・摂動は部分的に加法的(warporig+dup: 実測0.682 vs 抽選予測0.441)\n"
"  → 『seed 摂動と区別できない』は文字どおりには偽。区別できる。\n\n"
"【それでも結論は不変・むしろ強化】決定論的成分は RMSE を動かさない:\n"
"  抽選を平均化する 32対の主効果は全て |mean| ≤ 0.0085 ft (0.13%)。\n"
"  符号検定 Bonferroni 後に生き残るのは spread のみ(p=0.042、+0.0085ft)、\n"
"  しかも dup は逆符号(−0.0080)。411→272列 全削除の Δ=+0.0087 は\n"
"  seed 抽選帯 [+0.0050,+0.0165] の内側。\n"
"  → 「剪定は CV を改善しない/272列は無料/Δ は抽選ノイズ」は成立。\n\n"
"【0.0357 について】指摘は正しいが実害なし。effects.json は既に\n"
"  seed 床(sd 0.0084)・32対主効果 sd(0.022-0.028)・bootstrap CI(±0.05)\n"
"  を併記しており、0.0357 単独に依存していない。",
fontsize=8.3,va='top',linespacing=1.5)

plt.tight_layout()
out=f"{EXP}/adversarial_oofspace_lottery_check.png"
plt.savefig(out,dpi=130); print("saved",out)
