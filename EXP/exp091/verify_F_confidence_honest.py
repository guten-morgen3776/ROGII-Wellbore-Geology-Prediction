"""F主張の核心精査: 「dominanceスコアはblind算出可能で、改善はtest半でも頑健」。
oracle整列(s*=0)では dom→success の AUC が 0.845→0.947 に上がる。だが success自体が
oracle整列に依存(argmaxが事前配置0に残ったか)。真のhonest confidenceは:
『blindに(=正解位置を知らずに)算出したdomが、blindマッチの成否を当てるか』。
注入shift設定で dom(blind算出)→ blind成功(注入shiftを±4ftで当てた) のAUCを測る。
これがbandで上がれば主張は生き残る。chanceなら主張は崩壊。
"""
import sys
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib,_match
def auc(score,label):
    s=np.asarray(score,float);y=np.asarray(label,float)
    m=np.isfinite(s)&np.isfinite(y);s,y=s[m],y[m]
    if y.sum()==0 or y.sum()==len(y):return np.nan
    o=np.argsort(s);sr=s[o];rnk=np.empty(len(s));i=0
    while i<len(s):
        j=i
        while j<len(s) and sr[j]==sr[i]:j+=1
        rnk[i:j]=(i+j-1)/2+1;i=j
    r=np.empty(len(s));r[o]=rnk;P=y.sum();Ng=len(y)-P
    return (r[y==1].sum()-P*(P+1)/2)/(P*Ng)
rng=np.random.default_rng(11)
fs=_lib.hz_files()
wells=[d for d in (_match.prep_well(p) for p in fs) if d is not None]
sstar=rng.integers(-30,31,size=len(wells))  # ±15ft blind range
BANDS=[("broadband",None,None),("HP<48",48,None),("HP<32",32,None),("HP<16",16,None)]
print("blind dominance → blind成功(注入shift±4ftで当て)判別AUC")
for lab,lo,hi in BANDS:
    doms=[];succ=[]
    for d,ss in zip(wells,sstar):
        h=_match.bandpass(np.roll(d["h"],int(ss)),lo,hi);tw=_match.bandpass(d["tw"],lo,hi)
        sh,c=_match.match_curve(h,tw,max_shift=40)
        if np.all(np.isnan(c)):doms.append(np.nan);succ.append(np.nan);continue
        k=np.nanargmax(c);hit=abs(sh[k]-ss*0.5)<=4
        e,dm,bst=_match.dominance(sh,c);doms.append(dm);succ.append(int(hit))
    doms=np.array(doms);succ=np.array(succ)
    print(f"  [{lab:9s}] blind成功率={np.nanmean(succ):.0%} AUC(blind_dom→blind成功)={auc(doms,succ):.3f}")
