"""注入shiftがロール端の効果でなく真にマッチ不能かを確認。
1) small s* (±10bin=±5ft)に限定して再検。
2) np.rollはcircular。端の不連続を避けるため、注入は『真TVT軸を平行移動』した
   のと等価かを、roll後の重なり領域だけで相関を取る match_curve がどう振る舞うか確認。
3) oracle設定での F AUC を再現(0.845/0.947)し、当該AUCがoracle整列の産物である事を示す。
"""
import sys
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib,_match
rng=np.random.default_rng(3)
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

fs=_lib.hz_files()
wells=[d for d in (_match.prep_well(p) for p in fs) if d is not None]
BANDS=[("broadband",None,None),("HP<48",48,None),("HP<32",32,None)]

for SMAX in [4,10,20]:  # bins
    sstar=rng.integers(-SMAX,SMAX+1,size=len(wells))
    print(f"\n=== 注入 |s*|<= {SMAX*0.5}ft ===")
    for lab,lo,hi in BANDS:
        se=[]
        for d,ss in zip(wells,sstar):
            h=_match.bandpass(np.roll(d["h"],int(ss)),lo,hi);tw=_match.bandpass(d["tw"],lo,hi)
            sh,c=_match.match_curve(h,tw,max_shift=40)
            if np.all(np.isnan(c)):se.append(np.nan);continue
            k=np.nanargmax(c);se.append(abs(sh[k]-ss*0.5))
        se=np.array(se)
        print(f"  [{lab:9s}] blind RMSE={np.sqrt(np.nanmean(se**2)):5.2f}ft acc2={np.nanmean(se<=2):.0%}")

# oracle F 再現
print("\n=== oracle設定 F AUC 再現(s*=0) ===")
for lab,lo,hi in [("broadband",None,None),("HP<48",48,None),("HP<32",32,None)]:
    doms=[];se=[]
    for d in wells:
        h=_match.bandpass(d["h"],lo,hi);tw=_match.bandpass(d["tw"],lo,hi)
        sh,c=_match.match_curve(h,tw);e,dm,bst=_match.dominance(sh,c)
        se.append(e);doms.append(dm)
    se=np.array(se);doms=np.array(doms);succ=(se<=4).astype(int)
    print(f"  [{lab:9s}] AUC(dom)={auc(doms,succ):.3f} fails={(succ==0).sum()}")
