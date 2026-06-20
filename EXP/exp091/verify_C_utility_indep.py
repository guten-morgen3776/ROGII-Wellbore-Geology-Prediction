"""confidence の実利を厳しく問う:
- broadband は盲hit 95.3% で既に高い。confidence選別の価値は「捨てるべき失敗井を捨てられるか」。
- 各bandで「precision>=0.99を保ちつつ最大何%の井を採用できるか(coverage@prec)」を比較。
- そもそも采用は band固有のマッチ(err)に対して。実運用は: あるbandでマッチ→domで信頼度→
  信頼できる井だけ採用。broadbandマッチ自体が一番正確(95.3%)なら、
  broadbandマッチ+別の信頼度指標 でもよいのでは? という反論も検査。
- 决定的: broadbandのマッチ(err)を、HP<16のdomで選別 vs broadbandのdomで選別。
  もしHP<16のdomがbroadbandマッチの正解もよく当てるなら「マッチはbroadbandのまま、
  信頼度だけHP<16で測る」が最強=仮説のbandpassは信頼度算出にのみ寄与。
"""
import sys, pickle
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np

with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_records.pkl","rb") as f:
    D = pickle.load(f)
recs=D["records"]; bands=D["bands"]; CORRECT=D["correct_ft"]; N=len(recs)
def col(b,k): return np.array([r.get(f"{b}_{k}",np.nan) for r in recs],float)

def auc(s,y):
    m=~np.isnan(s)&~np.isnan(y); s,y=s[m],y[m]
    if y.sum()==0 or y.sum()==len(y): return np.nan
    o=np.argsort(s); sr=s[o]; rnk=np.empty(len(s)); i=0
    while i<len(s):
        j=i
        while j<len(s) and sr[j]==sr[i]: j+=1
        rnk[i:j]=(i+j-1)/2+1; i=j
    r=np.empty(len(s)); r[o]=rnk; P=y.sum(); Ng=len(y)-P
    return (r[y==1].sum()-P*(P+1)/2)/(P*Ng)

print("=== coverage @ precision>=0.99 (採用井のhit率0.99以上を保つ最大採用率) ===")
for b in bands:
    dom=col(b,"dom"); err=col(b,"err"); m=~np.isnan(dom)&~np.isnan(err)
    dom,err=dom[m],err[m]; lab=(err<=CORRECT).astype(float)
    order=np.argsort(-dom)  # dom高い順に採用
    cum_hit=np.cumsum(lab[order]); ks=np.arange(1,len(order)+1)
    prec=cum_hit/ks
    ok=np.where(prec>=0.99)[0]
    cov = (ok.max()+1)/len(order) if len(ok) else 0.0
    print(f"{b:10s} coverage@prec0.99 = {cov:.3f}  (n={len(order)}, base={lab.mean():.3f})")

print("\n=== broadbandマッチ(err)を別bandのdomで選別 → AUC ===")
bb_err=col("broadband","err"); bb_lab=(bb_err<=CORRECT).astype(float)
for b in bands:
    a=auc(col(b,"dom"), bb_lab)
    print(f"  dom={b:10s} → broadband正解予測 AUC={a:.3f}")
print("  (もしHP<16のdomがbroadbandの正解も当てるなら、マッチはbroadbandでよく信頼度のみband化)")

print("\n=== 失敗井(broadband盲hit外し)の数と、HP<16 dom低位での回収 ===")
bb_dom=col("broadband","dom")
fail = bb_err>CORRECT
print(f"broadband失敗井 = {np.nansum(fail):.0f}/{N} ({np.nanmean(fail):.1%})")
# 失敗井をdom下位に落とせるか: 失敗井のdomパーセンタイル(低いほど良い選別)
for b in ["broadband","HP<16","HP<32"]:
    dom=col(b,"dom"); berr=col(b,"err"); bfail=berr>CORRECT
    m=~np.isnan(dom)&~np.isnan(bfail)
    d=dom[m]; ff=bfail[m]
    # 失敗井のdomランク(中央パーセンタイル, 低い=よく下位に落ちてる)
    ranks=(d[:,None]>d[None,:]).sum(1)/len(d)  # 高いほど上位
    if ff.sum():
        print(f"  {b:10s} 自band失敗{ff.sum():.0f}井のdom順位中央={np.median(ranks[ff==1]):.2f}(0=最下位,望ましい)")
