"""独立精査: E(予測価値)。中心的疑念=「blind」と称するE/Fは真TVT整列(shift0=正解)に
依存したoracleであり、真の盲予測ではない。本当に盲なら正解shiftはランダムに散るはず。
ここでは各井に既知ランダムshift s* を注入し『マッチがs*を当てられるか』を真に盲な設定で検定。
- 帯域別 blind shift RMSE / ±2ft率(点推定が改善するか)
- dominance→失敗判別AUC(confidence改善が真に盲な設定でも残るか)
- 同一bandのphase-surrogateで artifact null も作り real-surr 差を確認
"""
import sys, json
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match

rng = np.random.default_rng(7)
BANDS=[("broadband",None,None),("HP<48",48,None),("HP<32",32,None),("HP<16",16,None)]
MAXS=40; CORR=2.0; FAIL=4.0

def auc(score,label):
    s=np.asarray(score,float); y=np.asarray(label,float)
    m=np.isfinite(s)&np.isfinite(y); s,y=s[m],y[m]
    if y.sum()==0 or y.sum()==len(y): return np.nan
    o=np.argsort(s); sr=s[o]; rnk=np.empty(len(s)); i=0
    while i<len(s):
        j=i
        while j<len(s) and sr[j]==sr[i]: j+=1
        rnk[i:j]=(i+j-1)/2+1; i=j
    r=np.empty(len(s)); r[o]=rnk; P=y.sum(); Ng=len(y)-P
    return (r[y==1].sum()-P*(P+1)/2)/(P*Ng)

fs=_lib.hz_files()
wells=[d for d in (_match.prep_well(p) for p in fs) if d is not None]
print(f"wells={len(wells)}")

# 各井に既知整数shift s*(bins)を注入。h を s* ロールして「真の正解はs*」にする。
# match_curveはΔ=現roll-s* を探すので、argmax shift が s**0.5 に一致すべき。
# = blindの本質(正解位置を事前に知らない)を模す。s* は ±(MAXS-8) bin の範囲。
shifts_star = rng.integers(-(MAXS-10), MAXS-10+1, size=len(wells))

res={}
for lab,lo,hi in BANDS:
    sh_err=[]; doms=[]; bests=[]
    for d,sstar in zip(wells,shifts_star):
        h_raw=np.roll(d["h"], int(sstar))   # 正解位置を sstar*0.5 ft に移動
        h=_match.bandpass(h_raw,lo,hi); tw=_match.bandpass(d["tw"],lo,hi)
        sh,c=_match.match_curve(h,tw,max_shift=MAXS)
        if np.all(np.isnan(c)):
            sh_err.append(np.nan); doms.append(np.nan); bests.append(np.nan); continue
        k=np.nanargmax(c); sh_hat=sh[k]   # 推定 Δ shift (ft)
        true_shift=sstar*0.5
        sh_err.append(abs(sh_hat-true_shift))
        # dominance(局所2番手比)はそのまま
        e,dm,bst=_match.dominance(sh,c); doms.append(dm); bests.append(bst)
    sh_err=np.array(sh_err); doms=np.array(doms); bests=np.array(bests)
    succ=(sh_err<=FAIL).astype(int)
    res[lab]=dict(
        rmse=float(np.sqrt(np.nanmean(sh_err**2))),
        med=float(np.nanmedian(sh_err)),
        acc2=float(np.nanmean(sh_err<=CORR)),
        acc4=float(np.nanmean(sh_err<=FAIL)),
        nfail=int((succ==0).sum()),
        auc_dom=float(auc(doms,succ)),
        auc_best=float(auc(bests,succ)),
    )
    r=res[lab]
    print(f"[{lab:9s}] TRUE-BLIND shift RMSE={r['rmse']:6.2f}ft med={r['med']:.1f} "
          f"acc2={r['acc2']:.0%} acc4={r['acc4']:.0%} fails={r['nfail']:3d} | "
          f"AUC(dom)={r['auc_dom']:.3f} AUC(best)={r['auc_best']:.3f}")

json.dump(res, open("verify_E_prediction_value_indep.json","w"))
print("\n--- 対比: oracle整列版(s*=0強制)も同条件で ---")
for lab,lo,hi in BANDS:
    sh_err=[]
    for d in wells:
        h=_match.bandpass(d["h"],lo,hi); tw=_match.bandpass(d["tw"],lo,hi)
        sh,c=_match.match_curve(h,tw,max_shift=MAXS)
        if np.all(np.isnan(c)): sh_err.append(np.nan); continue
        k=np.nanargmax(c); sh_err.append(abs(sh[k]))
    sh_err=np.array(sh_err)
    print(f"[{lab:9s}] ORACLE(s*=0) RMSE={np.sqrt(np.nanmean(sh_err**2)):6.2f}ft acc2={np.nanmean(sh_err<=CORR):.0%}")
