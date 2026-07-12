import numpy as np
A = np.load('EXP/exp178/arms178.npz', allow_pickle=True)
well = A['well']; target = A['target'].astype(np.float64)
cnn = A['cnn'].astype(np.float64); pers = np.zeros_like(target)
cb = np.load('EXP/exp218/oof_cb__aug_top50.npz')['d_sub1'].astype(np.float64)
hgb202 = np.load('EXP/exp202/oof_aug_top50.npz')['d_sub1'].astype(np.float64)
w = np.load('EXP/exp207/oof_raw.npz')
warp = (w['pred'].astype(np.float64)-w['true'].astype(np.float64))+target
pf = np.load('EXP/exp213/oof_pf_arms.npz', allow_pickle=True)
sel=pf['selector_decorr'].astype(np.float64); uk=pf['uk'].astype(np.float64)
winner211=pf['winner211'].astype(np.float64)
cseg=np.load('EXP/exp222/oof_cseg.npz')['cseg'].astype(np.float64)
# map g_r (per wid) to points
gr_w=pf['g_r'].astype(np.float64); wid=pf['wid']
gmap={wv:gv for wv,gv in zip(wid,gr_w)}
gr=np.array([gmap[wv] for wv in well],dtype=np.float64)
# verify winner211 == (1-gr)*sel+gr*uk
print("winner211 recon maxabs", np.max(np.abs(winner211-((1-gr)*sel+gr*uk))))
pf219=(1-gr)*(0.65*sel+0.35*cseg)+gr*uk
def P(x): return np.sqrt(np.mean((x-target)**2))
print("C1 pers",round(P(pers),4))
print("C2 pf219",round(P(pf219),4),"hgbCB",round(P(cb),4),"cnn",round(P(cnn),4),"warp",round(P(warp),4),"cseg",round(P(cseg),4))
print("   winner211",round(P(winner211),4),"hgb202",round(P(hgb202),4))
def B(arms,wt): return P(sum(a*x for a,x in zip(wt,arms)))
safe=[.22,.495,.22,.165,-.10]; priv=[.1725,.5175,.23,.23,-.15]
a213=[winner211,hgb202,cnn,warp,pers]; a222=[pf219,cb,cnn,warp,pers]
print("C3 safe",round(B(a213,safe),4),"->",round(B(a222,safe),4),"d",round(B(a222,safe)-B(a213,safe),4))
print("C3 priv",round(B(a213,priv),4),"->",round(B(a222,priv),4),"d",round(B(a222,priv)-B(a213,priv),4))
pfo=[pf219,hgb202,cnn,warp,pers]; hgo=[winner211,cb,cnn,warp,pers]
print("C4 base",round(B(a213,safe),4),"pf_only",round(B(pfo,safe),4),"hgb_only",round(B(hgo,safe),4),"both",round(B(a222,safe),4))
