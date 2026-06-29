import numpy as np, json
arms=np.load('EXP/exp124/arms.npz', allow_pickle=True)
target=arms['target']; well=arms['well']; seed_std=arms['seed_std']
plik=np.load('EXP/exp143/oof_plus_likpf.npz')['d_sub1']
base=np.load('EXP/exp143/oof_base_top30.npz')['d_sub1']
N=len(target); out={}

post=plik-target  # signed post-likpf residual

# Key insight check: decile RMSE rising = base error magnitude correlates w/ spread.
# But does likpf REDUCE the spread-dependence? Compare base vs post decile reduction.
idx=np.argsort(seed_std)
red=[]
for q in range(10):
    lo=int(q*N/10); hi=int((q+1)*N/10); sel=idx[lo:hi]
    rb=np.sqrt(np.mean((base[sel]-target[sel])**2))
    rp=np.sqrt(np.mean((plik[sel]-target[sel])**2))
    red.append(rb-rp)
out['decile_likpf_reduction']=[float(x) for x in red]

# Does likpf gain GROW with spread? If likpf already eats the multimodal channel,
# its gain should be LARGEST where spread is large (it captured it). Residual headroom
# = whatever spread-correlation REMAINS after.
# Best-case MTP-as-feature upper bound: a feature can only remove the part of post-res
# variance that is a deterministic function of (mode structure). Spread is its proxy.
# R2 of post-res on a rich spread-basis (seed_std, log, and pf-vs-plik disagreement):
disagree = np.abs(arms['pf']-plik)  # pf is a mode-ish alt readout
X = np.column_stack([seed_std, np.log1p(seed_std), seed_std**2, disagree, np.log1p(disagree)])
X = np.column_stack([np.ones(N), X])
# ridge solve for signed post residual
import numpy.linalg as la
XtX=X.T@X + 1e-3*np.eye(X.shape[1])
beta=la.solve(XtX, X.T@post)
pred=X@beta
res2=post-pred
out['rmse_post']=float(np.sqrt(np.mean(post**2)))
out['rmse_after_rich_spread_basis']=float(np.sqrt(np.mean(res2**2)))
out['headroom_rich_basis_ft']=out['rmse_post']-out['rmse_after_rich_spread_basis']
out['R2_post_on_spread_basis']=float(1-np.var(res2)/np.var(post))

# Even more optimistic: per-decile signed conditional mean removal (nonparam f(spread))
nb=100; qs=np.quantile(seed_std,np.linspace(0,1,nb+1)); qs[-1]+=1e-9
b=np.clip(np.searchsorted(qs,seed_std)-1,0,nb-1)
cm=np.bincount(b,weights=post)/np.maximum(np.bincount(b),1)
out['rmse_after_100bin_condmean']=float(np.sqrt(np.mean((post-cm[b])**2)))
out['headroom_100bin_ft']=out['rmse_post']-out['rmse_after_100bin_condmean']

json.dump(out,open('EXP/exp148/upper_bracket.json','w'),indent=2)
for k,v in out.items():
    if not isinstance(v,list): print(k,'=',v)
print('decile likpf reduction', [round(x,2) for x in red])
