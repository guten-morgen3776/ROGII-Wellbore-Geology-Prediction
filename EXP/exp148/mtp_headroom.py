import numpy as np, json
arms=np.load('EXP/exp124/arms.npz', allow_pickle=True)
target=arms['target']; well=arms['well']; seed_std=arms['seed_std']; md_since=arms['md_since']
base=np.load('EXP/exp143/oof_base_top30.npz')['d_sub1']
plik=np.load('EXP/exp143/oof_plus_likpf.npz')['d_sub1']
N=len(target)
out={}

def pooled(r): return float(np.sqrt(np.mean(r**2)))
flat=pooled(0.0-target)
out['sanity_flat']=flat
out['base_pooled']=pooled(base-target)
out['plik_pooled']=pooled(plik-target)

# between/within decomposition of residuals
uw, inv = np.unique(well, return_inverse=True)
nW=len(uw)
out['n_wells']=int(nW)
cnt=np.bincount(inv)

def decomp(pred):
    res=pred-target
    # per-well mean residual (between), residual minus well-mean (within)
    sw=np.bincount(inv, weights=res)
    wm=sw/cnt          # per-well mean residual
    betw_point=wm[inv] # broadcast
    within=res-betw_point
    # pooled SSE = between SSE + within SSE (point-weighted)
    sse=np.sum(res**2)
    sse_betw=np.sum(cnt*wm**2)   # = sum over points of betw_point^2
    sse_with=np.sum(within**2)
    return dict(pooled=float(np.sqrt(sse/N)),
                between=float(np.sqrt(sse_betw/N)),
                within=float(np.sqrt(sse_with/N)),
                wm=wm)

db=decomp(base); dp=decomp(plik)
out['base_decomp']={k:db[k] for k in ['pooled','between','within']}
out['plik_decomp']={k:dp[k] for k in ['pooled','between','within']}

# gain decomposition: how much of total/between/within gain
def sse(pred): return np.sum((pred-target)**2)
g_tot=sse(base)-sse(plik)
# between gain via SSE of between component
sse_betw=lambda d: np.sum(cnt*d['wm']**2)
g_betw=sse_betw(db)-sse_betw(dp)
g_with=(sse(base)-sse_betw(db))-(sse(plik)-sse_betw(dp))
out['gain_total_sse']=float(g_tot)
out['gain_between_frac']=float(g_betw/g_tot)
out['gain_within_frac']=float(g_with/g_tot)
out['base_between_ft']=db['between']; out['plik_between_ft']=dp['between']
out['base_within_ft']=db['within']; out['plik_within_ft']=dp['within']

# TASK2: residual between-well offset remaining after likpf
wm_p=dp['wm']  # per-well mean residual after likpf
out['plik_wm_rms']=float(np.sqrt(np.mean(cnt*wm_p**2)/N))  # = between
out['plik_wm_abs_median']=float(np.median(np.abs(wm_p)))
# point-weighted between in ft already = dp['between']
# concentration: rank wells by between SSE contribution
betw_sse_w = cnt*wm_p**2
order=np.argsort(betw_sse_w)[::-1]
tot_betw_sse=betw_sse_w.sum()
for frac in [0.05,0.10,0.20]:
    k=int(np.ceil(frac*nW))
    out[f'betw_top{int(frac*100)}pct_wells_share']=float(betw_sse_w[order[:k]].sum()/tot_betw_sse)
# top wells list
out['top10_offset_wells']=[(str(uw[i]), float(wm_p[i]), int(cnt[i])) for i in order[:10]]

# TASK3: per-well aggregate seed_std vs post-likpf |well-mean-residual|
sstd_w = np.bincount(inv, weights=seed_std)/cnt   # mean spread per well
# corr at WELL level (between channel)
def corr(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    m=np.isfinite(a)&np.isfinite(b)
    return float(np.corrcoef(a[m],b[m])[0,1])
out['corr_wellspread_vs_post_offset_abs']=corr(sstd_w, np.abs(wm_p))
out['corr_wellspread_vs_base_offset_abs']=corr(sstd_w, np.abs(db['wm']))

# POINT level: post-likpf |residual| vs seed_std
res_p=np.abs(plik-target)
res_b=np.abs(base-target)
out['corr_point_seedstd_vs_post_absres']=corr(seed_std,res_p)
out['corr_point_seedstd_vs_base_absres']=corr(seed_std,res_b)

# colinearity: likpf contribution (base pred - plik pred) vs seed_std
likcontrib = base-plik   # how much likpf moved the prediction
out['corr_point_seedstd_vs_likcontrib_abs']=corr(seed_std, np.abs(likcontrib))
# also corr of likpf contrib magnitude with how wrong base was
out['corr_likcontrib_abs_vs_base_absres']=corr(np.abs(likcontrib), res_b)

# decile curves by seed_std (point level)
idx=np.argsort(seed_std)
dec_post=[]; dec_base=[]; dec_spread=[]
for q in range(10):
    lo=int(q*N/10); hi=int((q+1)*N/10)
    sel=idx[lo:hi]
    dec_spread.append(float(np.mean(seed_std[sel])))
    dec_post.append(float(np.sqrt(np.mean((plik[sel]-target[sel])**2))))
    dec_base.append(float(np.sqrt(np.mean((base[sel]-target[sel])**2))))
out['decile_seedstd_mean']=dec_spread
out['decile_post_rmse']=dec_post
out['decile_base_rmse']=dec_base

# TASK4: upper bracket. An MTP feature can at best remove the part of post-likpf
# residual that is PREDICTABLE from spread. Estimate via: fit post-residual^2 on
# spread (point-level monotone via decile), compute achievable RMSE if each decile
# could be reduced to the lowest-decile floor (optimistic), AND a regression R2 bound.
# Optimistic-but-bounded: variance of post-residual explainable by seed_std.
# Use a nonparametric: bin seed_std into 50 bins, conditional mean of res^2, the
# "removable" piece = reduction if we could subtract the spread-predictable signed part.
# Signed: can MTP predict the SIGN/level? corr(seed_std, signed post-res) ~ direction.
out['corr_point_seedstd_vs_post_signedres']=corr(seed_std, plik-target)
# headroom via conditional-mean removal of squared error predictable by seed_std:
nb=50
qs=np.quantile(seed_std, np.linspace(0,1,nb+1))
qs[-1]+=1e-9
b=np.clip(np.searchsorted(qs,seed_std)-1,0,nb-1)
sse_post=np.sum((plik-target)**2)
# best a feature purely f(seed_std) could do = subtract conditional mean residual
cm=np.bincount(b, weights=(plik-target))/np.maximum(np.bincount(b),1)
res_after=(plik-target)-cm[b]
out['rmse_after_seedstd_condmean']=float(np.sqrt(np.mean(res_after**2)))
out['headroom_seedstd_only_ft']=out['plik_pooled']-out['rmse_after_seedstd_condmean']

json.dump(out, open('EXP/exp148/mtp_headroom.json','w'), indent=2)
for k,v in out.items():
    if not isinstance(v,(list,dict)): print(k,'=',v)
print('--- base_decomp', out['base_decomp'])
print('--- plik_decomp', out['plik_decomp'])
print('--- gain between/within frac', out['gain_between_frac'], out['gain_within_frac'])
print('--- decile spread', [round(x,3) for x in dec_spread])
print('--- decile base ', [round(x,2) for x in dec_base])
print('--- decile post ', [round(x,2) for x in dec_post])
print('--- top10 offset wells', out['top10_offset_wells'][:5])
