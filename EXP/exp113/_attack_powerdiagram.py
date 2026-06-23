"""
Adversarial attack: can a POWER DIAGRAM (additively-weighted nearest-prototype)
recover the 'grp' typewell assignment from pure geometry, beating the ~78% Voronoi ceiling?

Power-diagram assignment: g*(x) = argmin_g ( ||x - s_g||^2 - w_g )
The pairwise boundary {g,h} is LINEAR in x:
   ||x-s_g||^2 - w_g  <  ||x-s_h||^2 - w_h
 -2 x.(s_g - s_h) + (||s_g||^2 - ||s_h||^2) - (w_g - w_h) < 0
 => linear in x.  So power-diagram label = argmax_g ( 2 s_g.x - ||s_g||^2 + w_g )
 == argmax_g ( a_g . x + b_g )   with a_g = 2 s_g,  b_g = w_g - ||s_g||^2.

So a power diagram is EXACTLY a linear classifier whose weight vectors a_g = 2 s_g are
constrained to be twice the site location, i.e. the class score is an affine function of x
with the linear part = 2*site. A *general* linear classifier (LDA / softmax with free a_g)
is a strictly larger family. We test a hierarchy:

  V   plain Voronoi (sites only, w=0)             -- baseline ~78%
  PD  power diagram (sites + weights)             -- the requested attack
  LIN free linear/affine score per class (a_g,b_g) free  -- upper bound for "linear regions"
        (this is what any additively-weighted scheme can AT MOST achieve, and more)

We do this in 2D (x,y), heel/mid/toe choices, and 3D (x,y,z).
For PD and V we directly maximize hard label recovery via multi-start local optimization
(coordinate / gradient on a smooth surrogate then evaluate hard accuracy).
For LIN we use a proper linear classifier; since it can memorize, we ALSO report
cross-validated accuracy (leave wells out) so we don't fool ourselves.
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y_raw = df['grp'].values
classes = np.unique(y_raw)
K = len(classes)
cls_idx = {c:i for i,c in enumerate(classes)}
y = np.array([cls_idx[c] for c in y_raw])
N = len(y)
print(f"N={N} wells, K={K} groups")

def coords(name):
    if name=='heel': return df[['x_heel','y_heel']].values, df[['x_heel','y_heel','z_heel']].values
    if name=='mid':  return df[['x_mid','y_mid']].values,  df[['x_mid','y_mid','z_mid']].values
    if name=='toe':  return df[['x_toe','y_toe']].values,  df[['x_toe','y_toe','z_toe']].values
    if name=='ps':   return df[['ps_x','ps_y']].values,    df[['ps_x','ps_y','ps_z']].values

# ---------------------------------------------------------------
# Plain Voronoi (sites only). Optimal sites with given labels => the
# label-recovery-maximizing site set is found by local search; but a strong,
# fast, near-optimal site is the per-group GEOMEDIAN (Fermat-Weber) or MEAN.
# We confirm the ceiling with MANY random restarts of a hard-accuracy site search.
# ---------------------------------------------------------------
def assign_voronoi(X, sites):
    # nearest site
    d = ((X[:,None,:]-sites[None,:,:])**2).sum(-1)
    return d.argmin(1)

def assign_power(X, sites, w):
    # argmin ||x-s||^2 - w  == argmax 2 s.x - ||s||^2 + w
    score = 2*X@sites.T - (sites**2).sum(1)[None,:] + w[None,:]
    return score.argmax(1)

def acc(yhat): return (yhat==y).mean()

def geomedian(P, iters=200):
    m = P.mean(0)
    for _ in range(iters):
        d = np.sqrt(((P-m)**2).sum(1))+1e-9
        wt = 1.0/d
        m = (P*wt[:,None]).sum(0)/wt.sum()
    return m

def per_group_sites(X, fn):
    S = np.zeros((K, X.shape[1]))
    for c in range(K):
        S[c] = fn(X[y==c])
    return S

# coordinate-ascent on sites to maximize HARD accuracy (greedy local moves)
def optimize_voronoi(X, init, restarts=40, n_steps=60):
    best_acc, best_sites = -1, None
    scale = X.std(0)
    for r in range(restarts):
        if r==0:
            sites = init.copy()
        else:
            # init = jittered group means
            sites = per_group_sites(X, lambda P: P.mean(0))
            sites = sites + rng.normal(0,0.3,sites.shape)*scale
        cur = acc(assign_voronoi(X, sites))
        for step in range(n_steps):
            improved=False
            order = rng.permutation(K)
            for c in order:
                base = sites[c].copy()
                for sc in (1.0,0.4,0.15):
                    cand = base + rng.normal(0, sc, X.shape[1])*scale
                    sites[c]=cand
                    a = acc(assign_voronoi(X,sites))
                    if a>cur:
                        cur=a; base=cand.copy(); improved=True
                    else:
                        sites[c]=base
            if not improved: break
        if cur>best_acc:
            best_acc=cur; best_sites=sites.copy()
    return best_acc, best_sites

# ---------------------------------------------------------------
# POWER DIAGRAM optimization.
# Parameterize directly by (sites s_g, weights w_g). Optimize a smooth
# surrogate (softmax cross-entropy on the linear scores 2 s.x - |s|^2 + w),
# then refine hard accuracy by coordinate moves on w and s.
# Because the score is linear in x with slope tied to site, we also do a
# constrained linear-classifier view to get a strong init.
# ---------------------------------------------------------------
def softmax_ce_powerdiagram(X, l2=1e-6, restarts=8, maxit=400):
    """Fit sites+weights minimizing softmax CE. Returns best hard acc + params."""
    Xs = X.copy()
    mu = Xs.mean(0); sd = Xs.std(0)
    Z = (Xs-mu)/sd  # work in standardized space; site in same space
    D = Z.shape[1]
    Ymat = np.eye(K)[y]
    def unpack(theta):
        s = theta[:K*D].reshape(K,D)
        w = theta[K*D:]
        return s,w
    def scores(s,w):
        return 2*Z@s.T - (s**2).sum(1)[None,:] + w[None,:]
    def negll(theta):
        s,w = unpack(theta)
        sc = scores(s,w)
        sc -= sc.max(1,keepdims=True)
        e = np.exp(sc); p = e/e.sum(1,keepdims=True)
        ll = -(Ymat*np.log(p+1e-12)).sum()/N
        ll += l2*( (s**2).sum() + (w**2).sum() )
        # gradient
        G = (p - Ymat)/N
        # d score_g/d s_g = 2 Z - 2 s_g ; but per-sample. dL/ds_g = sum_i G[i,g]*(2 Z_i - 2 s_g)
        gs = 2*(G.T@Z) - 2*(G.sum(0)[:,None]*s)
        gs += 2*l2*s
        gw = G.sum(0) + 2*l2*w
        grad = np.concatenate([gs.ravel(), gw])
        return ll, grad
    best_acc=-1; best=None
    for r in range(restarts):
        if r==0:
            s0 = per_group_sites(Z, lambda P:P.mean(0))
        else:
            s0 = per_group_sites(Z, lambda P:P.mean(0)) + rng.normal(0,0.5,(K,D))
        w0 = rng.normal(0,0.1,K)
        theta0 = np.concatenate([s0.ravel(), w0])
        res = minimize(negll, theta0, jac=True, method='L-BFGS-B',
                       options={'maxiter':maxit})
        s,w = unpack(res.x)
        yhat = scores(s,w).argmax(1)
        a = (yhat==y).mean()
        if a>best_acc:
            best_acc=a; best=(s,w,mu,sd)
    return best_acc, best

# hard-accuracy coordinate refine on weights only (sites fixed from CE fit)
def refine_weights(X, sites, w, n_iter=300):
    Z = X  # already in same space as sites
    cur_w = w.copy()
    def acc_w(ww):
        sc = 2*Z@sites.T - (sites**2).sum(1)[None,:] + ww[None,:]
        return (sc.argmax(1)==y).mean()
    cur = acc_w(cur_w)
    step = (X.std()*0.5)
    for it in range(n_iter):
        improved=False
        for c in rng.permutation(K):
            for delta in (step, -step, step*0.3, -step*0.3):
                ww=cur_w.copy(); ww[c]+=delta
                a=acc_w(ww)
                if a>cur:
                    cur=a; cur_w=ww; improved=True
        step*=0.8
        if step< X.std()*1e-3 and not improved: break
    return cur, cur_w

# ---------------------------------------------------------------
# UPPER BOUND: free affine linear classifier (LDA, softmax) — strictly larger than power diagram.
# Report training acc AND 5-fold CV acc (held-out wells) so flexibility doesn't fool us.
# ---------------------------------------------------------------
def linear_upper_bound(X):
    sc = StandardScaler().fit_transform(X)
    out={}
    # LDA
    lda=LinearDiscriminantAnalysis()
    lda.fit(sc,y); out['LDA_train']=lda.score(sc,y)
    # softmax LR (multinomial)
    lr=LogisticRegression(max_iter=4000, C=1e4)
    lr.fit(sc,y); out['LR_train']=lr.score(sc,y)
    # CV
    skf=StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    # need >=2 per class for stratified; tiny classes => use simple split fallback
    accs_lda=[]; accs_lr=[]
    for tr,te in skf.split(sc,y):
        try:
            l=LinearDiscriminantAnalysis().fit(sc[tr],y[tr]); accs_lda.append(l.score(sc[te],y[te]))
        except Exception: pass
        r=LogisticRegression(max_iter=2000,C=1.0).fit(sc[tr],y[tr]); accs_lr.append(r.score(sc[te],y[te]))
    out['LDA_cv']=np.mean(accs_lda) if accs_lda else np.nan
    out['LR_cv']=np.mean(accs_lr)
    return out

# ===============================================================
results = {}
for which in ['heel','mid','toe','ps']:
    X2, X3 = coords(which)
    for dim,X in [('2D',X2),('3D',X3)]:
        tag=f"{which}-{dim}"
        # baselines: mean / geomedian Voronoi
        Smean = per_group_sites(X, lambda P:P.mean(0))
        Sgeo  = per_group_sites(X, geomedian)
        a_mean = acc(assign_voronoi(X,Smean))
        a_geo  = acc(assign_voronoi(X,Sgeo))
        # optimized voronoi (many restarts)
        a_vor, Svor = optimize_voronoi(X, Sgeo, restarts=25, n_steps=40)
        # power diagram via CE
        a_pd_ce, best = softmax_ce_powerdiagram(X, restarts=6, maxit=500)
        s_ce,w_ce,mu,sd = best
        # refine weights in standardized space
        Zstd=(X-mu)/sd
        a_pd_ref, w_ref = refine_weights(Zstd, s_ce, w_ce)
        results[tag]=dict(mean=a_mean,geo=a_geo,vor=a_vor,pd_ce=a_pd_ce,pd_ref=a_pd_ref)
        print(f"{tag:10s} | Vor mean={a_mean:.3f} geo={a_geo:.3f} OPT={a_vor:.3f} || PD ce={a_pd_ce:.3f} ref={a_pd_ref:.3f}")

print("\n=== LINEAR UPPER BOUND (free affine per class; strictly > power diagram) ===")
for which in ['heel','mid','ps']:
    X2,X3=coords(which)
    for dim,X in [('2D',X2),('3D',X3)]:
        ub=linear_upper_bound(X)
        print(f"{which}-{dim}: LDA train={ub['LDA_train']:.3f} cv={ub['LDA_cv']:.3f} | LR train={ub['LR_train']:.3f} cv={ub['LR_cv']:.3f}")

# best power-diagram across all configs
best_pd = max(max(r['pd_ce'],r['pd_ref']) for r in results.values())
best_vor= max(r['vor'] for r in results.values())
print(f"\nBEST Voronoi (opt) = {best_vor:.4f}")
print(f"BEST Power diagram = {best_pd:.4f}")
print(f"Power-diagram > 85%? {best_pd>0.85}")
