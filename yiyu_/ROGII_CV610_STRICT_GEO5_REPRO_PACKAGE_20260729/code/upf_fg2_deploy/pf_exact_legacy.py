from lightgbm import LGBMRegressor, log_evaluation, early_stopping
try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:
    from sklearn.metrics import mean_squared_error as _mse
    def root_mean_squared_error(y,p): return _mse(y,p)**0.5
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from joblib import Parallel, delayed

from pathlib import Path
from numba import njit
import matplotlib.pyplot as plt
import multiprocessing
import seaborn as sns
import pandas as pd
import numpy as np
import warnings
import joblib
import time
import glob
import os

warnings.filterwarnings("ignore")

class CFG:
    dataset_path = Path("/home/yiyu/rogii/datasets/rogii-wellbore-geology-prediction")
    artifacts_path = Path("/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts")
    
    seed = 42
    n_splits = 5
    cv = GroupKFold(n_splits=n_splits)
    
    metric = root_mean_squared_error

SELECTOR_N_EVAL_THRESHOLD = 4840.0
SELECTOR_Z_SPAN_THRESHOLDS = (136.73000000000016, 185.5133333333342)

SELECTOR_BIN_VARIANTS = {
    0: 'pf_scale_5_hold_0.2',
    1: 'pf_scale_3_hold_0.15',
    2: 'pf_scale_12_beam_0.2_hold_0.15',
    3: 'pf_scale_5_hold_0.15',
    4: 'pf_scale_5_beam_0.05_hold_0.05',
    5: 'pf_scale_12_beam_0.2_hold_0.05',
}

SELECTOR_GLOBAL_VARIANT = 'pf_scale_8_hold_0.2'
SELECTOR_SCALES = (3.0, 5.0, 8.0, 12.0)

FORMATION_COLS = ['ANCC', 'ASTNU', 'ASTNL', 'EGFDU', 'EGFDL', 'BUDA']

BEAM_CONFIGS = [
    (10, 20.0, 144.0, 2),
    (10,  8.0,  64.0, 2),
    ( 8, 35.0, 220.0, 1),
    (10, 14.0,  90.0, 5),
    (20,  4.0,  36.0, 3),
    (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2),
    (20, 30.0, 200.0, 2),
    (15, 10.0,  80.0, 4),
    (25,  6.0,  50.0, 3),
    (10, 40.0, 300.0, 1),
    (12, 18.0, 120.0, 5),
    (30,  8.0,  70.0, 2),
    (10, 50.0, 400.0, 0),
]


def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
    tw_g = tw_tr.dropna(subset=['Geology'])
    ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    if np.isnan(ref_tvt):
        ref_col = tw_g['Geology'].iloc[0]
        ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()
    return ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset


def load_well(wid, split='train'):
    base = CFG.dataset_path / split
    hw = pd.read_csv(base / f'{wid}__horizontal_well.csv')
    tw = pd.read_csv(base / f'{wid}__typewell.csv')
    return hw, tw


def run_particle_filter(hw, tw, n_particles=500, seed=42):
    tw_s   = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0

    last     = kn.iloc[-1]
    last_tvt = float(last['TVT_input'])
    last_Z   = float(last['Z'])
    last_MD  = float(last['MD'])

    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values)
    dz = np.diff(tail['Z'].values)
    dm = np.diff(tail['MD'].values)
    m  = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N   = n_particles
    rng = np.random.default_rng(seed)
    ls   = last_tvt + last_Z
    pos  = ls + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w    = np.ones(N) / N

    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float)
    z_v  = ev['Z'].values.astype(float)
    # Interpolate GR gaps before tracking
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev))
    prev_MD = last_MD
    log_lik = 0.0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos  = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos   = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d  = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w)
            u0  = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos  = pos[idx]  + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w    = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]

    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=128, scale=5.0):
    preds = []
    liks  = []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p)
        liks.append(ll)

    liks   = np.array(liks)
    liks_n = liks - liks.max()
    weights = np.exp(liks_n / scale)
    weights /= weights.sum()

    return (weights[:, None] * np.stack(preds, 0)).sum(0)


def run_pf_lik_ensemble_scales(hw, tw, scales=SELECTOR_SCALES, n_particles=500, n_seeds=128):
    preds = []
    liks = []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p)
        liks.append(ll)
    pred_arr = np.stack(preds, 0)
    liks = np.array(liks)
    liks_n = liks - liks.max()
    out = {}
    for scale in scales:
        weights = np.exp(liks_n / float(scale))
        weights /= weights.sum()
        out[f'pf_scale_{scale:g}'] = (weights[:, None] * pred_arr).sum(0)
    out['pf_mean'] = pred_arr.mean(0)
    return out


def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n  = len(hgr)
    nt = len(tw_tvt)
    if n == 0:
        return np.array([last_tvt])

    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1)
        sgr = savgol_filter(hgr, win, min(2, win - 1))
    else:
        sgr = hgr.copy()

    si = int(np.argmin(np.abs(tw_tvt - last_tvt)))

    MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC    = mc * np.array([2., 1., 0., 1., 2.])

    bidx  = np.full(bs, si, dtype=np.int64)
    bcost = np.full(bs, np.inf)
    bcost[0] = 0.
    bn = 1

    result = np.zeros(n)

    for step in range(n):
        gv = sgr[step]
        ni = bidx[:bn, None] + MOVES[None, :]
        ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt)

        gr_e = (gv - tw_gr[ci])**2 / es
        tot  = bcost[:bn, None] + gr_e + MC[None, :]
        tot  = np.where(valid, tot, np.inf)

        ni_f  = ni.flatten()
        tot_f = tot.flatten()
        vf    = valid.flatten()
        ni_f  = ni_f[vf]
        tot_f = tot_f[vf]

        order = np.argsort(tot_f)
        ni_s  = ni_f[order]
        tot_s = tot_f[order]

        _, first = np.unique(ni_s, return_index=True)
        ni_u  = ni_s[first]
        tot_u = tot_s[first]

        kept = min(bs, len(ni_u))
        top  = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top  = top[np.argsort(tot_u[top])]

        bidx[:kept]  = ni_u[top]
        bcost[:kept] = tot_u[top]
        if kept < bs:
            bidx[kept:]  = bidx[kept - 1]
            bcost[kept:] = np.inf
        bn = kept

        result[step] = tw_tvt[bidx[0]]

    return result


def run_beam_ensemble(hw, tw):
    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy()

    last_tvt = float(kn.iloc[-1]['TVT_input'])
    tw_s  = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)
    hgr    = gr_all[ev.index]

    beam_results = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
                    for (bs, mc, es, r) in BEAM_CONFIGS]

    beam_mean = np.stack(beam_results, 0).mean(0)

    out = hw['TVT_input'].values.astype(float).copy()
    out[list(ev.index)] = beam_mean
    return out


def selector_well_code(hw):
    eval_mask = hw['TVT_input'].isna().to_numpy()
    n_eval = float(eval_mask.sum())
    z_eval = hw.loc[eval_mask, 'Z'].values.astype(float)
    z_span = float(np.nanmax(z_eval) - np.nanmin(z_eval)) if len(z_eval) else 0.0
    n_bin = int(n_eval > SELECTOR_N_EVAL_THRESHOLD)
    z_bin = int(np.searchsorted(SELECTOR_Z_SPAN_THRESHOLDS, z_span, side='right'))
    code = n_bin + 2 * z_bin
    variant = SELECTOR_BIN_VARIANTS.get(code, SELECTOR_GLOBAL_VARIANT)
    return code, variant, n_eval, z_span


def parse_selector_variant(name):
    parts = name.split('_')
    scale = float(parts[2])
    beam_weight = 0.0
    hold_weight = 0.0
    if 'beam' in parts:
        beam_weight = float(parts[parts.index('beam') + 1])
    if 'hold' in parts:
        hold_weight = float(parts[parts.index('hold') + 1])
    return scale, beam_weight, hold_weight


def apply_selector_variant(name, pf_by_scale, tvt_beam, last_known_tvt):
    scale, beam_weight, hold_weight = parse_selector_variant(name)
    base = pf_by_scale.get(f'pf_scale_{scale:g}')
    if base is None:
        base = pf_by_scale[SELECTOR_GLOBAL_VARIANT.split('_beam_')[0].split('_hold_')[0]]
    pred = (1.0 - beam_weight) * base + beam_weight * tvt_beam
    pred = (1.0 - hold_weight) * pred + hold_weight * last_known_tvt
    return pred

SEED=42
NCPU=min(192,multiprocessing.cpu_count())

FORMATIONS=["ANCC","ASTNU","ASTNL","EGFDU","EGFDL","BUDA"]
PLANE_K=10; DENSE_SPW=60; DENSE_K=20; N_SPLITS=5

BEAMS=[
    (10,20.0,144.0,2,"cons"),
    (10, 8.0, 64.0,2,"loose"),
    ( 8,35.0,220.0,1,"vcons"),
    (10,14.0, 90.0,5,"sm5"),
    (20, 4.0, 36.0,3,"vloose"),
    (12,12.0,100.0,3,"mid"),
    (15,25.0,180.0,2,"stiff"),
]

PF_N=600; ANCC_N=600
PF_MOM=0.993; PF_VN=0.005; PF_PN=0.01
PF_GR_SIG_MIN=10.; PF_GR_SIG_MAX=60.; PF_GR_SIG_DEF=30.
PF_INIT_V_STD=0.02; PF_INIT_SPR=0.5; PF_RESAMP=0.5
PF_ROUGH_P=0.2; PF_ROUGH_V=0.003; PF_GR_WIN=5; PF_GR_WT=0.3
ANCC_ALPHA=0.998; ANCC_RN=0.002; ANCC_PN=0.005
ANCC_IR=0.01; ANCC_IS=0.3; ANCC_RP=0.1; ANCC_RR=0.001

@njit(cache=True)
def _interp1(grid, v, vmin, step):
    i = int((v - vmin) / step)
    if i < 0: return grid[0]
    n = len(grid) - 1
    if i >= n: return grid[n]
    t = (v - vmin) / step - i
    return grid[i]*(1.-t) + grid[i+1]*t

@njit(cache=True)
def _resamp(pos, aux, w, N, rp, rv):
    cum = np.zeros(N+1)
    for j in range(N): cum[j+1]=cum[j]+w[j]
    u0=np.random.uniform(0.,1./N)
    np2=np.empty(N); na=np.empty(N); ci=0
    for j in range(N):
        u=u0+j/N
        while ci<N-1 and cum[ci+1]<u: ci+=1
        np2[j]=pos[ci]+rp*np.random.randn()
        na[j] =aux[ci]+rv*np.random.randn()
    return np2,na

@njit(cache=True)
def _beam_jit(sgr, tw_gr, si, BS, mc, es):
    """Beam search ±2 delta, Numba JIT."""
    n=len(sgr); nt=len(tw_gr); MAX=BS*6
    bidx=np.zeros(BS,np.int64); bidx[0]=si
    bcost=np.full(BS,1e30);     bcost[0]=0.; bn=np.int64(1)
    hI=np.zeros((n,BS),np.int64); hP=np.zeros((n,BS),np.int64)
    cI=np.zeros(MAX,np.int64); cC=np.full(MAX,1e30); cP=np.zeros(MAX,np.int64)
    for step in range(n):
        gv=sgr[step]; nc=np.int64(0)
        for bi in range(bn):
            idx=bidx[bi]; cost=bcost[bi]
            for d in range(-2,3):            # ±2: TVT can go down
                ni=idx+d
                if ni<0 or ni>=nt: continue
                tot=cost+(gv-tw_gr[ni])**2/es+mc*(d if d>=0 else -d)
                fnd=np.int64(-1)
                for ci in range(nc):
                    if cI[ci]==ni: fnd=ci; break
                if fnd>=0:
                    if tot<cC[fnd]: cC[fnd]=tot; cP[fnd]=bi
                else:
                    if nc<MAX: cI[nc]=ni; cC[nc]=tot; cP[nc]=bi; nc+=1
        kept=min(BS,nc)
        for i in range(kept):
            mi=i
            for j in range(i+1,nc):
                if cC[j]<cC[mi]: mi=j
            if mi!=i:
                cI[i],cI[mi]=cI[mi],cI[i]
                cC[i],cC[mi]=cC[mi],cC[i]
                cP[i],cP[mi]=cP[mi],cP[i]
        hI[step,:kept]=cI[:kept]; hP[step,:kept]=cP[:kept]
        bidx[:kept]=cI[:kept]; bcost[:kept]=cC[:kept]; bn=kept
    best=np.int64(0)
    for b in range(1,bn):
        if bcost[b]<bcost[best]: best=b
    path=np.zeros(n,np.int64); b=best
    for s in range(n-1,-1,-1): path[s]=hI[s,b]; b=hP[s,b]
    return path

@njit(cache=True)
def _pf_ancc(md_v,z_v,gr_v,gg,vmin,step,gs,ls,ir,N,
              ALPHA,RN,PN,IS,RP,RR,RESAMP):
    pos=np.empty(N); rate=np.empty(N); w=np.ones(N)/N
    for j in range(N):
        pos[j]=ls+IS*np.random.randn()
        rate[j]=ir+0.01*np.random.randn()
    pts=np.empty(len(md_v)); std_=np.empty(len(md_v)); pm=md_v[0]-1.
    for i in range(len(md_v)):
        dm=md_v[i]-pm; dm=max(dm,1.)
        for j in range(N):
            rate[j]=ALPHA*rate[j]+RN*np.random.randn()
            pos[j]+=rate[j]*dm+PN*np.random.randn()
            tvt_j=pos[j]-z_v[i]
            tvt_j=max(tvt_j,vmin-50.); tvt_j=min(tvt_j,vmin+len(gg)*step+50.)
            pos[j]=tvt_j+z_v[i]
        if not np.isnan(gr_v[i]):
            ws=0.
            for j in range(N):
                eg=_interp1(gg,pos[j]-z_v[i],vmin,step)
                d=(gr_v[i]-eg)/gs
                lk=max(np.exp(-0.5*d*d) if d*d<600. else 0.,1e-300)
                w[j]*=lk; ws+=w[j]
            if ws>0.:
                for j in range(N): w[j]/=ws
            else:
                for j in range(N): w[j]=1./N
        ne=0.
        for j in range(N): ne+=w[j]*w[j]
        if 1./ne<RESAMP*N:
            pos,rate=_resamp(pos,rate,w,N,RP,RR)
            for j in range(N): w[j]=1./N
        tv=0.
        for j in range(N): tv+=w[j]*(pos[j]-z_v[i])
        pts[i]=tv; va=0.
        for j in range(N): va+=w[j]*(pos[j]-z_v[i]-tv)**2
        std_[i]=va**0.5; pm=md_v[i]
    return pts,std_

@njit(cache=True)
def _pf_z(md_v,z_v,gr_v,gr_sm_v,gg_p,gg_s,vmin,step,
          gs,ip,iv,beta,icpt,zsig,N,
          MOM,VN,PN,GR_WT,RP,RV,RESAMP):
    pos=np.empty(N); vel=np.empty(N); w=np.ones(N)/N
    for j in range(N):
        pos[j]=ip+0.5*np.random.randn()
        vel[j]=iv+0.02*np.random.randn()
    pts=np.empty(len(md_v)); std_=np.empty(len(md_v)); pm=md_v[0]-1.; pz=z_v[0]-1.
    for i in range(len(md_v)):
        dm=md_v[i]-pm; dm=max(dm,1.)
        dzd=(z_v[i]-pz)/dm; ve=beta*dzd+icpt
        for j in range(N):
            vel[j]=MOM*vel[j]+VN*np.random.randn()
            pos[j]+=vel[j]*dm+PN*np.random.randn()
            pos[j]=max(pos[j],vmin-50.); pos[j]=min(pos[j],vmin+len(gg_p)*step+50.)
        if not np.isnan(gr_v[i]):
            ws=0.
            for j in range(N):
                ep=_interp1(gg_p,pos[j],vmin,step)
                dp=(gr_v[i]-ep)/gs
                lp=max(np.exp(-0.5*dp*dp) if dp*dp<600. else 0.,1e-300)
                if not np.isnan(gr_sm_v[i]):
                    es=_interp1(gg_s,pos[j],vmin,step)
                    ds=(gr_sm_v[i]-es)/(gs*1.5)
                    ls=max(np.exp(-0.5*ds*ds) if ds*ds<600. else 0.,1e-300)
                    lk=(1.-GR_WT)*lp+GR_WT*ls
                else: lk=lp
                lk=max(lk,1e-300); w[j]*=lk; ws+=w[j]
            if ws>0.:
                for j in range(N): w[j]/=ws
            else:
                for j in range(N): w[j]=1./N
        ws2=0.
        for j in range(N):
            dv=(vel[j]-ve)/max(zsig*2.,0.005)
            lz=max(np.exp(-0.5*dv*dv) if dv*dv<600. else 0.,1e-300)
            w[j]*=lz; ws2+=w[j]
        if ws2>0.:
            for j in range(N): w[j]/=ws2
        else:
            for j in range(N): w[j]=1./N
        ne=0.
        for j in range(N): ne+=w[j]*w[j]
        if 1./ne<RESAMP*N:
            pos,vel=_resamp(pos,vel,w,N,RP,RV)
            for j in range(N): w[j]=1./N
        wm=0.
        for j in range(N): wm+=w[j]*pos[j]
        pts[i]=wm; va=0.
        for j in range(N): va+=w[j]*(pos[j]-wm)**2
        std_[i]=va**0.5; pm=md_v[i]; pz=z_v[i]
    return pts,std_

# Dense grid for O(1) typewell lookup
def _grid(tw_tvt,tw_gr,step=0.2):
    tmin=float(tw_tvt.min()); tmax=float(tw_tvt.max())
    tvt_g=np.arange(tmin,tmax+step,step)
    return np.interp(tvt_g,tw_tvt,tw_gr).astype(np.float64),float(tmin),float(step)

def _gr_sig(hw,tw_tvt,tw_gr):
    kn=hw[hw['TVT_input'].notna()&hw['GR'].notna()]
    if len(kn)<20: return float(PF_GR_SIG_DEF)
    return float(np.clip(np.std(kn['GR'].values-np.interp(kn['TVT_input'].values,tw_tvt,tw_gr)),
                          PF_GR_SIG_MIN,PF_GR_SIG_MAX))

def _nn(arr,v):
    i=int(np.searchsorted(arr,v,'left'))
    if i>=len(arr): return len(arr)-1
    if i>0 and abs(arr[i-1]-v)<=abs(arr[i]-v): return i-1
    return i

def _smooth(vals,fb,r):
    s=pd.Series(vals,dtype='float32').interpolate(limit_direction='both').fillna(fb)
    return (s.rolling(r*2+1,center=True,min_periods=1).mean() if r>0 else s).to_numpy(np.float32)

def beam_search(gr_h,tw_tvt,tw_gr,start_tvt,bs,mc,es,r):
    si=_nn(tw_tvt,start_tvt)
    sgr=_smooth(gr_h,float(np.nanmean(tw_gr)),r).astype(np.float64)
    path=_beam_jit(sgr,tw_gr.astype(np.float64),si,bs,float(mc),float(es))
    return tw_tvt[path].astype(np.float32)

def run_pf_ancc(hw,tw_tvt,tw_gr,N=ANCC_N):
    gs=_gr_sig(hw,tw_tvt,tw_gr)
    kn=hw[hw['TVT_input'].notna()]; ev=hw[hw['TVT_input'].isna()]
    if len(ev)==0: return np.array([]),np.array([])
    ls=float(kn['TVT_input'].iloc[-1]+kn['Z'].iloc[-1])
    tail=kn.tail(30); dt=np.diff(tail['TVT_input'].values)
    dz=np.diff(tail['Z'].values); dm=np.diff(tail['MD'].values); m=dm>0
    ir=float(np.median((dt+dz)[m]/dm[m])) if m.sum()>=3 else 0.
    gg,gmin,gst=_grid(tw_tvt,tw_gr)
    pts,std=_pf_ancc(ev['MD'].values.astype(np.float64),ev['Z'].values.astype(np.float64),
                      ev['GR'].values.astype(np.float64),gg,gmin,gst,
                      gs,ls,ir,N,ANCC_ALPHA,ANCC_RN,ANCC_PN,ANCC_IS,ANCC_RP,ANCC_RR,PF_RESAMP)
    return pts.astype(np.float32),std.astype(np.float32)

def run_pf_z(hw,tw_tvt,tw_gr,N=PF_N):
    gs=_gr_sig(hw,tw_tvt,tw_gr)
    tw_s=pd.Series(tw_gr).rolling(PF_GR_WIN,center=True,min_periods=1).mean().values.astype(np.float32)
    kna=hw[hw['TVT_input'].notna()]; ev=hw[hw['TVT_input'].isna()]
    if len(ev)==0: return np.array([]),np.array([])
    dz_k=np.diff(kna['Z'].values); dvt=np.diff(kna['TVT_input'].values)
    dmd_k=np.diff(kna['MD'].values); m2=dmd_k>0
    if m2.sum()>=10:
        vz=dz_k[m2]/dmd_k[m2]; vt=dvt[m2]/dmd_k[m2]
        A=np.column_stack([vz,np.ones_like(vz)]); c,_,_,_=np.linalg.lstsq(A,vt,rcond=None)
        beta,icpt,zsig=float(c[0]),float(c[1]),max(float(np.std(vt-(c[0]*vz+c[1]))),0.001)
    else: beta,icpt,zsig=-1.,0.,0.1
    t2=kna.tail(20); dvt2=np.diff(t2['TVT_input'].values); dmd2=np.diff(t2['MD'].values); m3=dmd2>0
    iv=float(np.median(dvt2[m3]/dmd2[m3])) if m3.sum()>=3 else 0.
    gg,gmin,gst=_grid(tw_tvt,tw_gr)
    gs2,_,_=_grid(tw_tvt,tw_s)
    gr_sm=hw['GR'].rolling(PF_GR_WIN,center=True,min_periods=1).mean()
    pts,std=_pf_z(ev['MD'].values.astype(np.float64),ev['Z'].values.astype(np.float64),
                   ev['GR'].values.astype(np.float64),
                   gr_sm.loc[ev.index].values.astype(np.float64),
                   gg,gs2,gmin,gst,gs,float(kna['TVT_input'].iloc[-1]),iv,
                   beta,icpt,zsig,N,
                   PF_MOM,PF_VN,PF_PN,PF_GR_WT,PF_ROUGH_P,PF_ROUGH_V,PF_RESAMP)
    return pts.astype(np.float32),std.astype(np.float32)


_md=np.linspace(1,50,20,np.float64); _z=np.zeros(20,np.float64); _gr=np.full(20,50.,np.float64)
_gg=np.linspace(45,55,100,np.float64)
_pf_ancc(_md,_z,_gr,_gg,45.,0.1,20.,50.,0.,8,0.998,0.002,0.005,0.3,0.1,0.001,0.5)
_pf_z(_md,_z,_gr,_gr,_gg,_gg,45.,0.1,20.,50.,0.,-1.,0.,0.1,8,0.993,0.005,0.01,0.3,0.2,0.003,0.5)
_beam_jit(np.random.randn(30),np.random.randn(50),25,8,15.,100.)

def robust_slope(x,y,w=None):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y)
    if m.sum()<2 or np.std(x[m])<1e-6: return 0.
    return float(np.polyfit(x[m],y[m],1)[0])

def affine_cal(kgr,tw_at_k,min_pts=20):
    v=np.isfinite(kgr)&np.isfinite(tw_at_k)
    if v.sum()<min_pts or np.std(tw_at_k[v])<1e-6:
        return 1.,float(np.nanmean(kgr)-np.nanmean(tw_at_k)) if v.any() else 0.
    a,b=np.polyfit(tw_at_k[v],kgr[v],1); return float(a),float(b)

def seg_b_well(ktvt,kz,form_col):
    """Segment b_well: early/mid/late thirds + full prefix.
    Returns (b_full, b_early, b_mid, b_late, b_wls) for feature richness."""
    bv=ktvt+kz-form_col; n=len(bv)
    b_full=float(np.median(bv))
    b_late=float(np.median(bv[max(0,n-50):])) if n>=5 else b_full
    t1,t2=n//3, 2*n//3
    b_early=float(np.median(bv[:max(1,t1)])) if t1>0 else b_full
    b_mid  =float(np.median(bv[t1:max(t1+1,t2)])) if t2>t1 else b_full
    # WLS (tail-upweighted)
    w=np.exp(0.02*np.arange(n)); w/=w.sum()
    b_wls=float(np.dot(w,bv))
    return b_full,b_early,b_mid,b_late,b_wls

def multi_scale_ncc(kgr,ktvt,hgr,hws=(8,15,25),stride=3):
    """Multi-scale NCC. Returns score-weighted ensemble + per-scale signals."""
    out=[]
    for hw in hws:
        win=2*hw+1; nk=len(kgr); nh=len(hgr)
        if nk<win+1 or nh==0:
            out.append((np.full(nh,ktvt[-1],np.float32),np.zeros(nh,np.float32))); continue
        kg=pd.Series(kgr).rolling(5,center=True,min_periods=1).mean().values.astype(np.float32)
        hg=pd.Series(hgr).rolling(5,center=True,min_periods=1).mean().values.astype(np.float32)
        sts=np.arange(0,nk-win+1,stride,dtype=np.int32); M=len(sts)
        if M==0:
            out.append((np.full(nh,ktvt[-1],np.float32),np.zeros(nh,np.float32))); continue
        C=kg[sts[:,None]+np.arange(win,dtype=np.int32)[None,:]].astype(np.float32)
        Cn=(C-C.mean(1,keepdims=True))/(C.std(1,keepdims=True)+1e-6)
        hp=np.pad(hg,hw,mode='edge')
        H=hp[np.arange(nh)[:,None]+np.arange(win)[None,:]].astype(np.float32)
        Hn=(H-H.mean(1,keepdims=True))/(H.std(1,keepdims=True)+1e-6)
        ncc=Hn@Cn.T/win; best=ncc.argmax(1); score=ncc.max(1).astype(np.float32)
        out.append((ktvt[np.clip(sts[best]+hw,0,nk-1)].astype(np.float32),score))
    # Score-weighted ensemble (NEW: softmax-weighted combination)
    tvts=np.stack([o[0] for o in out],1); scores=np.stack([o[1] for o in out],1)
    sw=np.exp(3.*scores); sw/=sw.sum(1,keepdims=True)+1e-9
    sc_ens=(tvts*sw).sum(1).astype(np.float32)
    return out, sc_ens   # [(tvt8,sc8),(tvt15,sc15),(tvt25,sc25)], ensemble

class FormationPlaneKNN:
    def __init__(self,well_ids,data_dir):
        rows=[]
        for wid in well_ids:
            p=data_dir/f'{wid}__horizontal_well.csv'
            try: df=pd.read_csv(p,usecols=['X','Y']+FORMATIONS).dropna()
            except: continue
            if len(df)==0: continue
            row={'wid':wid,'x':float(df['X'].median()),'y':float(df['Y'].median())}
            for c in FORMATIONS: row[f'{c}_m']=float(df[c].median())
            rows.append(row)
        self.df=pd.DataFrame(rows); self.wmap={w:i for i,w in enumerate(self.df['wid'])}
        xy=self.df[['x','y']].to_numpy(); self.scale=np.where(xy.std(0)<1e-3,1.,xy.std(0))
        self.tree=cKDTree(xy/self.scale)
        self.xa=self.df['x'].to_numpy(); self.ya=self.df['y'].to_numpy()
        self.fa=self.df[[f'{c}_m' for c in FORMATIONS]].to_numpy(np.float64)

    def impute(self,xy_q,self_wid=None,k=PLANE_K):
        q=xy_q/self.scale; nf=min(k+5,len(self.df))
        dist,idx=self.tree.query(q,k=nf,workers=-1)
        if self_wid in self.wmap: dist=np.where(idx==self.wmap[self_wid],np.inf,dist)
        ord=np.argpartition(dist,min(k-1,nf-1),1)[:,:k]
        dk=np.take_along_axis(dist,ord,1); ik=np.take_along_axis(idx,ord,1)
        vk=np.isfinite(dk); w=np.where(vk,1./(dk+1e-3),0.).astype(np.float64)
        xn=self.xa[ik]; yn=self.ya[ik]; fn=self.fa[ik]; wx=w*xn; wy=w*yn
        A=np.zeros((len(q),3,3))
        A[:,0,0]=(wx*xn).sum(1); A[:,0,1]=(wx*yn).sum(1); A[:,0,2]=wx.sum(1)
        A[:,1,0]=A[:,0,1]; A[:,1,1]=(wy*yn).sum(1); A[:,1,2]=wy.sum(1)
        A[:,2,0]=A[:,0,2]; A[:,2,1]=A[:,1,2]; A[:,2,2]=w.sum(1)
        A[:,0,0]+=1e-9; A[:,1,1]+=1e-9; A[:,2,2]+=1e-9
        rhs=np.stack([(wx[:,:,None]*fn).sum(1),(wy[:,:,None]*fn).sum(1),(w[:,:,None]*fn).sum(1)],1)
        try: coef=np.linalg.solve(A,rhs)
        except:
            coef=np.zeros((len(q),3,6))
            for r in range(len(q)):
                try: coef[r]=np.linalg.pinv(A[r])@rhs[r]
                except: pass
        Xq=xy_q[:,0]; Yq=xy_q[:,1]
        pred=(Xq[:,None]*coef[:,0,:]+Yq[:,None]*coef[:,1,:]+coef[:,2,:]).astype(np.float32)
        pred[~vk.any(1)]=self.fa.mean(0)
        return pred,np.where(vk,dk,np.inf).min(1).astype(np.float32)

class DenseANCCImputer:
    def __init__(self,well_ids,data_dir,spw=DENSE_SPW):
        xs,ys,anccs,wids=[],[],[],[]
        for wid in well_ids:
            p=data_dir/f'{wid}__horizontal_well.csv'
            try: df=pd.read_csv(p,usecols=['X','Y','ANCC']).dropna()
            except: continue
            if len(df)==0: continue
            ix=np.linspace(0,len(df)-1,min(spw,len(df)),dtype=int); s=df.iloc[ix]
            xs.append(s['X'].values); ys.append(s['Y'].values)
            anccs.append(s['ANCC'].values); wids.extend([wid]*len(s))
        self.xy=np.column_stack([np.concatenate(xs),np.concatenate(ys)])
        self.ancc=np.concatenate(anccs).astype(np.float32); self.wids=np.array(wids)
        self.scale=np.where(self.xy.std(0)<1e-3,1.,self.xy.std(0))
        self.tree=cKDTree(self.xy/self.scale)

    def impute(self,xy_q,self_wid=None,k=DENSE_K,nfetch=5000):
        xy_q=np.atleast_2d(xy_q); q=xy_q/self.scale; nf=min(nfetch,len(self.ancc))
        dist,idx=self.tree.query(q,k=nf,workers=-1)
        if self_wid: dist=np.where(self.wids[idx]==self_wid,np.inf,dist)
        ord=np.argpartition(dist,min(k-1,nf-1),1)[:,:k]
        dk=np.take_along_axis(dist,ord,1); ik=np.take_along_axis(idx,ord,1)
        vk=np.isfinite(dk); w=np.where(vk,1./(dk+1e-3),0.)
        sw=w.sum(1); safe=np.where(sw<1e-9,1.,sw); an=self.ancc[ik]
        ap=(an*w).sum(1)/safe; ap=np.where(sw<1e-9,float(self.ancc.mean()),ap)
        var=((an-ap[:,None])**2*w).sum(1)/safe
        return ap.astype(np.float32),np.sqrt(np.maximum(var,0.)).astype(np.float32),np.where(vk,dk,np.inf).min(1).astype(np.float32)

_FI=None
_DI=None

def init_spatial_imputers():
    global _FI, _DI
    if _FI is not None and _DI is not None:
        return _FI, _DI
    hw_paths=sorted((CFG.dataset_path / "train").glob('*__horizontal_well.csv'))
    train_wids=[p.stem.replace('__horizontal_well','') for p in hw_paths]
    _FI=FormationPlaneKNN(train_wids,CFG.dataset_path / "train")
    _DI=DenseANCCImputer(train_wids,CFG.dataset_path / "train")
    return _FI, _DI

ANCH_OFFS=np.array([-80,-40,-20,-10,-5,0,5,10,20,40,80],np.float32)
BEAM_OFFS=np.array([-40,-20,-10,-5,-3,0,3,5,10,20,40],np.float32)
SC_OFFS  =np.array([-30,-15,-8,-4,-2,0,2,4,8,15,30],np.float32)
PF_OFFS  =np.array([-30,-15,-8,-4,-2,0,2,4,8,15,30],np.float32)

def build_well(hw_path,tw_path,is_train):
    global _FI,_DI
    init_spatial_imputers()
    wid=Path(hw_path).stem.replace('__horizontal_well','')
    try:
        hw=pd.read_csv(hw_path); tw=pd.read_csv(tw_path).sort_values('TVT')
    except: return None
    if is_train and 'TVT' not in hw.columns: return None
    kn=hw[hw['TVT_input'].notna()]; ev=hw[hw['TVT_input'].isna()]
    if len(ev)==0 or len(kn)<10: return None
    if is_train and hw['TVT'].isna().all(): return None
    tw_tvt=tw['TVT'].to_numpy(np.float32); tw_gr=tw['GR'].to_numpy(np.float32)
    if len(tw_tvt)<3: return None

    pf_a,std_a=run_pf_ancc(hw,tw_tvt,tw_gr)
    if len(pf_a)==0: return None
    pf_z,std_z=run_pf_z(hw,tw_tvt,tw_gr)
    pf_use=pf_a.astype(np.float32); std_use=std_a.astype(np.float32)
    has_z=len(pf_z)==len(pf_a) and not np.any(np.isnan(pf_z))

    lk=kn.iloc[-1]; last_tvt=float(lk['TVT_input'])
    gr_full=hw['GR'].astype(float).interpolate(limit_direction='both').fillna(float(np.nanmean(tw_gr)))
    hgr=gr_full.iloc[ev.index[0]:].to_numpy(np.float32)
    kgr=gr_full.iloc[:len(kn)].to_numpy(np.float32)

    # 7 beams (Numba JIT ±2)
    bpaths={}
    for (bs,mc,es,r,tag) in BEAMS:
        bpaths[tag]=beam_search(hgr,tw_tvt,tw_gr,last_tvt,bs,mc,es,r)
    beam_ref=(bpaths['cons']+bpaths['sm5'])/2.

    # Multi-scale NCC → score-weighted ensemble
    ktvt=kn['TVT_input'].to_numpy(np.float32)
    sc_res,sc_ens=multi_scale_ncc(kgr,ktvt,hgr,hws=(8,15,25),stride=3)
    sc8,sc8s=sc_res[0]; sc15,sc15s=sc_res[1]; sc25,sc25s=sc_res[2]
    sc_cons=(sc8+sc15+sc25)/3.
    sc_trust=float(np.clip(len(kn)/200.,0.,0.6))
    hyb_ref=(1-sc_trust)*beam_ref+sc_trust*sc_ens  # use ensemble not single

    tw_at_k=np.interp(ktvt,tw_tvt,tw_gr).astype(np.float32)
    a_cal,b_cal=affine_cal(kgr,tw_at_k)
    kmd=kn['MD'].to_numpy(np.float32); kz=kn['Z'].to_numpy(np.float32)
    pfx_rmse=float(np.sqrt(np.mean((kgr-tw_at_k)**2)))
    slp_all=robust_slope(kmd,ktvt); slp_50=robust_slope(kmd[-50:],ktvt[-50:])
    slp_z=robust_slope(kz,ktvt)

    swid=wid if is_train else None
    xy_ev=ev[['X','Y']].to_numpy(np.float64); xy_kn=kn[['X','Y']].to_numpy(np.float64)
    form_ev,knn_d=_FI.impute(xy_ev,self_wid=swid)
    form_kn,_   =_FI.impute(xy_kn,self_wid=swid)
    z_kn=kn['Z'].to_numpy(np.float32); z_ev=ev['Z'].to_numpy(np.float32)

    # Per-formation: segment b_well (early/mid/late/wls) + TVT + known-zone RMSE
    tvt_fs={}; form_rmse={}; form_list=[]
    for fi2,fn in enumerate(FORMATIONS):
        b_full,b_early,b_mid,b_late,b_wls=seg_b_well(ktvt,z_kn,form_kn[:,fi2])
        tvt_f  =(-z_ev+form_ev[:,fi2]+b_full ).astype(np.float32)
        tvt_fw =(-z_ev+form_ev[:,fi2]+b_wls  ).astype(np.float32)
        tvt_f50=(-z_ev+form_ev[:,fi2]+b_late ).astype(np.float32)
        tvt_fs[f'tvtF_{fn}']=tvt_f; tvt_fs[f'tvtFw_{fn}']=tvt_fw
        tvt_fs[f'tvtF50_{fn}']=tvt_f50
        tvt_fs[f'bw_{fn}']=np.float32(b_full); tvt_fs[f'bww_{fn}']=np.float32(b_wls)
        tvt_fs[f'bw50_{fn}']=np.float32(b_late)
        tvt_fs[f'bw_early_{fn}']=np.float32(b_early)   # NEW: early segment
        tvt_fs[f'bw_mid_{fn}']=np.float32(b_mid)       # NEW: mid segment
        form_rmse[fn]=float(np.sqrt(np.mean((ktvt-(-z_kn+form_kn[:,fi2]+b_full))**2)))
        form_list.append(tvt_f)

    fs=np.stack(form_list,1)
    form_mean_d=(fs.mean(1)-last_tvt).astype(np.float32)
    form_std_d =fs.std(1).astype(np.float32)
    form_rng_d =(fs.max(1)-fs.min(1)).astype(np.float32)

    d_ancc,d_std,d_dist=_DI.impute(xy_ev,self_wid=swid)
    d_kn,d_std_kn,_=_DI.impute(xy_kn,self_wid=swid)
    b_vd=ktvt+z_kn-d_kn
    _,b_de,b_dm,b_dl,b_dw=seg_b_well(ktvt,z_kn,d_kn)
    b_d=float(np.median(b_vd))
    tvt_dense  =(-z_ev+d_ancc+b_d  ).astype(np.float32)
    tvt_densew =(-z_ev+d_ancc+b_dw ).astype(np.float32)
    tvt_dense50=(-z_ev+d_ancc+b_dl ).astype(np.float32)
    res_kn=ktvt+z_kn-d_kn
    d_rmse=float(np.sqrt(np.mean(res_kn**2))); d_bias=float(np.mean(res_kn)); d_nb_std=float(np.mean(d_std_kn))

    all_sigs=[pf_use]+[p for p in bpaths.values()]+[sc8,sc15,sc25,sc_ens,tvt_fs['tvtF_ANCC'],tvt_dense]
    sig_mat=np.stack(all_sigs,1)
    sig_std=sig_mat.std(1).astype(np.float32)
    sig_mean=(sig_mat.mean(1)-last_tvt).astype(np.float32)

    gr_s=pd.Series(gr_full.values); rolls={}
    for w in [5,21,51,101]:
        r=gr_s.rolling(w,center=True,min_periods=1)
        rolls[f'grm{w}']=r.mean().iloc[ev.index].values.astype(np.float32)
        rolls[f'grs{w}']=r.std().fillna(0).iloc[ev.index].values.astype(np.float32)
    for lag in [1,5,15,30]:
        rolls[f'glag{lag}']=gr_s.shift(lag).bfill().iloc[ev.index].values.astype(np.float32)
        rolls[f'glead{lag}']=gr_s.shift(-lag).ffill().iloc[ev.index].values.astype(np.float32)
    gr_d1=gr_s.diff().fillna(0.).iloc[ev.index].values.astype(np.float32)
    gr_d2=gr_s.diff().diff().fillna(0.).iloc[ev.index].values.astype(np.float32)
    gr_env=gr_s.rolling(21,center=True,min_periods=1).max().iloc[ev.index].values.astype(np.float32)
    gr_nrg=np.sqrt(np.maximum((gr_s**2).rolling(21,center=True,min_periods=1).mean(),0.)
                   ).iloc[ev.index].values.astype(np.float32)

    hmd=ev['MD'].to_numpy(np.float32); md_since=hmd-float(lk['MD'])
    slp_b_all=(last_tvt+slp_all*md_since).astype(np.float32)
    slp_b_50 =(last_tvt+slp_50 *md_since).astype(np.float32)

    mdd=hw['MD'].diff().replace(0,np.nan)
    dzdmd=(hw['Z'].diff()/mdd).iloc[ev.index].values.astype(np.float32)
    dxdmd=(hw['X'].diff()/mdd).iloc[ev.index].values.astype(np.float32)
    dydmd=(hw['Y'].diff()/mdd).iloc[ev.index].values.astype(np.float32)

    nh=len(ev); frac=(np.arange(nh)/max(nh-1,1)).astype(np.float32)
    def sc(v): return np.full(nh,np.float32(v),np.float32)

    feats={
        'well':wid,'id':[f'{wid}_{i}' for i in ev.index],
        'last_known_tvt':sc(last_tvt),
        'pf_ancc':pf_use,'pf_ancc_std':std_use,
        'pf_ancc_delta':(pf_use-last_tvt).astype(np.float32),
        'pf_z':(pf_z.astype(np.float32) if has_z else sc(last_tvt)),
        'pf_z_delta':((pf_z-last_tvt).astype(np.float32) if has_z else sc(0.)),
        'pf_vs_z':((pf_use-pf_z.astype(np.float32)) if has_z else sc(0.)),
        **{f'beam_{t}_d':(p-np.float32(last_tvt)).astype(np.float32) for t,p in bpaths.items()},
        'beam_mean_d':np.stack([(p-last_tvt) for p in bpaths.values()],1).mean(1).astype(np.float32),
        'beam_std_d': np.stack([(p-last_tvt) for p in bpaths.values()],1).std(1).astype(np.float32),
        'beam_med_d': np.median(np.stack([(p-last_tvt) for p in bpaths.values()],1),1).astype(np.float32),
        'sc8_d':(sc8-np.float32(last_tvt)).astype(np.float32),'sc8_sc':sc8s,
        'sc15_d':(sc15-np.float32(last_tvt)).astype(np.float32),'sc15_sc':sc15s,
        'sc25_d':(sc25-np.float32(last_tvt)).astype(np.float32),'sc25_sc':sc25s,
        'sc_cons_d':(sc_cons-np.float32(last_tvt)).astype(np.float32),
        'sc_ens_d':(sc_ens-np.float32(last_tvt)).astype(np.float32),  # score-weighted ensemble
        'sc_trust':sc(sc_trust),'hyb_d':(hyb_ref-np.float32(last_tvt)).astype(np.float32),
        'sig_std':sig_std,'sig_mean_d':sig_mean,
        **tvt_fs,
        **{f'frm_rmse_{fn}':sc(form_rmse[fn]) for fn in FORMATIONS},
        'form_mean_d':form_mean_d,'form_std_d':form_std_d,'form_rng_d':form_rng_d,
        'spatial_ancc_d':(form_ev[:,0]-np.float32(np.interp(last_tvt,tw_tvt,tw_gr))),
        'spatial_knn_dist':knn_d,
        'dense_ancc':d_ancc,'dense_std':d_std,'dense_dist':d_dist,
        'tvt_dense_d' :(tvt_dense -last_tvt).astype(np.float32),
        'tvt_densew_d':(tvt_densew-last_tvt).astype(np.float32),
        'tvt_dense50_d':(tvt_dense50-last_tvt).astype(np.float32),
        'dense_rmse':sc(d_rmse),'dense_bias':sc(d_bias),'dense_nb_std':sc(d_nb_std),
        'pf_vs_spatial':(pf_use-tvt_fs['tvtF_ANCC']).astype(np.float32),
        'pf_vs_dense':(pf_use-tvt_dense).astype(np.float32),
        'spatial_vs_dense':(tvt_fs['tvtF_ANCC']-tvt_dense).astype(np.float32),
        'beam_vs_spatial':(bpaths['cons']-tvt_fs['tvtF_ANCC']).astype(np.float32),
        'sc_vs_beam':(sc_ens-bpaths['cons']).astype(np.float32),
        'cal_a':sc(a_cal),'cal_b':sc(b_cal),
        'pfx_rmse':sc(pfx_rmse),'known_len':sc(len(kn)),'eval_len':sc(nh),
        'slp_all':sc(slp_all),'slp_50':sc(slp_50),'slp_z':sc(slp_z),
        'slp_b_d_all':(slp_b_all-last_tvt).astype(np.float32),
        'slp_b_d_50': (slp_b_50 -last_tvt).astype(np.float32),
        'ktvt_range':sc(float(np.ptp(ktvt))),'ktvt_std':sc(float(ktvt.std())),
        'md_since':md_since,'frac':frac,'frac2':frac**2,'sqrt_frac':np.sqrt(frac),
        'z':z_ev,
        'dx':(ev['X']-float(lk['X'])).to_numpy(np.float32),
        'dy':(ev['Y']-float(lk['Y'])).to_numpy(np.float32),
        'dz':(z_ev-float(lk['Z'])).astype(np.float32),
        'dxy':np.sqrt((ev['X']-float(lk['X']))**2+(ev['Y']-float(lk['Y']))**2).to_numpy(np.float32),
        'dzdmd':dzdmd,'dxdmd':dxdmd,'dydmd':dydmd,
        'gr':hgr,'gr_d1':gr_d1,'gr_d2':gr_d2,'gr_env':gr_env,'gr_nrg':gr_nrg,
        'gr_vs_tw_anc':hgr-np.float32(np.interp(last_tvt,tw_tvt,tw_gr)),
        'gr_vs_slp_all':hgr-np.interp(slp_b_all,tw_tvt,tw_gr).astype(np.float32),
        **{f'tda{int(o)}' :hgr-np.float32(np.interp(last_tvt+o,tw_tvt,tw_gr)) for o in ANCH_OFFS},
        **{f'tdbc{int(o)}':hgr-np.interp(beam_ref+o,tw_tvt,tw_gr).astype(np.float32) for o in BEAM_OFFS},
        **{f'tdsc{int(o)}':hgr-np.interp(sc_ens+o,tw_tvt,tw_gr).astype(np.float32) for o in SC_OFFS},
        **{f'tdpf{int(o)}':hgr-np.interp(pf_use+o,tw_tvt,tw_gr).astype(np.float32) for o in PF_OFFS},
        'tw_range':sc(float(np.ptp(tw_tvt))),'tw_gr_mean':sc(float(tw_gr.mean())),
    }
    for k,v in rolls.items(): feats[k]=v
    result=pd.DataFrame(feats)
    if is_train:
        if 'TVT' not in ev.columns or ev['TVT'].isna().all(): return None
        result['target']=(ev['TVT'].to_numpy(np.float32)-np.float32(last_tvt))
    return result

def build_dataset(paths,is_train,label):
    args=[(str(p),str(p.parent/f'{p.stem.replace("__horizontal_well","")}__typewell.csv'),is_train)
          for p in paths
          if (p.parent/f'{p.stem.replace("__horizontal_well","")}__typewell.csv').exists()]
    t0=time.time()
    res=Parallel(n_jobs=NCPU,prefer='threads',verbose=3)(
        delayed(build_well)(hp,tp,it) for hp,tp,it in args)
    parts=[r for r in res if r is not None]
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()


# ==================== Inference-only kernel entrypoint ====================
#!/usr/bin/env python3
"""Infer-only P0 soft055 w060 F-rect submission.

Loads public Ravaghi trained base models from the artifact dataset, applies the
locally frozen second-level Ridge fold ensemble, blends it with a fixed
struct_hybrid + softobs055 PF source average at pf_scale_3, then applies the
deterministic F=TVT+Z rectification used in the local P0 CV audit.  This
intentionally performs no model training on Kaggle.
"""
import os
from pathlib import Path
import sys
import types
import warnings
import zlib

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error

rl = sys.modules[__name__]


DATA_ROOT = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
if not DATA_ROOT.exists():
    DATA_ROOT = Path("/kaggle/input/rogii-wellbore-geology-prediction")
if not DATA_ROOT.exists():
    DATA_ROOT = Path(os.environ.get("ROGII_DATA_DIR", "/home/yiyu/rogii/datasets/rogii-wellbore-geology-prediction"))

ART_ROOT = Path("/kaggle/input/wellbore-geology-prediction-artifacts")
if not ART_ROOT.exists():
    ART_ROOT = Path("/kaggle/input/datasets/ravaghi/wellbore-geology-prediction-artifacts")
if not ART_ROOT.exists():
    ART_ROOT = Path(os.environ.get(
        "RAVAGHI_ARTIFACT_DIR",
        "/home/yiyu/rogii/datasets/ravaghi_wellbore_geology_prediction_artifacts_kaggle_current",
    ))

ONKAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
OUT_PATH = Path("/kaggle/working/submission.csv") if ONKAGGLE else Path("submission_levelcons_p0chord_rate075_starttight_local.csv")

MODEL_DIRS = ["lightgbm-1", "lightgbm-2", "lightgbm-3", "catboost-1", "catboost-2"]

RIDGE_INTERCEPTS = np.array(
    [-0.18320775032043457, -0.19101393222808838, -0.224159836769104, -0.191192626953125, -0.14542460441589355],
    dtype=np.float32,
)
RIDGE_COEFS = np.array(
    [
        [0.0, 0.2911567986011505, 0.38378193974494934, 0.08868265897035599, 0.3258693218231201],
        [0.053661931306123734, 0.39128851890563965, 0.5169801712036133, 0.0, 0.15848520398139954],
        [0.0, 0.31343886256217957, 0.48635944724082947, 0.05501436069607735, 0.22994305193424225],
        [0.0, 0.3842366635799408, 0.44450387358665466, 0.07253403216600418, 0.18571855127811432],
        [0.0, 0.23798350989818573, 0.5057194232940674, 0.12051041424274445, 0.21425989270210266],
    ],
    dtype=np.float32,
)
PP_ALPHA = 1.0
PP_TAU = 85.0
PP_W_PF = 0.09
FINAL_W_RIDGE = 0.40
FINAL_W_PF = 0.60
STRUCT_SEED = 1745
STRUCT_N_SEEDS = int(os.environ.get("ROGII_STRUCT_N_SEEDS", "32"))
STRUCT_N_PARTICLES = int(os.environ.get("ROGII_STRUCT_N_PARTICLES", "300"))
RATE075_N_SEEDS = int(os.environ.get("ROGII_RATE075_N_SEEDS", "16"))
RATE075_N_PARTICLES = int(os.environ.get("ROGII_RATE075_N_PARTICLES", "120"))
STRUCT_RATE_OFFSETS = (-0.004, 0.0, 0.004)
STRUCT_RATE_CLIP = 0.08
STRUCT_SUBW = 60
STRUCT_KQ = 60
STRUCT_GRID_STEP = 0.5
STRUCT_MOM = 0.998
STRUCT_VN = 0.002
STRUCT_PN = 0.005
STRUCT_RP = 0.1
STRUCT_RR = 0.001
STRUCT_RESAMP = 0.5
STRUCT_OBS_POWER = 1.0
SOFTOBS_OBS_POWER = 0.55
SOFTOBS_RESAMP = 0.35
STRUCT_DEPLOY_SCALE = "pf_scale_3"
STRUCT_SCALES = (3.0, 5.0, 8.0, 12.0)
FRECT_FRAC = 0.18
_STRUCT_CLOUD = None


class DummyTrainer:
    def __setstate__(self, state):
        self.__dict__.update(state)

    def predict(self, X):
        preds = [m.predict(X) for m in self.estimators]
        return np.mean(np.stack(preds, axis=0), axis=0)


def install_unpickle_shims() -> None:
    koolbox = types.ModuleType("koolbox")
    trainer_pkg = types.ModuleType("koolbox.trainer")
    trainer_mod = types.ModuleType("koolbox.trainer.trainer")
    koolbox.Trainer = DummyTrainer
    trainer_pkg.Trainer = DummyTrainer
    trainer_mod.Trainer = DummyTrainer
    sys.modules.setdefault("koolbox", koolbox)
    sys.modules.setdefault("koolbox.trainer", trainer_pkg)
    sys.modules.setdefault("koolbox.trainer.trainer", trainer_mod)
    try:
        import sklearn.metrics._regression as reg

        if not hasattr(reg, "root_mean_squared_error"):
            reg.root_mean_squared_error = lambda y, p, **kw: mean_squared_error(y, p, **kw) ** 0.5
    except Exception:
        pass


def load_trainer(name: str) -> DummyTrainer:
    paths = sorted((ART_ROOT / "models" / name).glob("*.pkl"))
    if not paths:
        # Older artifact layout fallback.
        paths = sorted((ART_ROOT / "models" / name).glob("models.pkl"))
    if not paths:
        raise FileNotFoundError(f"No artifact model found for {name} under {ART_ROOT}")
    obj = joblib.load(paths[0])
    if hasattr(obj, "estimators"):
        return obj
    if isinstance(obj, list):
        wrapper = DummyTrainer()
        wrapper.estimators = obj
        return wrapper
    raise TypeError(f"Unsupported model artifact for {name}: {type(obj)}")


def ridge_fold_ensemble(base_pred: np.ndarray) -> np.ndarray:
    fold_preds = base_pred @ RIDGE_COEFS.T + RIDGE_INTERCEPTS[None, :]
    return fold_preds.mean(axis=1).astype(np.float32)


def apply_pp(df: pd.DataFrame, model_drift: np.ndarray, pf_drift: np.ndarray) -> np.ndarray:
    d = model_drift * (1.0 - PP_W_PF) + pf_drift * PP_W_PF
    d = d * (1.0 - np.exp(-np.maximum(df["md_since"].to_numpy(float), 0.0) / PP_TAU))
    return (d * PP_ALPHA).astype(np.float32)


def sg_smooth(df: pd.DataFrame, col: str, sg_w: int = 17, sg_p: int = 3) -> pd.DataFrame:
    df = df.copy()
    for _, g in df.groupby("well", sort=False):
        v = g[col].to_numpy(np.float32)
        wl = min(sg_w, len(v))
        if wl % 2 == 0:
            wl -= 1
        if wl >= sg_p + 2:
            v = savgol_filter(v, wl, sg_p)
        df.loc[g.index, col] = v
    return df


def moving_average_edge(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(x) <= 2:
        return x.astype(np.float32, copy=True)
    window = int(min(window, len(x)))
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return x.astype(np.float32, copy=True)
    pad = window // 2
    xp = np.pad(x.astype(np.float64), (pad, pad), mode="edge")
    ker = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(xp, ker, mode="valid").astype(np.float32)


def apply_f_rectification(sub: pd.DataFrame, frac: float = FRECT_FRAC) -> pd.DataFrame:
    out = sub.copy()
    vals = out["tvt"].to_numpy(np.float64, copy=True)
    for _, idx in out.groupby("well", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        if len(pos) <= 2:
            continue
        z = out.loc[pos, "z"].to_numpy(np.float64)
        tvt = vals[pos]
        win = max(5, int(round(len(pos) * float(frac))))
        if win % 2 == 0:
            win += 1
        vals[pos] = moving_average_edge(tvt + z, win).astype(np.float64) - z
    out["tvt"] = vals.astype(np.float32)
    return out


CHORD_W = 0.10  # transfer-safe rate-persistence prior (chord de-bend). Mirrors cv/rate_persistence_prior.py
def apply_chord_shrink(sub: pd.DataFrame, w: float = CHORD_W) -> pd.DataFrame:
    """Fixed global de-bend in F=TVT+Z space toward the chord connecting hidden
    start and end (removes spurious extrapolated curvature; preserves net drift).
    No fitting. Per well:  F_corr = (1-w)*F_pred + w*[F_start + r_ref*(md-md0)],
    r_ref = (F_end-F_start)/(md_end-md0).  Identity at w=0."""
    out = sub.copy()
    vals = out["tvt"].to_numpy(np.float64, copy=True)
    md_all = out["md_since"].to_numpy(np.float64)  # md - lk_MD; chord only needs (md - md0)
    z_all = out["z"].to_numpy(np.float64)
    for _, idx in out.groupby("well", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        if len(pos) < 5:
            continue
        order = np.argsort(md_all[pos], kind="stable")
        pos = pos[order]
        md = md_all[pos]; z = z_all[pos]; tvt = vals[pos]
        f_pred = tvt + z
        span = md[-1] - md[0]
        if not np.isfinite(span) or span <= 1.0:
            continue
        r_ref = (f_pred[-1] - f_pred[0]) / span
        f_ref = f_pred[0] + r_ref * (md - md[0])
        f_corr = (1.0 - w) * f_pred + w * f_ref
        vals[pos] = f_corr - z
    out["tvt"] = vals.astype(np.float32)
    return out


def load_well(wid: str, split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame]:
    hw = pd.read_csv(DATA_ROOT / split / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(DATA_ROOT / split / f"{wid}__typewell.csv")
    return hw, tw


def struct_robust_slope(y: np.ndarray, md: np.ndarray) -> float | None:
    dy = np.diff(y.astype(float))
    dm = np.diff(md.astype(float))
    ok = np.isfinite(dy) & np.isfinite(dm) & (dm > 0)
    if ok.sum() < 3:
        return None
    vals = dy[ok] / dm[ok]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return None
    lo, hi = np.nanquantile(vals, [0.05, 0.95])
    vals = vals[(vals >= lo) & (vals <= hi)]
    if len(vals) == 0:
        return None
    return float(np.nanmedian(vals))


def struct_robust_rate(tvt: np.ndarray, z: np.ndarray, md: np.ndarray) -> float | None:
    return struct_robust_slope(tvt.astype(float) + z.astype(float), md.astype(float))


def init_struct_cloud() -> dict[str, object]:
    global _STRUCT_CLOUD
    if _STRUCT_CLOUD is not None:
        return _STRUCT_CLOUD
    rows = []
    wells = []
    train_dir = DATA_ROOT / "train"
    for path in sorted(train_dir.glob("*__horizontal_well.csv")):
        wid = path.name.split("__", 1)[0]
        try:
            df = pd.read_csv(path, usecols=["X", "Y", "ANCC"])
        except Exception:
            continue
        if len(df) == 0 or "ANCC" not in df.columns:
            continue
        anc = df["ANCC"].interpolate(limit_direction="both").to_numpy(np.float64)
        idx = np.linspace(0, len(df) - 1, min(STRUCT_SUBW, len(df))).astype(int)
        block = np.column_stack(
            [
                df["X"].to_numpy(np.float64)[idx],
                df["Y"].to_numpy(np.float64)[idx],
                anc[idx],
            ]
        )
        ok = np.isfinite(block).all(axis=1)
        if ok.any():
            rows.append(block[ok])
            wells.extend([wid] * int(ok.sum()))
    if not rows:
        raise RuntimeError(f"no ANCC structural cloud rows found under {train_dir}")
    cloud = np.vstack(rows)
    _STRUCT_CLOUD = {
        "xy": cloud[:, :2],
        "s": cloud[:, 2],
        "well": np.asarray(wells, dtype=object),
        "tree": cKDTree(cloud[:, :2]),
    }
    print(f"struct cloud rows={len(cloud)} wells={len(set(wells))}", flush=True)
    return _STRUCT_CLOUD


def struct_local_plane_s(xy: np.ndarray, self_well: str) -> np.ndarray:
    cloud = init_struct_cloud()
    tree: cKDTree = cloud["tree"]  # type: ignore[assignment]
    cloud_xy = np.asarray(cloud["xy"], dtype=np.float64)
    cloud_s = np.asarray(cloud["s"], dtype=np.float64)
    cloud_well = np.asarray(cloud["well"], dtype=object)
    k = min(STRUCT_KQ + STRUCT_SUBW + 5, len(cloud_s))
    _, idx = tree.query(np.asarray(xy, dtype=np.float64), k=k, workers=1)
    if idx.ndim == 1:
        idx = idx[:, None]
    out = np.empty(len(xy), dtype=np.float64)
    for i, ji0 in enumerate(idx):
        ji = ji0[(cloud_well[ji0] != self_well) & np.isfinite(cloud_s[ji0])][:STRUCT_KQ]
        if len(ji) < 3:
            vals = cloud_s[ji0][np.isfinite(cloud_s[ji0])]
            out[i] = float(np.nanmean(vals)) if len(vals) else np.nan
            continue
        mat = np.column_stack([cloud_xy[ji, 0], cloud_xy[ji, 1], np.ones(len(ji))])
        try:
            coef, *_ = np.linalg.lstsq(mat, cloud_s[ji], rcond=None)
            out[i] = float(coef[0] * xy[i, 0] + coef[1] * xy[i, 1] + coef[2])
        except Exception:
            out[i] = float(np.nanmean(cloud_s[ji]))
    return out


def struct_rates(hw: pd.DataFrame, wid: str) -> list[float]:
    known = hw[hw["TVT_input"].notna()]
    hs = int(len(known))
    n = int(hw["TVT_input"].isna().sum())
    if n < 5:
        return []
    idx = np.linspace(hs, len(hw) - 1, min(240, n)).astype(int)
    xy = hw.iloc[idx][["X", "Y"]].to_numpy(np.float64)
    s = struct_local_plane_s(xy, wid)
    md = hw.iloc[idx]["MD"].to_numpy(np.float64)
    spans: list[tuple[int, int]] = [(0, len(idx))]
    for frac0, frac1 in [(0.0, 0.25), (0.0, 0.5), (0.25, 0.75), (0.5, 1.0), (0.75, 1.0)]:
        a = int(frac0 * len(idx))
        b = max(int(frac1 * len(idx)), a + 5)
        b = min(len(idx), b)
        if b - a >= 5:
            spans.append((a, b))
    rates = []
    for a, b in spans:
        r = struct_robust_slope(s[a:b], md[a:b])
        if r is not None:
            rates.append(r)
    out: list[float] = []
    for r in rates:
        if np.isfinite(r) and not any(abs(r - q) < 1e-6 for q in out):
            out.append(float(r))
    return out


def struct_rate_bank(hw: pd.DataFrame, wid: str) -> np.ndarray:
    known = hw[hw["TVT_input"].notna()]
    hs = int(len(known))
    tvt = hw["TVT_input"].to_numpy(float)
    z = hw["Z"].to_numpy(float)
    md = hw["MD"].to_numpy(float)
    rates = []
    for win in [30, 60, 120, 300, 800, hs]:
        start = max(0, hs - int(win))
        r = struct_robust_rate(tvt[start:hs], z[start:hs], md[start:hs])
        if r is not None:
            rates.append(r)
    if not rates:
        rates = [0.0]
    bank = []
    for rate in list(rates[:2]) + list(struct_rates(hw, wid)[:4]):
        for off in STRUCT_RATE_OFFSETS:
            bank.append(rate + off)
    bank = [float(np.clip(r, -STRUCT_RATE_CLIP, STRUCT_RATE_CLIP)) for r in bank if np.isfinite(r)]
    if not bank:
        bank = [float(np.clip(rates[0], -STRUCT_RATE_CLIP, STRUCT_RATE_CLIP))]
    out = []
    for r in bank:
        if not any(abs(r - q) < 1e-6 for q in out):
            out.append(r)
    return np.asarray(out, dtype=np.float64)


def run_struct_particle_filter(
    hw: pd.DataFrame,
    tw: pd.DataFrame,
    rate_mu: float,
    n_particles: int,
    seed: int,
    obs_power: float = STRUCT_OBS_POWER,
    resamp_frac: float = STRUCT_RESAMP,
    rate_noise_scale: float = 1.0,
    resample_rate_noise_scale: float = 1.0,
    init_rate_noise_scale: float = 1.0,
    init_pos_noise_scale: float = 1.0,
    early_rate_noise_scale: float = 1.0,
    early_rate_frac: float = 0.0,
) -> tuple[np.ndarray, float]:
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].to_numpy(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).to_numpy(float)
    known = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return hw["TVT_input"].to_numpy(float).copy(), 0.0
    last = known.iloc[-1]
    last_tvt = float(last["TVT_input"])
    last_z = float(last["Z"])
    prev_md = float(last["MD"])
    tw_at_k = np.interp(known["TVT_input"].to_numpy(float), tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(np.nan_to_num(known["GR"].to_numpy(float)) - tw_at_k), 10.0, 60.0))

    rng = np.random.default_rng(int(seed))
    n = int(n_particles)
    pos = last_tvt + last_z + 2.0 * float(init_pos_noise_scale) * rng.standard_normal(n)
    rate = float(rate_mu) + 0.01 * float(init_rate_noise_scale) * rng.standard_normal(n)
    weights = np.ones(n, dtype=np.float64) / n
    out_vals = hw["TVT_input"].to_numpy(float).copy()
    gr_interp = hw["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(float)
    log_lik = 0.0

    ev_indices = list(ev.index)
    denom = max(len(ev_indices) - 1, 1)
    for step_i, ridx in enumerate(ev_indices):
        md_i = float(hw.at[ridx, "MD"])
        z_i = float(hw.at[ridx, "Z"])
        gr_i = float(gr_interp[ridx])
        dm_step = max(md_i - prev_md, 1.0)
        local_rate_scale = float(rate_noise_scale)
        if float(early_rate_frac) > 0.0 and (step_i / denom) <= float(early_rate_frac):
            local_rate_scale *= float(early_rate_noise_scale)
        noise = STRUCT_VN * local_rate_scale * rng.standard_normal(n)
        rate_n = STRUCT_MOM * rate + (1.0 - STRUCT_MOM) * float(rate_mu) + noise
        pos_n = pos + rate_n * dm_step + STRUCT_PN * rng.standard_normal(n)
        tvt_p = np.clip(pos_n - z_i, tw_tvt[0] - 100.0, tw_tvt[-1] + 100.0)
        pos_n = tvt_p + z_i
        expected_gr = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_i - expected_gr) / gs
        lk = np.exp(-0.5 * float(obs_power) * np.minimum(d * d, 80.0))
        lk = np.maximum(lk, 1e-30)
        avg_lk = float((weights * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-30))
        weights_n = weights * lk
        ws = float(weights_n.sum())
        weights_n = weights_n / ws if ws > 0 else np.ones(n, dtype=np.float64) / n
        n_eff = 1.0 / float((weights_n * weights_n).sum())
        if n_eff < float(resamp_frac) * n:
            cum = np.cumsum(weights_n)
            u0 = rng.uniform(0, 1.0 / n)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(n) / n), 0, n - 1)
            pos = pos_n[idx] + STRUCT_RP * rng.standard_normal(n)
            rate = rate_n[idx] + STRUCT_RR * float(resample_rate_noise_scale) * rng.standard_normal(n)
            weights = np.ones(n, dtype=np.float64) / n
        else:
            pos = pos_n
            rate = rate_n
            weights = weights_n
        out_vals[ridx] = float(np.dot(weights, pos - z_i))
        prev_md = md_i
    return out_vals, float(log_lik)


def run_struct_pf_by_scale(
    hw: pd.DataFrame,
    tw: pd.DataFrame,
    wid: str,
    n_particles: int = STRUCT_N_PARTICLES,
    n_seeds: int = STRUCT_N_SEEDS,
    obs_power: float = STRUCT_OBS_POWER,
    resamp_frac: float = STRUCT_RESAMP,
    rate_noise_scale: float = 1.0,
    resample_rate_noise_scale: float = 1.0,
    init_rate_noise_scale: float = 1.0,
    init_pos_noise_scale: float = 1.0,
    early_rate_noise_scale: float = 1.0,
    early_rate_frac: float = 0.0,
) -> dict[str, np.ndarray]:
    rates = struct_rate_bank(hw, wid)
    well_seed_base = zlib.crc32(str(wid).encode("utf-8")) & 0xFFFFFFFF
    preds = []
    liks = []
    for s in range(int(n_seeds)):
        pred, ll = run_struct_particle_filter(
            hw,
            tw,
            rate_mu=float(rates[s % len(rates)]),
            n_particles=int(n_particles),
            seed=int((STRUCT_SEED + 1009 * s + well_seed_base) % (2**32 - 1)),
            obs_power=float(obs_power),
            resamp_frac=float(resamp_frac),
            rate_noise_scale=float(rate_noise_scale),
            resample_rate_noise_scale=float(resample_rate_noise_scale),
            init_rate_noise_scale=float(init_rate_noise_scale),
            init_pos_noise_scale=float(init_pos_noise_scale),
            early_rate_noise_scale=float(early_rate_noise_scale),
            early_rate_frac=float(early_rate_frac),
        )
        preds.append(pred)
        liks.append(ll)
    pred_arr = np.stack(preds, axis=0)
    liks = np.asarray(liks, dtype=np.float64)
    liks_n = liks - float(np.nanmax(liks))
    out = {}
    for scale in STRUCT_SCALES:
        weights = np.exp(np.clip(liks_n / float(scale), -700.0, 0.0))
        sw = float(weights.sum())
        weights = weights / sw if sw > 0 else np.ones_like(weights) / len(weights)
        out[f"pf_scale_{scale:g}"] = (weights[:, None] * pred_arr).sum(axis=0)
    out["pf_mean"] = pred_arr.mean(axis=0)
    return out


def sub2_level_consensus_sources(sample: pd.DataFrame) -> pd.DataFrame:
    sample = sample.copy()
    sample["well"] = sample["id"].str[:8]
    sample["row_idx"] = sample["id"].str[9:].astype(int)
    test_wells = sorted(sample["well"].unique())
    sample_keys = pd.MultiIndex.from_frame(sample[["well", "row_idx"]])

    def load_cached_column(path: Path, column: str) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(f"Missing cached predictions: {path}")
        df = pd.read_pickle(path)
        if "well" not in df.columns or "row_idx" not in df.columns:
            raise RuntimeError(f"{path} missing well/row_idx columns")
        if column not in df.columns:
            raise RuntimeError(f"{path} missing {column}")
        df = df.copy()
        df["well"] = df["well"].astype(str)
        df = df[df["well"].isin(test_wells)]
        values = df.set_index(["well", "row_idx"])[column].reindex(sample_keys)
        if values.isna().any():
            raise RuntimeError(f"{path}:{column} lost rows during alignment")
        return values.to_numpy(np.float32)

    print(f"Level-consensus cached PF sources wells={len(test_wells)} rows={len(sample)}", flush=True)
    p0_struct = load_cached_column(
        PF_DIR / "predictions_full_struct_hybrid_revert_s16_p120.pkl",
        "pf_scale_3",
    )
    p0_softobs055 = load_cached_column(
        PF_DIR / "predictions_full_struct_hybrid_softobs055_revert_s16_p120.pkl",
        "pf_scale_3",
    )
    tvt_rate075_source = load_cached_column(
        PF_DIR / "predictions_full_struct_hybrid_softobs060_rate075_revert_s16_p120.pkl",
        "pf_scale_8",
    )
    tvt_starttight_source = load_cached_column(
        PF_DIR / "predictions_full_struct_hybrid_softobs060_rate075_starttight_revert_s16_p120.pkl",
        "pf_scale_8",
    )
    tvt_p0_source = 0.5 * p0_struct + 0.5 * p0_softobs055
    return pd.DataFrame(
        {
            "id": sample["id"].to_numpy(),
            "tvt_p0_source": tvt_p0_source.astype(np.float32),
            "tvt_rate075_source": tvt_rate075_source.astype(np.float32),
            "tvt_starttight_source": tvt_starttight_source.astype(np.float32),
        }
    )


def main() -> None:
    np.random.seed(STRUCT_SEED)
    print(f"DATA_ROOT={DATA_ROOT}", flush=True)
    print(f"ART_ROOT={ART_ROOT}", flush=True)
    if not (ART_ROOT / "models").exists():
        raise FileNotFoundError(f"Missing artifact models directory: {ART_ROOT / 'models'}")
    install_unpickle_shims()
    rl.CFG.dataset_path = DATA_ROOT
    rl.CFG.artifacts_path = ART_ROOT
    rl.NCPU = int(os.environ.get("RAVI_WORKERS", "4"))

    sample = pd.read_csv(DATA_ROOT / "sample_submission.csv")
    max_test_wells = int(os.environ.get("ROGII_MAX_TEST_WELLS", "0"))
    if (not ONKAGGLE) and max_test_wells > 0:
        keep_wells = sorted(sample["id"].str[:8].unique())[:max_test_wells]
        sample = sample[sample["id"].str[:8].isin(keep_wells)].reset_index(drop=True)
        print(f"local smoke limited to wells={keep_wells} rows={len(sample)}", flush=True)
    test_paths = sorted((DATA_ROOT / "test").glob("*__horizontal_well.csv"))
    if (not ONKAGGLE) and max_test_wells > 0:
        keep = set(sample["id"].str[:8].unique())
        test_paths = [p for p in test_paths if p.name.split("__", 1)[0] in keep]
    test_df = rl.build_dataset(test_paths, is_train=False, label="test")
    features = [c for c in test_df.columns if c not in {"well", "id", "target"}]
    X_test = test_df[features]
    print(f"test_df={test_df.shape} features={len(features)}", flush=True)

    base_preds = []
    for name in MODEL_DIRS:
        print(f"Loading/predicting {name}", flush=True)
        tr = load_trainer(name)
        base_preds.append(np.asarray(tr.predict(X_test), dtype=np.float32))
    base_pred = np.stack(base_preds, axis=1)
    ridge_drift = ridge_fold_ensemble(base_pred)
    pf_test = test_df["pf_ancc"].to_numpy(np.float32) - test_df["last_known_tvt"].to_numpy(np.float32)
    ridge_pp = apply_pp(test_df, ridge_drift, pf_test)
    test_df = test_df.copy()
    test_df["pred"] = test_df["last_known_tvt"].to_numpy(np.float32) + ridge_pp
    test_df = sg_smooth(test_df, "pred")
    sub1 = sample[["id"]].merge(test_df[["id", "pred"]].rename(columns={"pred": "tvt_sub1"}), on="id", how="left")

    sub2 = sub2_level_consensus_sources(sample)
    sub = sub1.merge(sub2, on="id", how="left")
    sub = sub.merge(test_df[["id", "well", "z", "md_since"]], on="id", how="left")
    fallback = float(test_df["last_known_tvt"].mean() + ridge_drift.mean()) if len(test_df) else 0.0
    sub["tvt_sub1"] = sub["tvt_sub1"].fillna(fallback)
    for col in ["tvt_p0_source", "tvt_rate075_source", "tvt_starttight_source"]:
        sub[col] = sub[col].fillna(sub["tvt_sub1"])
    if sub["z"].isna().any() or sub["well"].isna().any() or sub["md_since"].isna().any():
        raise RuntimeError("Missing z/well/md_since columns for F rectification")

    sub["tvt"] = FINAL_W_RIDGE * sub["tvt_sub1"] + FINAL_W_PF * sub["tvt_p0_source"]
    p0_work = apply_chord_shrink(apply_f_rectification(sub, FRECT_FRAC), CHORD_W)
    sub["tvt_p0_chord"] = p0_work["tvt"].to_numpy(np.float32)
    sub["tvt_rate075"] = (
        FINAL_W_RIDGE * sub["tvt_sub1"].to_numpy(np.float32)
        + FINAL_W_PF * sub["tvt_rate075_source"].to_numpy(np.float32)
    ).astype(np.float32)
    sub["tvt_starttight"] = (
        FINAL_W_RIDGE * sub["tvt_sub1"].to_numpy(np.float32)
        + FINAL_W_PF * sub["tvt_starttight_source"].to_numpy(np.float32)
    ).astype(np.float32)

    level = (
        sub.groupby("well", sort=False)["tvt_p0_chord"].transform("mean").to_numpy(np.float64)
        + sub.groupby("well", sort=False)["tvt_rate075"].transform("mean").to_numpy(np.float64)
        + sub.groupby("well", sort=False)["tvt_starttight"].transform("mean").to_numpy(np.float64)
    ) / 3.0
    p0_mean = sub.groupby("well", sort=False)["tvt_p0_chord"].transform("mean").to_numpy(np.float64)
    shape = sub["tvt_p0_chord"].to_numpy(np.float64) - p0_mean
    sub["tvt"] = (level + shape).astype(np.float32)
    out = sub[["id", "tvt"]]
    if len(out) != len(sample):
        raise RuntimeError(f"submission row mismatch {len(out)} != {len(sample)}")
    if out["tvt"].isna().any():
        raise RuntimeError("NaN in submission")
    print(
        "p0_struct_soft055_frect summary "
        f"ridge_w={FINAL_W_RIDGE:.2f} pf_w={FINAL_W_PF:.2f} "
        f"softobs_power={SOFTOBS_OBS_POWER:.2f} pf_scale={STRUCT_DEPLOY_SCALE} frect_frac={FRECT_FRAC:.2f} chord_w={CHORD_W:.2f} "
        f"p0_mean={sub['tvt_p0_chord'].mean():.4f} rate075_mean={sub['tvt_rate075'].mean():.4f} "
        f"starttight_mean={sub['tvt_starttight'].mean():.4f} "
        f"final_mean={out['tvt'].mean():.4f}",
        flush=True,
    )
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} rows={len(out)}", flush=True)
    print(out.head().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
