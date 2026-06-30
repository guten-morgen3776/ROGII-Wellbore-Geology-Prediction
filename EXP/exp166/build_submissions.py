"""exp166 — 提出用 .ipynb を4本生成: t8 / combined / kde / selector。
全て **exp160 numba_grid base**(高速版PF)を共有エンジンとして使い、各変種は base に対し
**1軸だけ**変える(exp166 pf_engine.py と同一実装=私が honest CV で測った当のもの)。
deploy ロジックは exp011/exp160 と同一(可視井=物理モデル / 隠し井=PF変種)。自己完結(コンペデータのみ)。

  python build_submissions.py   # -> submission_{t8,combined,kde,selector}_nb.ipynb
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))


# ============================================================ shared cell: 環境 ============
CELL_ENV = r'''import os, glob, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd

NUMBA_OK = False
try:
    import numba
    from numba import njit, prange
    NUMBA_OK = True
    print(f'[numba] version={numba.__version__}  threads={numba.get_num_threads()} (prange並列)')
except Exception as e:
    print(f'[numba] import失敗 -> numpyフォールバックで継続: {e!r}')

N_SEEDS = 128
N_PART  = 500
SCALE   = 5.0
SPREAD  = 2.0   # exp160 base init spread (exp166 解析と同一・全変種共通)
ENTROPY = 12345
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5
FORCE_HIDDEN = False   # ローカルsmoke: 可視井もPF経路で走らせ提出形式を確認(本番False)

def find_input_dir():
    cands = ['/kaggle/input/rogii-wellbore-geology-prediction',
             '/kaggle/input/competitions/rogii-wellbore-geology-prediction']
    try:
        here = os.path.dirname(os.path.abspath(__file__)); cands.append(os.path.abspath(os.path.join(here, '..', '..', 'input')))
    except NameError:
        pass
    cands += [os.path.join(os.getcwd(), 'input'), os.path.abspath(os.path.join(os.getcwd(), '..', '..', 'input'))]
    for c in cands:
        if os.path.isfile(os.path.join(c, 'sample_submission.csv')):
            print('INPUT_DIR =', c); return c
    hits = glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    if hits:
        d = os.path.dirname(hits[0]); print('INPUT_DIR(glob) =', d); return d
    raise FileNotFoundError('competition data not found')

def load_well(wid, base):
    return (pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv')),
            pd.read_csv(os.path.join(base, f'{wid}__typewell.csv')))

def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
    tw_g = tw_tr.dropna(subset=['Geology'])
    ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    if np.isnan(ref_tvt):
        ref_col = tw_g['Geology'].iloc[0]; ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()
    return ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset
'''


# ============================================================ shared cell: 統一エンジン ====
# exp166/pf_engine.py の numba 実装をインライン(cache=True は除去=ノート制約)+ numpy フォールバック。
# 変種フラグ: VARIANTS[name] = (kernel, nu, prop, ref)  kernel:0 gauss/1 student-t  prop:0 gauss-mom/1 KDE  ref:0 tw/1 combined
CELL_ENGINE = r'''VARIANTS = {'base': (0, 8.0, 0, 0), 't8': (1, 8.0, 0, 0),
            'combined': (0, 8.0, 0, 1), 'kde': (0, 8.0, 1, 0)}

def _build_grid(tvt, gr, step=0.1):
    vmin = float(tvt[0]); vmax = float(tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    return np.interp(xs, tvt, gr).astype(np.float64), vmin, step

if NUMBA_OK:
    @njit(fastmath=False)
    def _interp1(gg, v, vmin, step):
        n = len(gg) - 1; t = (v - vmin) / step; i = int(t)
        if i < 0: return gg[0]
        if i >= n: return gg[n]
        f = t - i; return gg[i] * (1.0 - f) + gg[i + 1] * f

    @njit(fastmath=False)
    def _systematic(w, N, u0):
        idx = np.empty(N, np.int64); ci = 0; cums = np.cumsum(w)
        for j in range(N):
            u = u0 + j / N
            while ci < N - 1 and cums[ci] < u: ci += 1
            idx[j] = ci
        return idx

    @njit(fastmath=False)
    def _pf_once(md_v, z_v, gr_v, gg, vmin, step,
                 ggb, vminb, stepb, a0b, a1b, has_build, w_steps,
                 kernel, nu, prop, innov, mom_kde, rlo, rhi,
                 gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, init_spread, out_pred):
        np.random.seed(int(seed))
        pos = last_tvt + last_Z + init_spread * np.random.standard_normal(N)
        rate = ir + 0.01 * np.random.standard_normal(N)
        w = np.ones(N) / N; n = len(md_v); prev_MD = last_MD; log_lik = 0.0; nb = len(innov)
        for i in range(n):
            dm = md_v[i] - prev_MD
            if dm < 1.0: dm = 1.0
            if prop == 0:
                rate = MOM * rate + VN * np.random.standard_normal(N)
            else:
                idxs = np.random.randint(0, nb, N)
                for j in range(N):
                    rj = mom_kde * rate[j] + innov[idxs[j]]
                    if rj < rlo: rj = rlo
                    elif rj > rhi: rj = rhi
                    rate[j] = rj
            pos = pos + rate * dm + PN * np.random.standard_normal(N)
            zi = z_v[i]; gri = gr_v[i]; wi = w_steps[i]; ws = 0.0
            for j in range(N):
                tvt_j = pos[j] - zi
                if tvt_j < lo: tvt_j = lo
                elif tvt_j > hi: tvt_j = hi
                pos[j] = tvt_j + zi
                eg = _interp1(gg, tvt_j, vmin, step)
                if has_build and wi > 0.0 and tvt_j >= a0b and tvt_j <= a1b:
                    egb = _interp1(ggb, tvt_j, vminb, stepb)
                    eg = wi * egb + (1.0 - wi) * eg
                d = (gri - eg) / gs
                if kernel == 0:
                    dd = d * d
                    if dd > 600.0: dd = 600.0
                    lk = np.exp(-0.5 * dd)
                else:
                    lk = (1.0 + d * d / nu) ** (-(nu + 1.0) / 2.0)
                if lk < 1e-300: lk = 1e-300
                w[j] = w[j] * lk; ws += w[j]
            log_lik += np.log(ws if ws > 1e-300 else 1e-300)
            if ws > 0.0:
                for j in range(N): w[j] = w[j] / ws
            else:
                for j in range(N): w[j] = 1.0 / N
            s2 = 0.0
            for j in range(N): s2 += w[j] * w[j]
            if 1.0 / s2 < RESAMP * N:
                u0 = np.random.uniform(0.0, 1.0 / N); idx = _systematic(w, N, u0)
                posn = np.empty(N); raten = np.empty(N)
                rp = RP * np.random.standard_normal(N); rr = RR * np.random.standard_normal(N)
                for j in range(N):
                    posn[j] = pos[idx[j]] + rp[j]; raten[j] = rate[idx[j]] + rr[j]
                pos = posn; rate = raten
                for j in range(N): w[j] = 1.0 / N
            tv = 0.0
            for j in range(N): tv += w[j] * (pos[j] - zi)
            out_pred[i] = tv; prev_MD = md_v[i]
        return log_lik

    @njit(parallel=True, fastmath=False)
    def _ens(md_v, z_v, gr_v, gg, vmin, step, ggb, vminb, stepb, a0b, a1b, has_build, w_steps,
             kernel, nu, prop, innov, mom_kde, rlo, rhi,
             gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, init_spread, preds):
        liks = np.empty(Sd)
        for s in prange(Sd):
            liks[s] = _pf_once(md_v, z_v, gr_v, gg, vmin, step, ggb, vminb, stepb, a0b, a1b, has_build, w_steps,
                               kernel, nu, prop, innov, mom_kde, rlo, rhi,
                               gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s], init_spread, preds[s])
        return liks

def _pf_numpy(S, variant, seed, gg, vmin, step, build, kde, init_spread):
    """numba 不可時のフォールバック(同一数式・default_rng)。"""
    kernel, nu, prop, ref = VARIANTS[variant]
    md_v, z_v, gr_v = S['md_v'], S['z_v'], S['gr_v']; lo, hi = S['lo'], S['hi']
    gs, last_tvt, last_Z, last_MD, ir = S['gs'], S['last_tvt'], S['last_Z'], S['last_MD'], S['ir']
    N = N_PART; n = len(md_v); rng = np.random.default_rng(int(seed))
    has_build = ref == 1 and build is not None and build.get('has_build', False)
    if has_build:
        ggb, vminb, stepb, a0b, a1b, w_steps = build['ggb'], build['vminb'], build['stepb'], build['a0b'], build['a1b'], build['w_steps']
    if prop == 1 and kde is not None:
        innov = kde['innov']; nb = len(innov); mom_kde = float(kde['mom'])
        rlo = float(kde['rate_lo']) - 0.05; rhi = float(kde['rate_hi']) + 0.05
    pos = last_tvt + last_Z + init_spread * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    res = np.empty(n); prev = last_MD; ll = 0.0
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        if prop == 0:
            rate = MOM * rate + VN * rng.standard_normal(N)
        else:
            rate = np.clip(mom_kde * rate + innov[rng.integers(0, nb, N)], rlo, rhi)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo, hi); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, S['tw_tvt'], S['tw_gr'])
        if has_build and w_steps[i] > 0.0:
            cov = (tvt_p >= a0b) & (tvt_p <= a1b); egb = np.interp(tvt_p, build['Ta'], build['Ga'])
            eg = np.where(cov, w_steps[i] * egb + (1.0 - w_steps[i]) * eg, eg)
        d = (gr_v[i] - eg) / gs
        lk = (1.0 + d * d / nu) ** (-(nu + 1.0) / 2.0) if kernel == 1 else np.exp(-0.5 * np.minimum(d * d, 600.))
        lk = np.maximum(lk, 1e-300); ll += np.log(max(float((w * lk).sum()), 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w ** 2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N); w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev = md_v[i]
    return res, ll

def run_store(S, variant, n_seeds=N_SEEDS, init_spread=SPREAD, build=None, kde=None):
    """全 seed の予測(Sd,n)と log-lik(Sd,)。seeds は exp160/exp166 と同一 SeedSequence(12345)。"""
    kernel, nu, prop, ref = VARIANTS[variant]
    md_v, z_v, gr_v = S['md_v'], S['z_v'], S['gr_v']; n = len(md_v); Sd = n_seeds
    gg, vmin, step = _build_grid(S['tw_tvt'], S['tw_gr'])
    seeds = np.random.SeedSequence(ENTROPY).generate_state(Sd).astype(np.int64)
    if ref == 1 and build is not None and build.get('has_build', False):
        ggb, vminb, stepb, a0b, a1b, w_steps, has_build = build['ggb'], build['vminb'], build['stepb'], build['a0b'], build['a1b'], build['w_steps'], True
    else:
        ggb, vminb, stepb, a0b, a1b, w_steps, has_build = np.zeros(2), 0.0, 1.0, 0.0, -1.0, np.zeros(n), False
    if prop == 1 and kde is not None:
        innov = kde['innov'].astype(np.float64); mom_kde = float(kde['mom']); rlo = float(kde['rate_lo']) - 0.05; rhi = float(kde['rate_hi']) + 0.05
    else:
        innov = np.zeros(1); mom_kde = MOM; rlo = -1e9; rhi = 1e9
    preds = np.empty((Sd, n))
    if NUMBA_OK:
        liks = _ens(md_v, z_v, gr_v, gg, vmin, step, ggb, vminb, stepb, float(a0b), float(a1b), has_build, w_steps.astype(np.float64),
                    int(kernel), float(nu), int(prop), innov, mom_kde, rlo, rhi,
                    S['gs'], S['last_tvt'], S['last_Z'], S['last_MD'], S['ir'], S['lo'], S['hi'], N_PART, Sd, seeds, float(init_spread), preds)
    else:
        liks = np.empty(Sd)
        for s in range(Sd):
            preds[s], liks[s] = _pf_numpy(S, variant, int(seeds[s]), gg, vmin, step, build, kde, init_spread)
    return preds, liks

def combine(preds, liks, scale=SCALE):
    lk = liks - liks.max(); w = np.exp(lk / float(scale)); w /= w.sum(); return w @ preds

def prep_well(hw, tw):
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(np.float64); tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(np.float64)
    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0 or len(kn) < 5: return None
    last = kn.iloc[-1]; last_tvt, last_Z, last_MD = float(last['TVT_input']), float(last['Z']), float(last['MD'])
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30); dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values); m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev['MD'].values.astype(np.float64); z_v = ev['Z'].values.astype(np.float64)
    gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(np.float64)[ev.index]
    return dict(md_v=md_v, z_v=z_v, gr_v=gr_v, tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs,
                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,
                lo=float(tw_tvt[0] - 100), hi=float(tw_tvt[-1] + 100), n=len(ev),
                ev_index=ev.index.values, last_known=last_tvt)

# ---- combined(exp132 ramp)用: 自ビルド参照 + ramp 重み ----
def incl_deg(df):
    dZ = df['Z'].diff(); dXY = np.hypot(df['X'].diff(), df['Y'].diff())
    return np.degrees(np.arctan2(dXY, -dZ))
def make_ref(tvt, gr):
    m = np.isfinite(tvt) & np.isfinite(gr); tvt, gr = tvt[m], gr[m]
    if len(tvt) < 2: return None, None
    o = np.argsort(tvt); tvt, gr = tvt[o], gr[o]
    u, idx = np.unique(tvt, return_inverse=True); g = np.zeros_like(u); c = np.zeros_like(u)
    np.add.at(g, idx, gr); np.add.at(c, idx, 1.0); return u, g / c
def build_setup(hw, RAMP_D=2400.0):
    hw = hw.copy(); hw['incl'] = incl_deg(hw)
    hor = hw['incl'].values >= 85; il = int(np.argmax(hor)) if hor.any() else len(hw)
    build = hw.iloc[:il]; Ta, Ga = make_ref(build['TVT_input'].values, build['GR'].values)
    if Ta is None or len(Ta) < 2: return dict(has_build=False)
    ggb, vminb, stepb = _build_grid(Ta, Ga)
    ev = hw[hw['TVT_input'].isna()]; bx, by = build['X'].values, build['Y'].values
    if len(bx) == 0: return dict(has_build=False)
    d = np.sqrt((ev['X'].values[:, None] - bx[None, :]) ** 2 + (ev['Y'].values[:, None] - by[None, :]) ** 2).min(axis=1)
    w_steps = np.clip(1.0 - d / RAMP_D, 0.0, 1.0).astype(np.float64)
    return dict(has_build=True, ggb=ggb, vminb=vminb, stepb=stepb, a0b=float(Ta[0]), a1b=float(Ta[-1]),
                w_steps=w_steps, Ta=Ta, Ga=Ga)
print('engine ready  (', 'numba_grid' if NUMBA_OK else 'numpy-fallback', ')')
'''


# ============================================================ shared cell: deploy ==========
CELL_DEPLOY = r'''INPUT_DIR = find_input_dir()
TRAIN_DIR = os.path.join(INPUT_DIR, 'train'); TEST_DIR = os.path.join(INPUT_DIR, 'test')
hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))
test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
sample = pd.read_csv(os.path.join(INPUT_DIR, 'sample_submission.csv'))
sample['well'] = sample['id'].str[:8]; sample['row_idx'] = sample['id'].str[9:].astype(int)
train_wids = set(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))

setup_globals()   # 変種固有の事前準備(kde の bank 再構築など)

rows = []; t0 = time.time(); n_pf = 0; n_phys = 0
for wi, wid in enumerate(test_wells):
    hw_te, tw_te = load_well(wid, TEST_DIR); tvt_phys = None; tw_ref = tw_te
    if (not FORCE_HIDDEN) and wid in train_wids:        # 可視井: 物理モデル(exp011 deployed と同一)
        try:
            hw_tr, tw_tr = load_well(wid, TRAIN_DIR); hw_te['TVT_input'] = hw_tr['TVT_input'].values
            tvt_phys = tvt_from_contacts(hw_tr, tw_tr); tw_ref = tw_tr
        except Exception as e:
            print('  phys failed', wid, e); tvt_phys = None
    if tvt_phys is None:                                # 隠し井: PF 変種
        try:
            out_full = pf_predict(hw_te, tw_ref); n_pf += 1
        except Exception as e:
            print('  PF failed', wid, repr(e))
            lk = hw_te['TVT_input'].dropna(); fill = float(lk.iloc[-1]) if len(lk) else 0.0
            out_full = hw_te['TVT_input'].fillna(fill).values.astype(float)
    else:
        n_phys += 1
    ws = sample[sample['well'] == wid]
    for _, row in ws.iterrows():
        ridx = int(row['row_idx'])
        v = float(tvt_phys.iloc[ridx]) if tvt_phys is not None else float(out_full[ridx])
        rows.append({'id': row['id'], 'tvt': v})
    if (wi + 1) % 20 == 0:
        print(f'  {wi+1}/{len(test_wells)} wells  {time.time()-t0:.0f}s  (pf={n_pf} phys={n_phys})')

sub = pd.DataFrame(rows); sub.to_csv('submission.csv', index=False)
assert sub['tvt'].notna().all() and np.isfinite(sub['tvt'].values).all(), 'NaN/inf in submission!'
print(f'\nDONE: {len(sub)} rows  PF井={n_pf} 物理井={n_phys}  {time.time()-t0:.0f}s  engine={"numba_grid" if NUMBA_OK else "numpy"}')
print(sub.head())
'''


# ============================================================ 変種固有 pf_predict ==========
VAR_T8 = r'''VARIANT = 't8'   # Student-t(nu=8) 尤度カーネル (exp159, LB転移確認済キャラクタ)
def setup_globals():
    pass
def pf_predict(hw, tw):
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None: return out
    preds, liks = run_store(S, VARIANT, n_seeds=N_SEEDS, init_spread=SPREAD)
    out[S['ev_index']] = combine(preds, liks, SCALE); return out
'''

VAR_COMBINED = r'''VARIANT = 'combined'   # ramp 自ビルド×型井 参照 (exp132)
def setup_globals():
    pass
def pf_predict(hw, tw):
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None: return out
    bs = build_setup(hw)
    preds, liks = run_store(S, VARIANT, n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    out[S['ev_index']] = combine(preds, liks, SCALE); return out
'''

VAR_KDE = r'''VARIANT = 'kde'   # データ学習 heavy-tail KDE dip 提案 (exp149 kde_heavy, global bank)
# --- 提案バンク(global)を train 全井からインライン再構築(= exp149 extract_dist の f==-1 と同一)---
from scipy.stats import gaussian_kde
from scipy.ndimage import uniform_filter1d
KDE_BANK = {}
def _extract_well_dip(hw):
    md = hw['MD'].values.astype(float); z = hw['Z'].values.astype(float)
    tvt = hw['TVT'].values.astype(float); ti = hw['TVT_input'].values.astype(float)
    ok = np.isfinite(md) & np.isfinite(z) & np.isfinite(tvt); md, z, tvt = md[ok], z[ok], tvt[ok]
    if len(md) < 40: return None
    pos = tvt + z
    pos_s = uniform_filter1d(pos, size=9, mode='nearest') if len(pos) >= 9 else pos
    dmd = np.diff(md); dz = np.diff(z); good = dmd > 0; dmd_safe = np.where(good, dmd, 1.0)
    incl = np.abs(np.where(good, dz / dmd_safe, 1.0)); rate = np.where(good, np.diff(pos_s) / dmd_safe, 0.0)
    keep = good & (incl < 0.20) & (np.abs(rate) < 0.30)
    if len(keep) > 12: keep[:6] = False; keep[-6:] = False
    rate_geo = rate[keep]; contig = keep[:-1] & keep[1:]
    return rate_geo, rate[:-1][contig], rate[1:][contig]
def setup_globals():
    tr = os.path.join(find_input_dir(), 'train')
    wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(tr, '*__horizontal_well.csv')))
    PV, CV, RT = [], [], []
    for wid in wells:
        try:
            hw = pd.read_csv(os.path.join(tr, f'{wid}__horizontal_well.csv'))
        except Exception:
            continue
        r = _extract_well_dip(hw)
        if r is None: continue
        RT.append(r[0]); PV.append(r[1]); CV.append(r[2])
    prev = np.concatenate(PV); cur = np.concatenate(CV); rate = np.concatenate(RT)
    innov = cur - 0.998 * prev; v = innov[np.isfinite(innov)]
    kde = gaussian_kde(v); kde.set_bandwidth(kde.factor * 0.5)
    bank = kde.resample(200000, seed=20260628)[0].astype(np.float64)
    KDE_BANK['innov'] = bank; KDE_BANK['mom'] = 0.998
    KDE_BANK['rate_lo'] = float(np.percentile(rate, 0.2)); KDE_BANK['rate_hi'] = float(np.percentile(rate, 99.8))
    print(f'[kde bank] wells={len(RT)} innov_std={np.std(v):.5f} rate=[{KDE_BANK["rate_lo"]:.4f},{KDE_BANK["rate_hi"]:.4f}] bank={len(bank)}')
def pf_predict(hw, tw):
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None: return out
    preds, liks = run_store(S, VARIANT, n_seeds=N_SEEDS, init_spread=SPREAD, kde=KDE_BANK)
    out[S['ev_index']] = combine(preds, liks, SCALE); return out
'''

VAR_SELECTOR = r'''# selector (exp023): base PF を scale-routing + beam-mix + persistence-hold で組む。
# spread=2.0(exp166 解析と同一・他arm paired)。本質は PF 単体でなく persistence/beam との事後ブレンド。
from scipy.signal import savgol_filter
SEL_SCALES = (3.0, 5.0, 8.0, 12.0)
SELECTOR_N_EVAL_THRESHOLD = 4840.0
SELECTOR_Z_SPAN_THRESHOLDS = (136.73000000000016, 185.5133333333342)
SELECTOR_BIN_VARIANTS = {0: "pf_scale_5_hold_0.2", 1: "pf_scale_3_hold_0.15", 2: "pf_scale_12_beam_0.2_hold_0.15",
                         3: "pf_scale_5_hold_0.15", 4: "pf_scale_5_beam_0.05_hold_0.05", 5: "pf_scale_12_beam_0.2_hold_0.05"}
SELECTOR_GLOBAL_VARIANT = "pf_scale_8_hold_0.2"
BEAM_CONFIGS = [(10, 20.0, 144.0, 2), (10, 8.0, 64.0, 2), (8, 35.0, 220.0, 1), (10, 14.0, 90.0, 5),
                (20, 4.0, 36.0, 3), (12, 12.0, 100.0, 3), (15, 25.0, 180.0, 2), (20, 30.0, 200.0, 2),
                (15, 10.0, 80.0, 4), (25, 6.0, 50.0, 3), (10, 40.0, 300.0, 1), (12, 18.0, 120.0, 5),
                (30, 8.0, 70.0, 2), (10, 50.0, 400.0, 0)]
def setup_globals():
    pass
def selector_well_code(hw):
    em = hw['TVT_input'].isna().to_numpy(); n_eval = float(em.sum())
    ze = hw.loc[em, 'Z'].values.astype(float)
    z_span = float(np.nanmax(ze) - np.nanmin(ze)) if len(ze) else 0.0
    nb = int(n_eval > SELECTOR_N_EVAL_THRESHOLD); zb = int(np.searchsorted(SELECTOR_Z_SPAN_THRESHOLDS, z_span, side='right'))
    code = nb + 2 * zb; return code, SELECTOR_BIN_VARIANTS.get(code, SELECTOR_GLOBAL_VARIANT)
def parse_selector_variant(name):
    parts = name.split('_'); scale = float(parts[2]); bw = hw_ = 0.0
    if 'beam' in parts: bw = float(parts[parts.index('beam') + 1])
    if 'hold' in parts: hw_ = float(parts[parts.index('hold') + 1])
    return scale, bw, hw_
def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n = len(hgr); nt = len(tw_tvt)
    if n == 0: return np.array([last_tvt])
    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1); sgr = savgol_filter(hgr, win, min(2, win - 1))
    else: sgr = hgr.copy()
    si = int(np.argmin(np.abs(tw_tvt - last_tvt))); MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC = mc * np.array([2., 1., 0., 1., 2.]); bidx = np.full(bs, si, dtype=np.int64)
    bcost = np.full(bs, np.inf); bcost[0] = 0.; bn = 1; result = np.zeros(n)
    for step in range(n):
        gv = sgr[step]; ni = bidx[:bn, None] + MOVES[None, :]; ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt); gr_e = (gv - tw_gr[ci]) ** 2 / es
        tot = bcost[:bn, None] + gr_e + MC[None, :]; tot = np.where(valid, tot, np.inf)
        ni_f = ni.flatten(); tot_f = tot.flatten(); vf = valid.flatten(); ni_f = ni_f[vf]; tot_f = tot_f[vf]
        order = np.argsort(tot_f); ni_s = ni_f[order]; tot_s = tot_f[order]
        _, first = np.unique(ni_s, return_index=True); ni_u = ni_s[first]; tot_u = tot_s[first]
        kept = min(bs, len(ni_u)); top = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top = top[np.argsort(tot_u[top])]; bidx[:kept] = ni_u[top]; bcost[:kept] = tot_u[top]
        if kept < bs: bidx[kept:] = bidx[kept - 1]; bcost[kept:] = np.inf
        bn = kept; result[step] = tw_tvt[bidx[0]]
    return result
def run_beam_ensemble(hw, tw):
    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0: return hw['TVT_input'].values.astype(float).copy()
    last_tvt = float(kn.iloc[-1]['TVT_input']); tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float); tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float); hgr = gr_all[ev.index]
    beams = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r) for (bs, mc, es, r) in BEAM_CONFIGS]
    out = hw['TVT_input'].values.astype(float).copy(); out[list(ev.index)] = np.stack(beams, 0).mean(0); return out
def pf_predict(hw, tw):
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None: return out
    preds, liks = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
    sc = {s: combine(preds, liks, s) for s in SEL_SCALES}        # eval-zone, 各 scale
    beam_full = run_beam_ensemble(hw, tw); beam_ev = beam_full[S['ev_index']]
    pers = S['last_known']
    code, variant = selector_well_code(hw); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    base_s = sc.get(scale_v, sc[5.0])
    pred = (1.0 - hold_w) * ((1.0 - beam_w) * base_s + beam_w * beam_ev) + hold_w * pers
    out[S['ev_index']] = pred; return out
'''


# ============================================================ markdown cell0 ===============
def md_cell(variant, title, body):
    return ("# ROGII Wellbore — 提出: PF **{t}** (exp166, exp160 高速版 base)\n\n".format(t=title) + body +
            "\n\n## アタッチが必要な外部データセット\n"
            "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
            "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
            "| 外部モデル/コード | — | **不要**(自己完結) |\n\n"
            "- **Accelerator**: **CPU**(numba `@njit`+`prange` が全コア並列。GPU 不要) ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
            "- **PFエンジン**: exp160 numba_grid(`@njit` はノート制約で `cache=True` を外す)。numba 不可時は numpy フォールバック(同一数式)。\n"
            "- **deploy**: 可視井=物理モデル(exp011 tvt_from_contacts) / 隠し井=PF変種。exp011/exp160 と同一ロジック。\n"
            "- **base/seed**: spread=2.0・128 seed・scale=5(exp166 で測った当の arm と同一)。\n")

MD = {
 't8': md_cell('t8', 'Student-t(ν=8)カーネル',
   "**変える軸=尤度カーネルのみ**。base の gaussian `exp(-0.5·min(d²,600))` を Student-t `(1+d²/8)^(-4.5)` に置換。\n"
   "exp166 honest 773 CV(exp160 base 10.7248): **t8 = 10.632(−0.092)**、%改善 57.7%(最 broad)・易井税最小。\n"
   "原典 exp159(旧 base)では −0.36 で **LB 転移確認済キャラクタ**。本提出で exp160 base 上の LB を実測。"),
 'combined': md_cell('combined', 'ramp 自ビルド×型井 参照',
   "**変える軸=尤度の参照のみ**。型井GRに、各井の**自ビルド区間GR**を距離 ramp `w=clip(1−d/2400)` で合成 `eg=w·GR_build+(1−w)·GR_tw`。\n"
   "exp166 honest CV: **combined = 10.520(−0.205)= 4 変種中 pooled 最良**。ただし利得は発散井救済 100%(thin-tail, 易井中立〜微悪)。\n"
   "参照は各井の自ファイル(ビルド区間+型井)のみで構築=外部不要。原典 exp132 は旧 base で LB 微悪(9.15→9.22)。"),
 'kde': md_cell('kde', 'heavy-tail KDE dip 提案',
   "**変える軸=提案分布のみ**。gauss-momentum `rate=0.998·rate+0.002·N` を、train から学習した heavy-tail KDE innovation に置換。\n"
   "提案バンク(global)は train 全井から**インライン再構築**(exp149 extract_dist の global と同一・断層不使用ゆえ外部不要)。\n"
   "exp166 honest CV: **kde = 10.693(−0.032, ほぼ消滅)**。発散井で −3ft 級だが易井を +1.1 悪化させる**純 thin-tail**。\n"
   "exp160 base が既にテールを削ったため救済余地が枯渇(原典 −0.45 は旧 base に発散余地が多かった分)。LB 未計測だったので実測。"),
 'selector': md_cell('selector', 'selector(scale-route + beam + persistence-hold)',
   "**事後結合**。base PF を scale{3,5,8,12} で combine し、井の幾何 bin(n_eval×z_span)で routing、beam(14-config GR追従)と\n"
   "persistence を per-bin で混合(exp023 selector を忠実移植、PF は exp160 高速版 spread=2.0)。\n"
   "exp166 honest CV: **selector = 10.168(−0.557)= 単独最強**で最 broad(persistence-hold が bulk を広く縮小)。\n"
   "本質は PF 単体でなく persistence/beam との事後ブレンド。原典 exp023/exp163(spread3)は 10.288。"),
}

PLAN = {
 't8':       (MD['t8'],       [CELL_ENV, CELL_ENGINE, VAR_T8, CELL_DEPLOY]),
 'combined': (MD['combined'], [CELL_ENV, CELL_ENGINE, VAR_COMBINED, CELL_DEPLOY]),
 'kde':      (MD['kde'],      [CELL_ENV, CELL_ENGINE, VAR_KDE, CELL_DEPLOY]),
 'selector': (MD['selector'], [CELL_ENV, CELL_ENGINE, VAR_SELECTOR, CELL_DEPLOY]),
}


def make_nb(md, code_cells):
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True)}]
    for c in code_cells:
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                      'source': c.splitlines(keepends=True)})
    return {'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.11'}, 'accelerator': 'none'},
            'nbformat': 4, 'nbformat_minor': 5}


for name, (md, code_cells) in PLAN.items():
    nb = make_nb(md, code_cells)
    path = os.path.join(HERE, f'submission_{name}_nb.ipynb')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('wrote', path, 'cells:', len(nb['cells']))
