"""exp212 提出ノート生成: (1) C_segment_pf 単体 (2) base ⊕ C_segment_pf blend。
exp160 の test 推論スキャフォールドを再利用し、隠し井のエンジンを差し替え/ブレンド。"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- shared code blocks ----------
CELL1 = r'''import os, glob, time, math, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

NUMBA_OK = False
try:
    import numba
    from numba import njit, prange
    NUMBA_OK = True
    print(f'[numba] version={numba.__version__}  threads={numba.get_num_threads()} (prange並列コア)')
except Exception as e:
    print(f'[numba] import 失敗: {e!r} -> numpy フォールバックで継続')

# --- ハイパラ(base PF は exp160/exp011 と同一) ---
N_SEEDS, N_PART, SCALE = 128, 500, 5.0
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5
# --- C_segment_pf の追加パラ(exp212): 区分線形セグメント ---
MU_L, SIG_L, SIG_R = math.log(40.0), 0.6, 0.01

def find_input_dir():
    cands = ['/kaggle/input/competitions/rogii-wellbore-geology-prediction',
             '/kaggle/input/rogii-wellbore-geology-prediction',
             os.path.join(os.getcwd(), 'input'),
             os.path.abspath(os.path.join(os.getcwd(), '..', '..', 'input'))]
    for c in cands:
        if os.path.isfile(os.path.join(c, 'sample_submission.csv')):
            print('INPUT_DIR =', c); return c
    hits = glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    if hits:
        d = os.path.dirname(hits[0]); print('INPUT_DIR(glob) =', d); return d
    raise FileNotFoundError('competition data not found')

INPUT_DIR = find_input_dir()
TRAIN_DIR = os.path.join(INPUT_DIR, 'train')
TEST_DIR  = os.path.join(INPUT_DIR, 'test')
'''

CELL_PREP = r'''# ===== prep / load / 可視井物理モデル(exp011=exp160 と数値一致) =====
def load_well(wid, base):
    return (pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv')),
            pd.read_csv(os.path.join(base, f'{wid}__typewell.csv')))

def prep_well(hw, tw):
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(np.float64)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(np.float64)
    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0 or len(kn) < 5:
        return None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last['TVT_input']), float(last['Z']), float(last['MD'])
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev['MD'].values.astype(np.float64); z_v = ev['Z'].values.astype(np.float64)
    gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(np.float64)[ev.index]
    return dict(md_v=md_v, z_v=z_v, gr_v=gr_v, tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs,
                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,
                lo=float(tw_tvt[0]-100), hi=float(tw_tvt[-1]+100), n=len(ev),
                ev_index=ev.index.values)

def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
    tw_g = tw_tr.dropna(subset=['Geology'])
    ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    if np.isnan(ref_tvt):
        ref_col = tw_g['Geology'].iloc[0]
        ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()
    return ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset

def _build_grid(tw_tvt, tw_gr, step=0.1):
    vmin = float(tw_tvt[0]); vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    return np.interp(xs, tw_tvt, tw_gr).astype(np.float64), vmin, step
print('prep / load 定義 OK')
'''

# --- numba 共通ヘルパ(両エンジンで使用) ---
HELPERS = r'''# ===== numba 共通ヘルパ(注: ノートセルは source file 無 -> cache=True 不可) =====
if NUMBA_OK:
    @njit(fastmath=False)
    def _interp1(gg, v, vmin, step):
        n = len(gg) - 1
        t = (v - vmin) / step
        i = int(t)
        if i < 0: return gg[0]
        if i >= n: return gg[n]
        f = t - i
        return gg[i] * (1.0 - f) + gg[i + 1] * f
    @njit(fastmath=False)
    def _systematic(w, N, u0):
        idx = np.empty(N, np.int64); ci = 0; cums = np.cumsum(w)
        for j in range(N):
            u = u0 + j / N
            while ci < N - 1 and cums[ci] < u:
                ci += 1
            idx[j] = ci
        return idx
'''

# --- base PF エンジン(exp160 と同一) ---
BASE_ENGINE = r'''# ===== base PF(exp160 numba_grid = per-row momentum, 事後平均) =====
if NUMBA_OK:
    @njit(fastmath=False)
    def _pf_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, out_pred):
        np.random.seed(int(seed))
        base = last_tvt + last_Z
        pos = base + 2.0 * np.random.standard_normal(N)
        rate = ir + 0.01 * np.random.standard_normal(N)
        w = np.ones(N) / N; n = len(md_v); prev_MD = last_MD; log_lik = 0.0
        for i in range(n):
            dm = md_v[i] - prev_MD
            if dm < 1.0: dm = 1.0
            rate = MOM * rate + VN * np.random.standard_normal(N)
            pos = pos + rate * dm + PN * np.random.standard_normal(N)
            zi = z_v[i]; gri = gr_v[i]; ws = 0.0
            for j in range(N):
                tvt_j = pos[j] - zi
                if tvt_j < lo: tvt_j = lo
                elif tvt_j > hi: tvt_j = hi
                pos[j] = tvt_j + zi
                eg = _interp1(gg, tvt_j, vmin, step)
                d = (gri - eg) / gs; dd = d * d
                if dd > 600.0: dd = 600.0
                lk = np.exp(-0.5 * dd)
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
    def _base_ens(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, preds):
        liks = np.empty(Sd)
        for s in prange(Sd):
            liks[s] = _pf_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s], preds[s])
        return liks

def _base_numpy(S, Sd, N, gg, vmin, step):
    md_v, z_v, gr_v = S['md_v'], S['z_v'], S['gr_v']; tw_tvt, tw_gr = S['tw_tvt'], S['tw_gr']
    gs, lo, hi = S['gs'], S['lo'], S['hi']; n = len(md_v)
    preds = np.empty((Sd, n)); liks = np.empty(Sd); ss = np.random.SeedSequence(12345).generate_state(Sd)
    for s in range(Sd):
        rng = np.random.default_rng(int(ss[s]))
        pos = (S['last_tvt']+S['last_Z']) + 2.0*rng.standard_normal(N)
        rate = S['ir'] + 0.01*rng.standard_normal(N); w = np.ones(N)/N; prev = S['last_MD']; ll = 0.0
        for i in range(n):
            dm = max(md_v[i]-prev, 1.0)
            rate = MOM*rate + VN*rng.standard_normal(N); pos = pos + rate*dm + PN*rng.standard_normal(N)
            tvt_p = np.clip(pos-z_v[i], lo, hi); pos = tvt_p + z_v[i]
            eg = np.interp(tvt_p, tw_tvt, tw_gr); d = (gr_v[i]-eg)/gs
            lk = np.maximum(np.exp(-0.5*np.minimum(d**2, 600.)), 1e-300)
            ll += np.log(max(float((w*lk).sum()), 1e-300)); w = w*lk; wsum = w.sum()
            w = w/wsum if wsum > 0 else np.ones(N)/N
            if 1.0/(w**2).sum() < RESAMP*N:
                cum = np.cumsum(w); u0 = rng.uniform(0, 1.0/N)
                idx = np.clip(np.searchsorted(cum, u0+np.arange(N)/N), 0, N-1)
                pos = pos[idx]+RP*rng.standard_normal(N); rate = rate[idx]+RR*rng.standard_normal(N); w = np.ones(N)/N
            preds[s, i] = float(np.dot(w, pos-z_v[i])); prev = md_v[i]
        liks[s] = ll
    return preds, liks

def run_base_pf(S, n_seeds=N_SEEDS, n_particles=N_PART, scale=SCALE):
    gg, vmin, step = _build_grid(S['tw_tvt'], S['tw_gr']); Sd, N, n = n_seeds, n_particles, len(S['md_v'])
    if NUMBA_OK:
        seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64); preds = np.empty((Sd, n))
        liks = _base_ens(S['md_v'], S['z_v'], S['gr_v'], gg, vmin, step, S['gs'], S['last_tvt'], S['last_Z'],
                         S['last_MD'], S['ir'], S['lo'], S['hi'], N, Sd, seeds, preds)
    else:
        preds, liks = _base_numpy(S, Sd, N, gg, vmin, step)
    wts = np.exp((liks - liks.max())/scale); wts /= wts.sum()
    return (wts[:, None]*preds).sum(0)
'''

# --- C_segment_pf エンジン(exp212 = 区分線形セグメント, SMC+事後平均) ---
SEG_ENGINE = r'''# ===== C_segment_pf(exp212 = 区分線形セグメント, SMC + 事後平均 + Gaussian) =====
# base との唯一の差: dynamics を per-row momentum -> セグメント(pos,dip r,md_rem;
#   LogNormal長; 境界で r を persistence 再抽選; 境界間は r 凍結で直進)に変更。
if NUMBA_OK:
    @njit(fastmath=False)
    def _seg_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, mu_L, sig_L, sig_r, out_pred):
        np.random.seed(int(seed))
        base = last_tvt + last_Z
        pos = base + 2.0 * np.random.standard_normal(N)
        r = ir + 0.01 * np.random.standard_normal(N)
        md_rem = np.empty(N)
        for j in range(N):
            md_rem[j] = np.exp(mu_L + sig_L * np.random.standard_normal())
        w = np.ones(N) / N; n = len(md_v); prev_MD = last_MD; log_lik = 0.0
        for i in range(n):
            dm = md_v[i] - prev_MD
            if dm < 1.0: dm = 1.0
            zi = z_v[i]; gri = gr_v[i]; ws = 0.0
            for j in range(N):
                md_rem[j] -= dm
                if md_rem[j] <= 0.0:
                    r[j] = r[j] + sig_r * np.random.standard_normal()
                    md_rem[j] = np.exp(mu_L + sig_L * np.random.standard_normal())
                pos[j] = pos[j] + r[j] * dm
                tvt_j = pos[j] - zi
                if tvt_j < lo: tvt_j = lo
                elif tvt_j > hi: tvt_j = hi
                pos[j] = tvt_j + zi
                eg = _interp1(gg, tvt_j, vmin, step)
                d = (gri - eg) / gs; dd = d * d
                if dd > 600.0: dd = 600.0
                lk = np.exp(-0.5 * dd)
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
                posn = np.empty(N); rn = np.empty(N); remn = np.empty(N)
                rp = RP * np.random.standard_normal(N); rr = RR * np.random.standard_normal(N)
                for j in range(N):
                    posn[j] = pos[idx[j]] + rp[j]; rn[j] = r[idx[j]] + rr[j]; remn[j] = md_rem[idx[j]]
                pos = posn; r = rn; md_rem = remn
                for j in range(N): w[j] = 1.0 / N
            tv = 0.0
            for j in range(N): tv += w[j] * (pos[j] - zi)
            out_pred[i] = tv; prev_MD = md_v[i]
        return log_lik
    @njit(parallel=True, fastmath=False)
    def _seg_ens(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, mu_L, sig_L, sig_r, preds):
        liks = np.empty(Sd)
        for s in prange(Sd):
            liks[s] = _seg_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s], mu_L, sig_L, sig_r, preds[s])
        return liks

def _seg_numpy(S, Sd, N):
    md_v, z_v, gr_v = S['md_v'], S['z_v'], S['gr_v']; tw_tvt, tw_gr = S['tw_tvt'], S['tw_gr']
    gs, lo, hi = S['gs'], S['lo'], S['hi']; n = len(md_v)
    preds = np.empty((Sd, n)); liks = np.empty(Sd); ss = np.random.SeedSequence(12345).generate_state(Sd)
    for s in range(Sd):
        rng = np.random.default_rng(int(ss[s]))
        pos = (S['last_tvt']+S['last_Z']) + 2.0*rng.standard_normal(N)
        r = S['ir'] + 0.01*rng.standard_normal(N); md_rem = np.exp(MU_L + SIG_L*rng.standard_normal(N))
        w = np.ones(N)/N; prev = S['last_MD']; ll = 0.0
        for i in range(n):
            dm = max(md_v[i]-prev, 1.0); md_rem = md_rem - dm
            bd = md_rem <= 0.0
            if bd.any():
                r[bd] = r[bd] + SIG_R*rng.standard_normal(int(bd.sum()))
                md_rem[bd] = np.exp(MU_L + SIG_L*rng.standard_normal(int(bd.sum())))
            pos = pos + r*dm
            tvt_p = np.clip(pos-z_v[i], lo, hi); pos = tvt_p + z_v[i]
            eg = np.interp(tvt_p, tw_tvt, tw_gr); d = (gr_v[i]-eg)/gs
            lk = np.maximum(np.exp(-0.5*np.minimum(d**2, 600.)), 1e-300)
            ll += np.log(max(float((w*lk).sum()), 1e-300)); w = w*lk; wsum = w.sum()
            w = w/wsum if wsum > 0 else np.ones(N)/N
            if 1.0/(w**2).sum() < RESAMP*N:
                cum = np.cumsum(w); u0 = rng.uniform(0, 1.0/N)
                idx = np.clip(np.searchsorted(cum, u0+np.arange(N)/N), 0, N-1)
                pos = pos[idx]+RP*rng.standard_normal(N); r = r[idx]+RR*rng.standard_normal(N); md_rem = md_rem[idx]; w = np.ones(N)/N
            preds[s, i] = float(np.dot(w, pos-z_v[i])); prev = md_v[i]
        liks[s] = ll
    return preds, liks

def run_seg_pf(S, n_seeds=N_SEEDS, n_particles=N_PART, scale=SCALE):
    gg, vmin, step = _build_grid(S['tw_tvt'], S['tw_gr']); Sd, N, n = n_seeds, n_particles, len(S['md_v'])
    if NUMBA_OK:
        seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64); preds = np.empty((Sd, n))
        liks = _seg_ens(S['md_v'], S['z_v'], S['gr_v'], gg, vmin, step, S['gs'], S['last_tvt'], S['last_Z'],
                        S['last_MD'], S['ir'], S['lo'], S['hi'], N, Sd, seeds, MU_L, SIG_L, SIG_R, preds)
    else:
        preds, liks = _seg_numpy(S, Sd, N)
    wts = np.exp((liks - liks.max())/scale); wts /= wts.sum()
    return (wts[:, None]*preds).sum(0)
'''

WARMUP = r'''# ===== JIT 暖機 + サニティ(train 1井で prep->推論が通るか) =====
probe = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))[:1]
if not probe:
    probe = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))[:1]
bdir = TRAIN_DIR if glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')) else TEST_DIR
if probe:
    hw, tw = load_well(probe[0], bdir)
    S = prep_well(hw, tw)
    if S is not None:
        t0 = time.time(); _p = ENGINE_WARM(S); print(f'warmup井 {probe[0]}: n={S["n"]} 予測平均={float(np.mean(_p)):.2f}  {time.time()-t0:.1f}s (JIT込)')
'''

def SUB(engine_line):
    return r'''# ===== submission.csv 生成 (可視井=物理 / 隠し井=下記エンジン) =====
hw_files = sorted(glob.glob(os.path.join(TEST_DIR, '*__horizontal_well.csv')))
test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
sample = pd.read_csv(os.path.join(INPUT_DIR, 'sample_submission.csv'))
sample['well'] = sample['id'].str[:8]; sample['row_idx'] = sample['id'].str[9:].astype(int)
train_wids = set(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))

rows = []; t0 = time.time(); n_eng = 0; n_phys = 0
for wi, wid in enumerate(test_wells):
    hw_te, tw_te = load_well(wid, TEST_DIR); tvt_phys = None; tw_ref = tw_te
    if wid in train_wids:                          # 可視井(3井): 物理モデル(全提出で共通)
        try:
            hw_tr, tw_tr = load_well(wid, TRAIN_DIR)
            hw_te['TVT_input'] = hw_tr['TVT_input'].values
            tvt_phys = tvt_from_contacts(hw_tr, tw_tr); tw_ref = tw_tr
        except Exception:
            tvt_phys = None
    out_full = hw_te['TVT_input'].values.astype(float).copy()
    if tvt_phys is None:
        try:
            S = prep_well(hw_te, tw_ref)
            if S is not None:
                pred_ev = ''' + engine_line + r'''
                out_full[S['ev_index']] = pred_ev; n_eng += 1
            else:
                lk = hw_te['TVT_input'].dropna(); fill = float(lk.iloc[-1]) if len(lk) else 0.0
                out_full = hw_te['TVT_input'].fillna(fill).values.astype(float)
        except Exception as e:
            lk = hw_te['TVT_input'].dropna(); fill = float(lk.iloc[-1]) if len(lk) else 0.0
            out_full = hw_te['TVT_input'].fillna(fill).values.astype(float)
    else:
        n_phys += 1
    ws = sample[sample['well'] == wid]
    for _, row in ws.iterrows():
        ridx = int(row['row_idx'])
        tvt = float(tvt_phys.iloc[ridx]) if tvt_phys is not None else float(out_full[ridx])
        rows.append({'id': row['id'], 'tvt': tvt})
    if (wi + 1) % 20 == 0:
        print(f'  {wi+1}/{len(test_wells)} wells  {time.time()-t0:.0f}s  (engine={n_eng} phys={n_phys})')

sub = pd.DataFrame(rows); sub.to_csv('submission.csv', index=False)
print(f'\nDONE: {len(sub)} rows  engine井={n_eng} 物理井={n_phys}  {time.time()-t0:.0f}s  numba={NUMBA_OK}')
print(sub.head())
'''

def nb(cells):
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}

# ---------- (1) C_segment_pf 単体 ----------
MD_C = r'''# exp212 — C_segment_pf 単体 提出

我々PF([exp160])の**軌道モデルだけ**を per-row momentum → **区分線形セグメント**
(pos, per-length dip r, md_rem; LogNormal長; 境界で r を persistence 再抽選; 境界間は r 凍結で直進)
に替えたアーム。SMC + 事後平均 + Gaussian尤度 + 128seed は base と同一。
honest CV(773) standalone = **10.682**(base 10.7248 とほぼ同等), ρ(base)=0.85, blend gain −0.431。
発散尾の井を stiffening で救済([exp212] README)。**LB 提出で転移を確認する用**。

## アタッチが必要な外部データセット
| 種別 | 名称 / Kaggle 上の絶対パス | 必須/任意 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction/` (or `/kaggle/input/rogii-wellbore-geology-prediction/`) | **必須** |
| モデル/コード添付 | 不要(エンジンは本ノートにインライン) | — |

- **Accelerator: CPU**(numba `prange`、Kaggle 4コア)。GPU 不要。
- 出力: **`submission.csv`**(列 `id,tvt`)。実行 ≤ 9h(200隠し井 × PF、seed128/particle500 で数分〜十数分)。
- 可視井(train と重複する 3 井)は物理モデル(全提出で共通)、隠し井は C_segment_pf。
'''
c_cells = [("markdown", MD_C), ("code", CELL1), ("code", CELL_PREP),
           ("code", HELPERS + "\n" + SEG_ENGINE + "\nprint('C_segment_pf エンジン OK')\n"),
           ("code", WARMUP.replace("ENGINE_WARM", "run_seg_pf")),
           ("code", SUB("run_seg_pf(S)"))]
json.dump(nb(c_cells), open(os.path.join(HERE, "submission_exp212_C_segment_pf.ipynb"), "w"), ensure_ascii=False, indent=1)

# ---------- (2) base ⊕ C_segment_pf blend ----------
MD_B = r'''# exp212 — base PF ⊕ C_segment_pf blend 提出

隠し井を **base PF と C_segment_pf の凸ブレンド** `W_BASE*base + (1-W_BASE)*C` で予測。
`W_BASE=0.485` は honest CV(773) の 2-arm 最適重み(exp212 verify.json)。
honest CV blend gain = **−0.431**(base 10.7248 → 10.293, bootstrap CI [−0.70,−0.17], 空間block-HO 6/8改善)。
★注: 利得はほぼ発散尾 rescue(top15井=87%)で robust core ~−0.2、機序は exp201/203 の stiffening 再パラメータ化。
**LB 転移の確認用**(clean A/B)。

## アタッチが必要な外部データセット
| 種別 | 名称 / Kaggle 上の絶対パス | 必須/任意 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction/` (or `/kaggle/input/rogii-wellbore-geology-prediction/`) | **必須** |
| モデル/コード添付 | 不要(両エンジンをインライン) | — |

- **Accelerator: CPU**(numba `prange`、Kaggle 4コア)。GPU 不要。
- 出力: **`submission.csv`**。隠し井は base+C の 2 エンジンを両方回すため base 単体の約 2 倍時間。
- 可視井(3 井)は物理モデル(共通)。`W_BASE` はセル冒頭で変更可。
'''
CELL1_B = CELL1 + "\nW_BASE = 0.485   # base の重み(exp212 verify 最適 w*=0.485)。blend = W_BASE*base + (1-W_BASE)*C\n"
b_cells = [("markdown", MD_B), ("code", CELL1_B), ("code", CELL_PREP),
           ("code", HELPERS + "\n" + BASE_ENGINE + "\n" + SEG_ENGINE + "\nprint('base + C_segment_pf 両エンジン OK')\n"),
           ("code", WARMUP.replace("ENGINE_WARM(S)", "(W_BASE*run_base_pf(S) + (1-W_BASE)*run_seg_pf(S))")),
           ("code", SUB("W_BASE * run_base_pf(S) + (1.0 - W_BASE) * run_seg_pf(S)"))]
json.dump(nb(b_cells), open(os.path.join(HERE, "submission_exp212_blend_base_C.ipynb"), "w"), ensure_ascii=False, indent=1)

print("wrote submission_exp212_C_segment_pf.ipynb / submission_exp212_blend_base_C.ipynb")
