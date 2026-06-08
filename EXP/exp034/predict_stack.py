"""
ROGII Wellbore — exp034 本番: selector-PF(sp45) ⊥ offset-UK-k4 の global 線形ブレンド。

  pred_TVT = last_known + A·(selPF - last_known) + B·(UK - last_known)
  A=0.62727 (selector-PF 重み), B=0.70731 (offset-UK-k4 重み)   ← 773 train で fit(no-intercept LS)

exp019(raw-PF 11.08 ⊥ offset-plane 12.29 → 9.51)を「洗練版」に置換した後継:
  selector-PF(sp45, 10.59) ⊥ offset-UK-k4(10.64)→ **honest 773 CV 8.618(well=tw, gap 0 = リークなし堅牢)**。

★combiner 選定(EXP/exp034/stack.log):
  lin2(本ファイル)       well 8.6175 / tw 8.6179 / gap +0.0004  ← **本命(完全堅牢)**
  ridge+ / NNLS (周辺特徴込)  ~8.59           (lin2 比 −0.02 = ノイズ内, 周辺特徴は冗長)
  gated-per-well lam0.3     8.473 / 8.496 / gap +0.023  ← CV最良だが要 GBDT 同梱・微過学習
  GBDT per-point           9.0 / 9.27 / gap +0.26      ← ✗ 型井過学習(exp019 と同じ轍)
  → 周辺特徴(cloud_comb/beam/raw-PF)・regime handoff・per-point GBDT はいずれも lin2 を上回らない。
    2成分が既に直交十分・両者 tamed なので **固定2スカラが最も堅牢**。

⚠CV→LB 注意([[rogii-exp019-stack]] / docs/cv_lb_scores.md):
  selector-PF は重テールで CV悲観→LB楽観(単体 LB 8.78=favorable draw)、offset-UK は spatial CV楽観→LB悲観
  (単体 LB 12.0)。exp019 と同型の逆相殺で CV≈LB を期待するが magnitude は別。**8.618 を LB値として期待せず実提出で確認**。

selector-PF は sp45(初期spread 4.5, seed 64; rogii-ridge-sp45-proj.ipynb 準拠)。注: honest CV では
spread 3.0(10.368)が sp45(10.586)より良い → spread を 3.0 にすると blend CV も僅かに改善余地あり(未検証レバー)。
offset-UK は EXP/exp029(K=4, 残差バリオグラム+1次トレンド)。variogram は partA_variogram.json を本ファイルに焼込。
Kaggle(/kaggle/input)・ローカル(input/)両対応・単体動作(他ファイル import 無し)。
"""
import os, glob, warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# ===== global blend coefficients — fit on FULL 773 train (no-intercept LS) =====
GLOBAL_A = 0.62727   # selector-PF (sp45) deviation weight
GLOBAL_B = 0.70731   # offset-UK-k4 deviation weight
N_SEEDS = 64
PF_SPREAD = 4.5      # sp45
# ===============================================================================

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
# ---- offset-UK (exp029 K=4) ----
K = 4
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6
# 残差バリオグラム(train 全体から global fit; exp021/exp029 と同一, partA_variogram.json 焼込)
VGM = {
    "ANCC":  {"model": "exp", "c0": 62.889232, "c": 175.098117, "a": 2858.954402},
    "ASTNU": {"model": "exp", "c0": 65.978939, "c": 183.665447, "a": 2858.849222},
    "ASTNL": {"model": "exp", "c0": 63.259328, "c": 177.099509, "a": 2858.849222},
    "EGFDU": {"model": "exp", "c0": 62.444611, "c": 179.956077, "a": 3036.522381},
    "EGFDL": {"model": "exp", "c0": 61.662561, "c": 172.090096, "a": 2858.851041},
    "BUDA":  {"model": "exp", "c0": 62.650281, "c": 174.280426, "a": 2858.849222},
}

# ---- selector-PF (rogii-ridge-sp45-proj 隠れ井エンジン) ----
SELECTOR_N_EVAL_THRESHOLD = 4840.0
SELECTOR_Z_SPAN_THRESHOLDS = (136.73000000000016, 185.5133333333342)
SELECTOR_BIN_VARIANTS = {
    0: "pf_scale_5_hold_0.2", 1: "pf_scale_3_hold_0.15",
    2: "pf_scale_12_beam_0.2_hold_0.15", 3: "pf_scale_5_hold_0.15",
    4: "pf_scale_5_beam_0.05_hold_0.05", 5: "pf_scale_12_beam_0.2_hold_0.05",
}
SELECTOR_GLOBAL_VARIANT = "pf_scale_8_hold_0.2"
SELECTOR_SCALES = (3.0, 5.0, 8.0, 12.0)


def find_input_dir():
    cands = ['/kaggle/input/rogii-wellbore-geology-prediction',
             '/kaggle/input/competitions/rogii-wellbore-geology-prediction',
             os.path.join(ROOT, 'input'), os.path.join(os.getcwd(), 'input')]
    for c in cands:
        if os.path.isfile(os.path.join(c, 'sample_submission.csv')):
            print(f'INPUT_DIR={c}'); return c
    hits = glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    if hits:
        d = os.path.dirname(hits[0]); print(f'Discovered INPUT_DIR={d}'); return d
    raise FileNotFoundError('Cannot locate competition data')


def load_well(wid, base):
    hw = pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(base, f'{wid}__typewell.csv'))
    return hw, tw


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# 物理モデル(可視井) — 本物テストでは不発火(exp019/exp004 と同一)
# =============================================================================
def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
    tw_g = tw_tr.dropna(subset=['Geology'])
    ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    if np.isnan(ref_tvt):
        ref_col = tw_g['Geology'].iloc[0]
        ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()
    return ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset


# =============================================================================
# offset-UK-k4(exp029 と数値同一)
# =============================================================================
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p)); A[:n, :n] = G + ridge * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


def build_reference(files):
    recs, cX, cY, cW = [], [], [], []
    cF = {c: [] for c in FORMS}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def _cap_idx(idx_arr):
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


def predict_uk(df, w, ref, cloud, k=K, blend_l=BLEND_L):
    """offset-UK-k4 の 1井 (pred_full, anchor, kn_mask)。exp029 predict_well と同一。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, VGM[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


# =============================================================================
# selector-PF (sp45)
# =============================================================================
def run_particle_filter(hw, tw, n_particles=500, seed=42, spread=PF_SPREAD):
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0
    last = kn.iloc[-1]
    last_tvt = float(last['TVT_input']); last_Z = float(last['Z']); last_MD = float(last['MD'])
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    N = n_particles; rng = np.random.default_rng(seed)
    ls = last_tvt + last_Z
    pos = ls + spread * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    md_v = ev['MD'].values.astype(float); z_v = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev)); prev_MD = last_MD; log_lik = 0.0
    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]; tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.)); lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum()); log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev_MD = md_v[i]
    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_lik_ensemble_scales(hw, tw, scales=SELECTOR_SCALES, n_particles=500, n_seeds=N_SEEDS):
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p); liks.append(ll)
    pred_arr = np.stack(preds, 0); liks = np.array(liks); liks_n = liks - liks.max()
    out = {}
    for scale in scales:
        weights = np.exp(liks_n / float(scale)); weights /= weights.sum()
        out[f"pf_scale_{scale:g}"] = (weights[:, None] * pred_arr).sum(0)
    out["pf_mean"] = pred_arr.mean(0)
    return out


BEAM_CONFIGS = [
    (10, 20.0, 144.0, 2), (10, 8.0, 64.0, 2), (8, 35.0, 220.0, 1),
    (10, 14.0, 90.0, 5), (20, 4.0, 36.0, 3), (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2), (20, 30.0, 200.0, 2), (15, 10.0, 80.0, 4),
    (25, 6.0, 50.0, 3), (10, 40.0, 300.0, 1), (12, 18.0, 120.0, 5),
    (30, 8.0, 70.0, 2), (10, 50.0, 400.0, 0),
]


def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n = len(hgr); nt = len(tw_tvt)
    if n == 0:
        return np.array([last_tvt])
    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1)
        sgr = savgol_filter(hgr, win, min(2, win - 1))
    else:
        sgr = hgr.copy()
    si = int(np.argmin(np.abs(tw_tvt - last_tvt)))
    MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC = mc * np.array([2., 1., 0., 1., 2.])
    bidx = np.full(bs, si, dtype=np.int64); bcost = np.full(bs, np.inf); bcost[0] = 0.; bn = 1
    result = np.zeros(n)
    for step in range(n):
        gv = sgr[step]
        ni = bidx[:bn, None] + MOVES[None, :]; ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt)
        gr_e = (gv - tw_gr[ci])**2 / es
        tot = bcost[:bn, None] + gr_e + MC[None, :]; tot = np.where(valid, tot, np.inf)
        ni_f = ni.flatten(); tot_f = tot.flatten(); vf = valid.flatten()
        ni_f = ni_f[vf]; tot_f = tot_f[vf]
        order = np.argsort(tot_f); ni_s = ni_f[order]; tot_s = tot_f[order]
        _, first = np.unique(ni_s, return_index=True)
        ni_u = ni_s[first]; tot_u = tot_s[first]
        kept = min(bs, len(ni_u))
        top = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top = top[np.argsort(tot_u[top])]
        bidx[:kept] = ni_u[top]; bcost[:kept] = tot_u[top]
        if kept < bs:
            bidx[kept:] = bidx[kept - 1]; bcost[kept:] = np.inf
        bn = kept; result[step] = tw_tvt[bidx[0]]
    return result


def run_beam_ensemble(hw, tw):
    kn = hw[hw['TVT_input'].notna()]; ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy()
    last_tvt = float(kn.iloc[-1]['TVT_input'])
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)
    hgr = gr_all[ev.index]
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
    return SELECTOR_BIN_VARIANTS.get(code, SELECTOR_GLOBAL_VARIANT)


def apply_selector_variant(name, pf_by_scale, tvt_beam, last_known_tvt):
    parts = name.split('_'); scale = float(parts[2]); bw = 0.0; hw_ = 0.0
    if 'beam' in parts:
        bw = float(parts[parts.index('beam') + 1])
    if 'hold' in parts:
        hw_ = float(parts[parts.index('hold') + 1])
    base = pf_by_scale.get(f"pf_scale_{scale:g}", pf_by_scale["pf_scale_8"])
    pred = (1.0 - bw) * base + bw * tvt_beam
    return (1.0 - hw_) * pred + hw_ * last_known_tvt


def predict_selector(hw, tw):
    """selector-PF(sp45) の全行 pred を返す。"""
    last_known = float(hw[hw['TVT_input'].notna()].iloc[-1]['TVT_input'])
    pf_by_scale = run_pf_lik_ensemble_scales(hw, tw)
    beam_full = run_beam_ensemble(hw, tw)
    variant = selector_well_code(hw)
    return apply_selector_variant(variant, pf_by_scale, beam_full, last_known)


# =============================================================================
# blend
# =============================================================================
def stack_blend(hw, tw, wid, ref, cloud, a=GLOBAL_A, b=GLOBAL_B):
    ev = hw['TVT_input'].isna().values; kn = hw['TVT_input'].notna().values
    out = hw['TVT_input'].values.astype(float).copy()
    if ev.sum() == 0 or kn.sum() == 0:
        return out
    last_val = float(hw['TVT_input'].values[kn][-1])
    sel_full = predict_selector(hw, tw)
    uk_out = predict_uk(hw, wid, ref, cloud)
    if uk_out is None:
        uk_full = np.full(len(hw), last_val)
    else:
        uk_full = np.where(np.isfinite(uk_out[0]), uk_out[0], last_val)
    d_sel = sel_full - last_val
    d_uk = uk_full - last_val
    out[ev] = last_val + a * d_sel[ev] + b * d_uk[ev]
    return out


def run_predictions(input_dir, force_hidden=False, verbose=True):
    train_dir = os.path.join(input_dir, 'train'); test_dir = os.path.join(input_dir, 'test')
    train_files = sorted(glob.glob(os.path.join(train_dir, '*__horizontal_well.csv')))
    train_wids = set(os.path.basename(f).split('__')[0] for f in train_files)
    if verbose:
        print(f'building offset-UK reference from {len(train_files)} train wells ...', flush=True)
    ref, cloud = build_reference(train_files)

    test_files = sorted(glob.glob(os.path.join(test_dir, '*__horizontal_well.csv')))
    test_wells = [os.path.basename(f).split('__')[0] for f in test_files]
    sample = pd.read_csv(os.path.join(input_dir, 'sample_submission.csv'))
    sample['well'] = sample['id'].str[:8]; sample['row_idx'] = sample['id'].str[9:].astype(int)

    rows = []
    for wid in test_wells:
        if verbose:
            print(f'Processing {wid}...', flush=True)
        hw_te, tw_te = load_well(wid, test_dir)
        tvt_phys = None; tw_ref = tw_te
        if (not force_hidden) and wid in train_wids:        # 可視井=物理(本物テストは全隠れで不発火)
            try:
                hw_tr, tw_tr = load_well(wid, train_dir)
                hw_te['TVT_input'] = hw_tr['TVT_input'].values
                tvt_phys = tvt_from_contacts(hw_tr, tw_tr); tw_ref = tw_tr
            except Exception as e:
                if verbose:
                    print(f'  physical failed: {e}')
        try:
            tvt_stack = stack_blend(hw_te, tw_ref, wid, ref, cloud)
        except Exception as e:
            if verbose:
                print(f'  stack failed: {e}')
            lk = hw_te['TVT_input'].dropna()
            lv = float(lk.iloc[-1]) if len(lk) else 0.0
            tvt_stack = hw_te['TVT_input'].fillna(lv).values.astype(float)

        ws = sample[sample['well'] == wid]
        for _, row in ws.iterrows():
            ridx = int(row['row_idx'])
            val = float(tvt_phys.iloc[ridx]) if tvt_phys is not None else float(tvt_stack[ridx])
            rows.append({'id': row['id'], 'tvt': val})
    return pd.DataFrame(rows)


def main():
    input_dir = find_input_dir()
    sub = run_predictions(input_dir, force_hidden=False)
    sub.to_csv('submission.csv', index=False)
    print(f'\nDone: {len(sub)} rows'); print(sub.head())


if __name__ == '__main__':
    main()
