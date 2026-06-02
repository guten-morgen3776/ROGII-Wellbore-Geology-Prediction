"""
ROGII Wellbore — exp019: persistence + PF + KNN-offset の honest スタック(本番, global ブレンド)。
★単体動作版: 他ファイルからの import 無し(PF=exp011/exp012, 物理, KNN=exp004 を逐語インライン)。

隠れ井(本物のテスト)の予測 = global 線形ブレンド(偏差空間):
    pred = last_val + A*(PF - last_val) + B*(KNN - last_val)
    A=0.595751 (PF重み), B=0.581141 (KNN重み)  ← 773 train で fit_global(十分統計の閉形式)。fold間で安定。

なぜブレンドか(EXP/exp019/README.md): PF(逐次GR状態空間)と KNN(近傍井の構造平面)は誤差が直交
(per-well rmse Spearman 0.16)。固定2スカラのブレンドだけで分散が落ち、773 honest CV:
    persistence 15.91 / PF 11.08 / KNN 12.29 / cloud-plane 9.98 -> ★ global blend 9.50(well/tw 一致, リークなし)。

⚠CV→LB 注意: KNN 成分は空間 CV 楽観(CV12.29→LB14.42)。9.50 は honest-CV としては本物だが LB へはそのまま乗らない
公算。必ず実提出で確認すること(docs/cv_lb_scores.md)。

PF は exp011/exp017 と数値同一。KNN は exp004 と数値同一。可視井は従来どおり物理モデル(本物テストは全隠れ=全ブレンド)。
Kaggle(/kaggle/input)でもローカル(repo の input/)でも単体で動く。
"""
import os, glob, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))

# ===== global blend coefficients — fit on FULL 773 train (sufficient-stats closed form) =====
GLOBAL_A = 0.595751   # PF deviation weight
GLOBAL_B = 0.581141   # KNN deviation weight
N_SEEDS = 128
# =============================================================================================

# ===== KNN offset-well hyperparameters (exp004 と同一) =====
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
K = 3              # 近傍オフセット井の数
BLEND_L = 40000.0  # flat へ戻すブレンド長(ft)
STEP = 25          # 点群ダウンサンプル間隔
DRIFT_CAP = 100.0  # アンカーからの予測ドリフト上限(ft)
MIN_NB_PTS = 10    # 平面フィットに必要な最小点数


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
# 物理モデル(可視井, exp012/exp004 と同一) — 本物テストでは不発火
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
# PF(exp011/exp012 と数値同一)
# =============================================================================
def run_particle_filter(hw, tw, n_particles=500, seed=42):
    """exp011 と数値同一の PF。(predictions_array, total_log_likelihood) を返す。"""
    tw_s   = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0

    last     = kn.iloc[-1]
    last_tvt = float(last['TVT_input']); last_Z = float(last['Z']); last_MD = float(last['MD'])

    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m  = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N = n_particles
    rng = np.random.default_rng(seed)
    ls   = last_tvt + last_Z
    pos  = ls + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w    = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float); z_v = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev)); prev_MD = last_MD; log_lik = 0.0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos  = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos   = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d  = (gr_v[i] - eg) / gs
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


def pf_ensemble(hw, tw, n_seeds=N_SEEDS):
    """exp011 と同一の 128-seed lik-ensemble の raw_pf を返す。"""
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=500, seed=s)
        preds.append(p); liks.append(ll)
    liks = np.array(liks); w = np.exp((liks - liks.max()) / 5.0); w /= w.sum()
    return (w[:, None] * np.stack(preds, 0)).sum(0)


# =============================================================================
# KNN offset-well 空間予測(exp004 と数値同一; reference は train から, self 除外)
# =============================================================================
def build_reference(files):
    """各坑井の median X,Y と、ダウンサンプルした地層点群を返す(train horizontal_well のみ)。"""
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]
        n = len(ds)
        cX.append(ds.X.values)
        cY.append(ds.Y.values)
        cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def predict_well(df, w, ref, cloud, k=K, blend_l=BLEND_L):
    """対象坑井 1本の (pred_full, anchor, kn_mask) を返す。使えない場合 None。"""
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None

    Xe = df.X.values
    Ye = df.Y.values
    Ze = df.Z.values
    TVTin = df.TVT_input.values

    aidx = np.where(kn)[0][-1]            # PS アンカー = 最後の既知 TVT_input
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")     # self は近傍集合から除外
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    nX = cloud["X"][mask]
    nY = cloud["Y"][mask]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    pw = np.exp(-np.hypot(nX - tx, nY - ty) / (np.hypot(nX - tx, nY - ty).std() + 1e-9))

    preds = []
    knerr = []
    for c in FORMS:
        fv = cloud[c][mask]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        A = np.c_[nX[m], nY[m], np.ones(m.sum())]
        sw = np.sqrt(pw[m])
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], fv[m] * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
        base = -Ze + form_all
        p = anchor + base - base[aidx]          # PS でアンカー
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))     # 既知ゾーン形状フィット品質

    if not preds:
        return np.full(len(df), anchor), anchor, kn

    preds = np.array(preds)
    knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0)
    wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)

    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift

    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


# =============================================================================
# スタック(global ブレンド)
# =============================================================================
def stack_blend(hw, tw, wid, ref, cloud, a=GLOBAL_A, b=GLOBAL_B):
    """隠れ井: pred = last_val + a*(PF-last_val) + b*(KNN-last_val)。eval帯のみ置換。"""
    ev = hw['TVT_input'].isna().values
    kn = hw['TVT_input'].notna().values
    out = hw['TVT_input'].values.astype(float).copy()
    if ev.sum() == 0 or kn.sum() == 0:
        return out
    last_val = float(hw['TVT_input'].values[kn][-1])
    raw_pf = pf_ensemble(hw, tw)
    knn_out = predict_well(hw, wid, ref, cloud)
    if knn_out is None:
        knn_full = np.full(len(hw), last_val)
    else:
        knn_full = np.where(np.isfinite(knn_out[0]), knn_out[0], last_val)
    d_pf = raw_pf - last_val
    d_knn = knn_full - last_val
    out[ev] = last_val + a * d_pf[ev] + b * d_knn[ev]
    return out


def run_predictions(input_dir, force_hidden=False, verbose=True):
    train_dir = os.path.join(input_dir, 'train'); test_dir = os.path.join(input_dir, 'test')
    train_files = sorted(glob.glob(os.path.join(train_dir, '*__horizontal_well.csv')))
    train_wids = set(os.path.basename(f).split('__')[0] for f in train_files)
    if verbose:
        print(f'building KNN offset reference from {len(train_files)} train wells ...', flush=True)
    ref, cloud = build_reference(train_files)

    test_files = sorted(glob.glob(os.path.join(test_dir, '*__horizontal_well.csv')))
    test_wells = [os.path.basename(f).split('__')[0] for f in test_files]
    sample = pd.read_csv(os.path.join(input_dir, 'sample_submission.csv'))
    sample['well'] = sample['id'].str[:8]; sample['row_idx'] = sample['id'].str[9:].astype(int)

    rows = []
    for wid in test_wells:
        if verbose: print(f'Processing {wid}...')
        hw_te, tw_te = load_well(wid, test_dir)
        tvt_phys = None; tw_ref_pf = tw_te
        if (not force_hidden) and wid in train_wids:        # 可視井 = 物理(本物テストは全隠れで不発火)
            try:
                hw_tr, tw_tr = load_well(wid, train_dir)
                hw_te['TVT_input'] = hw_tr['TVT_input'].values
                tvt_phys = tvt_from_contacts(hw_tr, tw_tr); tw_ref_pf = tw_tr
            except Exception as e:
                if verbose: print(f'  physical failed: {e}')
        try:
            tvt_stack = stack_blend(hw_te, tw_ref_pf, wid, ref, cloud)
            if verbose: print('  stack (PF+KNN blend) OK')
        except Exception as e:
            if verbose: print(f'  stack failed: {e}')
            last_known = hw_te['TVT_input'].dropna()
            lv = float(last_known.iloc[-1]) if len(last_known) else 0.0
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
