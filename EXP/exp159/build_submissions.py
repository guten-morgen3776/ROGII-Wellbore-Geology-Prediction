"""exp159 — 提出用 .ipynb を2本生成: (1) t8単体 (2) 3-way最適(base0.1/t5 0.3/t8 0.6)。
ベース=exp011 deployed ロジック(可視井=物理 / 隠し井=PFアンサンブル)。変えるのはPF尤度カーネルのみ。"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- 共通コード(cell1): IO + 物理モデル ----------
CELL_IO = r'''import os, glob, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')

def find_input_dir():
    cands = ['/kaggle/input/rogii-wellbore-geology-prediction',
             '/kaggle/input/competitions/rogii-wellbore-geology-prediction']
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        cands += [os.path.abspath(os.path.join(here, '..', '..', 'input'))]
    except NameError:
        pass
    cands += [os.path.join(os.getcwd(), 'input'),
              os.path.abspath(os.path.join(os.getcwd(), '..', '..', 'input'))]
    for c in cands:
        if os.path.isfile(os.path.join(c, 'sample_submission.csv')):
            print('INPUT_DIR=', c); return c
    hits = glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    if hits:
        d = os.path.dirname(hits[0]); print('Discovered INPUT_DIR=', d); return d
    raise FileNotFoundError('Cannot locate competition data')

def load_well(wid, base):
    hw = pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(base, f'{wid}__typewell.csv'))
    return hw, tw

def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
    tw_g = tw_tr.dropna(subset=['Geology'])
    ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    if np.isnan(ref_tvt):
        ref_col = tw_g['Geology'].iloc[0]
        ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()
    return ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset
'''

# ---------- 共通コード(cell2): PF(kernel可変) ----------
CELL_PF = r'''def run_particle_filter(hw, tw, n_particles=500, seed=42, kernel='gauss'):
    """exp011 と同一の PF。likelihood の kernel のみ可変:
       'gauss' = exp(-0.5*min(d^2,600))  (= 現状PF, exp011 bit一致)
       't5'/'t8' = Student-t (1+d^2/nu)^(-(nu+1)/2)  nu=5/8  (滑らかな重テール)"""
    nu = {'t3': 3.0, 't5': 5.0, 't8': 8.0}.get(kernel, None)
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
    pos = last_tvt + last_Z + 2.0 * rng.standard_normal(N)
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
        tvt_p = np.clip(pos - z_v[i], tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        if nu is not None:
            lk = (1.0 + d * d / nu) ** (-(nu + 1.0) / 2.0)
        else:
            lk = np.exp(-0.5 * np.minimum(d * d, 600.))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum()); log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w**2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev_MD = md_v[i]
    out_vals[list(ev.index)] = res
    return out_vals, log_lik

def run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=128, scale=5.0, kernel='gauss'):
    preds = []; liks = []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s, kernel=kernel)
        preds.append(p); liks.append(ll)
    liks = np.array(liks); weights = np.exp((liks - liks.max()) / scale); weights /= weights.sum()
    return (weights[:, None] * np.stack(preds, 0)).sum(0)
'''

# ---------- cell3: 予測ループ(変種ごとに PF_FN を差し替え) ----------
CELL_RUN_TMPL = r'''N_SEEDS = {nseeds}

def pf_predict(hw, tw):
    """{desc}"""
{pfbody}

def run_predictions(input_dir, verbose=True):
    train_dir = os.path.join(input_dir, 'train'); test_dir = os.path.join(input_dir, 'test')
    hw_files = sorted(glob.glob(os.path.join(test_dir, '*__horizontal_well.csv')))
    test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
    sample = pd.read_csv(os.path.join(input_dir, 'sample_submission.csv'))
    sample['well'] = sample['id'].str[:8]; sample['row_idx'] = sample['id'].str[9:].astype(int)
    train_wids = set(os.path.basename(f).split('__')[0]
                     for f in glob.glob(os.path.join(train_dir, '*__horizontal_well.csv')))
    rows = []
    for wid in test_wells:
        if verbose: print('Processing', wid, '...')
        hw_te, tw_te = load_well(wid, test_dir)
        tvt_phys = None; tw_tr = None
        if wid in train_wids:                                   # 可視井: 物理モデル(exp011と同一)
            try:
                hw_tr, tw_tr = load_well(wid, train_dir)
                hw_te['TVT_input'] = hw_tr['TVT_input'].values
                tvt_phys = tvt_from_contacts(hw_tr, tw_tr)
            except Exception as e:
                print('  phys failed:', e); tvt_phys = None
        try:                                                    # 隠し井: PF(尤度カーネル変種)
            tw_ref = tw_tr if tw_tr is not None else tw_te
            tvt_pf = pf_predict(hw_te, tw_ref)
        except Exception as e:
            print('  PF failed:', e)
            lk = hw_te['TVT_input'].dropna(); lv = float(lk.iloc[-1]) if len(lk) else 0.0
            tvt_pf = hw_te['TVT_input'].fillna(lv).values.astype(float)
        ws = sample[sample['well'] == wid]
        for _, row in ws.iterrows():
            ridx = int(row['row_idx'])
            v = float(tvt_phys.iloc[ridx]) if tvt_phys is not None else float(tvt_pf[ridx])
            rows.append({{'id': row['id'], 'tvt': v}})
    return pd.DataFrame(rows)

submission = run_predictions(find_input_dir())
submission.to_csv('submission.csv', index=False)
print('Done:', len(submission), 'rows'); print(submission.head())
'''

PFBODY_T8 = "    return run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=N_SEEDS, scale=5.0, kernel='t8')"
PFBODY_3WAY = (
    "    p_g = run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=N_SEEDS, scale=5.0, kernel='gauss')\n"
    "    p_5 = run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=N_SEEDS, scale=5.0, kernel='t5')\n"
    "    p_8 = run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=N_SEEDS, scale=5.0, kernel='t8')\n"
    "    return 0.10 * p_g + 0.30 * p_5 + 0.60 * p_8   # 3-way 最適 (exp159 honest CV)"
)

MD_T8 = """# ROGII Wellbore — 提出: PF尤度を **Student-t (ν=8)** に置換 (exp159)

**施策**: 現状PF(1点ガウス尤度)の kernel を Student-t(ν=8)に変更。発散井の救済を狙うロバスト化。
honest 773 CV: baseline 11.08 → **t8 10.73 (−0.36)**。ただし利得は thin-tail(発散井集中)で
易井は薄く悪化(+0.02)。**LB転移の有無を確認するための提出**。

## アタッチが必要な外部データセット
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/` (sample_submission.csv, train/, test/) | **必須**(コンペで自動マウント) |
| 外部モデル/コード | — | **不要**(本NBは自己完結, numpyのみ) |

- **Accelerator**: CPU(PFはnumpy, GPU不要)  ・ **出力**: `submission.csv`
- **seeds**: 128(deployed と同等, 実行時間も同等)
- 可視井=物理モデル / 隠し井=PF(t8) は exp011 deployed と同一ロジック(変更は尤度のみ)。
"""

MD_3WAY = """# ROGII Wellbore — 提出: PFカーネルの **3-way 凸ブレンド** (exp159)

**施策**: PF を 3カーネルで回し予測を凸ブレンド: **0.10·gauss + 0.30·t5 + 0.60·t8**。
honest 773 CV: baseline 11.08 → **3-way 10.74 (−0.27)**。凸ブレンドは誤差≤max(arm)で
破滅井を新生せず([[exp152]])、t8単体の downside を緩和。**LB転移の有無を確認するための提出**。

## アタッチが必要な外部データセット
| データ | Kaggle パス | 要否 |
|---|---|---|
| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/` (sample_submission.csv, train/, test/) | **必須**(コンペで自動マウント) |
| 外部モデル/コード | — | **不要**(本NBは自己完結, numpyのみ) |

- **Accelerator**: CPU  ・ **出力**: `submission.csv`
- **seeds**: 64(3カーネル分=単一128PFの約1.5倍の実行時間。9hr制限に余裕。honest CVも64seedで計測)
- 可視井=物理モデル / 隠し井=PF(3-wayブレンド) は exp011 deployed と同一ロジック(変更は尤度のみ)。
- ⚠ test規模が大きく9hrに近づく場合は N_SEEDS を 48 等へ下げて再実行。
"""

def make_nb(md, cells_code):
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True)}]
    for code in cells_code:
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                      'outputs': [], 'source': code.splitlines(keepends=True)})
    return {'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.11'}},
            'nbformat': 4, 'nbformat_minor': 5}

def build(name, md, nseeds, desc, pfbody):
    run = CELL_RUN_TMPL.format(nseeds=nseeds, desc=desc, pfbody=pfbody)
    nb = make_nb(md, [CELL_IO, CELL_PF, run])
    path = os.path.join(HERE, name)
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('wrote', path)

build('submission_t8_nb.ipynb', MD_T8, 128, "PF Student-t nu=8 lik-ensemble", PFBODY_T8)
build('submission_3way_nb.ipynb', MD_3WAY, 64, "PF 3-way blend 0.1 gauss + 0.3 t5 + 0.6 t8", PFBODY_3WAY)
