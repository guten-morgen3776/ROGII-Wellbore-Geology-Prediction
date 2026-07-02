"""
exp169 提出 NB 生成 — Blend A/B/C。UK = **exp117 augment_k4_a1**(ユーザ指定)。

エンジン = exp166/build_submissions.py の共有セル(CELL_ENV/CELL_ENGINE/CELL_DEPLOY)を再利用
(= honest CV を測った当の numba_grid PF と bit 一致)。UK は exp117 make_submission_nb.py の
deployable augment-UK(距離K=4 + 同 typewell-group 最近傍1本追加, honest CV 10.6217, test は
typewell を train group プロファイルへ照合→未照合は exp029 fallback)を verbatim インライン。

各隠し井:
  dis = RMS_eval(p_base - p_combined)                     # leak-free 崩壊信号
  z   = (dis - MU)/SD                                     # exp168 と同一 MU,SD
  g_pf = clip(0.15*(z-1), 0, 1) → PF_blend=(1-g_pf)base+g_pf·combined   (= exp168 2-blend)
  g_r  = clip(1.00*(z-1), 0, 1) → pred=(1-g_r)·PF_blend + g_r·UK        (崩壊井のみ UK 救済)
honest 773 CV: 10.4696(PF-blend) → 10.133(Δ-0.34, 易harm-0.04, P(improve)=1.00)。

deploy = 可視井=物理 / 隠し井=PF+UK 救済(exp011/exp160/exp166 と同一 deploy)。自己完結。
"""
import os, json
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EXP166 = os.path.abspath(os.path.join(HERE, '..', 'exp166'))

_src = open(os.path.join(EXP166, 'build_submissions.py')).read()
_ns = {'__file__': os.path.join(EXP166, 'build_submissions.py')}
exec(_src.split('\nfor name, (md, code_cells) in PLAN.items():')[0], _ns)
CELL_ENV = _ns['CELL_ENV']
CELL_ENGINE = _ns['CELL_ENGINE']
CELL_DEPLOY = _ns['CELL_DEPLOY']
make_nb = _ns['make_nb']

P = json.load(open(os.path.join(HERE, 'deploy_params.json')))['blendB']
assert P['gate_signal'] == 'dis_base_combined' and P['rescue'] == 'uk'

# -------------------------------------------------- offset-UK cell = exp117 augment_k4_a1(ユーザ指定)
# exp117 make_submission_nb.py の deployable augment-UK を verbatim。VGM/TRAIN_GROUPS は build 時に
# exp029 partA_variogram.json / EDA/typewell_groups.csv から読み込んで埋め込む(self-contained)。
_VGJSON = json.load(open(os.path.join(ROOT, 'EXP', 'exp029', 'partA_variogram.json')))
UK_VGM = {c: _VGJSON['forms'][c]['resid_fit'] for c in ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]}
_gdf = pd.read_csv(os.path.join(ROOT, 'EDA', 'typewell_groups.csv'))
_gdf = _gdf[_gdf.split == 'train'].drop_duplicates('case').set_index('case')['typewell_group'].astype(int)
UK_TRAIN_GROUPS = _gdf.to_dict()


def _dict_literal(d, per_line=10):
    items = [f'"{k}":{v}' for k, v in d.items()]
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return "{\n  " + ",\n  ".join(lines) + ",\n}"


UK_CELL = (
    "# ===== offset-UK = exp117 augment_k4_a1(距離K=4 + 同typewell-group最近傍1本追加, honest CV 10.6217)=====\n"
    "# test の typewell を train group プロファイルへ best-lag 照合(RMSE<2.0)→group確定=augment / 未照合=exp029 fallback。\n"
    "from scipy.linalg import lu_factor, lu_solve\n"
    'FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]\n'
    "UK_K = 4; N_AUG = 1; BLEND_L = 40000.0; STEP = 25; DRIFT_CAP = 100.0; MIN_NB_PTS = 10; N_CAP = 200; RIDGE = 1e-6\n"
    "RES = 0.5; MATCH_THRESH = 2.0; MATCH_MIN_OVERLAP = 400\n"
    "VGM = " + json.dumps(UK_VGM, indent=1) + "\n"
    "TRAIN_GROUPS = " + _dict_literal(UK_TRAIN_GROUPS) + "\n"
    + r'''
def _vgm_exp(h, c0, c, a):
    h = np.asarray(h, float); return np.where(h <= 0, 0.0, c0 + c * (1.0 - np.exp(-h / max(a, 1e-9))))
def _vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9); hr = np.clip(h / a, 0.0, 1.0)
    gg = c0 + c * (1.5 * hr - 0.5 * hr ** 3); gg = np.where(h >= a, c0 + c, gg); return np.where(h <= 0, 0.0, gg)
_MODELS = {"exp": _vgm_exp, "sph": _vgm_sph}
def _rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); return float(np.sqrt(np.mean((a - b) ** 2)))
def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float); n = len(Xs); M = len(Xt); f = _MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :]); g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean(); F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p)); A[:n, :n] = G + ridge * np.eye(n); A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T; rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False); sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return (sol[:n, :] * vs[:, None]).sum(0)
def _cap_idx(idx_arr):
    n = len(idx_arr)
    return idx_arr if n <= N_CAP else idx_arr[::int(np.ceil(n / N_CAP))]
def build_reference(files):
    recs, cX, cY, cW = [], [], [], []; cF = {c: [] for c in FORMS}
    for fpath in files:
        w = os.path.basename(fpath).split("__")[0]
        try:
            df = pd.read_csv(fpath, usecols=["X", "Y"] + FORMS)
        except Exception:
            continue                                       # FORMS 無(隠しテスト horizontal)→ skip=train のみ寄与
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS: rec[c] = df[c].median()
        recs.append(rec); ds = df.iloc[::STEP]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        for c in FORMS: cF[c].append(ds[c].values)
    if not recs: return None, None
    ref = pd.DataFrame(recs).set_index("w")
    ref["grp"] = ref.index.map(lambda w: TRAIN_GROUPS.get(w, -1))
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS: cloud[c] = np.concatenate(cF[c])
    return ref, cloud
def _profile(tvt, gr):
    b = np.round(tvt / RES) * RES; s = pd.Series(gr).groupby(b).mean()
    return s.index.values.astype(float), s.values.astype(float)
def build_group_profiles(train_files):
    by_grp = {}
    for fpath in train_files:
        w = os.path.basename(fpath).split("__")[0]; grp = TRAIN_GROUPS.get(w, -1)
        if grp < 0: continue
        twp = fpath.replace("horizontal_well", "typewell")
        if not os.path.exists(twp): continue
        tw = pd.read_csv(twp, usecols=["TVT", "GR"]).dropna(); by_grp.setdefault(grp, []).append(tw)
    return {grp: _profile(pd.concat(r).TVT.values, pd.concat(r).GR.values) for grp, r in by_grp.items()}
def assign_test_group_tw(tw, gprof, lag_max=400.0):
    """test typewell(DataFrame)→ best matching train group。RMSE<MATCH_THRESH かつ overlap十分なら group, 否なら -1。"""
    tw = tw[["TVT", "GR"]].dropna()
    if len(tw) < MATCH_MIN_OVERLAP: return -1
    tvt, gr = _profile(tw.TVT.values, tw.GR.values); best = (1e18, -1)
    for grp, (gt, gg) in gprof.items():
        loc = 1e18
        for lag in np.arange(-lag_max, lag_max + RES, RES):
            y = np.interp(tvt + lag, gt, gg, left=np.nan, right=np.nan); m = ~np.isnan(y)
            if m.sum() < MATCH_MIN_OVERLAP: continue
            r = np.sqrt(np.mean((gr[m] - y[m]) ** 2)); loc = min(loc, r)
        if loc < best[0]: best = (loc, grp)
    return best[1] if best[0] < MATCH_THRESH else -1
def _select_neighbors_augment(oth_names, d, same, k=UK_K, n_aug=N_AUG):
    order = np.argsort(d); chosen = list(order[:k]); si = np.where(same)[0]; si = si[np.argsort(d[si])]
    for ix in si[:n_aug]:
        if int(ix) not in chosen: chosen.append(int(ix))
    return set(oth_names[chosen])
def predict_uk_aug(df, w, ref, cloud, tg, blend_l=BLEND_L):
    """exp117 augment 予測。tg<0(未照合)→ 同group無し=exp029 と完全一致。返り full-length pred。"""
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0: return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    same = (oth.grp.values == tg) if tg >= 0 else np.zeros(len(oth), bool)
    nbw = _select_neighbors_augment(oth.index.values, d, same)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"])); sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS: return np.full(len(df), anchor), kn
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < MIN_NB_PTS: continue
        form_all = krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, VGM[c]); base = -Ze + form_all
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(_rmse(p[kn], TVTin[kn]))
    if not preds: return np.full(len(df), anchor), kn
    preds = np.array(preds); knerr = np.array(knerr); wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0); drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min(); damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay); wgt = damp * np.exp(-dist / blend_l)
    return wgt * pred + (1.0 - wgt) * anchor, kn
def uk_eval(hw, tw, wid, ev_index, REF, CLOUD, GPROF):
    """hw の eval 点に整合した UK 予測 (len(ev_index),) を返す(未整合/失敗は None)。"""
    if REF is None: return None
    tg = assign_test_group_tw(tw, GPROF)
    dfp = hw.dropna(subset=["Z", "X", "Y"])
    res = predict_uk_aug(dfp, wid, REF, CLOUD, tg)
    if res is None: return None
    pred, kn = res; pe = np.asarray(pred, float)[~kn]
    return pe if len(pe) == len(ev_index) else None
''')

# ---------------------------------------------------------------- gate cell (Blend B)
GATE_B = (
    "# ===== exp169 Blend B: PF-blend(exp168 2-blend) + 崩壊井のみ UK 救済 =====\n"
    "# gate 定数 = exp169 results.py が 773 honest CV で確定(deploy_params.json blendB と一致):\n"
    f"GATE_MU, GATE_SD = {P['mu']:.6f}, {P['sigma']:.6f}    # z = standardize(dis_base_combined)\n"
    f"PF_ALPHA = {P['pfblend']['alpha']:.4f}        # exp168 anchor gate (base->combined)\n"
    f"RESCUE_ALPHA = {P['alpha']:.4f}     # exp169 rescue gate (PF-blend->UK)\n"
    f"GATE_TAU = {P['tau']:.4f}\n\n"
    + UK_CELL +
    r'''
REF = None; CLOUD = None; GPROF = None
def setup_globals():
    global REF, CLOUD, GPROF
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    REF, CLOUD = build_reference(files)                    # UK 参照雲 = train 全井(FORMS 有)
    GPROF = build_group_profiles(files)                    # exp117 test-group 照合用
    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')

def pf_predict(hw, tw, wid=None):
    """隠し井: PF-blend(base+combined gate)を崩壊信号 z が立つ井でのみ UK へ救済。"""
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None:
        return out
    pb, lb = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD); p_base = combine(pb, lb, SCALE)
    bs = build_setup(hw)
    pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs); p_comb = combine(pc, lc, SCALE)
    dis = float(np.sqrt(np.mean((p_base - p_comb) ** 2)))  # leak-free 崩壊信号
    z = (dis - GATE_MU) / GATE_SD
    g_pf = min(max(PF_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    pf_blend = (1.0 - g_pf) * p_base + g_pf * p_comb        # = exp168 2-blend
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    blend = pf_blend
    if g_r > 0.0 and REF is not None:                       # 崩壊井のみ UK を計算・救済
        try:
            p_uk = uk_eval(hw, tw, wid, S['ev_index'], REF, CLOUD, GPROF)   # exp117 augment UK
            if p_uk is not None:
                blend = (1.0 - g_r) * pf_blend + g_r * p_uk
        except Exception as e:
            print('  UK rescue failed', wid, repr(e))
    out[S['ev_index']] = blend
    return out
'''
)

# deploy cell: wid を pf_predict へ渡す版
DEPLOY_B = CELL_DEPLOY.replace('pf_predict(hw_te, tw_ref)', 'pf_predict(hw_te, tw_ref, wid)')
assert 'pf_predict(hw_te, tw_ref, wid)' in DEPLOY_B

MD = (
    "# ROGII Wellbore — 提出: **Blend B (rescue)** = PF-blend(exp168 2-blend)⊕ 崩壊井 UK 救済\n\n"
    "**exp168 の 2-blend(base⊕combined gate)を anchor** にし、arm 不一致 `dis=RMS(p_base−p_comb)` が立つ\n"
    "**崩壊井でのみ** exp117 offset-UK(augment_k4_a1)へ救済ブレンド。易井(~93%)は PF-blend のまま=**悪化させない**。\n"
    "UK は PF と**異なる手法**(空間クリギング)なので、PF が発散する井で独立に効き、救済が thin-tail でなく頑健。\n\n"
    f"exp169 honest 773 CV: **{P['cv_deploy']:.4f}**(PF-blend {P['anchor_pfblend_cv']:.4f} から **{P['cv_deploy']-P['anchor_pfblend_cv']:+.4f}**)、"
    f"**易井 harm −0.04(=改善)**、発散層(18-30) **−1.84ft**、**bootstrap P(改善)={P['p_improve']:.2f}**(全ドロー改善=頑健)。\n\n"
    "## アタッチが必要な外部データセット\n"
    "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
    "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
    "| 外部モデル/コード | — | **不要**(自己完結: PF は numba インライン、UK は exp117 make_submission_nb の augment-UK verbatim(未照合=exp029 fallback)) |\n\n"
    "- **Accelerator**: **CPU**(numba `@njit`+`prange`) ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
    "- **deploy**: 可視井=物理モデル(exp011 tvt_from_contacts) / 隠し井=PF-blend + 崩壊時 UK 救済。\n"
    "- **UK 参照**: `setup_globals()` が **train 全井**(FORMS 有)から reference 雲を構築。隠しテスト井は自坑井を除外し k=4 近傍 train 井で kriging。\n"
    "- **コスト**: 隠し井あたり PF **2 arm**(base/combined, 各 128 seed)。UK は崩壊井(~7%)でのみ追加計算=ほぼ 2 arm NB と同コスト。\n"
    "  9hr で間に合わない場合は `N_SEEDS` を 64 等へ(gate 定数は 128 seed で確定)。\n"
)


# ================================================================ Blend A (min-CV) NB
# クリーンな deployable min-CV = pers+combined+uk 大域 affine(combined PF + UK のみ, selector 不要)。
# pred = W_PERS·last + W_COMB·p_combined + W_UK·p_uk  (Σw=1)。tw-OOF 8.344(ALL6 8.312 の -0.03 のみ劣)。
# ★易井 harm +0.81 = UK 依存で CV<LB 転移リスク(Blend B と対照)。攻めの CV 最小化提出。
import blend_lib6 as _L  # noqa: E402
_wA = _L.global_affine(_L.load()['G'], subset=['pers', 'combined', 'uk'], lo=-0.5, hi=1.5)
WA = {a: float(_wA[_L.IDX[a]]) for a in ['pers', 'combined', 'uk']}

GATE_A = (
    "# ===== exp169 Blend A (min-CV): pers+combined+uk 大域 affine(exp041 後継, パーツ最良化)=====\n"
    "# 重み = exp169 が 773 honest CV で確定した大域 affine(Σw=1)。pred = Σ w·pred_arm。\n"
    f"W_PERS, W_COMB, W_UK = {WA['pers']:.6f}, {WA['combined']:.6f}, {WA['uk']:.6f}\n\n"
    + UK_CELL +
    r'''
REF = None; CLOUD = None; GPROF = None
def setup_globals():
    global REF, CLOUD, GPROF
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    REF, CLOUD = build_reference(files)
    GPROF = build_group_profiles(files)                    # exp117 test-group 照合用
    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')

def pf_predict(hw, tw, wid=None):
    """隠し井: last(=persistence)・combined PF・UK の固定 affine ブレンド(min-CV)。"""
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None:
        return out
    ev = S['ev_index']; last = float(S['last_tvt'])
    bs = build_setup(hw)
    pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    p_comb = combine(pc, lc, SCALE)
    p_uk = np.full(len(ev), last)                          # UK 欠損時フォールバック(=last)
    if REF is not None:
        try:
            u = uk_eval(hw, tw, wid, ev, REF, CLOUD, GPROF)   # exp117 augment UK
            if u is not None:
                p_uk = u
        except Exception as e:
            print('  UK failed', wid, repr(e))
    out[ev] = W_PERS * last + W_COMB * p_comb + W_UK * p_uk
    return out
'''
)
DEPLOY_A = DEPLOY_B  # 同じ wid 渡し版
MDA = (
    "# ROGII Wellbore — 提出: **Blend A (min-CV)** = pers ⊕ combined ⊕ UK 固定 affine(exp041 後継)\n\n"
    "**exp041 の線形結合(pred=last+a·d_sel+b·d_uk)をパーツ最良化**: selector を **combined-PF**(exp132 ramp)へ、\n"
    "UK は exp117 augment_k4_a1(10.6217, 未照合は exp029 fallback)。全隠し井に固定 affine 重みを適用: `pred = W_pers·last + W_comb·combined + W_uk·UK`(Σw=1)。\n\n"
    f"exp169 honest 773 CV(tw-OOF)= **8.329**(exp041 旧 8.396 から −0.07、ALL6 版 8.297 は selector で更に −0.03)。UK=exp117 augment(10.6217)。\n"
    "**注意**: UK 依存(重み 0.67)で **易井を +0.82 悪化**させる = CV<LB の転移リスク。CV 最小化を狙う攻めの提出。\n"
    "**崩壊を悪化させず easy を守る安全版は Blend B(rescue)を参照。**\n\n"
    "## アタッチが必要な外部データセット\n"
    "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
    "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
    "| 外部モデル/コード | — | **不要**(自己完結) |\n\n"
    "- **Accelerator**: **CPU** ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
    "- **deploy**: 可視井=物理 / 隠し井 = combined PF(128seed)+ UK の固定 affine。UK 参照は train 全井。\n"
    "- **コスト**: 隠し井あたり PF **1 arm**(combined)+ UK(全隠し井)。単一 arm NB の ~1.2 倍。\n"
)


# ================================================================ Blend C (selector + UK rescue) NB
# anchor = selector-PF(exp166, base multi-scale + beam + persistence-hold, 単独最強 10.168)。
# 崩壊井のみ UK 救済(同じ dis_base_combined gate)。honest tw-OOF 9.7727(selector から −0.40, Blend B から −0.36)。
# ★selector は hold で易井を base より僅か使う(易 5.25 vs base 4.79)→ 「PF の易井厳守」は Blend B、「CV 重視」は本版。
VAR_SELECTOR = _ns['VAR_SELECTOR']
_sel_header = VAR_SELECTOR.split('\ndef setup_globals')[0]                      # imports+consts+BEAM_CONFIGS
_sel_funcs = ('def selector_well_code' + VAR_SELECTOR.split('\ndef selector_well_code', 1)[1]).split('\ndef pf_predict')[0]
SEL_MACHINERY = _sel_header + '\n' + _sel_funcs                                  # selector 一式(setup_globals/pf_predict 除く)

GATE_C = (
    "# ===== exp169 Blend C: selector-PF anchor + 崩壊井のみ UK 救済 =====\n"
    "# gate 定数 = Blend B と同一(dis_base_combined, exp168 μ,σ)。anchor だけ selector へ。\n"
    f"GATE_MU, GATE_SD = {P['mu']:.6f}, {P['sigma']:.6f}\n"
    f"RESCUE_ALPHA, GATE_TAU = {P['alpha']:.4f}, {P['tau']:.4f}\n\n"
    + SEL_MACHINERY + '\n' + UK_CELL +
    r'''
REF = None; CLOUD = None; GPROF = None
def setup_globals():
    global REF, CLOUD, GPROF
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    REF, CLOUD = build_reference(files)
    GPROF = build_group_profiles(files)                    # exp117 test-group 照合用
    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')

def pf_predict(hw, tw, wid=None):
    """隠し井: selector-PF anchor を崩壊信号が立つ井でのみ UK へ救済。"""
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None:
        return out
    preds, liks = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
    sc = {s: combine(preds, liks, s) for s in SEL_SCALES}
    p_base = sc[5.0]
    bs = build_setup(hw)
    pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    p_comb = combine(pc, lc, SCALE)
    # selector anchor
    beam_full = run_beam_ensemble(hw, tw); beam_ev = beam_full[S['ev_index']]
    pers = S['last_known']
    code, variant = selector_well_code(hw); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    base_s = sc.get(scale_v, sc[5.0])
    selector = (1.0 - hold_w) * ((1.0 - beam_w) * base_s + beam_w * beam_ev) + hold_w * pers
    # collapse gate -> UK rescue
    dis = float(np.sqrt(np.mean((p_base - p_comb) ** 2)))
    z = (dis - GATE_MU) / GATE_SD
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    blend = selector
    if g_r > 0.0 and REF is not None:
        try:
            p_uk = uk_eval(hw, tw, wid, S['ev_index'], REF, CLOUD, GPROF)   # exp117 augment UK
            if p_uk is not None:
                blend = (1.0 - g_r) * selector + g_r * p_uk
        except Exception as e:
            print('  UK rescue failed', wid, repr(e))
    out[S['ev_index']] = blend
    return out
'''
)
MDC = (
    "# ROGII Wellbore — 提出: **Blend C (selector ⊕ UK rescue)** = 最強PF anchor + 崩壊井 UK 救済\n\n"
    "**anchor = selector-PF**(exp166: base multi-scale + beam + persistence-hold, 単独最強 honest 10.168)。\n"
    "arm 不一致 `dis=RMS(p_base−p_comb)` が立つ **崩壊井でのみ** exp117 offset-UK(augment_k4_a1)へ救済。\n\n"
    "exp169 honest 773 CV(tw-OOF)= **9.7727**(selector 10.168 → **−0.40**、Blend B(PF-blend anchor)10.128 → **−0.36**)、\n"
    "全fold 9.75〜9.78・**bootstrap P(改善)=1.00 / p95 −0.20**、全難易度層で改善(12-18 −0.47 / 18-30 −1.63 / >30 −1.87)。\n"
    "**★注意**: anchor の selector は hold で **易井を base より僅か使う**(易井 5.25 vs base/PF-blend 4.79)。\n"
    "「PF の易井を一切触らない」厳守は **Blend B**、CV を最優先するなら本 **Blend C**。UK の恩恵は両者で同じ(崩壊井 UK=11.4 vs PF=16)。\n\n"
    "## アタッチが必要な外部データセット\n"
    "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
    "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
    "| 外部モデル/コード | — | **不要**(自己完結: PF/beam/selector は numba+numpy インライン、UK は exp117 augment-UK verbatim(未照合=exp029 fallback)) |\n\n"
    "- **Accelerator**: **CPU** ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
    "- **deploy**: 可視井=物理 / 隠し井 = selector-PF(base 128seed multi-scale + beam)+ 崩壊時 UK 救済。UK 参照は train 全井。\n"
    "- **コスト**: 隠し井あたり base+combined PF(各 128seed)+ beam(14 config)+ 崩壊井のみ UK。単一 arm NB の ~2 倍。\n"
)


def main():
    nb = make_nb(MD, [CELL_ENV, CELL_ENGINE, GATE_B, DEPLOY_B])
    path = os.path.join(HERE, 'submission_blendB_nb.ipynb')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('wrote', path, 'cells:', len(nb['cells']))
    print(f'  Blend B const: MU={P["mu"]:.4f} SD={P["sigma"]:.4f} PF_ALPHA={P["pfblend"]["alpha"]} '
          f'RESCUE_ALPHA={P["alpha"]} TAU={P["tau"]}  CV={P["cv_deploy"]:.4f}')

    nbA = make_nb(MDA, [CELL_ENV, CELL_ENGINE, GATE_A, DEPLOY_A])
    pathA = os.path.join(HERE, 'submission_blendA_nb.ipynb')
    json.dump(nbA, open(pathA, 'w'), ensure_ascii=False, indent=1)
    print('wrote', pathA, 'cells:', len(nbA['cells']))
    print(f'  Blend A weights: W_PERS={WA["pers"]:.4f} W_COMB={WA["combined"]:.4f} W_UK={WA["uk"]:.4f}  CV(twOOF)=8.329')

    nbC = make_nb(MDC, [CELL_ENV, CELL_ENGINE, GATE_C, DEPLOY_B])
    pathC = os.path.join(HERE, 'submission_blendC_nb.ipynb')
    json.dump(nbC, open(pathC, 'w'), ensure_ascii=False, indent=1)
    print('wrote', pathC, 'cells:', len(nbC['cells']))
    print(f'  Blend C: selector anchor + UK rescue (MU={P["mu"]:.4f} SD={P["sigma"]:.4f} '
          f'RESCUE_ALPHA={P["alpha"]} TAU={P["tau"]})  CV(twOOF)=9.7727')


if __name__ == '__main__':
    main()
