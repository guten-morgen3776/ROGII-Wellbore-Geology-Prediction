"""
exp221 提出 NB 生成 — exp219 winner の崩壊井救済 UK → exp195(K16-spline+kNN)差替版。

= exp219(exp211 winner の anchor に cseg 混合 ⊕ 崩壊井 UK 救済, honest 9.3519 / ★public LB 8.098)の
  **救済アームだけ** UK(exp117 augment-UK, honest 10.6217)→ exp195(K16-spline+kernel kNN, honest 9.7766)に差替。
  anchor(0.65·selector_decorr + 0.35·cseg)/ gate(dis(decorr,combined))/ 発火 61 井 は **完全に不変**。

honest 773 CV(tw-OOF)= 9.2378(exp219 winner 9.3519 → −0.114, bootstrap P(改善)0.97-0.99・p95<0=thin-tail でない)。

exp219 の cells(CELL_ENV/CELL_ENGINE/CELL_STIFF/SEG_CELL)をそのまま再利用し、
deploy(pf_predict)の UK 部分を exact-string patch で exp195 に差替:
  ①UK_CELL(exp117 augment-UK machinery)→ K16_CELL(exp195 field/κ + k16_eval, 純 numpy 自己完結)
  ②setup_globals: build_reference/build_group_profiles → k16_build_field_kappa
  ③globals init / rescue 呼出: uk_eval(...) → k16_eval(hw, S['ev_index'])
gate・stiff・selector・cseg・anchor・PF は一切変更しない(=最小変更)。

  EXP/exp008/.venv/bin/python EXP/exp221/build_submission.py
出力: submission_exp221_exp195_rescue_nb.ipynb
"""
import os
import sys
import json
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))

# exp219/build_submission.py を一意名でロード(内部で B211→B169→B166 連鎖ロード)。
for p in ['EXP/exp169', 'EXP/exp211', 'EXP/exp219']:
    sys.path.insert(0, os.path.join(ROOT, p))
_spec = importlib.util.spec_from_file_location('b219_build_submission',
                                               os.path.join(ROOT, 'EXP', 'exp219', 'build_submission.py'))
B219 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B219)   # noqa: E402

CELL_ENV = B219.CELL_ENV
CELL_ENGINE = B219.CELL_ENGINE
CELL_STIFF = B219.CELL_STIFF
SEG_CELL = B219.SEG_CELL
DEPLOY_B = B219.DEPLOY_B
make_nb = B219.make_nb
P = B219.P
PN_STIFF = B219.PN_STIFF
DECORR_R = B219.DECORR_R
GATE_CONST = B219.GATE_CONST
UK_CELL = B219.B211.UK_CELL          # exp117 augment-UK machinery(差替対象)

# ---- exp221/exp219 ノブ(anchor は不変, 救済のみ差替)----
LAM_CSEG = B219.LAM_CSEG             # 0.35 (exp219 winner anchor 内 cseg 混合比)


# ============================================================ K16_CELL: exp195 救済アーム(自己完結, 純 numpy)
K16_CELL = r'''# ===== exp195 K16-spline + kernel-kNN + adaptive κ(崩壊井 救済アーム, self-contained, honest 9.7766)=====
# exp221: exp219 の UK 救済を exp195 に差替。field/κ を train 全井から global に構築(setup_globals)し、
# 崩壊井で k16_eval が anchor(=TVT_input[PS]) + cumsum(κ[bin][seg]·g) を eval 点に返す。純 numpy(numba 不要)。
# 元 NB: rogii-k16-spline-kernel-knn-adaptive-kappa(exp195 に honest 773 CV 移植, 完全 leak-free 検証済)。
K16_THETA0 = 118.4; K16_NSEG = 16; K16_KNN_K = 15; K16_KNN_H = 500.0; K16_GATE = 0.35
K16_FIELD_MIN_PROJ = 0.3
K16_KBINS = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
K16_REGIMES = [0.0, 1000.0, 1500.0, 2000.0]
K16_NBIN = len(K16_KBINS) - 1
K16_FIELD = None; K16_KAPPA = None

def k16_segment_geometry(X, Y, s, n):
    edges = np.linspace(0, n, K16_NSEG + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side='left'), 0, K16_NSEG - 1)
    mid = np.empty((K16_NSEG, 2)); proj = np.empty(K16_NSEG)
    for j in range(K16_NSEG):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        az = np.degrees(np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])) % 360
        mid[j] = ((X[f0] + X[f1]) / 2.0, (Y[f0] + Y[f1]) / 2.0)
        proj[j] = np.cos(np.radians(az - K16_THETA0))
    return segid, mid, proj

def k16_kernel_knn(field, own_wi, mid, min_dist=0.0):
    keep = field[:, 3] != own_wi
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    Dh = np.empty(K16_NSEG); dd = np.empty(K16_NSEG)
    for j in range(K16_NSEG):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        kk = min(K16_KNN_K, len(cand) - 1)
        sel = cand[np.argpartition(d2[cand], kk)[:K16_KNN_K]]
        w = np.exp(np.maximum(-d2[sel] / (2 * K16_KNN_H ** 2), -700))
        Dh[j] = np.sum(w * fD[sel]) / np.sum(w)
        dd[j] = np.sqrt(np.median(d2[sel]))
    return Dh, dd

def k16_load_train(fp):
    w = pd.read_csv(fp, usecols=['X', 'Y', 'Z', 'TVT', 'TVT_input'])
    X, Y, Z = w['X'].to_numpy(), w['Y'].to_numpy(), w['Z'].to_numpy()
    ti = w['TVT_input'].to_numpy(); s = int(np.where(np.isfinite(ti))[0].max())
    ndz = -np.diff(Z)[s:]; n = len(ndz)
    segid, mid, proj = k16_segment_geometry(X, Y, s, n)
    tvt = w['TVT'].to_numpy()
    return dict(ndz=ndz, n=n, segid=segid, mid=mid, proj=proj, wi=None, R0=tvt[s + 1:] - tvt[s])

def k16_fit_spline_c(wd):
    n = wd['n']; U = np.cumsum(wd['ndz']); t = np.arange(1, n + 1.0)
    edges = np.linspace(0, n, K16_NSEG + 1)
    phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K16_NSEG)])
    return np.linalg.lstsq(phi, wd['R0'] - U, rcond=None)[0]

def k16_solve_kappa(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]

def k16_build_field_kappa(files):
    train = []
    for i, fp in enumerate(files):
        try:
            wd = k16_load_train(fp)
        except Exception:
            continue
        wd['wi'] = i; wd['c'] = k16_fit_spline_c(wd); train.append(wd)
    field = np.array([(wd['mid'][j, 0], wd['mid'][j, 1], wd['c'][j] / wd['proj'][j], wd['wi'])
                      for wd in train for j in range(K16_NSEG)
                      if abs(wd['proj'][j]) > K16_FIELD_MIN_PROJ])
    A = np.zeros((K16_NBIN, K16_NBIN)); y = np.zeros(K16_NBIN)
    for R in K16_REGIMES:
        for wd in train:
            Dh, dd = k16_kernel_knn(field, wd['wi'], wd['mid'], min_dist=R)
            g = wd['ndz'] + (Dh * wd['proj'])[wd['segid']]
            g = np.where(np.abs(wd['proj'][wd['segid']]) < K16_GATE, 0.0, g)
            bstep = np.digitize(dd, K16_KBINS[1:-1])[wd['segid']]
            Gm = np.column_stack([np.cumsum(np.where(bstep == b, g, 0.0)) for b in range(K16_NBIN)])
            A += Gm.T @ Gm; y += Gm.T @ wd['R0']
    kappa = k16_solve_kappa(A, y)
    return field, kappa

def k16_eval(hw, ev_index):
    """崩壊井の exp195 予測を eval 点(ev_index)で返す。eval ゾーンが PS 直後の連続区間でなければ None(=救済せず anchor)。"""
    X = hw['X'].to_numpy(); Y = hw['Y'].to_numpy(); Z = hw['Z'].to_numpy(); ti = hw['TVT_input'].to_numpy()
    fin = np.where(np.isfinite(ti))[0]
    if len(fin) == 0:
        return None
    s = int(fin.max()); ndz = -np.diff(Z)[s:]; n = len(ndz)
    ev = np.asarray(ev_index)
    if n != len(ev) or int(ev[0]) != s + 1 or int(ev[-1]) != len(Z) - 1:
        return None                         # eval が s+1..end の連続でない → 整合しないので救済しない
    segid, mid, proj = k16_segment_geometry(X, Y, s, n)
    Dh, dd = k16_kernel_knn(K16_FIELD, -1, mid)
    g = ndz + (Dh * proj)[segid]
    g = np.where(np.abs(proj[segid]) < K16_GATE, 0.0, g)
    kstep = K16_KAPPA[np.digitize(dd, K16_KBINS[1:-1])][segid]
    return ti[s] + np.cumsum(kstep * g)     # rows s+1..end == ev_index(TVT_input isna)
print('exp195 K16-spline rescue arm ready')
'''


def deploy_cell_exp221(lam_cseg):
    """exp219 の deploy(anchor に cseg 混合 + 崩壊井 UK 救済)の UK を exp195 に exact-string 差替。"""
    cell = B219.deploy_cell_cseg(lam_cseg)

    # ① UK machinery → K16 machinery(exp195)
    assert UK_CELL in cell, 'UK_CELL not found in deploy cell'
    cell = cell.replace(UK_CELL, K16_CELL, 1)

    # ② globals init
    assert 'REF = None; CLOUD = None; GPROF = None' in cell
    cell = cell.replace('REF = None; CLOUD = None; GPROF = None',
                        '# exp195 救済 globals は K16_CELL 内で定義済(K16_FIELD/K16_KAPPA)', 1)

    # ③ setup_globals(UK 参照構築 → exp195 field/κ 構築)
    uk_setup = (
        "def setup_globals():\n"
        "    global REF, CLOUD, GPROF\n"
        "    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n"
        "    REF, CLOUD = build_reference(files)\n"
        "    GPROF = build_group_profiles(files)\n"
        "    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')\n"
    )
    k16_setup = (
        "def setup_globals():\n"
        "    global K16_FIELD, K16_KAPPA\n"
        "    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))\n"
        "    K16_FIELD, K16_KAPPA = k16_build_field_kappa(files)\n"
        "    print(f'  [exp195] field pts={0 if K16_FIELD is None else len(K16_FIELD)}  kappa={None if K16_KAPPA is None else np.round(K16_KAPPA, 3)}')\n"
    )
    assert uk_setup in cell, 'UK setup_globals block not found'
    cell = cell.replace(uk_setup, k16_setup, 1)

    # ④ rescue 呼出(uk_eval → k16_eval)
    uk_rescue = (
        "    blend = anchor\n"
        "    if g_r > 0.0 and REF is not None:\n"
        "        try:\n"
        "            p_uk = uk_eval(hw, tw, wid, S['ev_index'], REF, CLOUD, GPROF)\n"
        "            if p_uk is not None:\n"
        "                blend = (1.0 - g_r) * anchor + g_r * p_uk\n"
        "        except Exception as e:\n"
        "            print('  UK rescue failed', wid, repr(e))\n"
    )
    k16_rescue = (
        "    blend = anchor\n"
        "    if g_r > 0.0 and K16_FIELD is not None:                 # exp221: 崩壊井のみ exp195 で救済\n"
        "        try:\n"
        "            p_k16 = k16_eval(hw, S['ev_index'])\n"
        "            if p_k16 is not None:\n"
        "                blend = (1.0 - g_r) * anchor + g_r * p_k16\n"
        "        except Exception as e:\n"
        "            print('  exp195 rescue failed', wid, repr(e))\n"
    )
    assert uk_rescue in cell, 'UK rescue block not found'
    cell = cell.replace(uk_rescue, k16_rescue, 1)

    # docstring も更新(UK → exp195)
    cell = cell.replace('崩壊信号が立つ井でのみ UK へ救済', '崩壊信号が立つ井でのみ exp195(K16-spline)へ救済', 1)

    # 差替漏れチェック
    assert 'uk_eval' not in cell and 'build_reference' not in cell and 'build_group_profiles' not in cell, \
        'UK residue remains after patch'
    assert cell.count('k16_eval(hw, S[') == 1 and 'k16_build_field_kappa(files)' in cell, 'k16 wiring failed'
    return cell


def md_cell_exp221(lam_cseg):
    gc = GATE_CONST['decorr']
    return (
        "# ROGII Wellbore — 提出: **exp221** = exp219 winner の崩壊井救済 **UK → exp195(K16-spline+kNN)** 差替\n\n"
        "exp219(exp211 winner の anchor に C_segment_pf を混合 ⊕ 崩壊井 UK 救済, honest 9.3519 / ★public LB 8.098 = 当チーム PF系最良)の\n"
        f"**救済アームだけ** UK(exp117 augment-UK, honest 10.6217)→ **exp195**(K16-spline+kernel kNN+adaptive κ, honest **9.7766**)に差替。\n"
        f"**anchor**(`(1−{lam_cseg})·selector_decorr + {lam_cseg}·cseg`)・**gate**(`dis=RMS(p_decorr−p_comb)`)・**発火 61 井** は exp219 と**完全に同一**。\n\n"
        "exp221 honest 773 CV(tw-OOF)= **9.2378**(exp219 winner 9.3519 → **−0.114**、ハイパラ追加ゼロの clean swap)。\n"
        "機序 = 発火61井(崩壊井)での救済アーム精度 **exp195=10.32 < UK=12.39**(−2.07ft)。易井は gate 共通で**完全に不変**(悪化ゼロ)。\n"
        "bootstrap P(改善)=0.97-0.99 / **p95<0**(well/group)= thin-tail でない。層別 全帯改善(>30 −1.24ft)。\n\n"
        "## アタッチが必要な外部データセット\n"
        "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
        "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
        "| 外部モデル/コード | — | **不要**(自己完結: PF/stiff/cseg/beam/selector は numba+numpy インライン、救済 exp195 は純 numpy K16-spline) |\n\n"
        "- **Accelerator**: **CPU**(numba `@njit`+`prange`) ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
        "- **deploy**: 可視井=物理(exp011 tvt_from_contacts) / 隠し井 = `(1−λ)·selector_decorr + λ·cseg` anchor + 崩壊時 exp195 救済。\n"
        "- **exp195 救済**: `setup_globals()` が train 全井から K16-spline drift field + global κ を構築(~数秒)。崩壊井のみ k16_eval を計算。\n"
        "- **コスト**: 隠し井あたり PF **4 arm**(base+stiff+combined+cseg, 各128seed)+ beam + 崩壊井のみ exp195(kNN, UK より軽い)≈ exp219 同水準(~3h, 9h 内)。\n"
        f"- gate 定数(exp219/exp211 と同一): MU={gc['mu']:.6f} SD={gc['sigma']:.6f} α={P['alpha']} τ={P['tau']} / LAM_CSEG={lam_cseg}。\n"
        "- ⚠ exp195 は UK 族で standalone は public 罰(軸2 spatial-shift)だが**露出は同一 narrow 61 井**。判断軸 honest CV(=private 期待)では明確に改善。要 public LB 実測。\n"
    )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--lam', type=float, default=LAM_CSEG)
    args = ap.parse_args()
    md = md_cell_exp221(args.lam)
    nb = make_nb(md, [CELL_ENV, CELL_ENGINE, CELL_STIFF, SEG_CELL,
                      deploy_cell_exp221(args.lam), DEPLOY_B])
    path = os.path.join(HERE, 'submission_exp221_exp195_rescue_nb.ipynb')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('wrote', path, 'cells:', len(nb['cells']))
    print(f'  LAM_CSEG={args.lam}  PN_STIFF={PN_STIFF}  DECORR_R={DECORR_R}  GATE=decorr '
          f'MU={GATE_CONST["decorr"]["mu"]:.4f} SD={GATE_CONST["decorr"]["sigma"]:.4f}  救済=exp195(K16-spline)')


if __name__ == '__main__':
    main()
