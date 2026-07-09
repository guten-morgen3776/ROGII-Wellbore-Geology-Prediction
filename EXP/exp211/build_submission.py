"""
exp211 提出 NB 生成 — exp169 Blend C の selector を「exp201 decorrelated blend を注入した
selector_decorr」に置き換えた版(= ユーザ仮説「selector の base を blend 版に」)。

= exp169 Blend C(selector anchor + 崩壊井 UK 救済)の engine に stiff PF(pn=PN_STIFF)を追加し、
  selector の base 成分を  (1-DECORR_R)*base + DECORR_R*stiff  に差し替えて anchor を作る。
  gate(崩壊信号 dis_base_combined → UK 救済)は Blend C と同一。

exp169 の shared cells(CELL_ENV/CELL_ENGINE/CELL_DEPLOY/UK_CELL/SEL_MACHINERY/gate 定数)を
そのまま再利用し、stiff PF セル(CELL_STIFF, exp201/pf_numba_pn と同一数式・NB 用 cache 無し)を挿入。

  EXP/exp008/.venv/bin/python EXP/exp211/build_submission.py
出力: submission_exp211_blendC_decorr_nb.ipynb
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EXP169 = os.path.join(ROOT, 'EXP', 'exp169')
sys.path.insert(0, EXP169)

# exp169 の提出ビルダ(module-level で shared cells / UK_CELL / SEL_MACHINERY / gate 定数 P を用意)
import build_submission as B169   # noqa: E402

CELL_ENV = B169.CELL_ENV
CELL_ENGINE = B169.CELL_ENGINE
DEPLOY_B = B169.DEPLOY_B          # wid を渡す deploy(Blend B/C 共通)
UK_CELL = B169.UK_CELL
SEL_MACHINERY = B169.SEL_MACHINERY
make_nb = B169.make_nb
P = B169.P                        # exp168/exp169 gate 定数(mu,sigma,alpha,tau)

# ---- exp211 ノブ(explore.py の 773 honest CV 最良で確定)----
PN_STIFF = 0.7      # stiff PF の process-noise 倍率(exp201 最良, corr≈0.88)
DECORR_R = 0.35     # selector 内 base の stiff 置換比(= exp201 の 0.65/0.35)。anchor & gate 共通
# gate 定数(773 honest で確定; per-fold OOF と fixed-μσ deploy が一致)
GATE_CONST = {
    'decorr': dict(mu=1.904763, sigma=3.259808),   # ★winner: dis_decorr_combined(base→decorr 置換の gate)
    'base':   dict(mu=P['mu'],  sigma=P['sigma']),  # 保守版: dis_base_combined(exp169 Blend C と同一 gate)
}
GATE_MODE = 'decorr'   # 'decorr'=winner(9.571) / 'base'=ユーザ仮説の最小変更版(9.727)


# ============================================================ CELL_STIFF: pn-scaled PF(per-seed)
CELL_STIFF = r'''# ===== stiff PF(exp201 pf_numba_pn と同一数式・process noise を pn_mult 倍, NB 用 cache 無し)=====
# base 変種のみ(kernel=0/ref=0/prop=0)。pn_mult=1.0 で engine の base と bit 一致(同 seed/grid)。
# selector と同じく per-seed を返し、per-well scale で combine → decorr blend を作れるようにする。
if NUMBA_OK:
    @njit(fastmath=False)
    def _interp1_s(gg, v, vmin, step):
        n = len(gg) - 1; t = (v - vmin) / step; i = int(t)
        if i < 0: return gg[0]
        if i >= n: return gg[n]
        f = t - i; return gg[i] * (1.0 - f) + gg[i + 1] * f

    @njit(fastmath=False)
    def _systematic_s(w, N, u0):
        idx = np.empty(N, np.int64); ci = 0; cums = np.cumsum(w)
        for j in range(N):
            u = u0 + j / N
            while ci < N - 1 and cums[ci] < u: ci += 1
            idx[j] = ci
        return idx

    @njit(fastmath=False)
    def _pf_once_pn(md_v, z_v, gr_v, gg, vmin, step,
                    gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, init_spread, out_pred,
                    mom, vn, pn, rp, rr, resamp):
        np.random.seed(int(seed))
        pos = last_tvt + last_Z + init_spread * np.random.standard_normal(N)
        rate = ir + 0.01 * np.random.standard_normal(N)
        w = np.ones(N) / N; n = len(md_v); prev_MD = last_MD; log_lik = 0.0
        for i in range(n):
            dm = md_v[i] - prev_MD
            if dm < 1.0: dm = 1.0
            rate = mom * rate + vn * np.random.standard_normal(N)
            pos = pos + rate * dm + pn * np.random.standard_normal(N)
            zi = z_v[i]; gri = gr_v[i]; ws = 0.0
            for j in range(N):
                tvt_j = pos[j] - zi
                if tvt_j < lo: tvt_j = lo
                elif tvt_j > hi: tvt_j = hi
                pos[j] = tvt_j + zi
                eg = _interp1_s(gg, tvt_j, vmin, step)
                d = (gri - eg) / gs
                dd = d * d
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
            if 1.0 / s2 < resamp * N:
                u0 = np.random.uniform(0.0, 1.0 / N); idx = _systematic_s(w, N, u0)
                posn = np.empty(N); raten = np.empty(N)
                rpj = rp * np.random.standard_normal(N); rrj = rr * np.random.standard_normal(N)
                for j in range(N):
                    posn[j] = pos[idx[j]] + rpj[j]; raten[j] = rate[idx[j]] + rrj[j]
                pos = posn; rate = raten
                for j in range(N): w[j] = 1.0 / N
            tv = 0.0
            for j in range(N): tv += w[j] * (pos[j] - zi)
            out_pred[i] = tv; prev_MD = md_v[i]
        return log_lik

    @njit(parallel=True, fastmath=False)
    def _ens_pn(md_v, z_v, gr_v, gg, vmin, step,
                gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, init_spread, preds,
                mom, vn, pn, rp, rr, resamp):
        liks = np.empty(Sd)
        for s in prange(Sd):
            liks[s] = _pf_once_pn(md_v, z_v, gr_v, gg, vmin, step,
                                  gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s], init_spread, preds[s],
                                  mom, vn, pn, rp, rr, resamp)
        return liks

def _pf_numpy_pn(S, seed, gg, vmin, step, init_spread, pn_mult):
    md_v, z_v, gr_v = S['md_v'], S['z_v'], S['gr_v']; lo, hi = S['lo'], S['hi']
    gs, last_tvt, last_Z, last_MD, ir = S['gs'], S['last_tvt'], S['last_Z'], S['last_MD'], S['ir']
    vn, pn, rp, rr = VN * pn_mult, PN * pn_mult, RP * pn_mult, RR * pn_mult
    N = N_PART; n = len(md_v); rng = np.random.default_rng(int(seed))
    pos = last_tvt + last_Z + init_spread * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    res = np.empty(n); prev = last_MD; ll = 0.0
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + vn * rng.standard_normal(N)
        pos = pos + rate * dm + pn * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo, hi); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, S['tw_tvt'], S['tw_gr'])
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d * d, 600.)), 1e-300)
        ll += np.log(max(float((w * lk).sum()), 1e-300)); w = w * lk; ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w ** 2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + rp * rng.standard_normal(N); rate = rate[idx] + rr * rng.standard_normal(N); w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev = md_v[i]
    return res, ll

def run_store_stiff(S, pn_mult, n_seeds=N_SEEDS, init_spread=SPREAD):
    """stiff PF の全 seed 予測(Sd,n)+log-lik(Sd,)。engine の run_store と同一 seed/grid。"""
    md_v, z_v, gr_v = S['md_v'], S['z_v'], S['gr_v']; n = len(md_v); Sd = n_seeds
    gg, vmin, step = _build_grid(S['tw_tvt'], S['tw_gr'])
    seeds = np.random.SeedSequence(ENTROPY).generate_state(Sd).astype(np.int64)
    preds = np.empty((Sd, n))
    if NUMBA_OK:
        liks = _ens_pn(md_v, z_v, gr_v, gg, vmin, step, S['gs'], S['last_tvt'], S['last_Z'],
                       S['last_MD'], S['ir'], S['lo'], S['hi'], N_PART, Sd, seeds, float(init_spread), preds,
                       MOM, VN * pn_mult, PN * pn_mult, RP * pn_mult, RR * pn_mult, RESAMP)
    else:
        liks = np.empty(Sd)
        for s in range(Sd):
            preds[s], liks[s] = _pf_numpy_pn(S, int(seeds[s]), gg, vmin, step, init_spread, pn_mult)
    return preds, liks
print('stiff PF (pn-scaled) ready')
'''


def gate_c_decorr(pn_stiff, decorr_r, gate_mode):
    gc = GATE_CONST[gate_mode]
    gate_desc = ('dis_decorr_combined(= base→decorr 置換の崩壊信号, ★winner)' if gate_mode == 'decorr'
                 else 'dis_base_combined(exp169 Blend C と同一)')
    return (
        "# ===== exp211 Blend C-decorr: selector_decorr(decorr blend を注入) anchor + 崩壊井 UK 救済 =====\n"
        "# selector の base 成分を (1-DECORR_R)*base + DECORR_R*stiff に差し替え(= exp201 decorrelated blend を注入)。\n"
        f"# gate 崩壊信号 = {gate_desc}\n"
        f"PN_STIFF = {pn_stiff}      # stiff PF の process-noise 倍率(exp201)\n"
        f"DECORR_R = {decorr_r}      # selector 内 base の stiff 置換比(exp201 0.65/0.35)\n"
        f"GATE_MODE = '{gate_mode}'   # 'decorr'=winner / 'base'=最小変更版\n"
        f"GATE_MU, GATE_SD = {gc['mu']:.6f}, {gc['sigma']:.6f}\n"
        f"RESCUE_ALPHA, GATE_TAU = {P['alpha']:.4f}, {P['tau']:.4f}\n\n"
        + SEL_MACHINERY + '\n' + UK_CELL +
        r'''
REF = None; CLOUD = None; GPROF = None
def setup_globals():
    global REF, CLOUD, GPROF
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    REF, CLOUD = build_reference(files)
    GPROF = build_group_profiles(files)
    print(f'  [UK] reference wells={0 if REF is None else len(REF)}  group profiles={0 if GPROF is None else len(GPROF)}')

def pf_predict(hw, tw, wid=None):
    """隠し井: selector_decorr(base→decorr blend)anchor を崩壊信号が立つ井でのみ UK へ救済。"""
    S = prep_well(hw, tw)
    out = hw['TVT_input'].values.astype(float).copy()
    if S is None:
        return out
    preds, liks = run_store(S, 'base', n_seeds=N_SEEDS, init_spread=SPREAD)
    sc = {s: combine(preds, liks, s) for s in SEL_SCALES}
    p_base = sc[5.0]
    preds_s, liks_s = run_store_stiff(S, PN_STIFF, n_seeds=N_SEEDS)          # stiff(pn0.7), same seeds
    sc_s = {s: combine(preds_s, liks_s, s) for s in SEL_SCALES}
    bs = build_setup(hw)
    pc, lc = run_store(S, 'combined', n_seeds=N_SEEDS, init_spread=SPREAD, build=bs)
    p_comb = combine(pc, lc, SCALE)
    beam_full = run_beam_ensemble(hw, tw); beam_ev = beam_full[S['ev_index']]
    pers = S['last_known']
    code, variant = selector_well_code(hw); scale_v, beam_w, hold_w = parse_selector_variant(variant)
    base_s = sc.get(scale_v, sc[5.0]); stiff_s = sc_s.get(scale_v, sc_s[5.0])
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s               # decorr blend at selector scale
    selector_decorr = (1.0 - hold_w) * ((1.0 - beam_w) * base_dc_s + beam_w * beam_ev) + hold_w * pers
    # collapse gate: decorr(base→decorr 置換, winner) or base(exp169 Blend C)。両方 leak-free。
    if GATE_MODE == 'decorr':
        p_decorr = (1.0 - DECORR_R) * p_base + DECORR_R * sc_s[5.0]          # decorr blend @ scale5
        dis = float(np.sqrt(np.mean((p_decorr - p_comb) ** 2)))
    else:
        dis = float(np.sqrt(np.mean((p_base - p_comb) ** 2)))
    z = (dis - GATE_MU) / GATE_SD
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    blend = selector_decorr
    if g_r > 0.0 and REF is not None:
        try:
            p_uk = uk_eval(hw, tw, wid, S['ev_index'], REF, CLOUD, GPROF)
            if p_uk is not None:
                blend = (1.0 - g_r) * selector_decorr + g_r * p_uk
        except Exception as e:
            print('  UK rescue failed', wid, repr(e))
    out[S['ev_index']] = blend
    return out
'''
    )


def md_cell(cv_str, pn_stiff, decorr_r, gate_mode):
    gate_line = ("gate(崩壊信号 `dis=RMS(p_decorr−p_comb)`, p_decorr=0.65·base+0.35·stiff → exp117 offset-UK 救済)も "
                 "base を decorr blend へ置換 = writeup『base sp45 を丸ごと置換』の忠実版(★winner)。"
                 if gate_mode == 'decorr' else
                 "gate(崩壊信号 `dis=RMS(p_base−p_comb)` → exp117 offset-UK 救済)は Blend C と同一(最小変更版)。")
    return (
        "# ROGII Wellbore — 提出: **exp211 Blend C-decorr** = selector に decorr blend を注入 ⊕ 崩壊井 UK 救済\n\n"
        "exp169 **Blend C**(selector-PF anchor + 崩壊井 UK 救済, honest 9.7727 / ★public LB 8.593 = 当チーム PF系最良)の\n"
        "**selector の base 成分**を、exp201 の **decorrelated PF blend**(base + process-noise を下げた stiff PF を\n"
        f"0.65/0.35, ★実 LB 8.604 で転移確認)に差し替えた anchor(= selector_decorr, DECORR_R={decorr_r}, PN_STIFF={pn_stiff})。\n"
        f"{gate_line}\n\n"
        f"{cv_str}\n\n"
        "## アタッチが必要な外部データセット\n"
        "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
        "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
        "| 外部モデル/コード | — | **不要**(自己完結: PF/stiff/beam/selector は numba+numpy インライン、UK は exp117 augment-UK verbatim) |\n\n"
        "- **Accelerator**: **CPU**(numba `@njit`+`prange`) ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
        "- **deploy**: 可視井=物理(exp011 tvt_from_contacts) / 隠し井 = selector_decorr(base+stiff PF 各128seed multi-scale + beam)+ 崩壊時 UK 救済。\n"
        "- **コスト**: 隠し井あたり PF **3 arm**(base+stiff+combined, 各128seed)+ beam + 崩壊井のみ UK。\n"
        "  exp169 Blend C(2 arm)+ stiff 1 arm ≈ 1.5x。exp201(2 arm)と同水準。9h 制限内(推定 ~2.5h)。\n"
        "  9h に不安なら `N_SEEDS` を 64 へ(gate 定数は 128 seed 確定)。\n"
    )


CV_STR = {
    'decorr': "exp211 honest 773 CV(tw-OOF)= **9.5710**(Blend C 9.7727 → **−0.202**、"
              "selector 10.168 → −0.60)。全難易度層で改善(12-18 −0.34 / >30 −1.60)、易井 harm 無し(5.21 vs 5.23)、"
              "**bootstrap P(改善)=1.00 / 95%CI[−0.33,−0.08]**(well/group 全 seed で下端も負=頑健, thin-tail でない)。",
    'base':   "exp211 honest 773 CV(tw-OOF)= **9.7273**(Blend C 9.7727 → **−0.045**)。gate は exp169 Blend C と同一で "
              "anchor(selector の base→decorr blend)だけ差し替えた最小変更版。gate も置換した winner は 9.571(GATE_MODE='decorr')。",
}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--pn', type=float, default=PN_STIFF)
    ap.add_argument('--r', type=float, default=DECORR_R)
    ap.add_argument('--gate', choices=['decorr', 'base'], default=GATE_MODE)
    args = ap.parse_args()

    md = md_cell(CV_STR[args.gate], args.pn, args.r, args.gate)
    nb = make_nb(md, [CELL_ENV, CELL_ENGINE, CELL_STIFF, gate_c_decorr(args.pn, args.r, args.gate), DEPLOY_B])
    path = os.path.join(HERE, 'submission_exp211_blendC_decorr_nb.ipynb')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    gc = GATE_CONST[args.gate]
    print('wrote', path, 'cells:', len(nb['cells']))
    print(f'  PN_STIFF={args.pn}  DECORR_R={args.r}  GATE_MODE={args.gate}  '
          f'gate MU={gc["mu"]:.4f} SD={gc["sigma"]:.4f}  RESCUE_ALPHA={P["alpha"]} TAU={P["tau"]}')


if __name__ == '__main__':
    main()
