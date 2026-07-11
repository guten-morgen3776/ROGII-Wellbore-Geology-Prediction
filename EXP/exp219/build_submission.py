"""
exp219 提出 NB 生成 — exp211 winner の anchor に C_segment_pf(cseg)を LAM_CSEG 混ぜた版。

= exp211 Blend C-decorr(selector_decorr anchor + 崩壊井 UK 救済, honest 9.5710 / ★public LB 8.271)の
  anchor を  **(1-LAM_CSEG)*selector_decorr + LAM_CSEG*cseg**  に差し替え。
  cseg = exp212 C_segment_pf(区分線形セグメント SMC, mean scale5, arm8)= 別クラス脱相関 PF アーム。
  gate(崩壊信号 dis(decorr,combined) → UK 救済)は exp211 winner と **完全に同一**(=narrow UK, LB 安全パターン)。

honest 773 CV(tw-OOF)= 9.3519(exp211 winner 9.5710 → −0.219, 全 fold で頑健, bootstrap p95<0)。

exp211 の cells(CELL_ENV/CELL_ENGINE/CELL_STIFF)をそのまま再利用し、SEG_CELL(exp212 seg engine,
NB 用 cache 無し・自己完結)を挿入。deploy(pf_predict)は exp211 の gate_c_decorr を patch して
anchor に cseg を混ぜる。gate・UK 救済・stiff・selector は一切変更しない(=最小変更)。

  EXP/exp008/.venv/bin/python EXP/exp219/build_submission.py
出力: submission_exp219_cseg_anchor_nb.ipynb
"""
import os
import sys
import json
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EXP211 = os.path.join(ROOT, 'EXP', 'exp211')

# exp211/build_submission.py を **一意なモジュール名**でロード(全 exp が build_submission.py なので
# そのまま import すると exp211 内部の `import build_submission as B169` が自分自身に解決して循環する)。
# exp211 が exp169/exp166 を連鎖ロードできるよう EXP211/EXP169 を path に載せてから exec する。
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp169'))
sys.path.insert(0, EXP211)
_spec = importlib.util.spec_from_file_location('b211_build_submission',
                                               os.path.join(EXP211, 'build_submission.py'))
B211 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B211)   # noqa: E402

CELL_ENV = B211.CELL_ENV
CELL_ENGINE = B211.CELL_ENGINE
CELL_STIFF = B211.CELL_STIFF
DEPLOY_B = B211.DEPLOY_B     # 未使用(pf_predict を patch 版に置換するため)
make_nb = B211.make_nb
P = B211.P
PN_STIFF = B211.PN_STIFF     # 0.7
DECORR_R = B211.DECORR_R     # 0.35
GATE_CONST = B211.GATE_CONST

# ---- exp219 ノブ(explore/explore2 の 773 honest CV 最良で確定)----
LAM_CSEG = 0.35              # anchor 内 cseg 混合比(plateau 0.325-0.40, 中心 0.35)
GATE_MODE = 'decorr'        # exp211 winner と同一 gate(dis(decorr,combined))


# ============================================================ SEG_CELL: C_segment_pf(自己完結, cache 無し)
SEG_CELL = r'''# ===== C_segment_pf(exp212 軸C, 区分線形セグメント SMC + 事後平均 + Gaussian, NB 用 cache 無し)=====
# base との唯一の差 = dynamics(per-row momentum -> セグメント: pos,dip r,md_rem; LogNormal長;
#   境界で r を persistence 再抽選, 境界間は r 凍結で直進)。emission/resample/readout は base と同一。
# 自己完結(_interp1_seg/_systematic_seg を自前定義)。seed=SeedSequence(12345), 500粒子, scale5 mean = exp212 忠実。
import math as _math
MU_L, SIG_L, SIG_R = _math.log(40.0), 0.6, 0.01
if NUMBA_OK:
    @njit(fastmath=False)
    def _interp1_seg(gg, v, vmin, step):
        n = len(gg) - 1; t = (v - vmin) / step; i = int(t)
        if i < 0: return gg[0]
        if i >= n: return gg[n]
        f = t - i; return gg[i] * (1.0 - f) + gg[i + 1] * f

    @njit(fastmath=False)
    def _systematic_seg(w, N, u0):
        idx = np.empty(N, np.int64); ci = 0; cums = np.cumsum(w)
        for j in range(N):
            u = u0 + j / N
            while ci < N - 1 and cums[ci] < u: ci += 1
            idx[j] = ci
        return idx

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
                eg = _interp1_seg(gg, tvt_j, vmin, step)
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
                u0 = np.random.uniform(0.0, 1.0 / N); idx = _systematic_seg(w, N, u0)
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
        pos = (S['last_tvt'] + S['last_Z']) + 2.0 * rng.standard_normal(N)
        r = S['ir'] + 0.01 * rng.standard_normal(N); md_rem = np.exp(MU_L + SIG_L * rng.standard_normal(N))
        w = np.ones(N) / N; prev = S['last_MD']; ll = 0.0
        for i in range(n):
            dm = max(md_v[i] - prev, 1.0); md_rem = md_rem - dm
            bd = md_rem <= 0.0
            if bd.any():
                r[bd] = r[bd] + SIG_R * rng.standard_normal(int(bd.sum()))
                md_rem[bd] = np.exp(MU_L + SIG_L * rng.standard_normal(int(bd.sum())))
            pos = pos + r * dm
            tvt_p = np.clip(pos - z_v[i], lo, hi); pos = tvt_p + z_v[i]
            eg = np.interp(tvt_p, tw_tvt, tw_gr); d = (gr_v[i] - eg) / gs
            lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.)), 1e-300)
            ll += np.log(max(float((w * lk).sum()), 1e-300)); w = w * lk; wsum = w.sum()
            w = w / wsum if wsum > 0 else np.ones(N) / N
            if 1.0 / (w**2).sum() < RESAMP * N:
                cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N); r = r[idx] + RR * rng.standard_normal(N); md_rem = md_rem[idx]; w = np.ones(N) / N
            preds[s, i] = float(np.dot(w, pos - z_v[i])); prev = md_v[i]
        liks[s] = ll
    return preds, liks

def run_seg_pf(S, n_seeds=N_SEEDS, n_particles=N_PART, scale=SCALE):
    """C_segment_pf の lik 加重 mean(scale5)= exp212 canonical / build_gram9 arm8 と bit 一致。"""
    gg, vmin, step = _build_grid(S['tw_tvt'], S['tw_gr']); Sd, N, n = n_seeds, n_particles, len(S['md_v'])
    if NUMBA_OK:
        seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64); preds = np.empty((Sd, n))
        liks = _seg_ens(S['md_v'], S['z_v'], S['gr_v'], gg, vmin, step, S['gs'], S['last_tvt'], S['last_Z'],
                        S['last_MD'], S['ir'], S['lo'], S['hi'], N, Sd, seeds, MU_L, SIG_L, SIG_R, preds)
    else:
        preds, liks = _seg_numpy(S, Sd, N)
    wts = np.exp((liks - liks.max()) / scale); wts /= wts.sum()
    return (wts[:, None] * preds).sum(0)
print('C_segment_pf (cseg) ready')
'''


def deploy_cell_cseg(lam_cseg):
    """exp211 winner の deploy(gate_c_decorr 'decorr')を patch: anchor に cseg を LAM_CSEG 混ぜる。"""
    cell = B211.gate_c_decorr(PN_STIFF, DECORR_R, 'decorr')
    # LAM_CSEG 定義を先頭付近(PN_STIFF 行の直後)に注入
    anchor_hdr = f"PN_STIFF = {PN_STIFF}"
    assert anchor_hdr in cell, 'PN_STIFF header not found for patch'
    cell = cell.replace(anchor_hdr, f"LAM_CSEG = {lam_cseg}   # anchor 内 cseg 混合比(exp219 winner)\n{anchor_hdr}", 1)
    # pf_predict: selector_decorr 計算直後に cseg を混ぜて anchor を作る
    src = "    selector_decorr = (1.0 - hold_w) * ((1.0 - beam_w) * base_dc_s + beam_w * beam_ev) + hold_w * pers\n"
    assert src in cell, 'selector_decorr line not found for patch'
    ins = (src +
           "    # exp219: 別クラス脱相関 PF(C_segment_pf)を anchor に混ぜて分散削減(gate/UK は不変)\n"
           "    cseg = run_seg_pf(S)                                    # arm8: raw segment PF, mean scale5\n"
           "    anchor = (1.0 - LAM_CSEG) * selector_decorr + LAM_CSEG * cseg\n")
    cell = cell.replace(src, ins, 1)
    # blend の起点と UK 救済を anchor 基準に置換
    cell = cell.replace("    blend = selector_decorr\n", "    blend = anchor\n", 1)
    cell = cell.replace("blend = (1.0 - g_r) * selector_decorr + g_r * p_uk",
                        "blend = (1.0 - g_r) * anchor + g_r * p_uk", 1)
    assert cell.count("run_seg_pf(S)") == 1 and "anchor =" in cell, 'patch failed'
    return cell


def md_cell(lam_cseg):
    gc = GATE_CONST['decorr']
    return (
        "# ROGII Wellbore — 提出: **exp219** = exp211 winner の anchor に C_segment_pf を混合 ⊕ 崩壊井 UK 救済\n\n"
        "exp211 **Blend C-decorr**(selector_decorr anchor + 崩壊井 UK 救済, honest 9.5710 / ★public LB 8.271 = 当チーム PF系最良)の\n"
        f"**anchor** を `(1−{lam_cseg})·selector_decorr + {lam_cseg}·cseg` に差し替え。cseg = exp212 **C_segment_pf**\n"
        "(区分線形セグメント SMC, base⊕C blend が LB 8.562 の別クラス脱相関 PF アーム)。\n"
        "gate(崩壊信号 `dis=RMS(p_decorr−p_comb)` → exp117 offset-UK 救済)は exp211 winner と**完全に同一**(narrow UK=LB安全)。\n\n"
        "exp219 honest 773 CV(tw-OOF)= **9.3519**(exp211 winner 9.5710 → **−0.219**、Blend C 9.7727 → −0.42)。\n"
        "全 fold(tw/well/bank)で頑健、bootstrap P(改善)=1.00 / **p95<0**(well/group)= thin-tail でない。\n"
        "**cseg 固有の利得**(stiff だけ増やしても改善せず, matched-control で確認)。\n\n"
        "## アタッチが必要な外部データセット\n"
        "| データ | Kaggle パス | 要否 |\n|---|---|---|\n"
        "| コンペデータ本体 | `/kaggle/input/rogii-wellbore-geology-prediction/`(sample_submission.csv, train/, test/) | **必須**(自動マウント) |\n"
        "| 外部モデル/コード | — | **不要**(自己完結: PF/stiff/cseg/beam/selector は numba+numpy インライン、UK は exp117 augment-UK verbatim) |\n\n"
        "- **Accelerator**: **CPU**(numba `@njit`+`prange`) ・ **Internet**: Off 可 ・ **出力**: `submission.csv`\n"
        "- **deploy**: 可視井=物理(exp011 tvt_from_contacts) / 隠し井 = `(1−λ)·selector_decorr + λ·cseg` anchor + 崩壊時 UK 救済。\n"
        "- **コスト**: 隠し井あたり PF **4 arm**(base+stiff+combined+cseg, 各128seed)+ beam + 崩壊井のみ UK。\n"
        "  exp211(3 arm)+ cseg 1 arm ≈ 1.33x。9h 制限内(推定 ~3h)。9h に不安なら `N_SEEDS` を 64 へ(gate 定数は 128 seed 確定)。\n"
        f"- gate 定数(exp211 と同一): MU={gc['mu']:.6f} SD={gc['sigma']:.6f} α={P['alpha']} τ={P['tau']}。\n"
    )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--lam', type=float, default=LAM_CSEG)
    args = ap.parse_args()
    md = md_cell(args.lam)
    # cells: env / engine / stiff / seg(cseg) / pf_predict(cseg anchor) / DEPLOY_B(driver: setup_globals+submission)
    nb = make_nb(md, [CELL_ENV, CELL_ENGINE, CELL_STIFF, SEG_CELL, deploy_cell_cseg(args.lam), DEPLOY_B])
    path = os.path.join(HERE, 'submission_exp219_cseg_anchor_nb.ipynb')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('wrote', path, 'cells:', len(nb['cells']))
    print(f'  LAM_CSEG={args.lam}  PN_STIFF={PN_STIFF}  DECORR_R={DECORR_R}  GATE=decorr '
          f'MU={GATE_CONST["decorr"]["mu"]:.4f} SD={GATE_CONST["decorr"]["sigma"]:.4f}')


if __name__ == '__main__':
    main()
