"""
exp176 提出NB生成: exp137 refined31 の inference NB を土台に、
  cell1 = exp137 refined31 の core を verbatim 流用(実績コード, njit cache無し)
  cell2 = ①exp160 正準PFエンジン(numba grid, spread2.0, cache=False) ②lik_pf を同名override
          (build_well_features が新版を使う=遅延束縛)→ 学習(pf160_feats)と同一エンジンで likpf parity
          ③5段モデル SCA_U2Net_Reg_5 ④refined31 keep_idx ⑤exp176 r31_pf160 重みで 5fold ensemble → submission
出力: EXP/exp176/submission_exp176_r31_pf160_nb.ipynb
Run: EXP/exp008/.venv/bin/python EXP/exp176/make_submission_r31_nb.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# ---- cell1: exp137 refined31 の core を verbatim ----
base_nb = json.load(open(ROOT / "EXP" / "exp137" / "submission_refined31_nb.ipynb"))
CELL1_SRC = "".join(base_nb["cells"][1]["source"])

# ---- exp160 正準PFエンジン(prediction-only, grid, spread2.0) ----
ENGINE = r'''
# ================= exp160 canonical PF engine (numba grid, init_spread=2.0) =================
#  学習(EXP/exp176/build_pf160_feats.py = pf_numba_diag)と同一。likpf は exp160 run_ens と bit一致。
#  ノートのセルは source を持たないため njit(cache=True) は不可 → cache=False。
from numba import njit as _njit, prange as _prange
_E_MOM, _E_VN, _E_PN, _E_RP, _E_RR, _E_RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5

@_njit(cache=False, fastmath=False)
def _e160_interp1(gg, v, vmin, step):
    n = len(gg) - 1
    t = (v - vmin) / step
    i = int(t)
    if i < 0:
        return gg[0]
    if i >= n:
        return gg[n]
    f = t - i
    return gg[i] * (1.0 - f) + gg[i + 1] * f

@_njit(cache=False, fastmath=False)
def _e160_systematic(w, N, u0):
    idx = np.empty(N, np.int64); ci = 0; cums = np.cumsum(w)
    for j in range(N):
        u = u0 + j / N
        while ci < N - 1 and cums[ci] < u:
            ci += 1
        idx[j] = ci
    return idx

@_njit(cache=False, fastmath=False)
def _e160_pf_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, out_pred):
    np.random.seed(int(seed))
    base = last_tvt + last_Z
    pos = base + 2.0 * np.random.standard_normal(N)
    rate = ir + 0.01 * np.random.standard_normal(N)
    w = np.ones(N) / N
    n = len(md_v); prev_MD = last_MD; log_lik = 0.0
    for i in range(n):
        dm = md_v[i] - prev_MD
        if dm < 1.0:
            dm = 1.0
        rate = _E_MOM * rate + _E_VN * np.random.standard_normal(N)
        pos = pos + rate * dm + _E_PN * np.random.standard_normal(N)
        zi = z_v[i]; ws = 0.0; gri = gr_v[i]
        for j in range(N):
            tvt_j = pos[j] - zi
            if tvt_j < lo:
                tvt_j = lo
            elif tvt_j > hi:
                tvt_j = hi
            pos[j] = tvt_j + zi
            eg = _e160_interp1(gg, tvt_j, vmin, step)
            d = (gri - eg) / gs; dd = d * d
            if dd > 600.0:
                dd = 600.0
            lk = np.exp(-0.5 * dd)
            if lk < 1e-300:
                lk = 1e-300
            w[j] = w[j] * lk; ws += w[j]
        log_lik += np.log(ws if ws > 1e-300 else 1e-300)
        if ws > 0.0:
            for j in range(N):
                w[j] = w[j] / ws
        else:
            for j in range(N):
                w[j] = 1.0 / N
        s2 = 0.0
        for j in range(N):
            s2 += w[j] * w[j]
        if 1.0 / s2 < _E_RESAMP * N:
            u0 = np.random.uniform(0.0, 1.0 / N)
            idx = _e160_systematic(w, N, u0)
            posn = np.empty(N); raten = np.empty(N)
            rp = _E_RP * np.random.standard_normal(N); rr = _E_RR * np.random.standard_normal(N)
            for j in range(N):
                posn[j] = pos[idx[j]] + rp[j]; raten[j] = rate[idx[j]] + rr[j]
            pos = posn; rate = raten
            for j in range(N):
                w[j] = 1.0 / N
        tv = 0.0
        for j in range(N):
            tv += w[j] * (pos[j] - zi)
        out_pred[i] = tv; prev_MD = md_v[i]
    return log_lik

@_njit(parallel=True, cache=False, fastmath=False)
def _e160_ens(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, preds):
    liks = np.empty(Sd)
    for s in _prange(Sd):
        liks[s] = _e160_pf_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s], preds[s])
    return liks

def _e160_preds(S, n_seeds=128, n_particles=500):
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    vmin = float(tw_tvt[0]); vmax = float(tw_tvt[-1]); step = 0.1
    xs = np.arange(vmin, vmax + step, step); gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    Sd, N = n_seeds, n_particles
    preds = np.empty((Sd, len(S["md_v"])))
    seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64)
    try:
        liks = _e160_ens(S["md_v"], S["z_v"], S["gr_v"], gg, vmin, step, S["gs"],
                         S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"], S["lo"], S["hi"], N, Sd, seeds, preds)
    except Exception as _e:
        # numba 不可環境フォールバック(1seed pure-python は非現実的なので last_tvt 事前で埋める)
        raise
    return preds, liks


# ============= lik_pf を exp160 エンジンで override(build_well_features が遅延束縛で使用) =============
def lik_pf(hw, tw, n_particles=500, n_seeds=128, scales=(3.0, 5.0, 8.0, 12.0), init_spr=None, seed_base=0):
    """exp160 正準PF(spread2.0/grid/SeedSequence(12345)/128seed×500粒子)で {scale: 絶対TVT予測} を返す。
    prep は exp160 pf_common.prep_well と一致(=学習 pf160_feats と同一)。init_spr/seed_base は無視。"""
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]; ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) < 5:
        return {}, np.array([], dtype=int)
    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"]); last_Z = float(last["Z"]); last_MD = float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dz = np.diff(tail["Z"].values); dm = np.diff(tail["MD"].values); m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    S = dict(md_v=ev["MD"].values.astype(float), z_v=ev["Z"].values.astype(float), gr_v=gr_v,
             tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs, last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,
             lo=float(tw_tvt[0] - 100), hi=float(tw_tvt[-1] + 100))
    preds, liks = _e160_preds(S, n_seeds=128, n_particles=500)
    ln = liks - liks.max(); out = {}
    for sc in scales:
        wts = np.exp(ln / float(sc)); wts /= wts.sum()
        out[f"pf_scale_{sc:g}"] = (wts[:, None] * preds).sum(0).astype(np.float32)
    out["pf_mean"] = preds.mean(0).astype(np.float32)
    return out, ev.index.values
'''

# ---- 5段モデル(exp147 model5.py の class を inline; building blocks は cell1 に有り) ----
MODEL5 = r'''
# ================= 5-stage SCA-U2Net (deepest pool removed) = exp147 model5 =================
class SCA_U2Net_Reg_5(nn.Module):
    """5段(最深pool削除)。I/O は SCA_U2Net_Reg と同一: x[B,in_ch,L] -> (fuse[B,L], sides[5])."""
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or UNetRegConfig()
        c, m, o = cfg.in_ch, cfg.mid_ch, cfg.out_ch
        sk, r = cfg.sam_kernel, cfg.cam_reduction
        self.e1 = USAE(7, c, m, o, sam_kernel=sk)
        self.e2 = USAE(6, o, m, o, sam_kernel=sk)
        self.e3 = USAE(5, o, m, o, sam_kernel=sk)
        self.e4 = USAE(4, o, m, o, sam_kernel=sk)
        self.e5 = UCAE(o, m, o, reduction=r, bottom=True)
        self.d4 = RSU(4, o * 2, m, o)
        self.d3 = RSU(5, o * 2, m, o)
        self.d2 = RSU(6, o * 2, m, o)
        self.d1 = RSU(7, o * 2, m, o)
        self.pool = nn.MaxPool1d(2, stride=2, ceil_mode=True)
        self.side1 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side2 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side3 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side4 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.side5 = nn.Conv1d(o, 1, kernel_size=3, padding=1)
        self.outconv = nn.Conv1d(5, 1, kernel_size=1)

    def forward(self, x):
        e1c1, e1c2 = self.e1(x)
        e2c1, e2c2 = self.e2(self.pool(e1c1))
        e3c1, e3c2 = self.e3(self.pool(e2c1))
        e4c1, e4c2 = self.e4(self.pool(e3c1))
        e5c = self.e5(self.pool(e4c1))
        hx5up = _upsample_like(e5c, e4c2.shape[-1])
        hx4d = self.d4(torch.cat([hx5up, e4c2], dim=1))
        hx4dup = _upsample_like(hx4d, e3c2.shape[-1])
        hx3d = self.d3(torch.cat([hx4dup, e3c2], dim=1))
        hx3dup = _upsample_like(hx3d, e2c2.shape[-1])
        hx2d = self.d2(torch.cat([hx3dup, e2c2], dim=1))
        hx2dup = _upsample_like(hx2d, e1c2.shape[-1])
        hx1d = self.d1(torch.cat([hx2dup, e1c2], dim=1))
        L = x.shape[-1]
        d1 = self.side1(hx1d)
        d2 = _upsample_like(self.side2(hx2d), L)
        d3 = _upsample_like(self.side3(hx3d), L)
        d4 = _upsample_like(self.side4(hx4d), L)
        d5 = _upsample_like(self.side5(e5c), L)
        fuse = self.outconv(torch.cat([d1, d2, d3, d4, d5], dim=1))
        return fuse.squeeze(1), [d1.squeeze(1), d2.squeeze(1), d3.squeeze(1), d4.squeeze(1), d5.squeeze(1)]
'''

# ---- driver ----
DRIVER = r'''
# ======================================================================
#  exp176 refined31 (5段 + exp160-likpf) inference driver
# ======================================================================
import glob, time
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch

def _find(cands, globpat=None):
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    if globpat:
        hits = sorted(glob.glob(globpat, recursive=True))
        if hits:
            return Path(hits[0])
    return None

# refined31 keep_idx (exp137 feat_importance dImp>=0, exp137/retrain.py と同一・build_cache_r31 と同一昇順)
KEEP_IDX = np.array([0,2,3,4,6,7,11,12,14,21,22,25,26,28,29,30,31,32,33,34,35,36,39,42,43,45,46,49,50,51,52], int)
assert len(KEEP_IDX) == 31

# --- competition data ---
COMP = _find([
    "/kaggle/input/rogii-wellbore-geology-prediction",
    "/kaggle/input/competitions/rogii-wellbore-geology-prediction",
], "/kaggle/input/*rogii*")
if COMP is None:
    COMP = Path("input")
train_dir = COMP / "train"; test_dir = COMP / "test"
CFG.dataset_path = COMP
print("COMP      :", COMP, "(exists)" if COMP.exists() else "(MISSING)")

# --- exp176 r31_pf160 models + norm ---
MODELS_DIR = _find([
    "/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160",
    "/kaggle/input/sca-u2net-r31-pf160/r31_pf160",
    "/kaggle/input/sca-u2net-r31-pf160",
], "/kaggle/input/**/r31_pf160")
if MODELS_DIR is None:
    MODELS_DIR = Path("EXP/exp176/retrain/r31_pf160")   # local fallback
print("MODELS_DIR:", MODELS_DIR, "(exists)" if MODELS_DIR.exists() else "(MISSING)")

norm = joblib.load(MODELS_DIR / "norm.pkl")
mean = np.asarray(norm["mean"], np.float32); std = np.asarray(norm["std"], np.float32)
assert len(mean) == 31 and len(std) == 31, f"norm len {len(mean)} != 31"

models = []
for f in range(5):
    m = SCA_U2Net_Reg_5(UNetRegConfig(in_ch=31)).to(DEVICE)
    sd = torch.load(MODELS_DIR / f"fold{f}.pt", map_location=DEVICE, weights_only=True)
    m.load_state_dict(sd); m.eval(); models.append(m)
print(f"loaded {len(models)} r31_pf160 5-stage fold models on {DEVICE}")

APPLY_SG = False   # 学習 OOF(9.2589) と一致

# --- warmup numba (最初の1井の compile を計測外に) は build 内で自然に走る ---
_t0 = time.time()
test_data = build_test_features(test_dir, train_dir)   # build_well_features -> 上書き lik_pf(exp160)
print(f"built features for {len(test_data)} test wells in {time.time()-_t0:.0f}s")

preds = []
for wd in test_data:
    wd31 = dict(wd)
    wd31["features"] = np.ascontiguousarray(wd["features"][:, KEEP_IDX])   # 56 -> refined31
    tvt, _ = predict_test_well(models, wd31, mean, std, DEVICE,
                               TRCFG.window_size, TRCFG.stride, apply_sg=APPLY_SG)
    preds.append(tvt)

sub = generate_submission(test_data, preds, test_dir, output_path="submission.csv")
print("submission rows:", len(sub), "| NaN:", int(sub["tvt"].isna().sum()))
print(sub.head().to_string())
'''

CELL0 = r"""# exp176 提出NB — SCA-U2Net **refined31 (5段/exp160-likpf)** inference

honest CV(TVT, 773 leak-free 5fold)=**9.2589**（[[exp137]] refined31 9.3045 と同等・likpf を [[exp160]] 正準PFに置換, [[exp147]] の5段化）。**推論のみ・ネット不要**。出力 `submission.csv`。

## アタッチが必要な外部データセット
| データ | Kaggle 上の絶対パス | 必須/任意 |
|---|---|---|
| コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/`（`train/`, `test/`, `sample_submission.csv`） | **必須** |
| exp176 重み | `/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160/`（`fold0..4.pt` + `norm.pkl`, `EXP/exp176/sca-u2net-r31-pf160.zip` を dataset 化） | **必須** |

- Accelerator = **CPU**（MPS/CUDA/CPU 自動選択・CPUで可）。出力 = `submission.csv`。コード添付不要（自己完結）。
- パスは先頭候補ハードコード + `/kaggle/input/**` glob フォールバック。ローカルは `input/` + `EXP/exp176/` にフォールバック。
- 構成: cell1 = SCA-U2Net core（[[exp137]] refined31 NB を verbatim 流用, njit cache無し）/ cell2 = exp160正準PFエンジン + `lik_pf` override（likpf を学習と同一エンジンに）+ 5段モデル + refined31 keep_idx + 5fold ensemble → submission。
"""

cell1_new = CELL1_SRC.rstrip() + "\n"
cell2_new = ENGINE + "\n" + MODEL5 + "\n" + DRIVER

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": CELL0.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell1_new.splitlines(keepends=True)},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell2_new.splitlines(keepends=True)},
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
out = HERE / "submission_exp176_r31_pf160_nb.ipynb"
json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
print(f"wrote {out}  ({out.stat().st_size} bytes, 3 cells)")
