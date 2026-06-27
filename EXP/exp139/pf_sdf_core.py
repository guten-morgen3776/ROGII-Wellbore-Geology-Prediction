"""exp139 core — pluggable-emission Particle Filter.

CNN-SDF が emission 尤度を吐き、PF が運動モデル+平滑事前+128seed集約でデコードする融合の
土台。観測尤度を「型井GR 1D(exp011)」と「SDF場参照」の log-space 凸結合に一般化:

    log_lk = (1-alpha)*log_lk_GR  +  alpha*log_lk_SDF
    lk     = max(exp(log_lk), 1e-300)

- alpha=0      => exp011/exp135 と **ビット一致**(型井GR尤度のみ)。サニティの錨。
- alpha=1      => 純 SDF emission。
- 0<alpha<1    => 混合。

SDF emission は `Emission` インターフェイス: `.residual(tvt_p, step_i) -> ft`。
これは「その候補 tvt_p の符号付き誤差の推定 = 40*SDF[i*(tvt_p), col(step_i)]」(資料§2)。
- OracleExactEmission: 真TVTを直接使う上限(=N(true, sigma))。plumbing & best-case。
- OracleGridEmission : 真TVTを exp042 相当のグリッド(型井0.5ft / 水平~12ft / clip±3)で量子化した
                       SDF場をバイリニア参照。表現フロア(CNN が完璧に学べた時の量子化限界)。
- ArrayGridEmission : 任意の SDF場(.npy 等; 将来 Phase2 で実CNN出力)を同じ参照器で使う。

運動モデル / resample(dip複製) / 読み出し / seed集約 は exp011/exp135 から不変。
torch 非依存(Phase0/1 は純 numpy/pandas)。
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import hashlib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))

# exp011/exp135 と同一ハイパラ
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


# --------------------------------------------------------------------------------------
# Emission インターフェイス(SDF側)
# --------------------------------------------------------------------------------------
def _gauss_loglik(resid, sigma):
    return -0.5 * np.minimum((resid / sigma) ** 2, 600.)


def make_smooth_noise(n, std, Lc, rng):
    """長さ n の平滑(低周波)ノイズ。白色を指数カーネル(相関長 Lc step)で平滑化し
    周辺 std を std に再スケール。CNN の滑らかな層変位誤差の代理。"""
    if std <= 0:
        return np.zeros(n)
    w = rng.standard_normal(n + 6 * int(max(Lc, 1)))
    k = np.exp(-np.arange(0, 6 * int(max(Lc, 1)) + 1) / max(Lc, 1e-6))
    k = k / k.sum()
    e = np.convolve(w, k, mode='same')[:n]
    s = e.std()
    return e * (std / s) if s > 1e-9 else e


class OracleExactEmission:
    """完璧 or 平滑バイアス付きの単峰 emission。center = true + bias。
    residual = center[step] - tvt_p。argmin デコード = center(=真+bias)。"""
    def __init__(self, true_v, bias=None):
        self.center = np.asarray(true_v, float) + (0.0 if bias is None else np.asarray(bias, float))

    def residual(self, tvt_p, i):
        return self.center[i] - tvt_p

    def log_lik(self, tvt_p, i, sigma):
        return _gauss_loglik(self.center[i] - tvt_p, sigma)

    def argmin_decode(self):
        return self.center.copy()


class MixtureOracleEmission:
    """多峰 emission(真の山 + 競合デコイの山)。CNN の GR 多義(別地層が競合)の代理。
    log_lik = logsumexp( w_true*N(true,σ), w_decoy*N(true+decoy_off,σ) )。
    argmin(=列ごと貪欲MAP)デコード: 重みの大きい山の中心を選ぶ(枝が飛ぶ)。
    PF はこの混合尤度を時間整合(運動事前)で復号 => 枝選択が頑健になるか検証。"""
    def __init__(self, true_v, decoy_off, w_true=1.0, w_decoy=1.0):
        self.true_v = np.asarray(true_v, float)
        self.decoy_off = np.asarray(decoy_off, float)  # 各step のデコイTVTオフセット
        self.lw_true = np.log(np.full(len(self.true_v), w_true) if np.isscalar(w_true) else np.asarray(w_true, float))
        self.lw_decoy = np.log(np.full(len(self.true_v), w_decoy) if np.isscalar(w_decoy) else np.asarray(w_decoy, float))

    def log_lik(self, tvt_p, i, sigma):
        a = self.lw_true[i] + _gauss_loglik(self.true_v[i] - tvt_p, sigma)
        b = self.lw_decoy[i] + _gauss_loglik(self.true_v[i] + self.decoy_off[i] - tvt_p, sigma)
        m = np.maximum(a, b)
        return m + np.log(np.exp(a - m) + np.exp(b - m))

    def argmin_decode(self):
        pick_decoy = self.lw_decoy > self.lw_true
        return np.where(pick_decoy, self.true_v + self.decoy_off, self.true_v)


class GridSDFEmission:
    """SDF場(T行=型井TVT 0.5ft, H列=水平ブロック)をバイリニア参照する汎用 emission。
    residual(tvt_p, i) = 40 * interp_over_typewell_TVT( SDF[:, col(i)] ) at tvt_p。
    OracleGrid も ArrayGrid(実CNN)も同器を使う(Phase2 への再利用性)。"""
    def __init__(self, sdf, t_grid, col_of_step):
        self.sdf = np.asarray(sdf, float)            # (T, H), 既に /40 & clip±3 済み
        self.t_grid = np.asarray(t_grid, float)      # (T,) 型井TVT(昇順)
        self.col_of_step = np.asarray(col_of_step, int)  # (n_eval,) 各評価行->列

    def residual(self, tvt_p, i):
        col = self.col_of_step[i]
        # np.interp は範囲外を端値にクランプ(SDFは±3にclip済 => ±120ft)
        s = np.interp(tvt_p, self.t_grid, self.sdf[:, col])
        return 40.0 * s

    def log_lik(self, tvt_p, i, sigma):
        return _gauss_loglik(self.residual(tvt_p, i), sigma)

    # 推論(argmin デコード, exp042 recover_trajectory_tvt 相当)
    def argmin_decode(self):
        i_star = np.argmin(np.abs(self.sdf), axis=0)   # (H,) 各列の |SDF| 最小行
        tvt_col = self.t_grid[i_star]                  # (H,)
        return tvt_col[self.col_of_step]               # (n_eval,)


def build_oracle_grid(md_v, true_v, tw_tvt, block_ft=12.0, t_step=0.5, clip=3.0):
    """真TVTから exp042 相当のグリッドで oracle SDF場を構築。
    列 = MD を block_ft ごとにブロック化し true_TVT のブロック平均(水平~12ft量子化)。
    行 = 型井TVT域を t_step(0.5ft)グリッド化。SDF = clip((h_tvt - t_tvt)/40, ±clip)。"""
    md0 = md_v[0]
    col_of_step = np.floor((md_v - md0) / block_ft).astype(int)
    col_of_step = np.clip(col_of_step, 0, None)
    ncol = int(col_of_step.max()) + 1
    h_tvt = np.empty(ncol)
    for c in range(ncol):
        m = col_of_step == c
        h_tvt[c] = true_v[m].mean() if m.any() else np.nan
    # 空ブロックは線形補間で埋める
    if np.isnan(h_tvt).any():
        idx = np.arange(ncol)
        good = ~np.isnan(h_tvt)
        h_tvt = np.interp(idx, idx[good], h_tvt[good])
    t_grid = np.arange(tw_tvt[0], tw_tvt[-1] + t_step, t_step)
    sdf = np.clip((h_tvt[None, :] - t_grid[:, None]) / 40.0, -clip, clip)
    return sdf, t_grid, col_of_step


# --------------------------------------------------------------------------------------
# PF コア(emission 一般化)
# --------------------------------------------------------------------------------------
def run_pf_once(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir,
                emission=None, alpha=0.0, sigma_sdf=5.0, n_particles=500, seed=42):
    """1 seed の PF。emission=None or alpha=0 => exp011/exp135 とビット一致。
    返り値 (res[n_eval], total_log_likelihood)。"""
    N = n_particles
    rng = np.random.default_rng(seed)
    pos = last_tvt + last_Z + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    lo_c, hi_c = tw_tvt[0] - 100, tw_tvt[-1] + 100
    res = np.empty(len(md_v))
    prev = last_MD
    ll = 0.0
    use_sdf = (alpha > 0.0 and emission is not None)
    use_gr = (alpha < 1.0)
    for i in range(len(md_v)):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo_c, hi_c)
        pos = tvt_p + z_v[i]

        log_lk = np.zeros(N)
        if use_gr:
            eg = np.interp(tvt_p, tw_tvt, tw_gr)
            d = (gr_v[i] - eg) / gs
            log_lk_gr = -0.5 * np.minimum(d ** 2, 600.)
            log_lk = log_lk + (1.0 - alpha) * log_lk_gr if use_sdf else log_lk_gr
        if use_sdf:
            log_lk_sdf = emission.log_lik(tvt_p, i, sigma_sdf)
            log_lk = log_lk + alpha * log_lk_sdf

        lk = np.maximum(np.exp(log_lk), 1e-300)
        ll += np.log(max(float((w * lk).sum()), 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w ** 2).sum() < RESAMP * N:
            cum = np.cumsum(w)
            u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i]))
        prev = md_v[i]
    return res, ll


def run_ens(args, emission=None, alpha=0.0, sigma_sdf=5.0, n_seeds=128, scale=5.0):
    """seed アンサンブル。各 seed を累積 log尤度で重み付け(exp011/exp135 と同一)。"""
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_pf_once(*args, emission=emission, alpha=alpha,
                            sigma_sdf=sigma_sdf, seed=s)
        preds.append(p)
        liks.append(ll)
    liks = np.array(liks)
    wts = np.exp((liks - liks.max()) / scale)
    wts /= wts.sum()
    return (wts[:, None] * np.stack(preds, 0)).sum(0)


# --------------------------------------------------------------------------------------
# 特徴抽出(exp135 process_well と同一の準備)
# --------------------------------------------------------------------------------------
def load_features(wid, base=BASE):
    """1 well を読み、PF入力 args と true/eval情報を返す。exp135 と同一の前処理。"""
    hw = pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(base, f'{wid}__typewell.csv'))
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s.TVT.values.astype(float)
    tw_gr = tw_s.GR.fillna(tw_s.GR.mean()).values.astype(float)
    kn = hw[hw.TVT_input.notna()]
    ev = hw[hw.TVT_input.isna()]
    if len(ev) == 0 or len(kn) < 5:
        return None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last.TVT_input), float(last.Z), float(last.MD)
    tw_at_k = np.interp(kn.TVT_input.values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn.GR.fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail.TVT_input.values)
    dz = np.diff(tail.Z.values)
    dm = np.diff(tail.MD.values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev.MD.values.astype(float)
    z_v = ev.Z.values.astype(float)
    gr_v = hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
    true = ev.TVT.values.astype(float)
    args = (md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir)
    return dict(args=args, true=true, last_tvt=last_tvt, md_v=md_v, tw_tvt=tw_tvt,
                n=len(true), n_known=len(kn), ev_index=ev.index.values.astype(int))


# --------------------------------------------------------------------------------------
# 劣化 emission ビルダー(Phase1; well 単位で決定論的 = 再開可能 & 公平比較)
# --------------------------------------------------------------------------------------
def well_rng(wid, salt=0):
    h = int(hashlib.md5(f'{wid}|{salt}'.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def make_smooth_bias_emission(true_v, std, Lc, wid):
    """単峰・平滑バイアス emission(CNN の滑らかな層変位誤差の代理)。
    center=true+smooth_noise(std)。argmin デコード=center => RMSE≈std。"""
    rng = well_rng(wid, salt=1)
    bias = make_smooth_noise(len(true_v), std, Lc, rng)
    return OracleExactEmission(true_v, bias=bias)


def make_multimodal_emission(true_v, D0, frac, Lc, klog, wid):
    """多峰 emission(真の山 + 競合デコイ ~D0 ft 離れ)。CNN の GR 多義の代理。
    frac = デコイが優勢(重み>真)になる step 割合。argmin はそこで枝が飛ぶ。
    PF は運動事前で枝を整合させられるか検証。"""
    rng = well_rng(wid, salt=2)
    n = len(true_v)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    decoy_off = sign * D0 + make_smooth_noise(n, D0 * 0.15, Lc, rng)
    raw = make_smooth_noise(n, 1.0, Lc, rng)
    thr = np.quantile(raw, 1.0 - frac) if 0 < frac < 1 else (np.inf if frac <= 0 else -np.inf)
    g = np.clip((raw - thr) * klog, -30, 30)  # lw_decoy - lw_true
    return MixtureOracleEmission(true_v, decoy_off, w_true=1.0, w_decoy=np.exp(g))
