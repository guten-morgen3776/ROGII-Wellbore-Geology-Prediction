"""
exp121 共有コア — 「PFの逐次予測を *二峰性* の視点で分解する」。

ユーザ仮説:
  PFがズレるきっかけは運動モデルのdip誤差。その上で、近傍(prior帯)に
  「真TVTでのGRフィットと同等か それ以上にフィットするGRシグナル」が存在すると、
  PFはそちらに引っ張られて少しずつズレ、逐次予測で誤差が累積する。
  → 深度の答えが二峰性になるなら、とりあえず *モードの平均* を取るのが現実的。

本モジュールは:
  (1) 本番PF(尤度加重 multi-seed アンサンブル, pf_core と同一ハイパラ)を回しつつ、
      各 eval step で「GR尤度の局所モード」を検出し、PF推定/モード平均/最近傍モード/真値
      を1ステップ単位で記録する計装版 `run_ensemble_traced`。
  (2) 「二峰なら平均を取る」介入版フィルタ `run_modeavg_filter`(honest 予測器)。

設計の肝:
  - モード検出は honest(真値不使用)。prior 中心 = 直前の PF 推定(motion 伝播)。
    その近傍窓 [center±W] で 事後 ∝ prior(τ)·GR尤度(τ) を grid 評価し、極大を拾う。
  - 「最近傍モード」だけは真値に最も近いモードを選ぶ oracle(分析専用, 予測には使わない)。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
import pf_core as pf  # noqa: E402
MOM, VN, PN, RP, RR, RESAMP = pf.MOM, pf.VN, pf.PN, pf.RP, pf.RR, pf.RESAMP


# ---------------------------------------------------------------- setup
def load_setup(wid, split="train"):
    """pf_core と同一の前処理。eval ゾーン配列 + typewell GRマップ + 初期dip を返す。"""
    hw, tw = pf.load_well(wid, split)
    have_true = "TVT" in hw.columns
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(float)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    n = len(ev)
    if n < 3 or len(kn) < 5:
        return None
    last = kn.iloc[-1]
    last_tvt, last_Z, last_MD = float(last["TVT_input"]), float(last["Z"]), float(last["MD"])
    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))
    tail = kn.tail(30)
    dt, dz, dm = np.diff(tail["TVT_input"].values), np.diff(tail["Z"].values), np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    md_v = ev["MD"].values.astype(float)
    z_v = ev["Z"].values.astype(float)
    gr_v = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean()).values.astype(float)[ev.index]
    tvt_true = hw["TVT"].values.astype(float)[ev.index] if have_true else np.full(n, np.nan)
    return dict(wid=wid, md_v=md_v, z_v=z_v, gr_v=gr_v, tvt_true=tvt_true,
                last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,
                tw_tvt=tw_tvt, tw_gr=tw_gr, gs=gs, n=n)


# ---------------------------------------------------------------- モード検出
def _smooth(p, sig_pts):
    if sig_pts < 0.5:
        return p
    half = int(np.ceil(3 * sig_pts))
    x = np.arange(-half, half + 1)
    k = np.exp(-0.5 * (x / sig_pts) ** 2)
    k /= k.sum()
    return np.convolve(p, k, mode="same")


def detect_modes(grid, post, sep_ft=3.0, valley_frac=0.80, mass_frac=0.08, smooth_pts=2.0):
    """
    grid 上の事後密度 post から局所モードを検出。
    返り: locs(モード位置, 質量降順), masses(各basin質量, 和=1), heights(ピーク高さ正規化)。

    判定: 局所極大を高さ降順に貪欲採用。既採用モードとの間の谷が
      valley_frac*min(両ピーク高) より浅ければ「同じ山」とみなし併合(=採用しない)。
      かつ 位置差 < sep_ft も同山として併合。最後に basin 質量 < mass_frac を捨てる。
    """
    dx = grid[1] - grid[0]
    p = _smooth(np.maximum(post, 0.0), smooth_pts)
    s = p.sum()
    if s <= 0:
        c = len(grid) // 2
        return np.array([grid[c]]), np.array([1.0]), np.array([1.0])
    p = p / s
    g = len(p)
    # 局所極大
    peaks = [k for k in range(1, g - 1) if p[k] >= p[k - 1] and p[k] > p[k + 1]]
    if not peaks:
        peaks = [int(np.argmax(p))]
    order = sorted(peaks, key=lambda k: p[k], reverse=True)
    accepted = []  # grid indices
    for k in order:
        merge = False
        for a in accepted:
            lo, hi = (k, a) if k < a else (a, k)
            valley = p[lo:hi + 1].min()
            if abs(grid[k] - grid[a]) < sep_ft or valley >= valley_frac * min(p[k], p[a]):
                merge = True
                break
        if not merge:
            accepted.append(k)
    accepted = sorted(accepted)
    # basin境界 = 隣接モード間の最小点
    bounds = [0]
    for j in range(len(accepted) - 1):
        a, b = accepted[j], accepted[j + 1]
        bounds.append(a + int(np.argmin(p[a:b + 1])))
    bounds.append(g)
    masses, locs, heights = [], [], []
    for j, k in enumerate(accepted):
        lo, hi = bounds[j], bounds[j + 1]
        masses.append(float(p[lo:hi].sum()))
        locs.append(float(grid[k]))
        heights.append(float(p[k]))
    masses = np.array(masses); locs = np.array(locs); heights = np.array(heights)
    keep = masses >= mass_frac
    if keep.sum() == 0:
        keep[np.argmax(masses)] = True
    masses, locs, heights = masses[keep], locs[keep], heights[keep]
    masses = masses / masses.sum()
    o = np.argsort(-masses)
    return locs[o], masses[o], heights[o] / heights.max()


def step_posterior(gr_obs, center, sigma_band, S, W, ngrid=361):
    """prior N(center, sigma_band) × GR尤度 を center±W の grid で評価。grid, post を返す。"""
    grid = np.linspace(center - W, center + W, ngrid)
    eg = np.interp(grid, S["tw_tvt"], S["tw_gr"])
    d = (gr_obs - eg) / S["gs"]
    lik = np.exp(-0.5 * np.minimum(d ** 2, 600.0))
    prior = np.exp(-0.5 * ((grid - center) / sigma_band) ** 2)
    return grid, prior * lik, lik


# ---------------------------------------------------------------- 計装アンサンブルPF
def gr_lik_at(tvt, gr_obs, S):
    """単点 GR 尤度 exp(-0.5((gr_obs-g(tvt))/gs)^2)。"""
    eg = float(np.interp(tvt, S["tw_tvt"], S["tw_gr"]))
    return float(np.exp(-0.5 * min(((gr_obs - eg) / S["gs"]) ** 2, 600.0)))


def oracle_trap(gr_obs, truth, S, W, alt_min_sep=4.0, ngrid=361):
    """
    center=truth の窓 [truth±W] で GR 尤度のみの地形を見る(分析専用 oracle)。
    返り: truth_lik(真位置のGRフィット), best_alt_dist/lik(真から alt_min_sep 以上離れた最良競合),
          likratio = best_alt_lik / truth_lik (>=1 で「真より良く合う競合が近傍に在る」=罠).
    """
    grid = np.linspace(truth - W, truth + W, ngrid)
    eg = np.interp(grid, S["tw_tvt"], S["tw_gr"])
    lik = np.exp(-0.5 * np.minimum(((gr_obs - eg) / S["gs"]) ** 2, 600.0))
    truth_lik = gr_lik_at(truth, gr_obs, S)
    far = np.abs(grid - truth) >= alt_min_sep
    if far.any():
        j = int(np.argmax(np.where(far, lik, -1.0)))
        best_lik = float(lik[j]); best_dist = float(grid[j] - truth)
    else:
        best_lik = 0.0; best_dist = np.nan
    ratio = best_lik / max(truth_lik, 1e-6)
    return truth_lik, best_dist, best_lik, ratio


def run_ensemble_traced(S, n_particles=300, n_seeds=16, scale=5.0,
                        W=18.0, sigma_band=8.0, record_modes=True, oracle_scan=True,
                        sep_ft=3.0, valley_frac=0.80, mass_frac=0.08, max_modes_rec=4):
    """
    本番尤度加重アンサンブルPF(pf_core.pf_ensemble_run と同一計算)を回し、
    アンサンブル予測 pred[i] に沿って各 step の GR尤度モードを検出して記録。

    prior 中心 = 直前アンサンブル推定を motion で1歩伝播した値(honest)。
    返り dict: pred(アンサンブル), preds(seed別), per-step 配列群。
    """
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    last_tvt, last_Z, last_MD, ir = S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"]
    lo_c, hi_c = S["tw_tvt"][0] - 100, S["tw_tvt"][-1] + 100
    n, N = S["n"], n_particles
    true = S["tvt_true"]

    preds = np.empty((n_seeds, n))
    liks = np.empty(n_seeds)
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
        rate = ir + 0.01 * rng.standard_normal(N)
        w = np.ones(N) / N
        ll = 0.0
        prev = last_MD
        for i in range(n):
            dm = max(md_v[i] - prev, 1.0)
            rate = MOM * rate + VN * rng.standard_normal(N)
            pos = pos + rate * dm + PN * rng.standard_normal(N)
            tvt_p = np.clip(pos - z_v[i], lo_c, hi_c)
            pos = tvt_p + z_v[i]
            eg = np.interp(tvt_p, S["tw_tvt"], S["tw_gr"])
            d = (gr_v[i] - eg) / S["gs"]
            lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
            ll += np.log(max(float((w * lk).sum()), 1e-300))
            w = w * lk
            ws = w.sum()
            w = w / ws if ws > 0 else np.ones(N) / N
            if 1.0 / (w ** 2).sum() < RESAMP * N:
                cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N)
                rate = rate[idx] + RR * rng.standard_normal(N)
                w = np.ones(N) / N
            preds[s, i] = float(np.dot(w, pos - z_v[i]))
            prev = md_v[i]
        liks[s] = ll
    wsd = np.exp((liks - liks.max()) / scale); wsd /= wsd.sum()
    pred = (wsd[:, None] * preds).sum(0)

    out = dict(wid=S["wid"], pred=pred, preds=preds, weights=wsd, n=n,
               md=md_v, true=true, last_tvt=last_tvt)
    if not record_modes:
        return out

    # ---- per-step モード検出(アンサンブル軌道に沿って, honest 中心)
    K = max_modes_rec
    n_modes = np.zeros(n, np.int16)
    mode_avg = np.full(n, np.nan)       # 質量加重モード平均
    map_mode = np.full(n, np.nan)       # 最大質量モード
    near_mode = np.full(n, np.nan)      # 真値に最も近いモード(oracle, 分析専用)
    near_mass = np.full(n, np.nan)      # その最近傍モードの質量
    top_mass = np.full(n, np.nan)       # 最大モード質量
    second_mass = np.full(n, np.nan)    # 第2モード質量
    mode_sep = np.full(n, np.nan)       # 上位2モードの距離
    locs_rec = np.full((n, K), np.nan)
    mass_rec = np.full((n, K), np.nan)
    center_rec = np.full(n, np.nan)
    # oracle(center=truth)で「真より良く合う近傍競合(罠)」を測る
    or_truthlik = np.full(n, np.nan)
    or_altdist = np.full(n, np.nan)
    or_altlik = np.full(n, np.nan)
    or_likratio = np.full(n, np.nan)
    # 局所dip(running)で prior 中心を伝播
    prev_pred = last_tvt
    prev_md = last_MD
    run_dip = ir
    for i in range(n):
        dmd = max(md_v[i] - prev_md, 1.0)
        center = prev_pred + run_dip * dmd
        center_rec[i] = center
        grid, post, lik = step_posterior(gr_v[i], center, sigma_band, S, W)
        locs, masses, heights = detect_modes(grid, post, sep_ft, valley_frac, mass_frac)
        m = len(locs)
        n_modes[i] = m
        mode_avg[i] = float(np.dot(masses, locs))
        map_mode[i] = locs[0]
        top_mass[i] = masses[0]
        second_mass[i] = masses[1] if m > 1 else 0.0
        if m > 1:
            mode_sep[i] = abs(locs[0] - np.delete(locs, 0)[np.argmax(np.delete(masses, 0))])
        else:
            mode_sep[i] = 0.0
        kk = min(m, K)
        locs_rec[i, :kk] = locs[:kk]
        mass_rec[i, :kk] = masses[:kk]
        if np.isfinite(true[i]):
            j = int(np.argmin(np.abs(locs - true[i])))
            near_mode[i] = locs[j]
            near_mass[i] = masses[j]
            if oracle_scan:
                tl, ad, al, lr = oracle_trap(gr_v[i], true[i], S, W)
                or_truthlik[i] = tl; or_altdist[i] = ad; or_altlik[i] = al; or_likratio[i] = lr
        # 次stepの中心 = 今のアンサンブル予測 + dip更新(EMA)
        new_dip = (pred[i] - prev_pred) / dmd
        run_dip = 0.9 * run_dip + 0.1 * new_dip
        prev_pred = pred[i]
        prev_md = md_v[i]

    out.update(n_modes=n_modes, mode_avg=mode_avg, map_mode=map_mode,
               near_mode=near_mode, near_mass=near_mass, top_mass=top_mass,
               second_mass=second_mass, mode_sep=mode_sep,
               locs=locs_rec, mass=mass_rec, center=center_rec,
               or_truthlik=or_truthlik, or_altdist=or_altdist,
               or_altlik=or_altlik, or_likratio=or_likratio)
    return out


# ---------------------------------------------------------------- 介入: 二峰なら平均を取るフィルタ
def run_soft_filter(S, strategy="postmean", n_particles=300, n_seeds=16, scale=5.0,
                    W=18.0, sigma_band=8.0, ngrid=161, bal=0.30, kappa=1.0,
                    sep_ft=3.0, valley_frac=0.80, mass_frac=0.08):
    """
    測定更新を「生の多峰GR尤度」から「局所posterior由来の *単峰ソフトターゲット* 」に
    置換した honest 逐次フィルタ。motion 部は元PFと完全同一。strategy だけが違う:

      strategy="maponly"  : ターゲット = 最大質量モード(=commit; 平均しない) … 平滑化のみの control
      strategy="modeavg"  : 二峰(第2質量>=bal)なら質量加重モード平均、単峰なら MAP … ユーザ案
      strategy="postmean" : ターゲット = 局所posterior重心(連続版モード平均; 検出不要)
      strategy="allavg"   : 常にモード平均(=modeavg with bal=0)

    factorial:  baseline(run_ensemble_traced record_modes=False) → maponly → modeavg/postmean。
      baseline→maponly が「平滑化(捕捉回避)」の寄与、maponly→modeavg/postmean が「平均」の寄与。
    """
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    last_tvt, last_Z, last_MD, ir = S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"]
    lo_c, hi_c = S["tw_tvt"][0] - 100, S["tw_tvt"][-1] + 100
    n, N = S["n"], n_particles
    sig_meas = sigma_band / max(kappa, 1e-6)
    tw_tvt, tw_gr, gs = S["tw_tvt"], S["tw_gr"], S["gs"]
    rel = np.linspace(-W, W, ngrid)
    prior_log = -0.5 * (rel / sigma_band) ** 2   # prior N(center, sigma_band) を grid 上で

    preds = np.empty((n_seeds, n))
    liks = np.empty(n_seeds)
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        pos = (last_tvt + last_Z) + 2.0 * rng.standard_normal(N)
        rate = ir + 0.01 * rng.standard_normal(N)
        w = np.ones(N) / N
        ll = 0.0
        prev = last_MD
        for i in range(n):
            dm = max(md_v[i] - prev, 1.0)
            rate = MOM * rate + VN * rng.standard_normal(N)
            pos = pos + rate * dm + PN * rng.standard_normal(N)
            tvt_p = np.clip(pos - z_v[i], lo_c, hi_c)
            pos = tvt_p + z_v[i]
            center = float(np.dot(w, tvt_p))           # 伝播後 prior 中心(seed内)
            grid = center + rel
            eg = np.interp(grid, tw_tvt, tw_gr)
            d = (gr_v[i] - eg) / gs
            post = np.exp(prior_log - 0.5 * np.minimum(d ** 2, 600.0))   # prior × GR尤度
            ps = post.sum()
            if strategy == "maponly":
                target = float(grid[np.argmax(post)])            # 支配モードへ commit
            elif strategy == "postmean":
                target = float(np.dot(grid, post) / ps) if ps > 0 else center  # 重心=連続平均
            else:  # modeavg(離散検出, 低速)
                locs, masses, _ = detect_modes(grid, post, sep_ft, valley_frac, mass_frac)
                target = float(np.dot(masses, locs)) if (len(locs) > 1 and masses[1] >= bal) else locs[0]
            dd = (tvt_p - target) / sig_meas
            lk = np.maximum(np.exp(-0.5 * np.minimum(dd ** 2, 600.0)), 1e-300)
            ll += np.log(max(float((w * lk).sum()), 1e-300))
            w = w * lk
            ws = w.sum()
            w = w / ws if ws > 0 else np.ones(N) / N
            if 1.0 / (w ** 2).sum() < RESAMP * N:
                cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
                pos = pos[idx] + RP * rng.standard_normal(N)
                rate = rate[idx] + RR * rng.standard_normal(N)
                w = np.ones(N) / N
            preds[s, i] = float(np.dot(w, pos - z_v[i]))
            prev = md_v[i]
        liks[s] = ll
    wsd = np.exp((liks - liks.max()) / scale); wsd /= wsd.sum()
    pred = (wsd[:, None] * preds).sum(0)
    return dict(wid=S["wid"], pred=pred, preds=preds, weights=wsd,
                md=md_v, true=S["tvt_true"], n=n, last_tvt=last_tvt)


def run_modeavg_filter(S, **kw):
    """back-compat: strategy=modeavg。"""
    return run_soft_filter(S, strategy="modeavg", **kw)
