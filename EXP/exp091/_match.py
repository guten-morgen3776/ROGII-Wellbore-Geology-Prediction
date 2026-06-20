"""horizontal↔typewell GRマッチングの基盤 + 周波数帯抽出。
真TVT(train正解)を使い「帯域を絞るとマッチが鋭く/正確になるか」を検定する。
"""
import numpy as np
from scipy import signal
import _lib


def gr_on_tvt(md_gr, tvt, grid):
    """horizontal GRを真TVT軸の一様gridへ(各binの中央値)。非単調でも可。"""
    good = ~np.isnan(md_gr) & ~np.isnan(tvt)
    g = md_gr[good]; t = tvt[good]
    out = np.full(len(grid), np.nan)
    dt = grid[1] - grid[0]
    idx = np.round((t - grid[0]) / dt).astype(int)
    for k in range(len(grid)):
        sel = g[idx == k]
        if len(sel):
            out[k] = np.median(sel)
    return out


def bandpass(x, lo_wl=None, hi_wl=None, fs=2.0):
    """波長で帯域通過。lo_wl=長波長側カット(=高域通過), hi_wl=短波長側カット(=低域通過)。
    fs=2.0 (0.5ft grid → cycles/ft)。NaNは線形補間してから処理し端を返す。"""
    v = x.copy()
    nan = np.isnan(v)
    if nan.all():
        return v
    idx = np.arange(len(v))
    v[nan] = np.interp(idx[nan], idx[~nan], v[~nan])
    v = signal.detrend(v)
    nyq = fs / 2
    lo = (1.0 / lo_wl) if lo_wl else None   # cycles/ft 下限(高域通過のカット)
    hi = (1.0 / hi_wl) if hi_wl else None   # cycles/ft 上限(低域通過のカット)
    if lo and hi:
        sos = signal.butter(4, [lo, min(hi, 0.99 * nyq)], btype="band", fs=fs, output="sos")
    elif lo:
        sos = signal.butter(4, lo, btype="high", fs=fs, output="sos")
    elif hi:
        sos = signal.butter(4, min(hi, 0.99 * nyq), btype="low", fs=fs, output="sos")
    else:
        return v
    y = signal.sosfiltfilt(sos, v)
    y[nan] = np.nan
    return y


def match_curve(h, tw, max_shift=40, dt=0.5):
    """h(TVT)をtwに対しΔシフトしながら正規化相関。真の正解Δ=0。
    戻り: shifts[ft], corr[Δ]。"""
    shifts = np.arange(-max_shift, max_shift + 1)
    out = np.full(len(shifts), np.nan)
    for i, s in enumerate(shifts):
        a = np.roll(h, s)
        m = ~np.isnan(a) & ~np.isnan(tw)
        if m.sum() < 30:
            continue
        aa = a[m] - a[m].mean(); bb = tw[m] - tw[m].mean()
        d = np.sqrt((aa * aa).sum() * (bb * bb).sum())
        if d > 0:
            out[i] = (aa * bb).sum() / d
    return shifts * dt, out


def dominance(shifts, corr):
    """最良ピークの卓越度 = 最良相関 / 2番目に高い局所ピーク相関。
    >1.2程度で一意, ≈1で識別不能(exp074の壁指標)。"""
    c = corr.copy()
    if np.all(np.isnan(c)):
        return np.nan, np.nan, np.nan
    k = np.nanargmax(c)
    best = c[k]; err = abs(shifts[k])
    # 最良ピーク近傍±3binを除いた局所最大
    mask = np.ones(len(c), bool)
    lo = max(0, k - 6); hi = min(len(c), k + 7)
    mask[lo:hi] = False
    runner = np.nanmax(c[mask]) if mask.any() and not np.all(np.isnan(c[mask])) else np.nan
    dom = best / runner if runner and runner > 0 else np.nan
    return err, dom, best


def band_coherence(h, tw, fs=2.0, nperseg=128):
    """真整列でのh↔twの周波数別コヒーレンス(共有地質信号がある帯域=高)。"""
    a, b = h.copy(), tw.copy()
    m = ~np.isnan(a) & ~np.isnan(b)
    if m.sum() < nperseg * 2:
        return np.array([]), np.array([])
    a = a[m] - a[m].mean(); b = b[m] - b[m].mean()
    f, Cxy = signal.coherence(a, b, fs=fs, nperseg=min(nperseg, len(a) // 2))
    return f, Cxy


def phase_surrogate(x, rng):
    """位相ランダム化(PSD保存)サロゲート。真の対応を壊し偽マッチnullを作る。"""
    v = x.copy(); nan = np.isnan(v)
    idx = np.arange(len(v))
    if nan.any():
        v[nan] = np.interp(idx[nan], idx[~nan], v[~nan])
    V = np.fft.rfft(v - v.mean())
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, len(V))); ph[0] = 1
    y = np.fft.irfft(V * ph, n=len(v))
    y[nan] = np.nan
    return y


def prep_well(path, grid_dt=0.5, min_span=60):
    """1井をマッチ可能形に整形。戻り dict or None。
    h_tvt, tw_tvt 同一TVT grid上のGR(まだ帯域処理前)。"""
    w = _lib.load_hz(path)
    tw = _lib.load_tw(path.replace("__horizontal_well", "__typewell"))
    # GRが存在しTVTも有効な範囲
    good = ~np.isnan(w["GR"]) & ~np.isnan(w["TVT"])
    if good.sum() < 100:
        return None
    tlo = np.nanpercentile(w["TVT"][good], 1)
    thi = np.nanpercentile(w["TVT"][good], 99)
    if thi - tlo < min_span:   # TVTが十分動く(地層を横切る)井のみ→マッチが意味を持つ
        return None
    # 共通TVTレンジ(horizontal実測 ∩ typewell)
    lo = max(tlo, np.nanmin(tw["tvt"]))
    hi = min(thi, np.nanmax(tw["tvt"]))
    if hi - lo < min_span:
        return None
    grid = np.arange(lo, hi, grid_dt)
    h_tvt = gr_on_tvt(w["GR"], w["TVT"], grid)
    tw_tvt = np.interp(grid, tw["tvt"], tw["GR"], left=np.nan, right=np.nan)
    if np.mean(~np.isnan(h_tvt)) < 0.5:
        return None
    return dict(wid=w["wid"], grid=grid, h=h_tvt, tw=tw_tvt, span=hi - lo)


if __name__ == "__main__":
    fs = _lib.hz_files()
    n_ok = 0
    errs, doms = [], []
    for p in fs[:60]:
        d = prep_well(p)
        if d is None:
            continue
        n_ok += 1
        sh, c = match_curve(d["h"], d["tw"])
        e, dom, best = dominance(sh, c)
        errs.append(e); doms.append(dom)
    errs = np.array(errs); doms = np.array(doms)
    print(f"マッチ可能井(60中): {n_ok}")
    print(f"broadband: |誤差|中央={np.nanmedian(errs):.1f}ft, 正解±2ft率={np.mean(errs<=2):.0%}, dominance中央={np.nanmedian(doms):.2f}")
