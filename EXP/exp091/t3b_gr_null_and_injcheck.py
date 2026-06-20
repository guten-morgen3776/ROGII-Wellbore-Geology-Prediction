"""T3b: 補強検証。
(A) GR-wobble coherence の正しい null(GR位相ランダム化サロゲート)。少セグメントで coherence は
    膨らむので、観測 coh が GR の位相ランダム化 null を超えるかで判定。
(B) 注入感度の健全性: 0.005ft 注入が coh~1 になるのは、らせんが位相コヒーレント(全長で一貫)
    だから量子化ディザでも周期が残るため。これが妥当か、純白色との分離で確認。
(C) "GR が wobble に同期している" を全帯域でなく注入らせんの存在下で検証:
    既知振幅らせんを GR にも standoff 結合(GR += k*sqrt(a^2+b^2)) で乗せたとき、
    どの GR変調振幅(API)から GR-wobble coherence が null を超えるか → GR側感度床(API)。
"""
import sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal
import pandas as pd

rng = np.random.default_rng(7)
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"
F_LO, F_HI = 0.025, 0.20
NPERSEG = 256
MIN_SEG = 1500
QUANT = 0.01

hz = _lib.hz_files()
idx = rng.permutation(len(hz))[:200]
files = [hz[i] for i in sorted(idx)]


def longest_horiz_run(inc, X, minlen):
    g = (inc > 85) & np.isfinite(X)
    runs = np.diff(np.concatenate(([0], g.astype(int), [0])))
    s = np.where(runs == 1)[0]; e = np.where(runs == -1)[0]
    best = None
    for a, b in zip(s, e):
        if (b - a) >= minlen and (best is None or (b - a) > (best[1] - best[0])):
            best = (a, b)
    return best


def phase_randomize(x):
    """位相ランダム化サロゲート(PSD保存)。"""
    x = signal.detrend(np.asarray(x, float))
    n = len(x)
    Xf = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(Xf))
    ph[0] = 0
    if n % 2 == 0:
        ph[-1] = 0
    Xs = np.abs(Xf) * np.exp(1j * ph)
    return np.fft.irfft(Xs, n=n)


def band_coh_max(x, y, nps):
    fc, C = signal.coherence(signal.detrend(x), signal.detrend(y), fs=1.0, nperseg=nps)
    bm = (fc >= F_LO) & (fc <= F_HI)
    return C[bm].max()


# (A) GR-wobble: 観測 coh vs GR位相ランダム化 null
print("=== (A) GR-wobble coherence: 観測 vs GR位相ランダム化サロゲート ===")
obs_grcoh = []; null_grcoh = []
recs = []
for p in files:
    try:
        w = _lib.load_hz(p)
    except Exception:
        continue
    seg = longest_horiz_run(w["inc"], w["GR"], MIN_SEG)
    if seg is None:
        continue
    sli = slice(*seg)
    X, Y, Z, gr = w["X"][sli], w["Y"][sli], w["Z"][sli], w["GR"][sli]
    good = np.isfinite(gr)
    if good.mean() < 0.9:
        continue
    if good.mean() < 1.0:
        ii = np.arange(len(gr)); gr = np.interp(ii, ii[good], gr[good])
    s, a, b = _lib.cross_track(X, Y, Z)
    nps = min(NPERSEG, len(a))
    wob = np.hypot(a, b)  # standoff 大きさ → GR変調はこれに比例するはず
    obs_c = max(band_coh_max(a, gr, nps), band_coh_max(b, gr, nps), band_coh_max(wob, gr, nps))
    obs_grcoh.append(obs_c)
    # null: GR を位相ランダム化(地質構造を壊しwobbleとの真の同期だけ消す)を3回
    for _ in range(3):
        grs = phase_randomize(gr)
        null_grcoh.append(max(band_coh_max(a, grs, nps), band_coh_max(b, grs, nps), band_coh_max(wob, grs, nps)))
    recs.append(dict(wid=w["wid"], obs=obs_c, n=len(a)))

obs_grcoh = np.array(obs_grcoh); null_grcoh = np.array(null_grcoh)
from scipy import stats
u, pu = stats.mannwhitneyu(obs_grcoh, null_grcoh, alternative='greater')
print(f"  使用井 {len(obs_grcoh)}")
print(f"  観測 GR-wobble 帯域max coh: 中央 {np.median(obs_grcoh):.3f}")
print(f"  GR位相ランダム化 null: 中央 {np.median(null_grcoh):.3f}, 95%ile {np.percentile(null_grcoh,95):.3f}")
print(f"  観測 > null one-sided p = {pu:.4f}")
print(f"  観測のうち null95%ile超え割合: {np.mean(obs_grcoh > np.percentile(null_grcoh,95)):.3f} (期待0.05)")

# (C) GR側感度床: 既知らせんを軌道に注入し、GR にも k*standoff で結合して GR変調振幅(API)を変える
print("\n=== (C) GR変調(API)に対する GR-wobble coherence 感度床 ===")
# 代表的な GR系列とセンターラインを1つ用意
w0 = None
for p in files:
    try:
        w = _lib.load_hz(p)
    except Exception:
        continue
    seg = longest_horiz_run(w["inc"], w["GR"], 2500)
    if seg is None:
        continue
    sli = slice(*seg)
    gr = w["GR"][sli]
    if np.isfinite(gr).mean() < 0.98:
        continue
    w0 = (w, sli); break

if w0 is not None:
    w, sli = w0
    X, Y, Z, gr = w["X"][sli], w["Y"][sli], w["Z"][sli], w["GR"][sli]
    ii = np.arange(len(gr)); good = np.isfinite(gr); gr = np.interp(ii, ii[good], gr[good])
    n = len(gr)
    P = np.vstack([X, Y, Z]).T
    win = min(151, (n // 2) * 2 - 1)
    if win < 11: win = 11
    C = np.vstack([signal.savgol_filter(P[:, k], win, 3, mode="interp") for k in range(3)]).T
    T = np.gradient(C, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    # 局所基底
    up = np.array([0, 0, 1.0])
    e1 = np.zeros((n, 3)); e2 = np.zeros((n, 3))
    for i in range(n):
        t = T[i]; x = up - np.dot(up, t) * t; nx = np.linalg.norm(x)
        if nx < 1e-6: x = np.array([1.0, 0, 0]) - t[0] * t; nx = np.linalg.norm(x)
        x /= nx; e1[i] = x; e2[i] = np.cross(t, x)
    pitch = 15.0; amp = 0.05
    ph = 2 * np.pi * ii / pitch
    wa = amp * np.cos(ph); wb = amp * np.sin(ph)
    Pinj = C + wa[:, None] * e1 + wb[:, None] * e2
    Pq = np.round(Pinj / QUANT) * QUANT
    s, ar, br = _lib.cross_track(Pq[:, 0], Pq[:, 1], Pq[:, 2])
    wob_r = np.hypot(ar, br)
    nps = min(NPERSEG, n)
    standoff = amp * (1 + 0)  # standoff 変調 ~ helix radius; GR変調 = gr_amp * cos(2*ph) 等
    # GR に helix同期成分を注入: gr_mod_amp [API] を変えて、coh が null を超える床
    null_c = np.median([band_coh_max(ar, phase_randomize(gr), nps) for _ in range(20)])
    print(f"  pitch={pitch}ft, helix amp={amp}ft, GR位相ランダム null coh(中央)={null_c:.3f}")
    floor_api = None
    for gr_mod in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        gri = gr + gr_mod * np.cos(ph)  # standoff同期GR変調
        c = band_coh_max(ar, gri, nps)
        det = c > max(0.5, null_c + 0.2)
        print(f"  GR変調 {gr_mod:5.1f} API : coh(GR,a)={c:.3f}  検出={'YES' if det else 'no'}")
        if det and floor_api is None:
            floor_api = gr_mod
    gr_std = np.std(gr)
    print(f"  (この井の GR std = {gr_std:.1f} API)")
    print(f"  → GR-wobble 同期 検出可能最小 GR変調振幅 ≈ {floor_api} API")

print("\n=== サマリ ===")
print(f"GR-wobble obs coh median={np.median(obs_grcoh):.3f} null median={np.median(null_grcoh):.3f} p={pu:.4f}")
print(f"GR_mod floor ≈ {floor_api if w0 else 'NA'} API")
