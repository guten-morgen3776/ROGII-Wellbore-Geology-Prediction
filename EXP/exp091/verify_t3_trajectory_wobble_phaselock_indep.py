"""独立再確認: T3 軌道らせん揺れ + GR位相同期。
敵対的に下記を検証:
 (1) a-b coherence の観測 vs 量子化白色null を別seed・別井集合で再現するか。
     かつ「観測<null」が refute の根拠として妥当か(白色nullがそもそも何を表すか)。
 (2) 感度床 0.005ft 主張の妥当性: 位相コヒーレントらせんを実センターラインに注入→量子化→回収coherence。
     現実的振幅(standoff数mm〜数cm)で本当に検出できるか。null(量子化白色)との分離を厳密に。
 (3) もし弱いらせんが実在したら、観測a-b coherenceがwhite-null未満になり得るか(=refuteのfalse confidence懸念)。
     → 量子化白色null + 微小らせん注入 で観測レベルの coherence が出るか感度を再確認。
"""
import sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal, stats

rng = np.random.default_rng(2025)  # 独立seed
F_LO, F_HI = 0.025, 0.20
NPERSEG = 256
MIN_SEG = 600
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


def band_coh_max(x, y, nps):
    fc, C = signal.coherence(signal.detrend(x), signal.detrend(y), fs=1.0, nperseg=nps)
    bm = (fc >= F_LO) & (fc <= F_HI)
    return C[bm].max() if bm.any() else np.nan


def local_basis(C):
    n = len(C)
    T = np.gradient(C, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    up = np.array([0, 0, 1.0])
    e1 = np.zeros((n, 3)); e2 = np.zeros((n, 3))
    for i in range(n):
        t = T[i]; x = up - np.dot(up, t) * t; nx = np.linalg.norm(x)
        if nx < 1e-6: x = np.array([1.0, 0, 0]) - t[0] * t; nx = np.linalg.norm(x)
        x /= nx; e1[i] = x; e2[i] = np.cross(t, x)
    return T, e1, e2


def centerline(P):
    n = len(P); win = min(151, (n // 2) * 2 - 1)
    if win < 11: win = 11
    return np.vstack([signal.savgol_filter(P[:, k], win, 3, mode="interp") for k in range(3)]).T


# ====== (1) 観測 a-b coherence vs 量子化白色 null (独立再現) ======
obs_coh = []; null_coh = []
reps = []
for p in files:
    try:
        w = _lib.load_hz(p)
    except Exception:
        continue
    seg = longest_horiz_run(w["inc"], w["GR"], MIN_SEG)
    if seg is None:
        continue
    sli = slice(*seg)
    X, Y, Z = w["X"][sli], w["Y"][sli], w["Z"][sli]
    s, a, b = _lib.cross_track(X, Y, Z)
    nps = min(NPERSEG, len(a))
    obs_coh.append(band_coh_max(a, b, nps))
    # 量子化白色null: センターライン + 観測std白色 + 量子化 + 同処理
    P = np.vstack([X, Y, Z]).T
    C = centerline(P); T, e1, e2 = local_basis(C)
    sa_std, sb_std = np.std(a), np.std(b)
    wa = rng.normal(0, sa_std, len(C)); wb = rng.normal(0, sb_std, len(C))
    Pn = C + wa[:, None] * e1 + wb[:, None] * e2
    Pq = np.round(Pn / QUANT) * QUANT
    s2, na, nb = _lib.cross_track(Pq[:, 0], Pq[:, 1], Pq[:, 2])
    null_coh.append(band_coh_max(na, nb, min(NPERSEG, len(na))))
    if len(reps) < 3 and len(a) > 2000:
        reps.append((w["wid"], C, T, e1, e2, sa_std, sb_std, a, b))

obs_coh = np.array(obs_coh); null_coh = np.array(null_coh)
u, pu = stats.mannwhitneyu(obs_coh, null_coh, alternative='greater')
print(f"=== (1) a-b 帯域max coherence (独立seed, n={len(obs_coh)}井) ===")
print(f"  観測 中央 {np.median(obs_coh):.3f}  (平均 {np.mean(obs_coh):.3f})")
print(f"  量子化白色null 中央 {np.median(null_coh):.3f} 95%ile {np.percentile(null_coh,95):.3f}")
print(f"  観測>null one-sided p={pu:.4f}  観測のnull95超え割合={np.mean(obs_coh>np.percentile(null_coh,95)):.3f}")
# 逆向き: 観測<null か(refuteの根拠) two-sided
print(f"  観測<null one-sided p={stats.mannwhitneyu(obs_coh, null_coh, alternative='less')[1]:.4f}")

# ====== (2)+(3) 感度床: 位相コヒーレントらせん注入 → 量子化 → 回収coh, null分離 ======
print("\n=== (2) 感度床: 位相コヒーレントらせん注入 (代表3井平均) ===")
amps = [0.002, 0.005, 0.01, 0.02, 0.05]
pitches = [15.0]
# 各代表井で注入し、注入帯域ビンの coh と、量子化白色null同ビン coh を比較
for amp in amps:
    for pitch in pitches:
        inj_cohs = []; null_cohs = []
        for (wid, C, T, e1, e2, sa_std, sb_std, a0, b0) in reps:
            n = len(C); ii = np.arange(n)
            ph = 2 * np.pi * ii / pitch
            # らせん注入: 振幅amp、quadrature。+ 実データの非らせん横ぶれ(白色std)も重畳して現実的に
            wa = amp * np.cos(ph) + rng.normal(0, sa_std, n)
            wb = amp * np.sin(ph) + rng.normal(0, sb_std, n)
            P = C + wa[:, None] * e1 + wb[:, None] * e2
            Pq = np.round(P / QUANT) * QUANT
            s, ia, ib = _lib.cross_track(Pq[:, 0], Pq[:, 1], Pq[:, 2])
            nps = min(NPERSEG, n)
            fc, Cab = signal.coherence(signal.detrend(ia), signal.detrend(ib), fs=1.0, nperseg=nps)
            k = np.argmin(np.abs(fc - 1.0/pitch))
            inj_cohs.append(Cab[k])
            # null同ビン
            wa0 = rng.normal(0, sa_std, n); wb0 = rng.normal(0, sb_std, n)
            Pn = C + wa0[:, None] * e1 + wb0[:, None] * e2
            Pqn = np.round(Pn / QUANT) * QUANT
            s, na, nb = _lib.cross_track(Pqn[:, 0], Pqn[:, 1], Pqn[:, 2])
            fc0, Cab0 = signal.coherence(signal.detrend(na), signal.detrend(nb), fs=1.0, nperseg=min(NPERSEG, n))
            null_cohs.append(Cab0[np.argmin(np.abs(fc0 - 1.0/pitch))])
        det = (np.mean(inj_cohs) > 0.5) and (np.mean(inj_cohs) > np.mean(null_cohs) + 0.2)
        print(f"  amp={amp:.3f}ft pitch={pitch:.0f}ft: inj coh={np.mean(inj_cohs):.3f}+-{np.std(inj_cohs):.2f}  null coh={np.mean(null_cohs):.3f}  検出={'YES' if det else 'no'}")

# ====== (4) 重要: 注入したのに白色重畳で観測レベル(0.18)未満になり得るか ======
# = 実データのa-b coh中央0.18 が「らせん無し」と整合するか、微小らせんでも説明できるか
print("\n=== (3) 観測coh中央(~0.18)に必要ならせん振幅(realistic wobble std重畳下) ===")
# realistic: observed std ~0.02ft. らせん振幅を変え、a-b帯域max coh が観測中央に達するか
target = np.median(obs_coh)
print(f"  観測a-b帯域max coh 中央 = {target:.3f}")
for amp in [0.0, 0.002, 0.005, 0.01, 0.02]:
    cohs = []
    for (wid, C, T, e1, e2, sa_std, sb_std, a0, b0) in reps:
        n = len(C); ii = np.arange(n); ph = 2*np.pi*ii/15.0
        wa = amp*np.cos(ph) + rng.normal(0, sa_std, n)
        wb = amp*np.sin(ph) + rng.normal(0, sb_std, n)
        P = C + wa[:,None]*e1 + wb[:,None]*e2
        Pq = np.round(P/QUANT)*QUANT
        s, ia, ib = _lib.cross_track(Pq[:,0], Pq[:,1], Pq[:,2])
        cohs.append(band_coh_max(ia, ib, min(NPERSEG, n)))
    print(f"  らせんamp={amp:.3f}ft: a-b帯域max coh={np.mean(cohs):.3f}+-{np.std(cohs):.2f}")
