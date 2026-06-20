"""T3: 軌道らせん揺れ + GR位相同期の検定。
仮説: ボアホール・スパイラル(らせん坑井)による standoff変調が GR を周期変調している。
検証:
 (i)  横ぶれ a,b が共通波長で周期的か(コヒーレンス/スペクトルピーク)
 (ii) a-b 位相差が ±90度(らせん quadrature)か
 (iii) GR の同帯域バンドパス成分が wobble と同波長で位相同期するか(magnitude-squared coherence / 位相)
重大注意: X/Y/Z は 0.01ft 量子化、横ぶれ std≈0.02ft。
 → 量子化サロゲート(量子化した白色 + 同センターライン処理)で null を作り、達成可能感度を推定。
"""
import sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

rng = np.random.default_rng(42)
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"

# 解析帯域: らせんピッチ 5-40 ft → 波長帯。fs=1 cycle/ft. 周波数 0.025-0.20 cyc/ft.
F_LO, F_HI = 0.025, 0.20     # helix band (pitch 5-40 ft)
NPERSEG = 256
MIN_SEG = 600                # 横ぶれ解析に必要な最小水平連続長(ft)
QUANT = 0.01                 # 軌道量子化(ft)

hz = _lib.hz_files()
# 多井: 250井をseed固定でサンプル
idx = rng.permutation(len(hz))[:250]
files = [hz[i] for i in sorted(idx)]


def longest_horiz_run(inc, X, minlen):
    """inc>85 かつ X(GR)非NaN の最長連続区間を返す (s,e) or None。"""
    g = (inc > 85) & np.isfinite(X)
    runs = np.diff(np.concatenate(([0], g.astype(int), [0])))
    s = np.where(runs == 1)[0]
    e = np.where(runs == -1)[0]
    best = None
    for a, b in zip(s, e):
        if (b - a) >= minlen and (best is None or (b - a) > (best[1] - best[0])):
            best = (a, b)
    return best


def band_metrics(a, b, gr, fs=1.0):
    """横ぶれ a,b と GR について、helix帯域の各指標を返す。"""
    out = {}
    n = len(a)
    nps = min(NPERSEG, n)
    a = signal.detrend(a); b = signal.detrend(b)
    gr = signal.detrend(gr)
    # --- (i) a,b スペクトル超過(べき/赤色背景に対するピーク) ---
    fa, pa = signal.welch(a, fs=fs, nperseg=nps)
    fb, pb = signal.welch(b, fs=fs, nperseg=nps)
    bandmask = (fa >= F_LO) & (fa <= F_HI)
    # a-b magnitude-squared coherence
    fc, Cab = signal.coherence(a, b, fs=fs, nperseg=nps)
    # cross-spectrum for phase
    fcs, Pab = signal.csd(a, b, fs=fs, nperseg=nps)
    # 帯域内の最大コヒーレンス周波数
    bm = (fc >= F_LO) & (fc <= F_HI)
    if bm.sum() == 0:
        return None
    # ピーク選択: a,b 両方のパワーが強くコヒーレントな点
    score = Cab[bm] * (pa[bm] + pb[bm])
    j = np.where(bm)[0][np.argmax(score)]
    f_peak = fc[j]
    out["f_peak"] = f_peak
    out["wl_peak"] = 1.0 / f_peak
    out["coh_ab"] = Cab[j]
    out["coh_ab_max"] = Cab[bm].max()
    out["coh_ab_band_mean"] = Cab[bm].mean()
    # a-b 位相差(deg)。±90 がらせん quadrature
    out["phase_ab"] = np.degrees(np.angle(Pab[j]))
    # --- (iii) GR の同帯域 coherence (wobble合成 sqrt(a^2+b^2)的に、a と GR / b と GR) ---
    fcg_a, Cag = signal.coherence(a, gr, fs=fs, nperseg=nps)
    fcg_b, Cbg = signal.coherence(b, gr, fs=fs, nperseg=nps)
    # f_peak に最も近いビン
    k = np.argmin(np.abs(fcg_a - f_peak))
    out["coh_gr_a"] = Cag[k]
    out["coh_gr_b"] = Cbg[k]
    out["coh_gr_band_max"] = np.maximum(Cag, Cbg)[(fcg_a >= F_LO) & (fcg_a <= F_HI)].max()
    # GR-a cross phase at peak
    _, Pag = signal.csd(a, gr, fs=fs, nperseg=nps)
    out["phase_gr_a"] = np.degrees(np.angle(Pag[k]))
    return out


def make_quant_surrogate(C, T, true_std_a, true_std_b, fs=1.0):
    """量子化サロゲート: センターライン C(滑らか) + 真の横ぶれ振幅と同等の白色を
    軌道に注入 → 0.01ft量子化 → 同じ cross_track 処理。
    これで「量子化由来 + 平滑由来」の偽コヒーレンス null を作る。"""
    n = len(C)
    # 白色横ぶれ(らせんでない)を局所平面2方向に。振幅は観測 std に合わせる
    noise = np.zeros((n, 3))
    # 接線直交2基底
    e1 = np.zeros((n, 3)); e2 = np.zeros((n, 3))
    up = np.array([0, 0, 1.0])
    for i in range(n):
        t = T[i]
        x = up - np.dot(up, t) * t
        nx = np.linalg.norm(x)
        if nx < 1e-6:
            x = np.array([1.0, 0, 0]) - t[0] * t
            nx = np.linalg.norm(x)
        x /= nx
        y = np.cross(t, x)
        e1[i] = x; e2[i] = y
    wa = rng.normal(0, true_std_a, n)
    wb = rng.normal(0, true_std_b, n)
    P = C + wa[:, None] * e1 + wb[:, None] * e2
    Pq = np.round(P / QUANT) * QUANT  # 量子化
    s, a, b = _lib.cross_track(Pq[:, 0], Pq[:, 1], Pq[:, 2])
    return a, b


def helix_inject(C, T, amp, pitch, fs=1.0):
    """既知振幅 amp(ft)・ピッチ pitch(ft) のらせんを注入して回収可能か測る(感度推定)。"""
    n = len(C)
    s = np.arange(n)  # 1ft 格子
    e1 = np.zeros((n, 3)); e2 = np.zeros((n, 3))
    up = np.array([0, 0, 1.0])
    for i in range(n):
        t = T[i]
        x = up - np.dot(up, t) * t
        nx = np.linalg.norm(x)
        if nx < 1e-6:
            x = np.array([1.0, 0, 0]) - t[0] * t; nx = np.linalg.norm(x)
        x /= nx
        y = np.cross(t, x)
        e1[i] = x; e2[i] = y
    ph = 2 * np.pi * s / pitch
    wa = amp * np.cos(ph)
    wb = amp * np.sin(ph)
    P = C + wa[:, None] * e1 + wb[:, None] * e2
    Pq = np.round(P / QUANT) * QUANT
    sa, a, b = _lib.cross_track(Pq[:, 0], Pq[:, 1], Pq[:, 2])
    return a, b


# ---- メインループ ----
res = []
surr_coh_ab = []   # 量子化null の a-b coherence (帯域max)
n_used = 0
rep = None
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
    gr = w["GR"][sli]
    if not np.all(np.isfinite(gr)):
        # 残ギャップを線形で埋める(短ギャップ補間済だが念のため)
        idxg = np.arange(len(gr))
        good = np.isfinite(gr)
        if good.sum() < len(gr) * 0.9:
            continue
        gr = np.interp(idxg, idxg[good], gr[good])
    s, a, b = _lib.cross_track(X, Y, Z)
    std_a, std_b = np.std(a), np.std(b)
    m = band_metrics(a, b, gr)
    if m is None:
        continue
    m["wid"] = w["wid"]; m["n"] = len(a); m["std_a"] = std_a; m["std_b"] = std_b
    res.append(m)
    n_used += 1

    # 量子化サロゲート null (各井1回, 計算量抑制)
    P = np.vstack([X, Y, Z]).T
    win = min(151, (len(P) // 2) * 2 - 1)
    if win < 11:
        win = 11
    C = np.vstack([signal.savgol_filter(P[:, k], win, 3, mode="interp") for k in range(3)]).T
    T = np.gradient(C, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    sa, sb = make_quant_surrogate(C, T, std_a, std_b)
    ms = band_metrics(sa, sb, gr)
    if ms is not None:
        surr_coh_ab.append(ms["coh_ab_max"])

    if rep is None and len(a) > 1500:
        rep = dict(wid=w["wid"], s=s, a=a, b=b, gr=gr, C=C, T=T,
                   std_a=std_a, std_b=std_b)

import pandas as pd
R = pd.DataFrame(res)
print(f"=== T3 解析: 使用井 {n_used} / サンプル {len(files)} ===")
print(f"横ぶれ std: a 中央 {R['std_a'].median():.4f} ft, b 中央 {R['std_b'].median():.4f} ft")
print(f"  (量子化 {QUANT} ft, 量子化ノイズ std ≈ {QUANT/np.sqrt(12):.4f} ft)")
print()
print("--- (i) a-b コヒーレンス(らせん帯域 0.025-0.20 cyc/ft = pitch 5-40ft) ---")
print(f"  帯域max coh 中央: {R['coh_ab_max'].median():.3f}  (平均 {R['coh_ab_max'].mean():.3f})")
print(f"  帯域mean coh 中央: {R['coh_ab_band_mean'].median():.3f}")
surr = np.array(surr_coh_ab)
print(f"  量子化サロゲート null 帯域max coh: 中央 {np.median(surr):.3f}, 95%ile {np.percentile(surr,95):.3f}, n={len(surr)}")
# 観測 vs null
from scipy import stats
obs = R['coh_ab_max'].to_numpy()
u, pu = stats.mannwhitneyu(obs, surr, alternative='greater')
print(f"  観測 > null (Mann-Whitney one-sided) p = {pu:.4f}")
frac_exceed = np.mean(obs > np.percentile(surr, 95))
print(f"  観測のうち null95%ile超え割合: {frac_exceed:.3f} (null期待 0.05)")
print()
print("--- (ii) a-b 位相差(±90度ならquadrature=らせん) ---")
ph = R['phase_ab'].to_numpy()
print(f"  |位相差| 中央: {np.median(np.abs(ph)):.1f} 度")
# quadrature近傍(75-105度の絶対値)割合
near90 = np.mean((np.abs(ph) > 75) & (np.abs(ph) < 105))
near0 = np.mean(np.abs(ph) < 30)
print(f"  |位相|∈[75,105]度 割合: {near90:.3f} (一様null期待≈0.167)")
print(f"  |位相|<30度 割合: {near0:.3f}")
# Rayleigh: 位相が90度方向に集中しているか。2θで折り返し
# quadrature signature: phase 集中度。circular で。
print()
print("--- (iii) GR バンドパス成分の wobble 同期 ---")
print(f"  coh(GR,a) at peak 中央: {R['coh_gr_a'].median():.3f}")
print(f"  coh(GR,b) at peak 中央: {R['coh_gr_b'].median():.3f}")
print(f"  GR-wobble 帯域max coh 中央: {R['coh_gr_band_max'].median():.3f}")
# GR-wobble null: GR と shuffled wobble。ここでは GR自身のべき背景から、
# coherence期待値は ~1/平均回数。nperseg=256 → segments少で coh膨らむのでnullと比較が必須。
print()

# ---- 感度推定: 既知振幅らせん注入 ----
print("--- 感度推定: 既知らせん注入の回収(代表井) ---")
sens = []
if rep is not None:
    C, T = rep["C"], rep["T"]
    base_a, base_b = rep["a"], rep["b"]
    nps = min(NPERSEG, len(base_a))
    for amp in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
        for pitch in [10.0, 20.0]:
            ia, ib = helix_inject(C, T, amp, pitch)
            # 注入らせん帯域での a-b coherence
            f_inj = 1.0 / pitch
            fc, Cab = signal.coherence(signal.detrend(ia), signal.detrend(ib), fs=1.0, nperseg=nps)
            k = np.argmin(np.abs(fc - f_inj))
            # 注入なし(量子化白色)サロゲート同pitchビンの coherence と比較
            sa0, sb0 = make_quant_surrogate(C, T, rep["std_a"], rep["std_b"])
            fc0, Cab0 = signal.coherence(signal.detrend(sa0), signal.detrend(sb0), fs=1.0, nperseg=nps)
            k0 = np.argmin(np.abs(fc0 - f_inj))
            sens.append((amp, pitch, Cab[k], Cab0[k0]))
            print(f"  amp={amp:.3f}ft pitch={pitch:.0f}ft : inj coh={Cab[k]:.3f}  null coh={Cab0[k0]:.3f}  検出={'YES' if Cab[k]>0.5 and Cab[k]>Cab0[k0]+0.2 else 'no'}")

# 検出閾(coh>0.5 かつ null+0.2 超え)を満たす最小 amp
floor = None
for amp, pitch, c, c0 in sens:
    if c > 0.5 and c > c0 + 0.2:
        if floor is None or amp < floor:
            floor = amp
print(f"\n  → 検出可能最小らせん振幅(感度床) ≈ {floor} ft" if floor else "\n  → 検出床: 0.2ftでも未検出")

# ================= 図 =================
fig = plt.figure(figsize=(15, 11))

# (1) 代表井 wobble a,b
ax1 = fig.add_subplot(3, 2, 1)
if rep is not None:
    L = min(1500, len(rep["a"]))
    ax1.plot(rep["s"][:L], rep["a"][:L], lw=0.8, label=f"横ぶれ a (std={rep['std_a']:.3f}ft)")
    ax1.plot(rep["s"][:L], rep["b"][:L], lw=0.8, label=f"横ぶれ b (std={rep['std_b']:.3f}ft)")
    ax1.axhline(0, color="k", lw=0.4)
    ax1.set_title(f"代表井 {rep['wid']} の横ぶれ2成分(らせんなら90度位相差)")
    ax1.set_xlabel("弧長 [ft]"); ax1.set_ylabel("横ぶれ [ft]")
    ax1.legend(fontsize=8)

# (2) 代表井 a-b coherence スペクトル + 量子化null
ax2 = fig.add_subplot(3, 2, 2)
if rep is not None:
    nps = min(NPERSEG, len(rep["a"]))
    fc, Cab = signal.coherence(signal.detrend(rep["a"]), signal.detrend(rep["b"]), fs=1.0, nperseg=nps)
    sa0, sb0 = make_quant_surrogate(rep["C"], rep["T"], rep["std_a"], rep["std_b"])
    fc0, Cab0 = signal.coherence(signal.detrend(sa0), signal.detrend(sb0), fs=1.0, nperseg=nps)
    ax2.plot(fc, Cab, label="観測 a-b coherence", lw=1.2)
    ax2.plot(fc0, Cab0, label="量子化白色サロゲート(null)", lw=1.0, alpha=0.8)
    ax2.axvspan(F_LO, F_HI, color="orange", alpha=0.15, label="らせん帯域(pitch5-40ft)")
    ax2.set_xlim(0, 0.5)
    ax2.set_title("a-b マグニチュード二乗コヒーレンス")
    ax2.set_xlabel("周波数 [cycle/ft]"); ax2.set_ylabel("coherence")
    ax2.legend(fontsize=8)

# (3) a-b coherence 帯域max: 観測 vs null ヒスト
ax3 = fig.add_subplot(3, 2, 3)
ax3.hist(obs, bins=30, alpha=0.6, density=True, label=f"観測(n={len(obs)})")
ax3.hist(surr, bins=30, alpha=0.6, density=True, label=f"量子化null(n={len(surr)})")
ax3.axvline(np.percentile(surr, 95), color="r", ls="--", lw=1, label="null 95%ile")
ax3.set_title(f"a-b 帯域max coherence: 観測 vs null  (p={pu:.3f})")
ax3.set_xlabel("帯域max coherence"); ax3.set_ylabel("密度")
ax3.legend(fontsize=8)

# (4) a-b 位相差ヒスト(quadrature検定)
ax4 = fig.add_subplot(3, 2, 4)
ax4.hist(ph, bins=36, range=(-180, 180), alpha=0.7, color="purple")
for v in [-90, 90]:
    ax4.axvline(v, color="r", ls="--", lw=1)
ax4.axvline(0, color="g", ls="--", lw=1)
ax4.set_title(f"a-b 位相差 (±90度=らせんquadrature)\n[75,105]度割合={near90:.2f} vs 一様0.167")
ax4.set_xlabel("位相差 [度]"); ax4.set_ylabel("井数")

# (5) GR-wobble coherence 観測 vs null的比較
ax5 = fig.add_subplot(3, 2, 5)
ax5.hist(R['coh_gr_band_max'].to_numpy(), bins=30, alpha=0.7, color="teal")
ax5.set_title(f"GR-wobble 帯域max coherence (中央={R['coh_gr_band_max'].median():.2f})\n少セグメントで膨らむため絶対値でなく分布形を見る")
ax5.set_xlabel("coherence"); ax5.set_ylabel("井数")

# (6) 感度曲線
ax6 = fig.add_subplot(3, 2, 6)
if sens:
    sdf = pd.DataFrame(sens, columns=["amp", "pitch", "coh", "coh_null"])
    for pitch, g in sdf.groupby("pitch"):
        ax6.plot(g["amp"], g["coh"], "o-", label=f"注入coh pitch={pitch:.0f}ft")
        ax6.plot(g["amp"], g["coh_null"], "x--", alpha=0.6, label=f"null pitch={pitch:.0f}ft")
    ax6.axhline(0.5, color="r", ls=":", label="検出閾0.5")
    ax6.set_xscale("log")
    ax6.set_title(f"感度: 既知らせん振幅 vs 回収coherence\n感度床≈{floor}ft" if floor else "感度床: 0.2ftでも未検出")
    ax6.set_xlabel("注入らせん振幅 [ft]"); ax6.set_ylabel("coherence")
    ax6.legend(fontsize=7)

plt.tight_layout()
figpath = os.path.join(HERE, "t3_helix_wobble.png")
plt.savefig(figpath, dpi=110)
print(f"\n図保存: {figpath}")

# サマリ数値を最後に
print("\n=== サマリ ===")
print(f"n_wells={n_used}")
print(f"obs a-b coh median={R['coh_ab_max'].median():.3f}, null median={np.median(surr):.3f}, p={pu:.4f}")
print(f"phase[75,105]frac={near90:.3f} (null 0.167)")
print(f"GR-a coh median={R['coh_gr_a'].median():.3f}")
print(f"sensitivity_floor={floor} ft")
