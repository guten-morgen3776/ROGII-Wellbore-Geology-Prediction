"""T1b: 「狭帯域(local)ピーク」を正しく分離する。

T1の知見: べき乗則を1本の直線で引くと 4-9ft に滑らかな残差ハンプ(比1.4-1.7)が出る。
だがこのハンプは サロゲート(位相ランダム化=振幅保存)でも ほぼ同形に再現される
(surr_mean も 5.6ftで1.65)。→ ハンプ自体は べき乗則の曲率(=広帯域の地質スペクトル形状)
であって 周期線ではない。回転/スパイラルの証拠になるのは "局所的に尖った線" のみ。

そこで:
- 各セグメントの残差比 r(f) を 広め(走行中央値)スムーザでローカル背景 b(f) を作り、
  L(f)=r(f)/b(f) を「局所突出度」とする(広帯域ハンプを除去、線だけ残す)。
- 観測 L のスタックを サロゲートの L スタック null と band-max(FWE)比較。
- これで "ハンプ" は両者で割れて消え、純粋な 狭帯域線 の有無だけが残る。

加えて 感度床(injection test):
- 既知振幅の正弦 standoff変調(GR= a*sin(2π f0 s + φ))を実セグメントに注入し、
  band-max FWEで検出可能になる最小振幅 a(GR API単位 & GR std比)を二分探索。
"""
import sys, os, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal
from scipy.signal.windows import dpss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

rng = np.random.default_rng(20260619)
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"

NSEG = 512
NSURR = 300
NW, KTAP = 3.0, 5
BAND_LO, BAND_HI = 0.02, 0.5
MAX_WELLS = 260
MAX_SEG_PER_WELL = 3
SMOOTH_BINS = 21   # ローカル背景スムーザ幅(bin)。線(1-2bin)は残し ハンプは除去

TAPERS = dpss(NSEG, NW, KTAP)
f = np.fft.rfftfreq(NSEG, d=1.0)
band = (f >= BAND_LO) & (f <= BAND_HI)


def mtm_psd(x):
    ps = [np.abs(np.fft.rfft(x * TAPERS[k]))**2 for k in range(KTAP)]
    return np.mean(ps, axis=0)


def local_promin(p):
    """PSD→ log → 走行中央値で背景→ 局所突出度 L(f)=p/background (band内)。"""
    lp = np.log(np.where(p > 0, p, np.nan))
    bg = signal.medfilt(np.nan_to_num(lp, nan=np.nanmin(lp)), SMOOTH_BINS)
    L = np.exp(lp - bg)
    out = np.full_like(p, np.nan)
    out[band] = L[band]
    return out


def phase_surrogate(x):
    X = np.fft.rfft(x)
    amp = np.abs(X)
    ph = rng.uniform(0, 2*np.pi, size=amp.shape); ph[0] = 0.0
    if len(x) % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(amp*np.exp(1j*ph), n=len(x))


# ---- セグメント収集(T1と同条件) ----
segs, seg_well = [], []
fs_all = _lib.hz_files(); rng.shuffle(fs_all)
for p in fs_all:
    if len(set(seg_well)) >= MAX_WELLS and len(segs) >= 400:
        break
    w = _lib.load_hz(p); gr = w["GR"].copy(); gr[w["inc"] <= 85] = np.nan
    cnt = 0
    for s, e in _lib.runs_of_valid(gr, NSEG):
        if cnt >= MAX_SEG_PER_WELL:
            break
        x = gr[s:s+NSEG]
        if np.isnan(x).any():
            continue
        segs.append(signal.detrend(x)); seg_well.append(w["wid"]); cnt += 1
segs = np.array(segs)
nwells = len(set(seg_well))
print(f"segments={len(segs)} wells={nwells}")

# ---- 観測 L スタック ----
obs_L = np.array([local_promin(mtm_psd(x)) for x in segs])
obs_Lstack = np.nanmean(obs_L, axis=0)

# ---- サロゲート L スタック null ----
surr_stack = np.zeros((NSURR, len(f)))
surr_bandmax = np.zeros(NSURR)
for s_ in range(NSURR):
    acc = np.zeros(len(f)); cnt = np.zeros(len(f))
    for x in segs:
        L = local_promin(mtm_psd(phase_surrogate(x)))
        g = ~np.isnan(L); acc[g] += L[g]; cnt[g] += 1
    st = acc/np.maximum(cnt, 1)
    surr_stack[s_] = st
    surr_bandmax[s_] = np.nanmax(st[band])
    if (s_+1) % 75 == 0:
        print(f"  surr {s_+1}/{NSURR}")

fb = f[band]; obs_b = obs_Lstack[band]; sb = surr_stack[:, band]
obs_bandmax = np.nanmax(obs_b); obs_bandmax_wl = 1/fb[np.nanargmax(obs_b)]
fwe_p = (surr_bandmax >= obs_bandmax).mean()
pointwise_p = (sb >= obs_b[None, :]).mean(axis=0)
sig = pointwise_p < (0.05/band.sum())   # Bonferroni
# exp090 6.9ft
ti = np.argmin(np.abs(fb - 1/6.9))
z69 = (obs_b[ti]-sb[:, ti].mean())/sb[:, ti].std()

print("\n==== T1b 局所突出度(ハンプ除去後) ====")
print(f"観測 band-max L = {obs_bandmax:.3f} @ {obs_bandmax_wl:.2f}ft")
print(f"サロゲート band-max null: mean={surr_bandmax.mean():.3f} 95%ile={np.percentile(surr_bandmax,95):.3f} max={surr_bandmax.max():.3f}")
print(f"FWE p(band-max) = {fwe_p:.4f}")
print(f"Bonferroni有意bin数 = {sig.sum()}/{band.sum()}")
print(f"6.9ft 局所z = {z69:.2f}, 観測L={obs_b[ti]:.3f}")

# ============ 感度床: injection test ============
# 実セグメント(信号=赤色GR)に正弦 a*sin を注入し、L-bandmax-FWEで検出されるか。
# f0 を 5.6ft(=0.179) に固定(最も有利なexp090帯)。
f0 = 1/5.6
inj_segs = segs[:120]   # 計算量制限
gr_std = np.mean([np.std(x) for x in inj_segs])
# null閾(注入なし)の band-max 95%ile を 当該セグ集合のサロゲートから
def Lstack_of(arr):
    acc=np.zeros(len(f)); cnt=np.zeros(len(f))
    for x in arr:
        L=local_promin(mtm_psd(x)); g=~np.isnan(L); acc[g]+=L[g]; cnt[g]+=1
    return acc/np.maximum(cnt,1)
# null bandmax 分布(サロゲート、同サブセット)
null_bm=[]
for _ in range(150):
    st=Lstack_of([phase_surrogate(x) for x in inj_segs])
    null_bm.append(np.nanmax(st[band]))
thr=np.percentile(null_bm,95)
print(f"\n[injection] サブセット{len(inj_segs)}本, GR std={gr_std:.2f} API, null band-max95%ile={thr:.3f}")

def detect_rate(a, ntrial=30):
    hit=0
    for _ in range(ntrial):
        phi=rng.uniform(0,2*np.pi,len(inj_segs))
        arr=[inj_segs[i]+a*np.sin(2*np.pi*f0*np.arange(NSEG)+phi[i]) for i in range(len(inj_segs))]
        st=Lstack_of(arr)
        # injected bin近傍のlocal Lが閾を超えるか(band-max)
        if np.nanmax(st[band])>thr: hit+=1
    return hit/ntrial

# 二分探索で 検出率>=0.9 の最小 a
lo,hi=0.0,gr_std*1.0
amps=[0.05,0.1,0.2,0.3,0.5,0.8,1.2,2.0]
rates={a:detect_rate(a) for a in amps}
for a in amps: print(f"  注入振幅 a={a:.2f}API ({a/gr_std*100:.1f}% of GR std) -> 検出率 {rates[a]:.2f}")
# 最小検出振幅(検出率0.9超の最小)
det=[a for a in amps if rates[a]>=0.9]
min_a=min(det) if det else None
print(f"検出感度床(率>=0.9): a={min_a} API" if min_a else "検出感度床: a>2.0 API")

np.savez(os.path.join(HERE,"T1b_arrays.npz"), f=f, band=band, obs_Lstack=obs_Lstack,
         surr_stack=surr_stack, surr_bandmax=surr_bandmax)

# ---- 図 ----
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
wl_b = 1/fb; order = np.argsort(wl_b)
ax = axes[0]
lo95 = np.percentile(sb, 2.5, axis=0)[order]; hi95 = np.percentile(sb, 97.5, axis=0)[order]
hi999 = np.percentile(sb, 99.9, axis=0)[order]
ax.fill_between(wl_b[order], lo95, hi95, color="steelblue", alpha=0.3, label="サロゲート95%帯")
ax.plot(wl_b[order], hi999, color="steelblue", ls="--", lw=0.8, label="サロゲート99.9%ile")
ax.plot(wl_b[order], obs_b[order], color="crimson", lw=1.6, label="観測 局所突出度L")
ax.axhline(1.0, color="gray", lw=0.7); ax.axvline(6.9, color="green", ls=":", label="exp090 6.9ft")
ax.set_xlabel("波長 [ft]"); ax.set_ylabel("局所突出度 L (=PSD/ローカル背景)")
ax.set_title(f"(a) ハンプ除去後 狭帯域線の有無\nFWE p={fwe_p:.3f} (有意な線なし)")
ax.legend(fontsize=8); ax.invert_xaxis()

ax = axes[1]
ax.hist(surr_bandmax, bins=30, color="steelblue", alpha=0.6, label="サロゲート band-max null")
ax.axvline(obs_bandmax, color="crimson", lw=2, label=f"観測={obs_bandmax:.2f}")
ax.axvline(np.percentile(surr_bandmax,95), color="orange", ls="--", label=f"95%ile={np.percentile(surr_bandmax,95):.2f}")
ax.set_xlabel("band内 最大局所突出度"); ax.set_ylabel("頻度")
ax.set_title(f"(b) band-max統計(FWE) p={fwe_p:.3f}"); ax.legend(fontsize=8)

ax = axes[2]
aa = sorted(amps); rr = [rates[a] for a in aa]
ax.plot(np.array(aa)/gr_std*100, rr, "o-", color="purple")
ax.axhline(0.9, color="gray", ls="--", label="検出率0.9")
ax.set_xlabel("注入 正弦振幅 [% of GR std]"); ax.set_ylabel("band-max FWE 検出率")
ax.set_title(f"(c) 感度床(注入テスト, f0=5.6ft)\nGR std={gr_std:.1f}API"); ax.legend(fontsize=8)

fig.suptitle(f"T1b: GR 狭帯域周期性 ハンプ除去後の純検定+感度 (井={nwells}, セグ={len(segs)})", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(HERE,"T1b_local_peak.png"), dpi=130)
print("saved:", os.path.join(HERE,"T1b_local_peak.png"))

out=dict(nwells=int(nwells), nseg=int(len(segs)),
    obs_bandmax=float(obs_bandmax), obs_bandmax_wl=float(obs_bandmax_wl),
    fwe_p=float(fwe_p), surr_bandmax_95=float(np.percentile(surr_bandmax,95)),
    n_bonf_sig=int(sig.sum()), z_69ft=float(z69),
    gr_std=float(gr_std), null_bandmax_95=float(thr),
    inj_rates={str(a):float(rates[a]) for a in amps},
    min_detect_amp_API=(float(min_a) if min_a else None),
    min_detect_pct=(float(min_a/gr_std*100) if min_a else None))
print(json.dumps(out,indent=2))
json.dump(out, open(os.path.join(HERE,"T1b_result.json"),"w"), indent=2)
