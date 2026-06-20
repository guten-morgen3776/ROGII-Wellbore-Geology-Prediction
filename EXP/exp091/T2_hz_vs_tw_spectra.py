"""T2: typewell(非回転参照) vs horizontal(LWD回転) のGRスペクトル/周期性比較。

決定的弁別:
 - horizontal GR(LWD,回転工具)とtypewell GR(垂直参照井, 非回転の可能性)を
   同一 cycles/ft 軸で比較。
 - サンプリング差を厳密に揃える: typewellは0.5ft格子→1ftへ間引き(decimate)し
   horizontal(1ft)と同じNyquist(0.5 cycles/ft)に。
 - 比較項目:
   (1) スペクトル傾き(べき乗則指数) — 地質起源なら両者同じはず。
   (2) 2-50ft帯のべき除去後残差ピーク高さ(最大残差比) — horizontalにのみ超過
       ピーク→LWD取得固有(回転/スパイラル)支持。両者同形→地質起源。
   (3) 井をまたいだ分布の差の有意性: Mann-Whitney U + KS。
 - サロゲートnull: 各horizontal区間に対し位相ランダム化サロゲートを作り、
   観測残差ピークがnullを超えるか(=多重比較・赤色雑音の偶然ピークを排除)。
"""
import sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal, stats
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

SEED = 12345
rng = np.random.default_rng(SEED)

HZ = _lib.hz_files()
TW = _lib.tw_files()
# id -> path
hzmap = {_lib.well_id(p): p for p in HZ}
twmap = {_lib.well_id(p): p for p in TW}
ids = sorted(set(hzmap) & set(twmap))

# 多井: 全773で集計値は計算可だが時間配慮し250井サブサンプル(seed固定)。
N_USE = 250
use_ids = list(rng.permutation(ids))[:N_USE]
print(f"使用井数 {len(use_ids)} / {len(ids)} (seed={SEED})")

# 解析帯域(cycles/ft): 2-50ft 波長 -> 0.02 .. 0.5 cycles/ft
LO, HI = 0.02, 0.45      # powerlaw fit / residual band
WL_LO, WL_HI = 2.0, 50.0 # ピーク探索 波長帯
F_PEAK_LO, F_PEAK_HI = 1.0/WL_HI, 1.0/WL_LO  # 0.02 .. 0.5
NPERSEG = 256
MIN_RUN = 400  # 解析に使う最小連続長(ft)

def powerlaw_fit_slope(f, p, lo=LO, hi=HI):
    m = (f > lo) & (f < hi) & (p > 0) & np.isfinite(p)
    if m.sum() < 6:
        return np.nan, None
    c = np.polyfit(np.log(f[m]), np.log(p[m]), 1)
    return c[0], c

def resid_ratio(f, p, c):
    fit = np.exp(np.polyval(c, np.log(f)))
    return p / fit

def seg_psd(x):
    """detrend済 Welch PSD。x は欠損なし連続。"""
    nps = min(NPERSEG, len(x))
    if nps < 64:
        return None, None
    f, p = signal.welch(signal.detrend(x), fs=1.0, nperseg=nps,
                        noverlap=nps // 2, window="hann")
    return f, p

def phase_surrogate(x, nsur=200):
    """位相ランダム化サロゲート(振幅スペクトル保存=同じべき乗則)。"""
    x = signal.detrend(np.asarray(x, float))
    n = len(x)
    Xf = np.fft.rfft(x)
    amp = np.abs(Xf)
    out = np.empty(nsur)
    for i in range(nsur):
        ph = rng.uniform(0, 2*np.pi, size=len(Xf))
        ph[0] = 0.0
        if n % 2 == 0:
            ph[-1] = 0.0
        Xs = amp * np.exp(1j*ph)
        xs = np.fft.irfft(Xs, n=n)
        f, p = seg_psd(xs)
        if f is None:
            out[i] = np.nan; continue
        sl, c = powerlaw_fit_slope(f, p)
        if c is None:
            out[i] = np.nan; continue
        rr = resid_ratio(f, p, c)
        mb = (f >= F_PEAK_LO) & (f <= F_PEAK_HI)
        out[i] = np.nanmax(rr[mb]) if mb.any() else np.nan
    return out

def analyze_series(v, axis_is_md, do_surr=False):
    """v: GR系列(欠損あり). 最長の有効連続区間で PSD/傾き/残差ピーク。
    戻り: dict or None"""
    runs = _lib.runs_of_valid(v, MIN_RUN)
    if not runs:
        return None
    # 最長区間
    s, e = max(runs, key=lambda r: r[1]-r[0])
    x = v[s:e].astype(float)
    # 残った単発NaNを線形補間(短ギャップ前提)
    if np.isnan(x).any():
        idx = np.arange(len(x)); g = ~np.isnan(x)
        if g.sum() < 64: return None
        x = np.interp(idx, idx[g], x[g])
    f, p = seg_psd(x)
    if f is None:
        return None
    sl, c = powerlaw_fit_slope(f, p)
    if c is None:
        return None
    rr = resid_ratio(f, p, c)
    mb = (f >= F_PEAK_LO) & (f <= F_PEAK_HI)
    peak = np.nanmax(rr[mb]) if mb.any() else np.nan
    fpeak = f[mb][np.nanargmax(rr[mb])] if mb.any() else np.nan
    res = dict(slope=sl, peak=peak, wl_peak=(1.0/fpeak if fpeak>0 else np.nan),
               f=f, p=p, rr=rr, n=len(x))
    if do_surr:
        sur = phase_surrogate(x, nsur=200)
        # 観測ピークのサロゲートnullに対するp値(片側: 観測>=null)
        sur = sur[np.isfinite(sur)]
        if len(sur) > 10:
            res["surr_p"] = (1 + np.sum(sur >= peak)) / (1 + len(sur))
            res["surr_p95"] = np.nanpercentile(sur, 95)
        else:
            res["surr_p"] = np.nan; res["surr_p95"] = np.nan
    return res

hz_slopes, hz_peaks, hz_wl, hz_surr_p, hz_surr95 = [], [], [], [], []
tw_slopes, tw_peaks, tw_wl = [], [], []
# 平均PSD用(共通f格子に内挿)
fgrid = np.linspace(0.01, 0.5, 120)
hz_rr_stack, tw_rr_stack = [], []
hz_psd_stack, tw_psd_stack = [], []

n_done = 0
for wid in use_ids:
    dh = _lib.load_hz(hzmap[wid])
    dt = _lib.load_tw(twmap[wid])
    # horizontal: 水平区間のみ(inc>85)でGRを取り出す。MD軸 1ft。
    grh = dh["GR"].copy()
    grh[dh["inc"] <= 85] = np.nan
    rh = analyze_series(grh, axis_is_md=True, do_surr=True)
    # typewell: TVT軸 0.5ft -> 1ftへ間引き(2点ごと)してNyquistを揃える
    grt = dt["GR"].astype(float)
    grt_1ft = grt[::2]  # decimate by 2 (anti-alias不要: 後でべき乗則のみ比較。念のため軽く)
    rt = analyze_series(grt_1ft, axis_is_md=False, do_surr=False)
    if rh is None or rt is None:
        continue
    hz_slopes.append(rh["slope"]); hz_peaks.append(rh["peak"]); hz_wl.append(rh["wl_peak"])
    hz_surr_p.append(rh.get("surr_p", np.nan)); hz_surr95.append(rh.get("surr_p95", np.nan))
    tw_slopes.append(rt["slope"]); tw_peaks.append(rt["peak"]); tw_wl.append(rt["wl_peak"])
    # 残差比とPSDを共通格子へ
    hz_rr_stack.append(np.interp(fgrid, rh["f"], rh["rr"], left=np.nan, right=np.nan))
    tw_rr_stack.append(np.interp(fgrid, rt["f"], rt["rr"], left=np.nan, right=np.nan))
    # PSDは正規化(中央値で割る)してログ平均
    ph = rh["p"]/np.nanmedian(rh["p"][(rh["f"]>LO)&(rh["f"]<HI)])
    pt = rt["p"]/np.nanmedian(rt["p"][(rt["f"]>LO)&(rt["f"]<HI)])
    hz_psd_stack.append(np.interp(fgrid, rh["f"], ph, left=np.nan, right=np.nan))
    tw_psd_stack.append(np.interp(fgrid, rt["f"], pt, left=np.nan, right=np.nan))
    n_done += 1

hz_slopes=np.array(hz_slopes); hz_peaks=np.array(hz_peaks); hz_wl=np.array(hz_wl)
tw_slopes=np.array(tw_slopes); tw_peaks=np.array(tw_peaks); tw_wl=np.array(tw_wl)
hz_surr_p=np.array(hz_surr_p); hz_surr95=np.array(hz_surr95)
print(f"\n解析成功 井数 {n_done}")

def summ(name, a):
    a=a[np.isfinite(a)]
    print(f"  {name}: med={np.median(a):.3f} mean={np.mean(a):.3f} "
          f"p25={np.percentile(a,25):.3f} p75={np.percentile(a,75):.3f} (n={len(a)})")

print("\n== スペクトル傾き(べき乗則指数) ==")
summ("horizontal", hz_slopes); summ("typewell  ", tw_slopes)
print("\n== べき除去後 最大残差比(2-50ft帯) ==")
summ("horizontal", hz_peaks); summ("typewell  ", tw_peaks)

# 井をまたいだ分布差の検定
mw_slope = stats.mannwhitneyu(hz_slopes[np.isfinite(hz_slopes)], tw_slopes[np.isfinite(tw_slopes)])
ks_slope = stats.ks_2samp(hz_slopes[np.isfinite(hz_slopes)], tw_slopes[np.isfinite(tw_slopes)])
mw_peak = stats.mannwhitneyu(hz_peaks[np.isfinite(hz_peaks)], tw_peaks[np.isfinite(tw_peaks)])
ks_peak = stats.ks_2samp(hz_peaks[np.isfinite(hz_peaks)], tw_peaks[np.isfinite(tw_peaks)])
print("\n== 分布差検定(井をまたいで) ==")
print(f"  傾き  MannWhitney p={mw_slope.pvalue:.3e}  KS p={ks_slope.pvalue:.3e}")
print(f"  残差ピーク MannWhitney p={mw_peak.pvalue:.3e}  KS p={ks_peak.pvalue:.3e}")
print(f"  残差ピーク中央値 hz-tw = {np.median(hz_peaks[np.isfinite(hz_peaks)])-np.median(tw_peaks[np.isfinite(tw_peaks)]):+.3f}")

# サロゲートnull: horizontalの残差ピークがnullを超える井の割合(=有意な周期持つ井)
sp = hz_surr_p[np.isfinite(hz_surr_p)]
frac_sig = np.mean(sp < 0.05)
# 多重比較補正(BH-FDR)後に残る井: 自前BH
order = np.argsort(sp); m=len(sp)
bh = sp[order]*m/(np.arange(1,m+1))
bh_sig = np.zeros(m, bool)
thr = sp[order] <= (np.arange(1,m+1)/m)*0.05
if thr.any():
    kmax = np.where(thr)[0].max()
    bh_sig[order[:kmax+1]] = True
print("\n== horizontal 残差ピークのサロゲート検定(位相ランダム化null) ==")
print(f"  サロゲートnull超過(p<0.05)の井割合: {frac_sig*100:.1f}%  (期待値5%; n={len(sp)})")
print(f"  BH-FDR(0.05)で有意に残る井: {bh_sig.sum()} / {m}")
print(f"  これら有意井のピーク波長(ft): {np.round(np.array(hz_wl)[np.isfinite(hz_surr_p)][bh_sig][:20],1) if bh_sig.any() else '(なし)'}")

# 感度: 既知の赤色雑音上に既知振幅の正弦を注入し、検出限界(残差比)を測る
print("\n== 感度較正: 既知振幅正弦注入での検出限界 ==")
# 代表 horizontal 区間を数本使い、GR std比 a%の正弦(波長10ft)を加えてピークが
# サロゲート95%tileを超える最小 a を探す。
cal_ids = use_ids[:20]
amps = np.array([0.0,0.02,0.05,0.08,0.12,0.18,0.25,0.35,0.5])  # GR_std比
detect_rate = np.zeros(len(amps))
nci=0
for wid in cal_ids:
    dh=_lib.load_hz(hzmap[wid]); grh=dh["GR"].copy(); grh[dh["inc"]<=85]=np.nan
    runs=_lib.runs_of_valid(grh,MIN_RUN)
    if not runs: continue
    s,e=max(runs,key=lambda r:r[1]-r[0]); x=grh[s:e].astype(float)
    if np.isnan(x).any():
        idx=np.arange(len(x));g=~np.isnan(x); x=np.interp(idx,idx[g],x[g])
    xs=signal.detrend(x); sd=np.std(xs)
    f0=1.0/10.0; t=np.arange(len(xs))
    # null 95%tile (この区間の)
    base=analyze_series(x,True,do_surr=True)
    if base is None or not np.isfinite(base.get("surr_p95",np.nan)): continue
    thr95=base["surr_p95"]
    for j,a in enumerate(amps):
        xa = x + a*sd*np.sin(2*np.pi*f0*t + rng.uniform(0,2*np.pi))
        ra=analyze_series(xa,True,do_surr=False)
        if ra is None: continue
        # 波長10ft近傍の残差比
        fb=(ra["f"]>=1/11.)&(ra["f"]<=1/9.)
        pk=np.nanmax(ra["rr"][fb]) if fb.any() else np.nan
        detect_rate[j]+= (pk>=thr95)
    nci+=1
detect_rate=detect_rate/max(nci,1)
print(f"  較正井数 {nci}, 注入波長10ft")
for a,d in zip(amps,detect_rate):
    print(f"   振幅 {a*100:4.0f}% of GR_std -> 検出率 {d*100:5.1f}%")
# 検出限界(検出率>=50%の最小振幅)
det_floor = amps[detect_rate>=0.5]
det_floor = det_floor[0] if len(det_floor) else np.nan
print(f"  検出限界(検出率50%): GR_stdの {det_floor*100 if np.isfinite(det_floor) else float('nan'):.0f}%")

# ===== 図 =====
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax=axes[0,0]
hz_psd_m=np.nanmedian(np.array(hz_psd_stack),axis=0)
tw_psd_m=np.nanmedian(np.array(tw_psd_stack),axis=0)
wl=1.0/fgrid
ax.loglog(wl, hz_psd_m, color="crimson", label="horizontal (LWD・回転)")
ax.loglog(wl, tw_psd_m, color="steelblue", label="typewell (垂直参照・非回転)")
ax.set_xlabel("波長 [ft]"); ax.set_ylabel("正規化PSD (中央値)")
ax.set_title("(a) 平均PSD 重ね合わせ\n両者の傾き(べき乗則)が一致するか")
ax.axvspan(2,50,color="gray",alpha=0.08)
ax.invert_xaxis(); ax.legend(); ax.grid(alpha=0.3,which="both")

ax=axes[0,1]
hz_rr_m=np.nanmedian(np.array(hz_rr_stack),axis=0)
tw_rr_m=np.nanmedian(np.array(tw_rr_stack),axis=0)
ax.plot(wl, hz_rr_m, color="crimson", label="horizontal")
ax.plot(wl, tw_rr_m, color="steelblue", label="typewell")
ax.axhline(1.0,color="k",ls=":",lw=0.8)
ax.set_xlabel("波長 [ft]"); ax.set_ylabel("べき除去後 残差比 (中央値)")
ax.set_title("(b) べき除去後 残差比\nhorizontalのみ超過ピーク→回転/スパイラル支持")
ax.set_xlim(50,2); ax.set_xscale("log"); ax.legend(); ax.grid(alpha=0.3)

ax=axes[1,0]
bins=np.linspace(min(hz_peaks.min(),tw_peaks.min()),
                 np.nanpercentile(np.concatenate([hz_peaks,tw_peaks]),99),40)
ax.hist(hz_peaks[np.isfinite(hz_peaks)],bins=bins,alpha=0.55,color="crimson",label="horizontal",density=True)
ax.hist(tw_peaks[np.isfinite(tw_peaks)],bins=bins,alpha=0.55,color="steelblue",label="typewell",density=True)
ax.set_xlabel("最大残差比 (2-50ft帯)"); ax.set_ylabel("密度")
ax.set_title(f"(c) 井ごとの最大残差比分布\nMannWhitney p={mw_peak.pvalue:.2e}")
ax.legend(); ax.grid(alpha=0.3)

ax=axes[1,1]
ax.plot(amps*100, detect_rate*100, "o-", color="darkgreen")
ax.axhline(50,color="r",ls=":",lw=0.8)
if np.isfinite(det_floor):
    ax.axvline(det_floor*100,color="r",ls="--",lw=0.8)
ax.set_xlabel("注入正弦 振幅 [% of GR_std]"); ax.set_ylabel("検出率 [%]")
ax.set_title(f"(d) 感度較正(注入波長10ft)\n検出限界(50%) = GR_stdの {det_floor*100 if np.isfinite(det_floor) else float('nan'):.0f}%")
ax.grid(alpha=0.3)

plt.suptitle("T2: horizontal(LWD・回転) vs typewell(参照・非回転) GRスペクトル比較", fontsize=13, y=1.00)
plt.tight_layout()
OUT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T2_hz_vs_tw_spectra.png"
plt.savefig(OUT, dpi=130, bbox_inches="tight")
print("\nfigure ->", OUT)

# 機械可読サマリ
print("\nSUMMARY_JSON", {
 "n_wells": int(n_done),
 "slope_hz_med": float(np.median(hz_slopes[np.isfinite(hz_slopes)])),
 "slope_tw_med": float(np.median(tw_slopes[np.isfinite(tw_slopes)])),
 "peak_hz_med": float(np.median(hz_peaks[np.isfinite(hz_peaks)])),
 "peak_tw_med": float(np.median(tw_peaks[np.isfinite(tw_peaks)])),
 "mw_peak_p": float(mw_peak.pvalue),
 "ks_peak_p": float(ks_peak.pvalue),
 "mw_slope_p": float(mw_slope.pvalue),
 "frac_hz_surr_sig": float(frac_sig),
 "bh_sig_wells": int(bh_sig.sum()),
 "detect_floor_pct": float(det_floor*100) if np.isfinite(det_floor) else None,
})
