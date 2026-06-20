"""T1: GR高分解能スペクトルの 2-50ft 帯(0.02-0.5 cyc/ft) 狭帯域周期性の有意性検定。

設計:
- 多数井(>=200)の水平区間の長セグメント(>=512、不足は>=256)を抽出。
- 各セグメントを detrend → multitaper(DPSS)PSD。1ft格子なので fs=1 cyc/ft。
- べき乗則(log-log直線)を log-domain でフィット除去 → 残差比 r(f)=PSD/fit。
- 位相ランダム化サロゲート(matched-PSD red-noise; FFT位相をランダム化して
  振幅スペクトル=観測のまま)を N=300 個生成し、同じ multitaper+べき除去パイプに通す。
- 観測残差ピークの p値: 各周波数 bin で「サロゲートが観測 r(f) を超えた割合」。
  band内の最大ピークについては「サロゲートのband-max分布」を null とし
  FWE補正済 p (max-statistic法) を出す。
- 井ごとに「べき除去後 最大ピーク波長」を集め、分布とCV(井間集中度)を見る。
  回転/スパイラルなら波長集中、地質なら散らばる。
- exp090の6-8ft弱ピークがこの null のどこに位置するか明示。

帰納的に正直: サロゲートは観測の自己相関(=赤色べき構造)を保存するので、
"赤色雑音だから当然出る山" を null として正しく差し引く。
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

NSEG = 512          # 解析窓長(ft)。波長分解能: 1/512 .. しっかり長く
NSURR = 300         # サロゲート数
NW = 3.0            # multitaper 時間帯域積
KTAP = 5            # テーパ数(<= 2NW-1)
BAND_LO, BAND_HI = 0.02, 0.5   # cyc/ft -> 波長 2..50 ft
MAX_WELLS = 260
MAX_SEG_PER_WELL = 3   # 1井からの寄与を制限(井間独立性)

TAPERS = dpss(NSEG, NW, KTAP)


def mtm_psd(x):
    """multitaper PSD (one-sided)。x は長さNSEG, 既にdetrend済を想定。"""
    n = len(x)
    psds = []
    for k in range(KTAP):
        X = np.fft.rfft(x * TAPERS[k])
        psds.append((X.real**2 + X.imag**2))
    p = np.mean(psds, axis=0)
    f = np.fft.rfftfreq(n, d=1.0)
    return f, p


def powerlaw_resid(f, p):
    """log-logでべき直線フィットしてband内残差比 r(f)=p/fit を返す。"""
    m = (f >= BAND_LO) & (f <= BAND_HI) & (p > 0)
    c = np.polyfit(np.log(f[m]), np.log(p[m]), 1)
    fit = np.exp(np.polyval(c, np.log(f)))
    r = np.full_like(p, np.nan)
    r[m] = p[m] / fit[m]
    return r, m


def phase_surrogate(x):
    """位相ランダム化サロゲート: 振幅スペクトル保存、位相を一様乱数化。
    実信号を保つため共役対称を満たす位相を作る。"""
    n = len(x)
    X = np.fft.rfft(x)
    amp = np.abs(X)
    ph = rng.uniform(0, 2*np.pi, size=amp.shape)
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    Xs = amp * np.exp(1j*ph)
    xs = np.fft.irfft(Xs, n=n)
    return xs


# ---- セグメント収集 ----
segs = []          # detrend済 GR セグメント
seg_well = []
fs_all = _lib.hz_files()
rng.shuffle(fs_all)
for p in fs_all:
    if len(set(seg_well)) >= MAX_WELLS and len(segs) >= 400:
        break
    w = _lib.load_hz(p)
    gr = w["GR"].copy()
    gr[w["inc"] <= 85] = np.nan
    cnt = 0
    for s, e in _lib.runs_of_valid(gr, NSEG):
        if cnt >= MAX_SEG_PER_WELL:
            break
        x = gr[s:s+NSEG]
        if np.isnan(x).any():
            continue
        x = signal.detrend(x)
        segs.append(x)
        seg_well.append(w["wid"])
        cnt += 1

segs = np.array(segs)
nwells = len(set(seg_well))
print(f"segments={len(segs)} from wells={nwells} (NSEG={NSEG})")

# ---- 観測 PSD/残差 スタック ----
f = np.fft.rfftfreq(NSEG, d=1.0)
band = (f >= BAND_LO) & (f <= BAND_HI)
obs_r = np.full((len(segs), len(f)), np.nan)
obs_logp = np.full((len(segs), len(f)), np.nan)
for i, x in enumerate(segs):
    ff, p = mtm_psd(x)
    r, m = powerlaw_resid(ff, p)
    obs_r[i] = r
    with np.errstate(divide="ignore"):
        obs_logp[i] = np.log(p)

obs_r_stack = np.nanmean(obs_r, axis=0)          # 残差比スタック
obs_logp_stack = np.nanmean(obs_logp, axis=0)

# 井ごと max ピーク波長(井内のセグメント平均残差からピーク)
well_peak_wl = {}
for wid in set(seg_well):
    idx = [i for i, w_ in enumerate(seg_well) if w_ == wid]
    rr = np.nanmean(obs_r[idx], axis=0)
    bb = band.copy()
    pk = np.nanargmax(np.where(bb, rr, -np.inf))
    well_peak_wl[wid] = 1.0 / f[pk]
peak_wls = np.array(list(well_peak_wl.values()))

# ---- サロゲート null: 各セグメントにサロゲートを当て、同じスタックを NSURR回 ----
# スタック残差の null 分布(各fでの帯) と band-max統計(FWE)
surr_stack = np.zeros((NSURR, len(f)))
surr_bandmax = np.zeros(NSURR)
for s_ in range(NSURR):
    acc = np.zeros(len(f))
    cnt = np.zeros(len(f))
    for x in segs:
        xs = phase_surrogate(x)
        ff, p = mtm_psd(xs)
        r, m = powerlaw_resid(ff, p)
        good = ~np.isnan(r)
        acc[good] += r[good]
        cnt[good] += 1
    st = acc / np.maximum(cnt, 1)
    surr_stack[s_] = st
    surr_bandmax[s_] = np.nanmax(st[band])
    if (s_+1) % 50 == 0:
        print(f"  surrogate {s_+1}/{NSURR}")

# ---- 有意性 ----
# (a) 各 bin の pointwise p
lo_band = np.percentile(surr_stack[:, band], 2.5, axis=0)
hi_band = np.percentile(surr_stack[:, band], 97.5, axis=0)
hi995 = np.percentile(surr_stack[:, band], 99.5, axis=0)
fb = f[band]
obs_b = obs_r_stack[band]
pointwise_p = (surr_stack[:, band] >= obs_b[None, :]).mean(axis=0)

# (b) band-max FWE
obs_bandmax = np.nanmax(obs_b)
obs_bandmax_f = fb[np.nanargmax(obs_b)]
fwe_p = (surr_bandmax >= obs_bandmax).mean()

# exp090 の 6-8ft (波長6.9ft) 近傍
target_wl = 6.9
target_f = 1.0/target_wl
ti = np.argmin(np.abs(fb - target_f))
obs_at_target = obs_b[ti]
surr_at_target = surr_stack[:, band][:, ti]
p_target = (surr_at_target >= obs_at_target).mean()
z_target = (obs_at_target - surr_at_target.mean())/surr_at_target.std()

# 感度: このスタック検出力で「band-max FWE p<0.05」を超えるのに必要な残差比超過
detect_floor_ratio = np.percentile(surr_bandmax, 95)   # この比を超えれば有意
# 振幅換算: 残差比 R の狭帯域ピークが意味する正弦波 standoff変調の RMS
# PSD比 R は (信号パワー+赤色)/赤色。超過パワー = (R-1)*fit. ピーク帯域幅 ~ 1bin.
# GR RMS と比較するための近似は後段で典型 fit レベルから算出。
print("\n==== 結果 ====")
print(f"band-max 観測残差比 = {obs_bandmax:.3f} @ 波長 {1/obs_bandmax_f:.2f} ft  (f={obs_bandmax_f:.3f})")
print(f"FWE補正 p(band-max) = {fwe_p:.4f}   (surrogate band-max 95%ile={detect_floor_ratio:.3f}, 99%ile={np.percentile(surr_bandmax,99):.3f})")
print(f"exp090 target 波長{target_wl}ft: 観測残差比={obs_at_target:.3f}, p(pointwise)={p_target:.4f}, z={z_target:.2f}")
print(f"井ごと最大ピーク波長: median={np.median(peak_wls):.2f}ft, IQR=[{np.percentile(peak_wls,25):.1f},{np.percentile(peak_wls,75):.1f}], CV={np.std(peak_wls)/np.mean(peak_wls):.3f}, n={len(peak_wls)}")
# 集中度: 一様(地質)なら 波長は band全域に散る。ヒストのエントロピー比較
hist, edges = np.histogram(peak_wls, bins=np.linspace(2, 50, 25))
pp = hist/hist.sum(); pp = pp[pp>0]
ent = -(pp*np.log(pp)).sum(); ent_max = np.log(len(hist))
print(f"波長ヒストの正規化エントロピー={ent/ent_max:.3f} (1=完全一様/散=地質, 0=1点集中=単一周期)")

# pointwise で 有意(FWE未補正 p<0.05)な bin が連続するか
sig_bins = pointwise_p < 0.025
print(f"pointwise p<0.025 のbin数 / band全bin = {sig_bins.sum()}/{band.sum()}")
if sig_bins.any():
    print("  該当波長:", [round(1/x,2) for x in fb[sig_bins]])

# ---- 感度の数値化 ----
# 典型セグメントで「振幅A ft 相当 standoff変調 → GR変調 g_std」を埋め込み、
# band-max FWE で検出可能になる最小Aを2分探索的に推定する代わりに
# 既知の入出力で校正: GR std と 残差比1.0超過 が見える最小注入を別スクリプトに回す前提で
# ここでは "検出済み感度床" = 残差比 detect_floor_ratio を典型超過パワーで提示。
# 注入テストは T1b として別途。ここまでで null/observed の関係は確定。

np.savez(os.path.join(_lib.HERE if hasattr(_lib,'HERE') else '.', "T1_arrays.npz"),
         f=f, obs_r_stack=obs_r_stack, surr_stack=surr_stack,
         obs_logp_stack=obs_logp_stack, peak_wls=peak_wls,
         surr_bandmax=surr_bandmax, band=band)

# ---- 図 ----
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"

ax = axes[0, 0]
mm = f > 0
ax.loglog(1/f[mm], np.exp(obs_logp_stack[mm]), color="k", lw=1.5, label="観測 PSD スタック")
ax.axvspan(2, 50, color="orange", alpha=0.1, label="解析帯 2-50ft")
ax.set_xlabel("波長 [ft]"); ax.set_ylabel("PSD"); ax.set_title("(a) GR multitaper PSD スタック (べき乗則=赤色)")
ax.legend(); ax.invert_xaxis()

ax = axes[0, 1]
wl_b = 1/fb
order = np.argsort(wl_b)
ax.fill_between(wl_b[order], lo_band[order], hi_band[order], color="steelblue", alpha=0.3, label="サロゲート95%帯")
ax.plot(wl_b[order], hi995[order], color="steelblue", ls="--", lw=0.8, label="サロゲート99.5%ile")
ax.plot(wl_b[order], obs_b[order], color="crimson", lw=1.8, label="観測 残差比 スタック")
ax.axhline(1.0, color="gray", lw=0.7)
ax.axvline(target_wl, color="green", ls=":", label=f"exp090 {target_wl}ft")
ax.set_xlabel("波長 [ft]"); ax.set_ylabel("残差比 (PSD/べき)")
ax.set_title(f"(b) べき除去後 残差比 vs サロゲートnull\nFWE p(band-max)={fwe_p:.3f}")
ax.legend(fontsize=8); ax.invert_xaxis()

ax = axes[1, 0]
ax.hist(surr_bandmax, bins=30, color="steelblue", alpha=0.6, label="サロゲート band-max null")
ax.axvline(obs_bandmax, color="crimson", lw=2, label=f"観測 band-max={obs_bandmax:.2f}")
ax.axvline(detect_floor_ratio, color="orange", ls="--", label=f"95%ile={detect_floor_ratio:.2f}")
ax.set_xlabel("band内 最大残差比"); ax.set_ylabel("頻度")
ax.set_title(f"(c) band-max統計 (FWE)  p={fwe_p:.3f}")
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.hist(peak_wls, bins=np.linspace(2, 50, 25), color="seagreen", alpha=0.7)
ax.axvline(np.median(peak_wls), color="k", ls="--", label=f"median={np.median(peak_wls):.1f}ft")
ax.set_xlabel("井ごと 最大ピーク波長 [ft]"); ax.set_ylabel("井数")
ax.set_title(f"(d) 井間ピーク波長分布 CV={np.std(peak_wls)/np.mean(peak_wls):.2f}\n正規化エントロピー={ent/ent_max:.2f} (高=散=地質)")
ax.legend(fontsize=8)

fig.suptitle(f"T1: GR 2-50ft帯 狭帯域周期性の有意性 (井={nwells}, セグ={len(segs)}, サロゲート={NSURR})", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "T1_gr_narrowband.png"), dpi=130)
print("\nsaved figure:", os.path.join(HERE, "T1_gr_narrowband.png"))

# 結論用 json
out = dict(nwells=int(nwells), nseg=int(len(segs)), NSEG=NSEG, NSURR=NSURR,
          obs_bandmax=float(obs_bandmax), obs_bandmax_wl=float(1/obs_bandmax_f),
          fwe_p=float(fwe_p), surr_bandmax_95=float(detect_floor_ratio),
          target_wl=target_wl, obs_at_target=float(obs_at_target),
          p_target=float(p_target), z_target=float(z_target),
          peak_wl_median=float(np.median(peak_wls)),
          peak_wl_CV=float(np.std(peak_wls)/np.mean(peak_wls)),
          peak_wl_entropy=float(ent/ent_max),
          n_sig_bins=int(sig_bins.sum()), n_band_bins=int(band.sum()))
print(json.dumps(out, indent=2))
with open(os.path.join(HERE, "T1_result.json"), "w") as fp:
    json.dump(out, fp, indent=2)
