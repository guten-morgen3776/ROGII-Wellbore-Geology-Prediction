"""独立再確認: T2 (horizontal LWD vs typewell) の核心主張を敵対的に検証。

検証する落とし穴:
(P1) typewell decimate [::2] のエイリアシング。anti-alias無しで0.5->1ft間引き。
     高周波が折返り tw残差比を歪める可能性。decimate(properly) と比較。
(P2) horizontal単独のサロゲート検定が本当に decisive か。
     surrogate p<0.05 の井割合(期待5%)、BH-FDR。スパイラル帯(5-40ft)に
     限定して再検定(全2-50帯ではなく物理帯域のみ)。
(P3) 感度床(sensitivity floor)が現実的か。波長10ftだけでなく スパイラル帯の
     複数波長(6,10,20,30ft)で検出床を測る。長波長ほど床は悪化するはず
     (区間長/分解能が効く)。スパイラル現実振幅 vs 床。
(P4) 1ft単発ドロップ・補間が偽ピークを作っていないか(補間で平滑化→低周波寄り)。
"""
import sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal, stats

rng = np.random.default_rng(2024)
HZ = {_lib.well_id(p): p for p in _lib.hz_files()}
TW = {_lib.well_id(p): p for p in _lib.tw_files()}
ids = sorted(set(HZ) & set(TW))
use = list(rng.permutation(ids))[:250]

LO, HI = 0.02, 0.45
NPERSEG = 256
MIN_RUN = 400
# スパイラル物理帯 5-40ft (タスクの物理前提) cycles/ft
SP_LO, SP_HI = 1/40., 1/5.

def psd(x):
    nps = min(NPERSEG, len(x))
    if nps < 64:
        return None, None
    f, p = signal.welch(signal.detrend(x), fs=1.0, nperseg=nps,
                        noverlap=nps // 2, window="hann")
    return f, p

def rr(x):
    f, p = psd(x)
    if f is None:
        return None, None
    m = (f > LO) & (f < HI) & (p > 0)
    if m.sum() < 6:
        return None, None
    c = np.polyfit(np.log(f[m]), np.log(p[m]), 1)
    fit = np.exp(np.polyval(c, np.log(f)))
    return f, p / fit

def longest(v):
    runs = _lib.runs_of_valid(v, MIN_RUN)
    if not runs:
        return None
    s, e = max(runs, key=lambda r: r[1]-r[0])
    x = v[s:e].astype(float)
    if np.isnan(x).any():
        idx = np.arange(len(x)); g = ~np.isnan(x)
        if g.sum() < 64:
            return None
        x = np.interp(idx, idx[g], x[g])
    return x

# ============ (P1) typewell エイリアシングの影響 ============
print("="*60)
print("(P1) typewell decimate のエイリアシング検証")
print("  naive [::2] vs scipy.decimate(FIRローパス付) で tw残差比を比較")
peak_naive, peak_proper = [], []
fgrid = np.linspace(0.02, 0.45, 90); wlg = 1./fgrid
spm = (fgrid >= SP_LO) & (fgrid <= SP_HI)
for wid in use[:120]:
    grt = _lib.load_tw(TW[wid])["GR"].astype(float)
    g = ~np.isnan(grt)
    if g.sum() < 2*MIN_RUN:
        continue
    # naive
    xn = longest(grt[::2])
    # proper: 補間してから decimate(8タップFIR内蔵)
    idx = np.arange(len(grt))
    grt_f = np.interp(idx, idx[g], grt[g]) if (~g).any() else grt
    try:
        dec = signal.decimate(grt_f, 2, ftype="fir", zero_phase=True)
    except Exception:
        continue
    xp = longest(dec)
    if xn is None or xp is None:
        continue
    fn, rn = rr(xn); fp, rp = rr(xp)
    if rn is None or rp is None:
        continue
    rn_g = np.interp(fgrid, fn, rn, left=np.nan, right=np.nan)
    rp_g = np.interp(fgrid, fp, rp, left=np.nan, right=np.nan)
    peak_naive.append(np.nanmax(rn_g[spm]))
    peak_proper.append(np.nanmax(rp_g[spm]))
peak_naive = np.array(peak_naive); peak_proper = np.array(peak_proper)
print(f"  n={len(peak_naive)}")
print(f"  tw スパイラル帯 最大残差比 naive[::2]:   med={np.nanmedian(peak_naive):.3f}")
print(f"  tw スパイラル帯 最大残差比 decimate(FIR): med={np.nanmedian(peak_proper):.3f}")
print(f"  → naiveが高ければ tw残差ピークの一部はエイリアス由来(tw>hzの主張が弱まる)")

# ============ (P2) horizontal サロゲート検定 スパイラル帯限定 ============
print("="*60)
print("(P2) horizontal サロゲート検定: スパイラル物理帯 5-40ft 限定")
surr_p_sp = []   # スパイラル帯のみでのp値
peak_wl_sp = []
nsur = 200
for wid in use:
    dh = _lib.load_hz(HZ[wid]); grh = dh["GR"].copy(); grh[dh["inc"] <= 85] = np.nan
    xh = longest(grh)
    if xh is None:
        continue
    fh, rh = rr(xh)
    if rh is None:
        continue
    mb = (fh >= SP_LO) & (fh <= SP_HI)
    if mb.sum() < 3:
        continue
    obs = np.nanmax(rh[mb]); owl = 1./fh[mb][np.nanargmax(rh[mb])]
    xd = signal.detrend(xh); Xf = np.fft.rfft(xd); amp = np.abs(Xf); n = len(xd)
    cnt = 0; ok = 0
    for _ in range(nsur):
        ph = rng.uniform(0, 2*np.pi, len(Xf)); ph[0] = 0
        if n % 2 == 0:
            ph[-1] = 0
        xs = np.fft.irfft(amp*np.exp(1j*ph), n=n)
        fs_, rs = rr(xs)
        if rs is None:
            continue
        ms = (fs_ >= SP_LO) & (fs_ <= SP_HI)
        if not ms.any():
            continue
        ok += 1
        if np.nanmax(rs[ms]) >= obs:
            cnt += 1
    if ok < 50:
        continue
    surr_p_sp.append((1+cnt)/(1+ok)); peak_wl_sp.append(owl)
surr_p_sp = np.array(surr_p_sp); peak_wl_sp = np.array(peak_wl_sp)
frac = np.mean(surr_p_sp < 0.05)
# BH-FDR
m = len(surr_p_sp); order = np.argsort(surr_p_sp)
thr = surr_p_sp[order] <= (np.arange(1, m+1)/m)*0.05
bh_n = (np.where(thr)[0].max()+1) if thr.any() else 0
print(f"  n={m}  スパイラル帯p<0.05の井割合={frac*100:.1f}% (期待5%)")
print(f"  BH-FDR(0.05)で有意に残る井: {bh_n}/{m}")
if (surr_p_sp < 0.05).sum() > 1:
    w = peak_wl_sp[surr_p_sp < 0.05]
    print(f"  超過井ピーク波長: std={np.std(w):.1f}ft range={w.min():.1f}-{w.max():.1f}ft (集中=回転 / 分散=偶然)")

# ============ (P3) 感度床: 複数波長 ============
print("="*60)
print("(P3) 感度床: スパイラル帯の複数波長で検出床を測る(10ftだけでは不十分)")
cal_ids = use[:25]
test_wl = [6., 10., 20., 30.]
amps = np.array([0.0, 0.03, 0.06, 0.10, 0.15, 0.22, 0.30, 0.45])
for WL in test_wl:
    f0 = 1./WL
    det = np.zeros(len(amps)); nci = 0
    for wid in cal_ids:
        dh = _lib.load_hz(HZ[wid]); grh = dh["GR"].copy(); grh[dh["inc"] <= 85] = np.nan
        x = longest(grh)
        if x is None:
            continue
        sd = np.std(signal.detrend(x))
        # この区間の null 95%tile を スパイラル帯で
        xd = signal.detrend(x); Xf = np.fft.rfft(xd); amp_s = np.abs(Xf); n = len(xd)
        nulls = []
        for _ in range(120):
            ph = rng.uniform(0, 2*np.pi, len(Xf)); ph[0] = 0
            if n % 2 == 0:
                ph[-1] = 0
            xs = np.fft.irfft(amp_s*np.exp(1j*ph), n=n)
            fs_, rs = rr(xs)
            if rs is None:
                continue
            ms = (fs_ >= 1/(WL*1.15)) & (fs_ <= 1/(WL*0.87))
            if ms.any():
                nulls.append(np.nanmax(rs[ms]))
        if len(nulls) < 50:
            continue
        thr95 = np.percentile(nulls, 95)
        t = np.arange(len(x))
        for j, a in enumerate(amps):
            xa = x + a*sd*np.sin(2*np.pi*f0*t + rng.uniform(0, 2*np.pi))
            fa, ra = rr(xa)
            if ra is None:
                continue
            mb = (fa >= 1/(WL*1.15)) & (fa <= 1/(WL*0.87))
            pk = np.nanmax(ra[mb]) if mb.any() else np.nan
            det[j] += (pk >= thr95)
        nci += 1
    det = det/max(nci, 1)
    floor50 = amps[det >= 0.5]
    floor50 = floor50[0]*100 if len(floor50) else np.nan
    floor90 = amps[det >= 0.9]
    floor90 = floor90[0]*100 if len(floor90) else np.nan
    print(f"  波長{WL:4.0f}ft (cal n={nci}): 検出床50%={floor50:.0f}% 90%={floor90:.0f}% of GR_std "
          f"| curve={[round(d,2) for d in det]}")

print("="*60)
print("DONE")
