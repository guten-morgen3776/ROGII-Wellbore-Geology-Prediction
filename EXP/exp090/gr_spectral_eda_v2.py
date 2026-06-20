"""
exp090 v2: 短ギャップ(<=3ft, 大半は1ft単発)を線形補間で埋めてから
GR のスペクトル/ノイズ/周期性を実測する。
"""
import glob, os
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "..", "input", "train")
hz_files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
tw_files = sorted(glob.glob(os.path.join(TRAIN, "*__typewell.csv")))
rng = np.random.default_rng(0)


def fill_short_gaps(v, max_gap=3):
    """<=max_gap の NaN を線形補間。長ギャップは NaN のまま。"""
    v = v.copy()
    isn = np.isnan(v)
    if isn.all():
        return v
    idx = np.arange(len(v))
    runs = np.diff(np.concatenate(([0], isn.astype(int), [0])))
    s = np.where(runs == 1)[0]
    e = np.where(runs == -1)[0]
    filled = v.copy()
    good = ~isn
    interp_all = np.interp(idx, idx[good], v[good])
    for a, b in zip(s, e):
        if (b - a) <= max_gap and a > 0 and b < len(v):
            filled[a:b] = interp_all[a:b]
    return filled


def long_segments(v, minlen):
    g = ~np.isnan(v)
    runs = np.diff(np.concatenate(([0], g.astype(int), [0])))
    s = np.where(runs == 1)[0]
    e = np.where(runs == -1)[0]
    return [v[a:b] for a, b in zip(s, e) if (b - a) >= minlen]


def avg_psd(files, col, fs, nseg, nmax):
    psds, freqs = [], None
    idx = rng.choice(len(files), size=min(nmax, len(files)), replace=False)
    nwell = 0
    for i in idx:
        v = pd.read_csv(files[i])[col].to_numpy()
        v = fill_short_gaps(v, 3)
        segs = long_segments(v, nseg)
        used = False
        for seg in segs:
            seg = signal.detrend(seg, type="linear")
            f, p = signal.welch(seg, fs=fs, nperseg=min(nseg, len(seg)))
            grid = np.linspace(1.0 / nseg, fs / 2, 160)
            psds.append(np.interp(grid, f, p))
            freqs = grid
            used = True
        nwell += used
    return freqs, np.median(np.vstack(psds), axis=0), np.vstack(psds), nwell


NSEG = 128
f_hz, P_hz, all_hz, n_hz = avg_psd(hz_files, "GR", 1.0, NSEG, 200)
f_tw, P_tw, all_tw, n_tw = avg_psd(tw_files, "GR", 2.0, NSEG, 200)
print(f"[PSD] horizontal: {n_hz} wells, {all_hz.shape[0]} segments")
print(f"[PSD] typewell  : {n_tw} wells, {all_tw.shape[0]} segments")


def slope_loglog(f, P, lo, hi):
    m = (f > lo) & (f < hi)
    return np.polyfit(np.log(f[m]), np.log(P[m]), 1)[0]


print(f"[PSD] スペクトル傾き(log-log, 0.02-0.4 c/ft) horizontal={slope_loglog(f_hz,P_hz,0.02,0.4):.2f} "
      f"typewell={slope_loglog(f_tw,P_tw,0.02,0.4):.2f}  (-2付近=赤色雑音/補間, 0付近=白色)")


def hf_floor(f, P):
    lf = P[(f > 0.02) & (f < 0.05)].mean()
    hf = P[f > f.max() * 0.85].mean()
    return hf / lf


print(f"[PSD] 高周波床/低周波 比 horizontal={hf_floor(f_hz,P_hz):.4f} typewell={hf_floor(f_tw,P_tw):.4f}")

# ---- 周期性: べき乗則をフィット除去し、残差にピークが残るか ----
m_band = (f_hz > 0.02) & (f_hz < 0.45)
coef = np.polyfit(np.log(f_hz[m_band]), np.log(P_hz[m_band]), 1)
fit = np.exp(np.polyval(coef, np.log(f_hz)))
resid = P_hz / fit  # 1付近=べき乗則どおり, >1=超過(周期/テクスチャ)
peak_idx = np.argmax(resid[m_band])
fb = f_hz[m_band]
print(f"[周期性] べき除去後の最大ピーク @ {fb[peak_idx]:.3f} c/ft "
      f"(波長 {1/fb[peak_idx]:.1f} ft), 残差比={resid[m_band][peak_idx]:.2f} "
      f"(>~2-3 で有意な周期、1付近なら周期なし)")

# ---- Poisson 検定(連続セグメント上で) ----
def poisson(files, col, nmax=150):
    means, hfvar = [], []
    for i in rng.choice(len(files), size=min(nmax, len(files)), replace=False):
        v = fill_short_gaps(pd.read_csv(files[i])[col].to_numpy(), 3)
        for seg in long_segments(v, 80):
            sm = np.convolve(seg, np.ones(11) / 11, mode="valid")
            hf = seg[5:-5] - sm
            for s in range(0, len(sm) - 40, 40):
                bm = seg[5 + s:5 + s + 40].mean()
                bv = hf[s:s + 40].var()
                if 20 < bm < 250:
                    means.append(bm); hfvar.append(bv)
    return np.array(means), np.array(hfvar)


m_hz, hv_hz = poisson(hz_files, "GR")
m_tw, hv_tw = poisson(tw_files, "GR")
print(f"[Poisson] corr(GR平均, 高周波分散) horizontal={np.corrcoef(m_hz,hv_hz)[0,1]:+.3f} "
      f"typewell={np.corrcoef(m_tw,hv_tw)[0,1]:+.3f}")
print(f"[Poisson] 高周波 std 中央値 horizontal={np.sqrt(np.median(hv_hz)):.2f} API "
      f"typewell={np.sqrt(np.median(hv_tw)):.2f} API")

# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
ax[0, 0].loglog(f_hz, P_hz, lw=2, label=f"horizontal (n={n_hz})")
ax[0, 0].loglog(f_tw, P_tw, lw=2, label=f"typewell (n={n_tw})")
# -2 傾きの参照線
ref = P_hz[10] * (f_hz / f_hz[10]) ** -2
ax[0, 0].loglog(f_hz, ref, "k:", lw=1, label="傾き -2 (赤色雑音)参照")
ax[0, 0].set_xlabel("空間周波数 [cycles/ft]"); ax[0, 0].set_ylabel("PSD")
ax[0, 0].set_title("GR パワースペクトル(短ギャップ補間後)")
ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=0.3, which="both")

ax[0, 1].plot(fb, resid[m_band], lw=1.5)
ax[0, 1].axhline(1.0, ls=":", c="gray")
ax[0, 1].set_ylim(0, 3)
ax[0, 1].set_xlabel("空間周波数 [cycles/ft]"); ax[0, 1].set_ylabel("PSD / べき乗則フィット")
ax[0, 1].set_title("周期性検定(べき除去後)\n1付近=周期なし、鋭いピーク>2-3で周期成分")
ax[0, 1].grid(alpha=0.3)

ax[1, 0].scatter(m_hz, np.sqrt(hv_hz), s=4, alpha=0.15, label="horizontal")
ax[1, 0].scatter(m_tw, np.sqrt(hv_tw), s=4, alpha=0.15, label="typewell")
# Poisson 期待線 sqrt(k*mean)
mm = np.linspace(20, 250, 50)
k = np.median(hv_hz) / np.median(m_hz)
ax[1, 0].plot(mm, np.sqrt(k * mm), "k--", label="Poisson期待(∝√mean)")
ax[1, 0].set_xlabel("局所 GR 平均 [API]"); ax[1, 0].set_ylabel("局所 高周波 std [API]")
ax[1, 0].set_title("Poisson 計数ノイズ検定"); ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3)

# 例トレース + 高周波
df = pd.read_csv(hz_files[0]); v = fill_short_gaps(df["GR"].to_numpy(), 3)
segs = long_segments(v, 300); seg = segs[0][:400] if segs else v[:400]
sm = np.convolve(seg, np.ones(11) / 11, mode="same")
x = np.arange(len(seg))
ax[1, 1].plot(x, seg, lw=0.8, label="GR")
ax[1, 1].plot(x, sm, lw=1.5, label="移動平均(11ft)")
ax[1, 1].plot(x, (seg - sm) + seg.min() - 12, lw=0.6, c="r", label="高周波(オフセット)")
ax[1, 1].set_xlabel("MD 相対 [ft]"); ax[1, 1].set_ylabel("GR [API]")
ax[1, 1].set_title("GR と高周波成分の例"); ax[1, 1].legend(fontsize=8)

plt.tight_layout()
out = os.path.join(HERE, "gr_spectral_eda_v2.png")
plt.savefig(out, dpi=120)
print(f"saved: {out}")
