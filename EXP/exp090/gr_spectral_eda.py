"""
exp090: GR の物理的/スペクトル的素性を実測する EDA。

問い:
  - GR は「波」か? フーリエ的な周期性/センサーノイズは取り出せるか?
  - horizontal well の GR は補間されているのか(=高周波ノイズが既に消えているか)?
  - Poisson 計数ノイズの痕跡(var ∝ mean)はあるか?
  - typewell(より生に近い)と horizontal でスペクトルは違うか?

出力: 図(png)と数値サマリ(stdout)。
"""
import glob, os, re
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "..", "input", "train")
OUT = HERE

hz_files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
tw_files = sorted(glob.glob(os.path.join(TRAIN, "*__typewell.csv")))
print(f"horizontal wells: {len(hz_files)}, typewells: {len(tw_files)}")

rng = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# 1) サンプリング間隔 と GR の小数精度(補間の痕跡)
# ---------------------------------------------------------------------------
def decimals(x):
    """値が小数何桁で表現されているか(補間されると桁数が爆発する)。"""
    s = repr(float(x))
    if "e" in s or "E" in s:
        return 17
    if "." not in s:
        return 0
    return len(s.split(".")[1])

md_steps, tw_steps = [], []
hz_dec, tw_dec = [], []
sample_idx = rng.choice(len(hz_files), size=min(120, len(hz_files)), replace=False)
for i in sample_idx:
    df = pd.read_csv(hz_files[i])
    md = df["MD"].to_numpy()
    md_steps.append(np.median(np.diff(md)))
    gr = df["GR"].dropna().to_numpy()[:200]
    hz_dec += [decimals(v) for v in gr]
for i in sample_idx[: min(120, len(tw_files))]:
    if i >= len(tw_files):
        continue
    df = pd.read_csv(tw_files[i])
    tvt = df["TVT"].to_numpy()
    tw_steps.append(np.median(np.diff(tvt)))
    gr = df["GR"].dropna().to_numpy()[:200]
    tw_dec += [decimals(v) for v in gr]

print(f"\n[サンプリング] horizontal MD step  median={np.median(md_steps):.4f} ft "
      f"(min {np.min(md_steps):.3f}, max {np.max(md_steps):.3f})")
print(f"[サンプリング] typewell  TVT step  median={np.median(tw_steps):.4f} ft "
      f"(min {np.min(tw_steps):.3f}, max {np.max(tw_steps):.3f})")
print(f"[小数精度] horizontal GR decimals: median={np.median(hz_dec):.0f}, "
      f">6桁の割合={np.mean(np.array(hz_dec) > 6):.2%}")
print(f"[小数精度] typewell  GR decimals: median={np.median(tw_dec):.0f}, "
      f">6桁の割合={np.mean(np.array(tw_dec) > 6):.2%}")

# ---------------------------------------------------------------------------
# 2) PSD (Welch) を多数 well で平均化
#    補間信号 -> 高周波で急峻にロールオフ(白色床なし)
#    生+Poisson -> 高周波で平坦な白色ノイズ床
# ---------------------------------------------------------------------------
def avg_psd(files, col_axis, col_val, fs, nseg=256, nmax=80):
    psds = []
    freqs = None
    idx = rng.choice(len(files), size=min(nmax, len(files)), replace=False)
    for i in idx:
        df = pd.read_csv(files[i])
        v = df[col_val].to_numpy()
        # 連続 non-NaN の最長区間を使う
        good = ~np.isnan(v)
        if good.sum() < nseg * 2:
            continue
        # 最長連続 True 区間
        runs = np.diff(np.concatenate(([0], good.astype(int), [0])))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        L = ends - starts
        k = np.argmax(L)
        seg = v[starts[k]:ends[k]]
        if len(seg) < nseg * 2:
            continue
        seg = seg - np.mean(seg)
        f, p = signal.welch(seg, fs=fs, nperseg=nseg, detrend="linear")
        psds.append(np.interp(np.linspace(f[1], f[-1], 200), f, p))
        if freqs is None:
            freqs = np.linspace(f[1], f[-1], 200)
    return freqs, np.median(np.vstack(psds), axis=0), len(psds)

f_hz, P_hz, n_hz = avg_psd(hz_files, "MD", "GR", fs=1.0)        # cycles/ft
f_tw, P_tw, n_tw = avg_psd(tw_files, "TVT", "GR", fs=2.0)       # 0.5ft -> fs=2 /ft
print(f"\n[PSD] horizontal: {n_hz} wells averaged, typewell: {n_tw} averaged")

# 高周波/低周波パワー比 で白色床の有無を定量化
def hf_lf_ratio(f, P):
    lf = P[(f > 0.02) & (f < 0.05)].mean()
    hf = P[f > f.max() * 0.8].mean()
    return hf / lf
print(f"[PSD] HF/LF power ratio  horizontal={hf_lf_ratio(f_hz,P_hz):.4f}  "
      f"typewell={hf_lf_ratio(f_tw,P_tw):.4f}  (大きいほど白色ノイズ床あり)")

# ---------------------------------------------------------------------------
# 3) Poisson 検定: 局所の高周波残差分散 vs 局所 GR 平均
# ---------------------------------------------------------------------------
def poisson_scan(files, col, nmax=120, win=15):
    means, hfvar = [], []
    idx = rng.choice(len(files), size=min(nmax, len(files)), replace=False)
    for i in idx:
        df = pd.read_csv(files[i])
        v = df[col].to_numpy()
        v = v[~np.isnan(v)]
        if len(v) < 200:
            continue
        # 高周波成分 = v - 移動平均
        kern = np.ones(win) / win
        sm = np.convolve(v, kern, mode="same")
        hf = v - sm
        # ブロックごとに(平均GR, 高周波分散)
        for s in range(win, len(v) - win, 50):
            blk_m = v[s:s + 50].mean()
            blk_v = hf[s:s + 50].var()
            if 20 < blk_m < 250:
                means.append(blk_m)
                hfvar.append(blk_v)
    return np.array(means), np.array(hfvar)

m_hz, hv_hz = poisson_scan(hz_files, "GR")
m_tw, hv_tw = poisson_scan(tw_files, "GR")
# Poisson なら hfvar ~ k*mean。相関係数を見る。
def corr(a, b):
    return np.corrcoef(a, b)[0, 1] if len(a) > 2 else np.nan
print(f"\n[Poisson] corr(局所GR平均, 高周波分散)  horizontal={corr(m_hz,hv_hz):+.3f}  "
      f"typewell={corr(m_tw,hv_tw):+.3f}  (>0で計数ノイズ的)")
print(f"[Poisson] 高周波std 中央値  horizontal={np.sqrt(np.median(hv_hz)):.2f} API  "
      f"typewell={np.sqrt(np.median(hv_tw)):.2f} API")

# ---------------------------------------------------------------------------
# 4) 補間痕跡: 2階差分=0(=完全直線)の連続率
#    元が粗い格子を線形補間すると、細かい格子上で2階差分0が並ぶ。
# ---------------------------------------------------------------------------
def linear_run_frac(files, col, nmax=120):
    fracs = []
    idx = rng.choice(len(files), size=min(nmax, len(files)), replace=False)
    for i in idx:
        df = pd.read_csv(files[i])
        v = df[col].to_numpy()
        v = v[~np.isnan(v)]
        if len(v) < 50:
            continue
        d2 = np.diff(v, 2)
        fracs.append(np.mean(np.abs(d2) < 1e-6))
    return np.array(fracs)
lr_hz = linear_run_frac(hz_files, "GR")
lr_tw = linear_run_frac(tw_files, "GR")
print(f"\n[補間痕跡] 2階差分≈0 の割合  horizontal={lr_hz.mean():.3%}  "
      f"typewell={lr_tw.mean():.3%}  (高いほど線形補間で水増し)")

# ---------------------------------------------------------------------------
# 図
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

ax[0, 0].loglog(f_hz, P_hz, label=f"horizontal GR (n={n_hz})", lw=2)
ax[0, 0].loglog(f_tw, P_tw, label=f"typewell GR (n={n_tw})", lw=2)
ax[0, 0].axvline(0.5, ls=":", c="gray")
ax[0, 0].set_xlabel("空間周波数 [cycles/ft]")
ax[0, 0].set_ylabel("PSD")
ax[0, 0].set_title("GR パワースペクトル(Welch平均)\n白色床があれば高周波で平坦になる")
ax[0, 0].legend()
ax[0, 0].grid(alpha=0.3, which="both")

ax[0, 1].scatter(m_hz, np.sqrt(hv_hz), s=4, alpha=0.2, label="horizontal")
ax[0, 1].scatter(m_tw, np.sqrt(hv_tw), s=4, alpha=0.2, label="typewell")
ax[0, 1].set_xlabel("局所 GR 平均 [API]")
ax[0, 1].set_ylabel("局所 高周波 std [API]")
ax[0, 1].set_title("Poisson 検定: 計数ノイズなら平均に比例して増える")
ax[0, 1].legend()
ax[0, 1].grid(alpha=0.3)

bins = np.arange(0, 18) - 0.5
ax[1, 0].hist(hz_dec, bins=bins, alpha=0.6, label="horizontal", density=True)
ax[1, 0].hist(tw_dec, bins=bins, alpha=0.6, label="typewell", density=True)
ax[1, 0].set_xlabel("GR の小数桁数")
ax[1, 0].set_ylabel("密度")
ax[1, 0].set_title("小数精度: 補間されると桁数が爆発する")
ax[1, 0].legend()

# 例: 1 well の GR と 高周波成分
df = pd.read_csv(hz_files[sample_idx[0]])
v = df["GR"].to_numpy()
md = df["MD"].to_numpy()
good = ~np.isnan(v)
v2, md2 = v[good][:600], md[good][:600]
sm = np.convolve(v2, np.ones(15) / 15, mode="same")
ax[1, 1].plot(md2, v2, lw=0.8, label="GR")
ax[1, 1].plot(md2, sm, lw=1.5, label="移動平均(15ft)")
ax[1, 1].plot(md2, (v2 - sm) + v2.min() - 10, lw=0.6, c="r", label="高周波成分(オフセット表示)")
ax[1, 1].set_xlabel("MD [ft]")
ax[1, 1].set_ylabel("GR [API]")
ax[1, 1].set_title("GR 信号と高周波成分の例")
ax[1, 1].legend(fontsize=8)

plt.tight_layout()
out = os.path.join(OUT, "gr_spectral_eda.png")
plt.savefig(out, dpi=120)
print(f"\nsaved: {out}")
