"""T5: (A) エイリアス可否の解析 (B) GR周期残差パワー vs 傾斜/曲率(dogleg) の層別相関
回転スパイラル仮説の方向性予測: 回転掘進(高傾斜・低dogleg)で強く、スライディング(高dogleg)で弱いはず。
"""
import sys, os, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
import pandas as pd
from scipy import signal, stats
import matplotlib.pyplot as plt
import japanize_matplotlib

HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"
rng = np.random.default_rng(20260619)

# ============================================================
# (A) エイリアス可否の解析
# ============================================================
# depth/rev = ROP / (RPM * 60)  [ft/rev]  (ROP=ft/hr, RPMはrev/min)
# 観測格子 Δ=1ft, Nyquist 周波数 = 0.5 cycles/ft → 観測波長 >= 2ft
# 直接回転の空間周波数 f_rot = 1/(depth/rev) [cycles/ft]
# 1ftへ再サンプリング → エイリアス周波数 f_alias = |f_rot - round(f_rot)| (folding)
#   実際には f_alias = min over k of |f_rot - k|, k整数; 観測帯にあるか
ROP = np.linspace(20, 300, 281)      # ft/hr
RPM = np.linspace(40, 200, 161)      # rev/min
ROPg, RPMg = np.meshgrid(ROP, RPM)
dpr = ROPg / (RPMg * 60.0)           # ft/rev (depth per revolution)
f_rot = 1.0 / dpr                    # cycles/ft, 真の回転空間周波数

# folding into [0, 0.5]
f_fold = np.abs(f_rot - np.round(f_rot))   # 0..0.5
lam_alias = np.where(f_fold > 1e-9, 1.0 / f_fold, np.inf)  # エイリアス後の見かけ波長 ft

# 観測帯 2-50ft に折り返すか
in_band = (lam_alias >= 2.0) & (lam_alias <= 50.0)

# 1ft窓平均(boxcar)による減衰: sinc(f_rot * Δ), Δ=1ft. ナイキスト以前の真周波数で評価
# 回転の物理周波数 f_rot は通常 >> Nyquist (sub-inch/rev) → sinc激しく減衰
sinc_atten = np.abs(np.sinc(f_rot * 1.0))   # numpy sinc = sin(pi x)/(pi x)

# 代表値: typical drilling ROP~60, RPM~120
def dpr_at(rop, rpm):
    return rop / (rpm * 60.0)
typ = dpr_at(60, 120)
print(f"[A] typical ROP=60,RPM=120 -> depth/rev = {typ:.4f} ft/rev (={typ*12:.3f} in/rev)")
print(f"[A] depth/rev range over grid: {dpr.min():.4f} .. {dpr.max():.4f} ft/rev")
print(f"[A] f_rot range: {f_rot.min():.3f} .. {f_rot.max():.3f} cycles/ft (Nyquist=0.5)")
# fraction of grid where f_rot < Nyquist (would NOT need aliasing - directly observable)
frac_below_nyq = (f_rot < 0.5).mean()
print(f"[A] fraction of ROP/RPM grid with f_rot < Nyquist(0.5): {frac_below_nyq*100:.2f}%")
print(f"[A] -> depth/rev > 2ft/rev needed; that is >24 in/rev (physically absurd for RPM>=40)")

# Where does f_rot < 0.5? need dpr > 2ft = ROP/(RPM*60)>2 -> ROP > 120*RPM ... impossible
# min RPM=40 -> need ROP > 4800 ft/hr. So direct rotation NEVER below Nyquist.
# fraction of grid where aliased apparent wavelength in 2-50ft AND sinc atten still appreciable
appreciable = in_band & (sinc_atten > 0.1)
print(f"[A] grid fraction aliasing into 2-50ft band: {in_band.mean()*100:.2f}%")
print(f"[A]   ...of those, with 1ft-window sinc atten > 0.1: {appreciable.mean()*100:.2f}%")
print(f"[A] sinc atten at typical f_rot: median={np.median(sinc_atten):.4g}, "
      f"max={sinc_atten.max():.4g}, 99pct={np.percentile(sinc_atten,99):.4g}")

# ============================================================
# (B) スパイラル仮説の方向性予測の検定
# ============================================================
# 各井で eval/全水平区間ごとに:
#   - 2-50ft帯のGR周期"残差"パワー: べき乗則除去後の超過パワー積分 (Welch PSD)
#   - 局所dogleg(曲率): X/Y/Zの2階差ベクトルの大きさ [deg/ft 相当]
#   - inclination
# スパイラル予測: rotary drilling(高inc, 低dogleg) -> 残差パワー大
#                  sliding(高dogleg) -> 残差パワー小
# nullはGR系列の位相ランダム化サロゲートで各井の残差パワー分布を作り、観測超過を評価。

LO_LAM, HI_LAM = 2.0, 50.0       # ft
flo, fhi = 1.0/HI_LAM, 1.0/LO_LAM  # 0.02 .. 0.5 cycles/ft

def dogleg_series(X, Y, Z):
    """局所dogleg(曲率)= 接線方向ベクトルの単位弧長あたり変化 [deg/ft]。"""
    d = np.vstack([np.gradient(X), np.gradient(Y), np.gradient(Z)]).T
    ds = np.linalg.norm(d, axis=1)
    T = d / np.maximum(ds[:, None], 1e-9)
    dT = np.vstack([np.gradient(T[:, k]) for k in range(3)]).T
    kappa = np.linalg.norm(dT, axis=1) / np.maximum(ds, 1e-9)  # rad/ft
    return np.degrees(kappa)  # deg/ft

def band_residual_power(gr, nperseg=256):
    """べき除去後、2-50ft帯の超過(残差比-1の正部分)パワー。観測値とサロゲートnull(中央値・p値)も。"""
    x = np.asarray(gr, float)
    x = x[~np.isnan(x)]
    if len(x) < 64:
        return None
    x = signal.detrend(x)
    nseg = min(nperseg, len(x))
    f, p = signal.welch(x, fs=1.0, nperseg=nseg)
    fr, ratio = _lib.powerlaw_residual(f, p, lo=0.02, hi=0.45)
    m = (fr >= flo) & (fr <= fhi) & (p > 0)
    if m.sum() < 5:
        return None
    obs = float(np.mean(np.maximum(ratio[m] - 1.0, 0.0)))  # 超過比平均
    obs_max = float(np.max(ratio[m]))
    # 位相ランダム化サロゲート: 振幅スペクトル保持・位相破壊 -> べき色は保つが周期コヒーレンス消す
    Xf = np.fft.rfft(x)
    mag = np.abs(Xf)
    surr = []
    NS = 200
    for _ in range(NS):
        ph = rng.uniform(0, 2*np.pi, len(Xf))
        ph[0] = 0
        if len(x) % 2 == 0:
            ph[-1] = 0
        xs = np.fft.irfft(mag * np.exp(1j*ph), n=len(x))
        fs_, ps_ = signal.welch(xs, fs=1.0, nperseg=nseg)
        frs, rs = _lib.powerlaw_residual(fs_, ps_, lo=0.02, hi=0.45)
        ms = (frs >= flo) & (frs <= fhi)
        if ms.sum() >= 5:
            surr.append(np.mean(np.maximum(rs[ms]-1.0, 0.0)))
    surr = np.array(surr)
    if len(surr) < 20:
        return None
    pval = float((1 + (surr >= obs).sum()) / (1 + len(surr)))
    excess = float(obs - np.median(surr))   # サロゲート中央値超過
    return dict(obs=obs, obs_max=obs_max, surr_med=float(np.median(surr)),
                surr_p95=float(np.percentile(surr,95)), pval=pval, excess=excess)

files = _lib.hz_files()
# サロゲートが重いので 220井サブサンプル(seed固定)
rng2 = np.random.default_rng(7)
idx = rng2.choice(len(files), size=min(220, len(files)), replace=False)
sub = [files[i] for i in sorted(idx)]
print(f"\n[B] wells used: {len(sub)} (of {len(files)})")

rows = []
for k, path in enumerate(sub):
    w = _lib.load_hz(path)
    inc = w["inc"]; X, Y, Z = w["X"], w["Y"], w["Z"]
    gr = w["GR"]
    horiz = inc > 85
    # 水平の最長連続区間を解析対象に (回転掘進帯を狙う)
    runs = _lib.runs_of_valid(np.where(horiz, 1.0, np.nan), minlen=128)
    if not runs:
        continue
    s, e = max(runs, key=lambda ab: ab[1]-ab[0])
    seg_gr = gr[s:e]
    if np.isnan(seg_gr).mean() > 0.5:
        continue
    res = band_residual_power(seg_gr)
    if res is None:
        continue
    dl = dogleg_series(X, Y, Z)[s:e]
    rows.append(dict(
        wid=w["wid"],
        inc_med=float(np.median(inc[s:e])),
        dogleg_med=float(np.nanmedian(dl)),
        dogleg_p90=float(np.nanpercentile(dl, 90)),
        n=e-s,
        **res,
    ))
    if (k+1) % 40 == 0:
        print(f"  ...{k+1}/{len(sub)} processed, kept {len(rows)}")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "t5_well_metrics.csv"), index=False)
print(f"\n[B] analyzed wells: {len(df)}")
print(df[["inc_med","dogleg_med","dogleg_p90","obs","surr_med","excess","pval","obs_max"]].describe().round(4).to_string())

# サロゲート比較: 全井で観測残差超過パワーがnullを上回っているか
sig = (df["pval"] < 0.05).mean()
print(f"\n[B] fraction wells with periodic excess vs surrogate p<0.05: {sig*100:.1f}%")
print(f"[B] median excess over surrogate (obs-surr_med): {df['excess'].median():.4f}")
print(f"[B] mean obs vs mean surr_med: {df['obs'].mean():.4f} vs {df['surr_med'].mean():.4f}")
# one-sample test: is excess > 0 across wells?
t_ex = stats.wilcoxon(df["excess"]) if (df["excess"]!=0).any() else None
print(f"[B] Wilcoxon excess>0 across wells: {t_ex}")

# 方向性予測の核心: 残差超過 vs dogleg と inc の相関 (Spearman)
def sp(a, b):
    r, p = stats.spearmanr(df[a], df[b], nan_policy="omit")
    return r, p
for ycol in ["excess", "obs"]:
    r_dl, p_dl = sp("dogleg_med", ycol)
    r_dl90, p_dl90 = sp("dogleg_p90", ycol)
    r_inc, p_inc = sp("inc_med", ycol)
    print(f"\n[B][{ycol}] Spearman vs dogleg_med : r={r_dl:+.3f} p={p_dl:.3g}  "
          f"(spiral predicts NEGATIVE)")
    print(f"[B][{ycol}] Spearman vs dogleg_p90 : r={r_dl90:+.3f} p={p_dl90:.3g}")
    print(f"[B][{ycol}] Spearman vs inc_med    : r={r_inc:+.3f} p={p_inc:.3g}  "
          f"(spiral predicts POSITIVE)")

# 層別: 低dogleg vs 高dogleg で残差超過の差 (Mann-Whitney)
med_dl = df["dogleg_med"].median()
lo_grp = df[df["dogleg_med"] <= med_dl]["excess"]
hi_grp = df[df["dogleg_med"] > med_dl]["excess"]
u, pu = stats.mannwhitneyu(lo_grp, hi_grp, alternative="greater")
print(f"\n[B] 低dogleg群 excess中央値={lo_grp.median():.4f} vs 高dogleg群={hi_grp.median():.4f}")
print(f"[B] Mann-Whitney (低>高, spiral予測): U={u:.0f} p={pu:.3g}")

# ============================================================
# 感度: このテストで検出できたはずの最小アーチファクト振幅
# 既知GR系列に既知振幅の正弦(波長 lam0)を注入し、p<0.05で検出できる最小振幅を推定
# ============================================================
print("\n[感度] 正弦注入検出限界の推定 (代表井 sample)...")
def inject_detect(gr, amp_frac, lam0=10.0, ntrial=30):
    x = np.asarray(gr, float); x = x[~np.isnan(x)]
    if len(x) < 128:
        return None
    x = signal.detrend(x)
    sd = np.std(x)
    n = len(x)
    t = np.arange(n)
    det = 0
    for _ in range(ntrial):
        ph0 = rng.uniform(0, 2*np.pi)
        inj = amp_frac * sd * np.sin(2*np.pi*t/lam0 + ph0)
        xi = x + inj
        # quick surrogate test (50 surr)
        f, p = signal.welch(xi, fs=1.0, nperseg=min(256, n))
        fr, ratio = _lib.powerlaw_residual(f, p, lo=0.02, hi=0.45)
        m = (fr >= flo) & (fr <= fhi)
        obs = np.mean(np.maximum(ratio[m]-1, 0))
        Xf = np.fft.rfft(x); mag = np.abs(Xf)
        ss = []
        for _ in range(50):
            ph = rng.uniform(0,2*np.pi,len(Xf)); ph[0]=0
            if n%2==0: ph[-1]=0
            xs = np.fft.irfft(mag*np.exp(1j*ph), n=n)
            fs_, ps_ = signal.welch(xs, fs=1.0, nperseg=min(256,n))
            frs, rs = _lib.powerlaw_residual(fs_, ps_, lo=0.02, hi=0.45)
            ms=(frs>=flo)&(frs<=fhi)
            ss.append(np.mean(np.maximum(rs[ms]-1,0)))
        if (1+np.sum(np.array(ss)>=obs))/(1+len(ss)) < 0.05:
            det += 1
    return det/ntrial

# 代表的な水平区間を5井集めて検出率曲線
samp_segs = []
for path in sub[:40]:
    w = _lib.load_hz(path)
    horiz = w["inc"] > 85
    runs = _lib.runs_of_valid(np.where(horiz,1.0,np.nan), minlen=256)
    if runs:
        s,e = max(runs, key=lambda ab: ab[1]-ab[0])
        g = w["GR"][s:e]
        if np.isnan(g).mean() < 0.3 and (e-s) >= 256:
            samp_segs.append(g)
    if len(samp_segs) >= 8:
        break
amps = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
det_curve = []
for a in amps:
    drs = [inject_detect(g, a, lam0=10.0, ntrial=12) for g in samp_segs]
    drs = [d for d in drs if d is not None]
    det_curve.append(np.mean(drs) if drs else np.nan)
    print(f"  注入振幅 {a*100:.0f}% of GRstd, λ=10ft: 検出率 {det_curve[-1]:.2f}")
# 検出限界(50%検出となる振幅)
det_curve = np.array(det_curve)
floor_amp = np.nan
for i in range(1, len(amps)):
    if det_curve[i] >= 0.5 and det_curve[i-1] < 0.5:
        # 線形補間
        floor_amp = np.interp(0.5, [det_curve[i-1], det_curve[i]], [amps[i-1], amps[i]])
        break
if np.isnan(floor_amp) and det_curve[-1] >= 0.5:
    floor_amp = amps[np.argmax(det_curve >= 0.5)]
print(f"[感度] 50%検出となる注入振幅(λ=10ft) ≈ {floor_amp*100:.1f}% of GR std")

# ============================================================
# 図
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# (1) depth/rev 等高線 + 観測帯に折り返す領域
ax = axes[0,0]
cf = ax.contourf(ROP, RPM, np.log10(dpr*12), levels=20, cmap="viridis")
cb = plt.colorbar(cf, ax=ax); cb.set_label("log10(depth/rev) [in/rev]")
# overlay: f_rot below Nyquist region (would not need alias) -- 存在しないことを示す
ax.contour(ROP, RPM, f_rot, levels=[0.5], colors="red", linewidths=2)
ax.set_xlabel("ROP [ft/hr]"); ax.set_ylabel("RPM [rev/min]")
ax.set_title("(A) depth/rev 等高線\n赤=f_rot=Nyquist(0.5) 等高線(grid内に存在せず→\n直接回転は常にNyquist超→1ft格子で観測不能)")
ax.text(0.5,0.5, f"depth/rev: {dpr.min()*12:.2f}-{dpr.max()*12:.2f} in/rev\n"
                 f"全域でf_rot≫Nyquist\n直接回転は1ft格子に出ない",
        transform=ax.transAxes, ha="center", va="center",
        bbox=dict(boxstyle="round", fc="white", alpha=0.85), fontsize=11)

# (2) 1ft窓 sinc 減衰 vs f_rot
ax = axes[0,1]
frline = np.linspace(0.01, 5, 1000)
ax.plot(frline, np.abs(np.sinc(frline*1.0)), lw=2, label="1ft boxcar |sinc(f·Δ)|")
ax.axvline(0.5, color="red", ls="--", label="Nyquist 0.5 cyc/ft")
ax.axvspan(f_rot.min(), min(f_rot.max(),5), alpha=0.15, color="orange",
           label=f"実回転 f_rot域 ({f_rot.min():.1f}-{f_rot.max():.0f})")
ax.set_xlabel("空間周波数 f_rot [cycles/ft]"); ax.set_ylabel("窓平均による振幅伝達")
ax.set_title("(A) 1ft窓平均(sinc)減衰\n実回転帯では平均化で強く減衰")
ax.legend(fontsize=9); ax.set_xlim(0,5)

# (3) 残差超過パワー vs dogleg
ax = axes[1,0]
sc = ax.scatter(df["dogleg_med"], df["excess"], c=df["inc_med"], cmap="plasma", s=25)
cb = plt.colorbar(sc, ax=ax); cb.set_label("傾斜中央値 [deg]")
r_dl, p_dl = sp("dogleg_med", "excess")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("局所dogleg中央値 [deg/ft]"); ax.set_ylabel("GR周期残差 超過パワー(サロゲート中央値超)")
ax.set_title(f"(B) 残差超過 vs dogleg\nSpearman r={r_dl:+.3f} (p={p_dl:.2g})\n"
             f"スパイラルなら負相関を予測")

# (4) excess の分布 vs サロゲートnull
ax = axes[1,1]
ax.hist(df["excess"], bins=30, color="steelblue", alpha=0.8, label="観測 excess(obs-surr中央)")
ax.axvline(0, color="red", lw=2, label="null中央=0")
ax.axvline(df["excess"].median(), color="darkgreen", ls="--", lw=2,
           label=f"観測中央={df['excess'].median():.3f}")
ax.set_xlabel("サロゲート中央値超過パワー"); ax.set_ylabel("井数")
ax.set_title(f"(B) 周期超過のnull比較\np<0.05の井 {sig*100:.0f}% / 注入感度≈{floor_amp*100:.0f}%GRstd")
ax.legend(fontsize=9)

plt.tight_layout()
figpath = os.path.join(HERE, "t5_alias_curvature.png")
plt.savefig(figpath, dpi=110)
print(f"\nsaved figure: {figpath}")

# サマリ保存
summary = dict(
    A_dpr_in_per_rev=[float(dpr.min()*12), float(dpr.max()*12)],
    A_frac_frot_below_nyquist=float(frac_below_nyq),
    A_sinc_atten_median=float(np.median(sinc_atten)),
    A_sinc_atten_max=float(sinc_atten.max()),
    B_n_wells=int(len(df)),
    B_frac_p_lt05=float(sig),
    B_median_excess=float(df["excess"].median()),
    B_mean_obs=float(df["obs"].mean()),
    B_mean_surr=float(df["surr_med"].mean()),
    B_spearman_dogleg_excess=[float(r_dl), float(p_dl)],
    B_spearman_inc_excess=list(map(float, sp("inc_med","excess"))),
    B_mwu_lowdogleg_p=float(pu),
    sens_floor_frac=float(floor_amp) if not np.isnan(floor_amp) else None,
    sens_det_curve=list(zip(amps, list(map(float, det_curve)))),
)
with open(os.path.join(HERE, "t5_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
print("\n=== SUMMARY ===")
print(json.dumps(summary, indent=2, default=float))
