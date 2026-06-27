"""
exp142 — horizontal GR と typewell GR の「一貫したノイズ(系統的・再現性のある不一致)」調査
================================================================================

問い(ユーザ): 「horizontal / typewell の GR に何かしらの一貫したノイズがないか」

exp090 は *well 単位スペクトル* で「センサーノイズ床・周期トーン」を否定したが、
**2 つの GR 測定(水平 vs 型井)を突き合わせた "一貫した不一致"** は見ていない。
本 exp はそこを全 773 train で実測する。

突き合わせ法
-----------
horizontal は MD(1ft)軸、typewell は TVT(0.5ft)軸。同じ地質位置で比べるため
**既知ゾーン(TVT_input が non-NaN)** の水平点 (TVT, GR_hz) に対し、
型井 GR を同じ TVT に内挿して GR_tw を作り、残差 r = GR_hz - GR_tw を見る。
r = [井固有レベル offset L_w] + [横引き地質ドリフト] + [測定/処理ノイズ]。
"一貫した(=井を跨いで再現する)" 成分があるかを 7 本の検定で切り分ける。

検定
----
T1 加法レベル offset L_w        : 大域バイアス? 井別ばらつき?(較正)
T2 乗法ゲイン(OLS / TLS slope)  : GR_hz は GR_tw の何倍の振幅か(希薄化に注意)
T3 振幅の "真の" 比較           : (a) 整合区間の std 比, (b) スペクトル比 P_hz/P_tw(波長別)
                                  => 水平GRが平滑化されているかの頑健判定
T4 残差の MD ドリフト           : 符号は井を跨いで一貫? 横距離/TVT変化との交絡を分離
T5 コヒーレント・ノイズ・テンプレ: 高周波残差を MD で重ね合わせ、共通波形が立つか(バッチ痕)
T6 自己相関(lag-1)             : 1ft 再サンプリングが入れる一貫した AR 構造
T7 離散アーティファクト         : 負値 / クリップ上限 / スタック(連続同値)

出力: コンソール要約 + per_well_stats.csv + gr_consistent_noise.png(多パネル)
"""
import glob, os, time, json, warnings
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- 日本語フォント(japanize_matplotlib は py3.12 で distutils 欠如のため手動指定) ---
for _f in ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Maru Gothic Pro", "Apple SD Gothic Neo"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = _f
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN = os.path.join(ROOT, "input", "train")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def fill_short_gaps(v, max_gap=3):
    v = v.copy()
    isn = np.isnan(v)
    if isn.all() or not isn.any():
        return v
    idx = np.arange(len(v))
    runs = np.diff(np.concatenate(([0], isn.astype(int), [0])))
    s = np.where(runs == 1)[0]; e = np.where(runs == -1)[0]
    good = ~isn
    interp_all = np.interp(idx, idx[good], v[good])
    for a, b in zip(s, e):
        if (b - a) <= max_gap and a > 0 and b < len(v):
            v[a:b] = interp_all[a:b]
    return v


def long_segments(v, minlen):
    g = ~np.isnan(v)
    runs = np.diff(np.concatenate(([0], g.astype(int), [0])))
    s = np.where(runs == 1)[0]; e = np.where(runs == -1)[0]
    return [v[a:b] for a, b in zip(s, e) if (b - a) >= minlen]


def hf_resid(seg, win=11):
    """移動平均を引いた高周波成分(振幅・自己相関の素材)。"""
    sm = np.convolve(seg, np.ones(win) / win, mode="same")
    return seg - sm


def tls_slope(x, y):
    """Total least squares(Deming, 誤差等分散仮定)slope。希薄化に頑健。"""
    x = x - x.mean(); y = y - y.mean()
    sxx = (x * x).mean(); syy = (y * y).mean(); sxy = (x * y).mean()
    if abs(sxy) < 1e-12:
        return np.nan
    return (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)


hz_files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
wells = [os.path.basename(f).split("__")[0] for f in hz_files]
log(f"wells = {len(wells)}")

# ---------------- per-well 統計 ----------------
rows = []
# スペクトル比用に PSD を貯める(cycles/ft グリッド)
# 公平比較のため型井も 1ft 格子へ再サンプリングして fs=1.0 で揃える(正規化を一致させる)
GRID = np.linspace(0.02, 0.45, 80)        # cycles/ft
psd_hz_acc, psd_tw_acc = [], []
# T5 コヒーレンス: PS 相対 MD で高周波残差を重ねる
REL = np.arange(-300, 301)                 # PS 前後 ±300ft
stack_sum = np.zeros(len(REL)); stack_n = np.zeros(len(REL))
hf_std_acc = []                            # horizontal 高周波 std(T5 の独立ノイズ床の基準)
hf_std_tw_acc = []                         # typewell 高周波 std(1ft 換算, 細スケール平滑度比較)
ac1_hz_acc, ac1_tw_acc = [], []            # T6 高周波の lag-1 自己相関(処理由来 AR 痕の検定)


def lag1_ac(x):
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return np.nan
    x = x - x.mean()
    d = (x * x).sum()
    return float((x[:-1] * x[1:]).sum() / d) if d > 0 else np.nan
# T7 アーティファクト
neg_pts = 0; tot_pts = 0; clip_hits = 0; stuck_run_pts = 0
gr_global_max = []

NSEG = 128
t0 = time.time()
for wi, w in enumerate(wells):
    hz = pd.read_csv(os.path.join(TRAIN, f"{w}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(TRAIN, f"{w}__typewell.csv"))
    grh = hz["GR"].to_numpy(); md = hz["MD"].to_numpy()
    tvt = hz["TVT"].to_numpy(); tin = hz["TVT_input"].to_numpy()
    X = hz["X"].to_numpy(); Y = hz["Y"].to_numpy()
    tt = tw["TVT"].to_numpy(); tg = tw["GR"].to_numpy()

    # --- T7 アーティファクト(生 GR 全点) ---
    g_all = grh[~np.isnan(grh)]
    tot_pts += g_all.size
    neg_pts += int(np.sum(g_all < 0))
    gr_global_max.append(g_all.max() if g_all.size else np.nan)
    # スタック(>=4 連続で完全同値)
    if g_all.size > 5:
        d0 = np.diff(g_all) == 0
        runs = np.diff(np.concatenate(([0], d0.astype(int), [0])))
        s = np.where(runs == 1)[0]; e = np.where(runs == -1)[0]
        stuck_run_pts += int(np.sum([(b - a + 1) for a, b in zip(s, e) if (b - a + 1) >= 3]))

    # --- 既知ゾーンで型井と突き合わせ ---
    known = ~np.isnan(tin)
    tvt_h = tvt[known]; gr_h = grh[known]; md_k = md[known]
    ok = ~np.isnan(gr_h) & ~np.isnan(tvt_h)
    tvt_h, gr_h, md_k = tvt_h[ok], gr_h[ok], md_k[ok]
    m = ~np.isnan(tt) & ~np.isnan(tg)
    tt2, tg2 = tt[m], tg[m]
    rec = dict(well=w)
    if len(tvt_h) >= 100 and len(tt2) >= 50:
        order = np.argsort(tt2); tt2, tg2 = tt2[order], tg2[order]
        inb = (tvt_h >= tt2.min()) & (tvt_h <= tt2.max())
        if inb.sum() >= 100:
            tvt_i, gr_i, md_i = tvt_h[inb], gr_h[inb], md_k[inb]
            gtw = np.interp(tvt_i, tt2, tg2)
            r = gr_i - gtw
            L = np.median(r)
            rec["offset"] = L
            rec["resid_std"] = float(np.std(r - L))
            # T2 ゲイン
            A = np.vstack([gtw, np.ones_like(gtw)]).T
            rec["ols_slope"] = float(np.linalg.lstsq(A, gr_i, rcond=None)[0][0])
            rec["tls_slope"] = float(tls_slope(gtw, gr_i))
            # T3a 整合区間の振幅 std 比(同じ TVT 区間, 各自の系列で)
            rec["std_hz"] = float(np.std(gr_i)); rec["std_tw"] = float(np.std(gtw))
            rec["std_ratio"] = rec["std_hz"] / (rec["std_tw"] + 1e-9)
            # 相関(横引き地質一致度)
            rec["corr"] = float(np.corrcoef(gr_i, gtw)[0, 1])
            # T4 MD ドリフト + 横距離
            rec["md_drift"] = float(np.polyfit(md_i, r, 1)[0] * 1000.0)   # API/1000ft
            rec["md_span"] = float(md_i.max() - md_i.min())
            # 横移動量(既知ゾーン内の XY 広がり)
            Xi = X[known][ok][inb]; Yi = Y[known][ok][inb]
            rec["lat_move"] = float(np.hypot(np.ptp(Xi), np.ptp(Yi)))

    # --- T3b スペクトル(短ギャップ補間→長セグメント Welch), well 単位の素材 ---
    vh = fill_short_gaps(grh, 3)
    for seg in long_segments(vh, NSEG):
        seg = signal.detrend(seg, type="linear")
        f, p = signal.welch(seg, fs=1.0, nperseg=NSEG)
        psd_hz_acc.append(np.interp(GRID, f, p))
    # 型井を 1ft TVT 格子へ再サンプリング(hz と同じ fs=1.0 で正規化を揃える)
    mt = ~np.isnan(tt) & ~np.isnan(tg)
    if mt.sum() > NSEG + 5:
        tts, tgs = tt[mt], tg[mt]
        oo = np.argsort(tts); tts, tgs = tts[oo], tgs[oo]
        grid1 = np.arange(np.ceil(tts.min()), np.floor(tts.max()) + 1, 1.0)
        if len(grid1) > NSEG:
            tg1 = np.interp(grid1, tts, tgs)
            hf_tw = hf_resid(tg1, 11)
            hf_std_tw_acc.append(np.std(hf_tw))               # 1ft 換算の細スケール std
            ac1_tw_acc.append(lag1_ac(hf_tw))
            for seg in long_segments(tg1, NSEG):
                seg = signal.detrend(seg, type="linear")
                f, p = signal.welch(seg, fs=1.0, nperseg=NSEG)
                psd_tw_acc.append(np.interp(GRID, f, p))

    # --- T5 コヒーレント残差テンプレ(PS 相対 MD で高周波を重ねる) ---
    # PS = 既知ゾーンの最後の MD(TVT_input 最終 non-NaN)
    if known.any():
        ps_md = md[known][-1]
        vfull = fill_short_gaps(grh, 3)
        gd = ~np.isnan(vfull)
        if gd.sum() > 50:
            hf = np.full_like(vfull, np.nan)
            # 連続塊ごとに高周波
            for seg_idx in [np.arange(len(vfull))]:
                pass
            # 単純化: 全系列の移動平均差(NaN は無視)
            filled = np.interp(np.arange(len(vfull)), np.where(gd)[0], vfull[gd])
            sm = np.convolve(filled, np.ones(11) / 11, mode="same")
            hf_all = np.where(gd, filled - sm, np.nan)
            hf_std_acc.append(np.nanstd(hf_all))
            ac1_hz_acc.append(lag1_ac(hf_all))
            rel_md = md - ps_md
            for k, rm in enumerate(REL):
                j = np.searchsorted(md, ps_md + rm)
                if 0 <= j < len(md) and abs(md[j] - (ps_md + rm)) < 0.6 and not np.isnan(hf_all[j]):
                    stack_sum[k] += hf_all[j]; stack_n[k] += 1
    rows.append(rec)
    if (wi + 1) % 150 == 0:
        log(f"  {wi+1}/{len(wells)} ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "per_well_stats.csv"), index=False)
paired = df.dropna(subset=["offset"])
log(f"paired wells = {len(paired)} / {len(df)}")

# ---------------- スペクトル比 ----------------
P_hz = np.median(np.vstack(psd_hz_acc), axis=0)
P_tw = np.median(np.vstack(psd_tw_acc), axis=0)
spec_ratio = P_hz / P_tw

# ---------------- T5 コヒーレンス ----------------
stack_mean = np.where(stack_n > 0, stack_sum / np.maximum(stack_n, 1), np.nan)
# ノイズが独立なら stack_mean ~ 0; 振幅を測る
coh_rms = np.sqrt(np.nanmean(stack_mean ** 2))
# 独立ノイズ床 = (高周波 std)/sqrt(重ね合わせ本数)。資料 std は高周波成分そのもの。
typ_hf_std = float(np.nanmedian(hf_std_acc)) if hf_std_acc else np.nan

# ================= 要約 =================
def stat(s):
    s = np.asarray(s, float); s = s[np.isfinite(s)]
    return f"mean={s.mean():+.3f} median={np.median(s):+.3f} std={s.std():.3f} n={s.size}"

print("\n" + "=" * 78)
print("exp142  horizontal GR vs typewell GR  一貫ノイズ検定  (train 773)")
print("=" * 78)
o = paired["offset"].values
se = o.std() / np.sqrt(len(o))
print(f"[T1 加法レベル offset GR_hz-GR_tw]  {stat(o)}")
print(f"     大域バイアス: mean={o.mean():+.3f} API  (SE={se:.3f}, |t|={abs(o.mean())/se:.1f})  "
      f"=> {'有意な大域バイアスあり' if abs(o.mean())/se>3 else '大域バイアスはほぼ0(井別ばらつき主体)'}")
print(f"[T2 乗法ゲイン OLS slope] {stat(paired['ols_slope'])}")
print(f"[T2 乗法ゲイン TLS slope] {stat(paired['tls_slope'])}   (希薄化補正後)")
print(f"[T3a 整合区間 std 比 hz/tw] {stat(paired['std_ratio'])}   "
      f"(<1 = 水平GRが平滑/低振幅)")
print(f"     std_hz median={np.median(paired['std_hz']):.2f}  std_tw median={np.median(paired['std_tw']):.2f} API")
print(f"[T3a 突き合わせ相関 corr(hz,tw)] {stat(paired['corr'])}  (横引き地質一致度)")
# T3b 細スケール平滑度: 高周波 std 比(1ft 換算, 窓効果に汚染されないクリーンな指標)
hf_hz_med = float(np.nanmedian(hf_std_acc)); hf_tw_med = float(np.nanmedian(hf_std_tw_acc))
print(f"[T3b 細スケール高周波 std] hz={hf_hz_med:.2f}  tw={hf_tw_med:.2f} API  比={hf_hz_med/hf_tw_med:.3f}  "
      f"(<1 = 水平GRは細スケールで平滑)")
# スペクトル傾き(両者同じなら "余分な処理ローパス" は無い)
def slope_loglog(P):
    m = (GRID > 0.03) & (GRID < 0.4)
    return float(np.polyfit(np.log(GRID[m]), np.log(P[m]), 1)[0])
print(f"[T3b スペクトル傾き] hz={slope_loglog(P_hz):.2f}  tw={slope_loglog(P_tw):.2f}  "
      f"(同傾き=処理由来の追加ローパス無し, 差は走向幾何由来)")
print("     (注: 絶対 PSD 比は 128ft 窓内のパワー分配差に汚染され誤読しやすいので傾き/hf-std で判定)")
print(f"[T4 MD ドリフト of 残差] {stat(paired['md_drift'])} API/1000ft  "
      f"(frac<0={np.mean(paired['md_drift']<0):.2f})")
mdv = paired.dropna(subset=["md_drift", "lat_move"])
if len(mdv) > 20:
    cc = np.corrcoef(mdv["md_drift"], mdv["lat_move"])[0, 1]
    print(f"     drift と横移動量の相関 = {cc:+.3f}  (交絡: 横に離れるほど地質ドリフト?)")
print(f"[T5 コヒーレント残差テンプレ] 重ね合わせ RMS = {coh_rms:.3f} API  "
      f"vs 単発高周波 std ~{typ_hf_std:.1f} API, 期待床 ~{typ_hf_std/np.sqrt(np.nanmedian(stack_n)):.2f} (N~{int(np.nanmedian(stack_n))})")
print(f"     => {'共通波形が立つ(バッチ痕の疑い)' if coh_rms > 2*typ_hf_std/np.sqrt(np.nanmedian(stack_n)) else 'ほぼ独立ノイズ(共通テンプレ無し)'}")
ac1_hz_med = float(np.nanmedian(ac1_hz_acc)); ac1_tw_med = float(np.nanmedian(ac1_tw_acc))
print(f"[T6 高周波 lag-1 自己相関] hz={ac1_hz_med:+.3f}  tw={ac1_tw_med:+.3f}  "
      f"(ほぼ同値 => 1ft内挿は hz に区別可能な AR 痕を付けていない。hz が突出して大きければ内挿平滑の痕)")
print(f"[T7 アーティファクト] 負GR={neg_pts}/{tot_pts}  "
      f"GRmax median={np.nanmedian(gr_global_max):.1f} p99={np.nanpercentile(gr_global_max,99):.1f}  "
      f"スタック(>=3連続同値)点率={stuck_run_pts/max(tot_pts,1)*100:.3f}%")
print("=" * 78)

# ================= 図 =================
fig, ax = plt.subplots(2, 3, figsize=(17, 10))

ax[0, 0].hist(o, bins=60, color="steelblue", alpha=0.85)
ax[0, 0].axvline(0, c="k", ls=":")
ax[0, 0].axvline(o.mean(), c="r", ls="--", label=f"平均 {o.mean():+.2f}")
ax[0, 0].set_title(f"T1 井別レベル offset (GR_hz - GR_tw)\nstd={o.std():.2f} API = 較正ばらつき")
ax[0, 0].set_xlabel("offset [API]"); ax[0, 0].legend()

ax[0, 1].hist(paired["ols_slope"], bins=50, alpha=0.6, label=f"OLS (med {np.median(paired['ols_slope']):.2f})")
ax[0, 1].hist(paired["tls_slope"].dropna(), bins=50, alpha=0.6, label=f"TLS (med {np.nanmedian(paired['tls_slope']):.2f})")
ax[0, 1].axvline(1.0, c="k", ls=":")
ax[0, 1].set_title("T2 ゲイン GR_hz ~ a·GR_tw\n(<1=水平GRの振幅が小, 但しOLSは希薄化)")
ax[0, 1].set_xlabel("slope a"); ax[0, 1].legend(fontsize=8)

ax[0, 2].hist(paired["std_ratio"], bins=50, color="seagreen", alpha=0.85)
ax[0, 2].axvline(1.0, c="k", ls=":")
ax[0, 2].axvline(np.median(paired["std_ratio"]), c="r", ls="--",
                 label=f"median {np.median(paired['std_ratio']):.2f}")
ax[0, 2].set_title("T3a 振幅 std 比 hz/tw(希薄化に頑健)\n<1 = 水平GRは平滑化されている")
ax[0, 2].set_xlabel("std(GR_hz)/std(GR_tw)"); ax[0, 2].legend()

ax[1, 0].loglog(GRID, P_hz, lw=2, label=f"horizontal (傾き {slope_loglog(P_hz):.2f})")
ax[1, 0].loglog(GRID, P_tw, lw=2, label=f"typewell (傾き {slope_loglog(P_tw):.2f})")
ax[1, 0].set_title(f"T3b パワースペクトル(両者 1ft 換算)\n同傾き=追加ローパス無し; 細scale hf-std 比={hf_hz_med/hf_tw_med:.2f}")
ax[1, 0].set_xlabel("空間周波数 [cycles/ft]"); ax[1, 0].set_ylabel("PSD")
ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3, which="both")

ax[1, 1].hist(paired["md_drift"], bins=60, color="indianred", alpha=0.85)
ax[1, 1].axvline(0, c="k", ls=":")
ax[1, 1].axvline(np.median(paired["md_drift"]), c="b", ls="--",
                 label=f"median {np.median(paired['md_drift']):.2f}")
ax[1, 1].set_title(f"T4 残差の MD ドリフト\nfrac<0={np.mean(paired['md_drift']<0):.2f} (符号の一貫性)")
ax[1, 1].set_xlabel("drift [API/1000ft]"); ax[1, 1].set_xlim(-30, 30); ax[1, 1].legend()

ax[1, 2].plot(REL, stack_mean, lw=0.8, color="purple")
ax[1, 2].axhline(0, c="k", ls=":")
ax[1, 2].axvline(0, c="gray", ls="--", alpha=0.5, label="PS")
band = typ_hf_std / np.sqrt(np.nanmedian(stack_n))
ax[1, 2].axhspan(-band, band, color="gray", alpha=0.15, label=f"独立ノイズ期待床 ±{band:.2f}")
ax[1, 2].set_title(f"T5 高周波残差の井間重ね合わせ\nRMS={coh_rms:.2f} (共通テンプレ検定)")
ax[1, 2].set_xlabel("PS 相対 MD [ft]"); ax[1, 2].set_ylabel("平均高周波 [API]"); ax[1, 2].legend(fontsize=8)

plt.tight_layout()
out = os.path.join(HERE, "gr_consistent_noise.png")
plt.savefig(out, dpi=120)
log(f"saved {out}")

summary = dict(
    n_paired=int(len(paired)),
    offset_mean=float(o.mean()), offset_std=float(o.std()),
    ols_slope_med=float(np.median(paired["ols_slope"])),
    tls_slope_med=float(np.nanmedian(paired["tls_slope"])),
    std_ratio_med=float(np.median(paired["std_ratio"])),
    corr_med=float(np.median(paired["corr"])),
    hf_std_hz=hf_hz_med, hf_std_tw=hf_tw_med, hf_std_ratio=hf_hz_med / hf_tw_med,
    slope_hz=slope_loglog(P_hz), slope_tw=slope_loglog(P_tw),
    md_drift_med=float(np.median(paired["md_drift"])),
    md_drift_frac_neg=float(np.mean(paired["md_drift"] < 0)),
    coh_rms=float(coh_rms), coh_floor=float(band),
    ac1_hz=ac1_hz_med, ac1_tw=ac1_tw_med,
    neg_gr=int(neg_pts), stuck_pct=float(stuck_run_pts / max(tot_pts, 1) * 100),
)
with open(os.path.join(HERE, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
log("summary.json written")
