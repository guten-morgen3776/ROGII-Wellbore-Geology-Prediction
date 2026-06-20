"""T4: 位相コヒーレンス長(Hilbert)による回転/スパイラル振動子の検定。

仮説: 回転(ボアホール・スパイラル/BHAホワール)はGRに「狭帯域・位相コヒーレント」な
周期成分を残すはず。複数候補帯(中心波長~6,10,16,25,40ft)でGRをバンドパス→Hilbert
解析信号→瞬時位相/瞬時周波数を得て「位相コヒーレンス長」(瞬時周波数が安定/位相が線形を
保つ距離)を測る。同一PSDの位相ランダム化(IAAFT類似 = phase-randomized)サロゲートの
コヒーレンス長と比較。GRが有意に長い→狭帯域コヒーレント振動子(回転支持)。
≈サロゲート→単なる広帯域赤色雑音(回転否定)。

null作り: 位相ランダム化サロゲート。PSD(=自己相関構造=赤色雑音のべき)を完全保存し
位相のみ壊す。よって「赤色雑音のべきだけでも生じるコヒーレンス長」がnull。これと比べる
ことで、地質スケール不変性(赤色雑音)の交絡を統計的に排除する。
"""
import sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

rng = np.random.default_rng(42)

# 候補帯: 中心波長(ft) -> 中心周波数(cycles/ft)
CENTER_LAMBDA = np.array([6.0, 10.0, 16.0, 25.0, 40.0])
CENTER_F = 1.0 / CENTER_LAMBDA
# 各帯の相対バンド幅(中心周波数の±比率)。狭帯域フィルタ。
BW_FRAC = 0.30  # f中心の±30% を通す帯域(Q~1.7)


def bandpass(x, fc, bw_frac, fs=1.0, order=4):
    lo = fc * (1 - bw_frac)
    hi = fc * (1 + bw_frac)
    nyq = fs / 2.0
    lo_n = max(lo / nyq, 1e-4)
    hi_n = min(hi / nyq, 0.999)
    if hi_n <= lo_n:
        return None
    sos = signal.butter(order, [lo_n, hi_n], btype="band", output="sos")
    return signal.sosfiltfilt(sos, x)


def coherence_length(x_band, fc, fs=1.0):
    """瞬時周波数の安定性から位相コヒーレンス長を測る。

    解析信号→瞬時位相→瞬時周波数(=dphi/ds /2pi)。狭帯域コヒーレント振動子なら
    瞬時周波数がfc付近で安定。広帯域雑音だと位相スリップ(瞬時周波数が大きく振れる)が
    頻発。コヒーレンス長 = 平均「位相スリップ間距離」。
    位相スリップ = 瞬時周波数が許容窓[fc/2, 2fc] を外れる点(包絡やスペクトル漏れで
    周波数が乱れた箇所)を境界とみなす。区間長(ft)の平均を返す。
    また瞬時周波数の標準偏差(/fc)も返す(小さいほどコヒーレント)。
    """
    z = signal.hilbert(x_band)
    phase = np.unwrap(np.angle(z))
    inst_f = np.diff(phase) / (2 * np.pi) * fs  # cycles/ft, 長さ n-1
    # 許容窓: fcの半分~2倍。これを外れたら位相スリップ境界。
    ok = (inst_f > fc * 0.5) & (inst_f < fc * 2.0)
    # ok連続区間の長さ(サンプル数=ft, fs=1)の分布
    runs = np.diff(np.concatenate(([0], ok.astype(int), [0])))
    s = np.where(runs == 1)[0]
    e = np.where(runs == -1)[0]
    lens = (e - s).astype(float) / fs
    cl = lens.mean() if len(lens) else 0.0
    # 瞬時周波数の正規化std(コヒーレント箇所のみ)
    if ok.sum() > 5:
        if_std = np.std(inst_f[ok]) / fc
    else:
        if_std = np.nan
    return cl, if_std, inst_f


def phase_randomize(x, rng):
    """位相ランダム化サロゲート: PSDを厳密保存し位相のみ一様乱数化。"""
    n = len(x)
    X = np.fft.rfft(x)
    mag = np.abs(X)
    ph = rng.uniform(0, 2 * np.pi, size=len(X))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0  # Nyquistは実数
    Xs = mag * np.exp(1j * ph)
    xs = np.fft.irfft(Xs, n=n)
    return xs


def process_segment(seg, fc, bw_frac, n_surr, rng):
    seg = signal.detrend(seg)
    xb = bandpass(seg, fc, bw_frac)
    if xb is None:
        return None
    cl_obs, ifstd_obs, _ = coherence_length(xb, fc)
    # サロゲート
    cls, ifstds = [], []
    for _ in range(n_surr):
        xs = phase_randomize(seg, rng)
        xsb = bandpass(xs, fc, bw_frac)
        cl_s, ifstd_s, _ = coherence_length(xsb, fc)
        cls.append(cl_s)
        ifstds.append(ifstd_s)
    return cl_obs, ifstd_obs, np.array(cls), np.array(ifstds)


def main():
    files = _lib.hz_files()
    rng_sel = np.random.default_rng(0)
    idx = rng_sel.choice(len(files), size=min(220, len(files)), replace=False)
    sel = [files[i] for i in idx]

    MIN_SEG = 256   # 各帯の最長波長40ft→十分なサイクル数確保のため長め
    N_SURR = 8      # 井×帯ごとサロゲート数(計算量と統計のバランス)

    # 集計: 帯ごと per-well の (cl_obs, cl_surr_mean, ifstd_obs, ifstd_surr_mean, z)
    per_band = {fc: dict(cl_obs=[], cl_sur=[], if_obs=[], if_sur=[], z=[], wid=[]) for fc in CENTER_F}

    nwell_used = 0
    for k, path in enumerate(sel):
        w = _lib.load_hz(path)
        gr = w["GR"]
        inc = w["inc"]
        # 水平区間(inc>85)かつGR非NaNの長い連続区間のみ使用(補間済みGR)
        mask = (inc > 85) & ~np.isnan(gr)
        # 連続区間
        runs = _lib.runs_of_valid(np.where(mask, gr, np.nan), MIN_SEG)
        if not runs:
            continue
        used_this = False
        for (a, b) in runs:
            seg = gr[a:b]
            if np.isnan(seg).any():
                continue
            if len(seg) < MIN_SEG:
                continue
            for fc in CENTER_F:
                # 帯域に対し最低でも ~6 サイクル必要
                if len(seg) < 6 / fc:
                    continue
                res = process_segment(seg, fc, BW_FRAC, N_SURR, rng)
                if res is None:
                    continue
                cl_obs, ifstd_obs, cls, ifstds = res
                cls_valid = cls[np.isfinite(cls)]
                if len(cls_valid) < 3:
                    continue
                cl_sur_mean = cls_valid.mean()
                cl_sur_std = cls_valid.std() + 1e-9
                z = (cl_obs - cl_sur_mean) / cl_sur_std
                d = per_band[fc]
                d["cl_obs"].append(cl_obs)
                d["cl_sur"].append(cl_sur_mean)
                d["if_obs"].append(ifstd_obs)
                d["if_sur"].append(np.nanmean(ifstds))
                d["z"].append(z)
                d["wid"].append(w["wid"])
                used_this = True
        if used_this:
            used_this and None
            nwell_used += 1
        if (k + 1) % 20 == 0:
            print(f"  processed {k+1}/{len(sel)} wells, wells_used={nwell_used}", flush=True)

    # ---- 集計・統計 ----
    print("\n==== T4 位相コヒーレンス長 結果 ====")
    print(f"使用井数: {nwell_used} / 選択 {len(sel)}")
    summary = {}
    for fc in CENTER_F:
        d = per_band[fc]
        lam = 1.0 / fc
        clo = np.array(d["cl_obs"], float)
        cls = np.array(d["cl_sur"], float)
        zs = np.array(d["z"], float)
        zs = zs[np.isfinite(zs)]
        nseg = len(clo)
        if nseg == 0:
            print(f"波長{lam:.0f}ft: セグメント無し")
            continue
        ratio = clo / np.maximum(cls, 1e-9)
        # 観測 cl の対サロゲート比 (中央値) と z の集計
        med_ratio = np.median(ratio)
        mean_z = np.mean(zs)
        # 多井集計のz: 各セグzの平均をsqrt(N)倍した combined z (独立近似)
        comb_z = np.mean(zs) * np.sqrt(len(zs))
        # 対応比較(paired) t風: cl_obs vs cl_sur
        diff = clo - cls
        paired_t = diff.mean() / (diff.std(ddof=1) / np.sqrt(nseg) + 1e-12)
        summary[fc] = dict(lam=lam, nseg=nseg, cl_obs=np.median(clo),
                           cl_sur=np.median(cls), med_ratio=med_ratio,
                           mean_z=mean_z, comb_z=comb_z, paired_t=paired_t,
                           if_obs=np.nanmedian(d["if_obs"]),
                           if_sur=np.nanmedian(d["if_sur"]))
        print(f"波長{lam:4.0f}ft (fc={fc:.4f}): n_seg={nseg:4d}  "
              f"CL_obs(med)={np.median(clo):6.2f}ft  CL_sur(med)={np.median(cls):6.2f}ft  "
              f"比={med_ratio:5.3f}  mean_z={mean_z:+.3f}  paired_t={paired_t:+.2f}  "
              f"IFstd obs/sur={np.nanmedian(d['if_obs']):.3f}/{np.nanmedian(d['if_sur']):.3f}")

    # 検出感度: 既知の合成正弦(振幅A)を注入したら、どのAでコヒーレンス長が
    # サロゲートを z>3 で超えるか(検出下限)を別途推定する小実験。
    print("\n---- 感度較正: 合成正弦注入でCLがサロゲートを超える最小振幅 ----")
    sens = sensitivity_test(sel, rng)

    # ---- 図 ----
    make_figures(summary, per_band, sens)
    return summary, sens, nwell_used


def sensitivity_test(sel, rng):
    """赤色雑音セグメント(=実GRの位相ランダム化版)に振幅Aのコヒーレント正弦を
    注入し、CLが純サロゲートを z>3 で超える最小Aを帯ごとに推定。
    AはGR-stdに対する比(SNR)で表す。"""
    fc_test = CENTER_F
    amps = np.array([0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0])  # GRstd比
    MIN_SEG = 512
    # 代表的な赤色雑音ベース: 実GRの長区間を位相ランダム化したもの群
    bases = []
    for path in sel[:60]:
        w = _lib.load_hz(path)
        gr = w["GR"]; inc = w["inc"]
        mask = (inc > 85) & ~np.isnan(gr)
        runs = _lib.runs_of_valid(np.where(mask, gr, np.nan), MIN_SEG)
        for (a, b) in runs:
            seg = gr[a:b]
            if not np.isnan(seg).any() and len(seg) >= MIN_SEG:
                bases.append(signal.detrend(seg)[:MIN_SEG])
        if len(bases) >= 40:
            break
    bases = bases[:40]
    print(f"  感度較正ベース区間数: {len(bases)} (各{MIN_SEG}ft)")

    # 検出指標は CL比(注入背景CL中央値 / 純背景CL中央値)を使う。
    # z統計は正弦注入でサロゲートstdが0に潰れ爆発するため不適。
    # 検出閾: 注入CL中央値が「純背景CL分布の95パーセンタイル」を超える最小A。
    result = {}  # fc -> (amps, ratio_median_array, detect_amp)
    for fc in fc_test:
        # 純背景CL分布(A=0): 各ベースを位相ランダム化したもののCL
        cl_null = []
        for base in bases:
            bg = phase_randomize(base, rng)
            xb = bandpass(bg, fc, BW_FRAC)
            if xb is None:
                continue
            cl, _, _ = coherence_length(xb, fc)
            cl_null.append(cl)
        cl_null = np.array(cl_null)
        null_med = np.median(cl_null)
        null_p95 = np.percentile(cl_null, 95)
        thresh_ratio = null_p95 / max(null_med, 1e-9)
        ratio_by_amp = []
        for A in amps:
            cls_inj = []
            for base in bases:
                gstd = np.std(base)
                s = np.arange(len(base))
                ph0 = rng.uniform(0, 2 * np.pi)
                inj = A * gstd * np.sin(2 * np.pi * fc * s + ph0)
                bg = phase_randomize(base, rng)  # 赤色雑音null背景(地質ピーク除去)
                xb = bandpass(bg + inj, fc, BW_FRAC)
                if xb is None:
                    continue
                cl, _, _ = coherence_length(xb, fc)
                cls_inj.append(cl)
            ratio_by_amp.append(np.median(cls_inj) / max(null_med, 1e-9) if cls_inj else np.nan)
        ratio_by_amp = np.array(ratio_by_amp)
        # 注入CL比が閾を超える最小A(線形補間)
        detect = np.nan
        for i in range(1, len(amps)):
            if np.isfinite(ratio_by_amp[i]) and ratio_by_amp[i] >= thresh_ratio and ratio_by_amp[i - 1] < thresh_ratio:
                t = (thresh_ratio - ratio_by_amp[i - 1]) / (ratio_by_amp[i] - ratio_by_amp[i - 1] + 1e-9)
                detect = amps[i - 1] + t * (amps[i] - amps[i - 1])
                break
        if np.isnan(detect) and np.isfinite(ratio_by_amp[-1]) and ratio_by_amp[-1] >= thresh_ratio:
            detect = amps[-1]
        result[fc] = (amps, ratio_by_amp, detect)
        lam = 1.0 / fc
        ds = f"{detect:.2f}" if np.isfinite(detect) else ">1.0"
        print(f"  波長{lam:4.0f}ft: 検出下限SNR(振幅/GRstd)={ds}  閾CL比={thresh_ratio:.2f}  "
              f"CL比@A: " + " ".join(f"{a:.2f}={r:.2f}" for a, r in zip(amps, ratio_by_amp)))
    return result


def make_figures(summary, per_band, sens):
    fcs = list(CENTER_F)
    lams = [1.0 / fc for fc in fcs]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (1) コヒーレンス長分布 観測 vs サロゲート (各帯 boxplot)
    ax = axes[0, 0]
    pos = np.arange(len(fcs))
    obs_data = [np.array(per_band[fc]["cl_obs"]) for fc in fcs]
    sur_data = [np.array(per_band[fc]["cl_sur"]) for fc in fcs]
    bp1 = ax.boxplot(obs_data, positions=pos - 0.18, widths=0.32, patch_artist=True,
                     showfliers=False)
    bp2 = ax.boxplot(sur_data, positions=pos + 0.18, widths=0.32, patch_artist=True,
                     showfliers=False)
    for b in bp1["boxes"]:
        b.set_facecolor("#d6604d"); b.set_alpha(0.7)
    for b in bp2["boxes"]:
        b.set_facecolor("#4393c3"); b.set_alpha(0.7)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{l:.0f}ft" for l in lams])
    ax.set_xlabel("中心波長")
    ax.set_ylabel("位相コヒーレンス長 [ft]")
    ax.set_title("コヒーレンス長分布: 観測GR(赤) vs 位相ランダム化サロゲート(青)")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["観測GR", "サロゲート(null)"], loc="upper left")

    # (2) 観測/サロゲート コヒーレンス長 比 と combined z
    ax = axes[0, 1]
    ratios = [summary[fc]["med_ratio"] if fc in summary else np.nan for fc in fcs]
    czs = [summary[fc]["comb_z"] if fc in summary else np.nan for fc in fcs]
    ax.bar(pos - 0.2, ratios, width=0.4, color="#d6604d", label="CL比(観測/サロゲート 中央値)")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{l:.0f}ft" for l in lams])
    ax.set_ylabel("コヒーレンス長 比", color="#d6604d")
    ax.set_xlabel("中心波長")
    ax2 = ax.twinx()
    ax2.plot(pos, czs, "o-", color="#1a9850", label="combined z")
    ax2.axhline(3, color="g", ls=":", lw=1)
    ax2.axhline(-3, color="g", ls=":", lw=1)
    ax2.set_ylabel("combined z (観測-サロゲート)", color="#1a9850")
    ax.set_title("CL比 と 統計的有意性(combined z)\n比≈1 & |z|<3 なら回転否定")
    ax.legend(loc="upper left"); ax2.legend(loc="upper right")

    # (3) 瞬時周波数の安定性 IFstd 観測 vs サロゲート
    ax = axes[1, 0]
    ifo = [summary[fc]["if_obs"] if fc in summary else np.nan for fc in fcs]
    ifs = [summary[fc]["if_sur"] if fc in summary else np.nan for fc in fcs]
    ax.plot(pos, ifo, "o-", color="#d6604d", label="観測GR")
    ax.plot(pos, ifs, "s--", color="#4393c3", label="サロゲート")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{l:.0f}ft" for l in lams])
    ax.set_xlabel("中心波長")
    ax.set_ylabel("瞬時周波数の正規化std (小=安定/コヒーレント)")
    ax.set_title("瞬時周波数の安定性\n観測≈サロゲート なら振動子無し")
    ax.legend()

    # (4) 感度較正
    ax = axes[1, 1]
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(fcs)))
    for c, fc in zip(cmap, fcs):
        amps, rarr, det = sens[fc]
        lam = 1.0 / fc
        ds = f"{det:.2f}" if np.isfinite(det) else ">1.0"
        ax.plot(amps, rarr, "o-", color=c, label=f"{lam:.0f}ft (下限SNR={ds})")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("注入正弦の振幅 / GRstd (SNR)")
    ax.set_ylabel("CL比 (注入背景 / 純赤色雑音背景)")
    ax.set_title("検出感度較正: 合成コヒーレント正弦の検出下限\nCL比が背景95%tileを超えるSNRが下限")
    ax.legend(fontsize=8)

    plt.suptitle("T4: 位相コヒーレンス長によるGR回転/スパイラルアーチファクト検定", fontsize=14)
    plt.tight_layout()
    out = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T4_phase_coherence.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    print(f"\n図を保存: {out}")


if __name__ == "__main__":
    summary, sens, nwell = main()
    # 全体まとめ
    print("\n==== まとめ ====")
    maxabs_z = 0.0
    for fc, s in summary.items():
        maxabs_z = max(maxabs_z, abs(s["comb_z"]))
    print(f"最大|combined z| = {maxabs_z:.2f}")
