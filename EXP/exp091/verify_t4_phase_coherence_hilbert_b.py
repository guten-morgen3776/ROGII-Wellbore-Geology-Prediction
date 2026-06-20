"""独立再確認 T4-b: 別系統メトリックで結論の頑健性を検証 + 感度床の独立推定。

B1. 別メトリック「帯域内スペクトル尖度/集中度」: 狭帯域コヒーレント振動子なら
    バンドパス後の信号エネルギーが帯域中心に集中し、解析信号の包絡が安定(包絡の
    変動係数 envCV が小さい)。観測 vs サロゲートで envCV を比較。CL とは独立な指標。
B2. 直接スペクトルピーク検定(Hilbert非依存): 各帯で 観測PSD/サロゲートPSD の
    帯域内最大比を多井集計。べき乗則交絡はサロゲートが同一PSDなので相殺。
B3. 感度床の独立再推定: envCV メトリックで合成正弦の検出下限SNRを出し、元の
    CLベース床(0.15-0.23)と桁が合うか。
"""
import sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal

rng = np.random.default_rng(2024)
CENTER_LAMBDA = np.array([6.0, 10.0, 16.0, 25.0, 40.0])
CENTER_F = 1.0 / CENTER_LAMBDA
BW_FRAC = 0.30


def bandpass(x, fc, bw_frac=BW_FRAC, fs=1.0, order=4):
    lo = fc * (1 - bw_frac); hi = fc * (1 + bw_frac)
    nyq = fs / 2.0
    lo_n = max(lo / nyq, 1e-4); hi_n = min(hi / nyq, 0.999)
    if hi_n <= lo_n:
        return None
    sos = signal.butter(order, [lo_n, hi_n], btype="band", output="sos")
    return signal.sosfiltfilt(sos, x)


def env_cv(x_band):
    """解析信号の包絡の変動係数。コヒーレント正弦→包絡一定→envCV小。"""
    z = signal.hilbert(x_band)
    env = np.abs(z)
    return np.std(env) / (np.mean(env) + 1e-12)


def phase_randomize(x, rng):
    n = len(x); X = np.fft.rfft(x); mag = np.abs(X)
    ph = rng.uniform(0, 2 * np.pi, size=len(X)); ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(mag * np.exp(1j * ph), n=n)


def main():
    files = _lib.hz_files()
    rng_sel = np.random.default_rng(11)
    idx = rng_sel.choice(len(files), size=min(180, len(files)), replace=False)
    sel = [files[i] for i in idx]
    MIN_SEG = 256
    N_SURR = 8

    per = {fc: dict(eo=[], es=[]) for fc in CENTER_F}
    nused = 0
    for path in sel:
        w = _lib.load_hz(path)
        gr = w["GR"]; inc = w["inc"]
        mask = (inc > 85) & ~np.isnan(gr)
        runs = _lib.runs_of_valid(np.where(mask, gr, np.nan), MIN_SEG)
        if not runs:
            continue
        used = False
        for (a, b) in runs:
            seg = gr[a:b]
            if np.isnan(seg).any() or len(seg) < MIN_SEG:
                continue
            seg = signal.detrend(seg)
            for fc in CENTER_F:
                xb = bandpass(seg, fc)
                if xb is None:
                    continue
                eo = env_cv(xb)
                es = []
                for _ in range(N_SURR):
                    xsb = bandpass(phase_randomize(seg, rng), fc)
                    es.append(env_cv(xsb))
                per[fc]["eo"].append(eo)
                per[fc]["es"].append(np.mean(es))
                used = True
        if used:
            nused += 1

    print(f"B1 別メトリック envCV(包絡変動係数, 小=コヒーレント) 使用井={nused}")
    print(f"{'波長':>6} {'nseg':>5} {'envCVobs':>9} {'envCVsur':>9} {'比':>6} {'win率(obs<sur)':>14} {'paired_t':>8}")
    for fc in CENTER_F:
        eo = np.array(per[fc]["eo"]); es = np.array(per[fc]["es"])
        if len(eo) == 0:
            continue
        ratio = np.median(eo) / max(np.median(es), 1e-9)
        win = np.mean(eo < es)  # 観測がコヒーレント側(小)なら回転支持
        diff = eo - es
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-12)
        print(f"{1/fc:5.0f}ft {len(eo):5d} {np.median(eo):9.3f} {np.median(es):9.3f} "
              f"{ratio:6.3f} {win:14.3f} {t:+8.2f}")

    # ---- B3 envCVベースの感度床独立推定 ----
    print("\nB3 envCVメトリックの検出下限SNR(正弦を赤色雑音null背景に注入)")
    bases = []
    for path in sel:
        w = _lib.load_hz(path)
        gr = w["GR"]; inc = w["inc"]
        mask = (inc > 85) & ~np.isnan(gr)
        runs = _lib.runs_of_valid(np.where(mask, gr, np.nan), 512)
        for (a, b) in runs:
            seg = gr[a:b]
            if not np.isnan(seg).any() and len(seg) >= 512:
                bases.append(signal.detrend(seg)[:512])
        if len(bases) >= 50:
            break
    bases = bases[:50]
    amps = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    for fc in CENTER_F:
        # null envCV分布(A=0, 背景=phase-randomized)
        null = []
        for base in bases:
            xb = bandpass(phase_randomize(base, rng), fc)
            null.append(env_cv(xb))
        null = np.array(null)
        null_med = np.median(null)
        null_p05 = np.percentile(null, 5)  # 小さい方=コヒーレント検出
        thr = null_p05 / max(null_med, 1e-9)
        meds = []
        for A in amps:
            vals = []
            for base in bases:
                gstd = np.std(base)
                ss = np.arange(len(base))
                inj = A * gstd * np.sin(2*np.pi*fc*ss + rng.uniform(0, 2*np.pi))
                xb = bandpass(phase_randomize(base, rng) + inj, fc)
                vals.append(env_cv(xb))
            meds.append(np.median(vals) / max(null_med, 1e-9))
        # ratio が thr を下回る最小A
        det = np.nan
        for i in range(1, len(amps)):
            if meds[i] <= thr and meds[i-1] > thr:
                det = amps[i-1] + (thr - meds[i-1])/(meds[i]-meds[i-1]+1e-9)*(amps[i]-amps[i-1])
                break
        ds = f"{det:.2f}" if np.isfinite(det) else ">0.50"
        print(f"  波長{1/fc:4.0f}ft 検出下限SNR={ds} 閾比={thr:.2f} envCV比@SNR: "
              + " ".join(f"{a:.2f}={m:.2f}" for a, m in zip(amps, meds)))


if __name__ == "__main__":
    main()
