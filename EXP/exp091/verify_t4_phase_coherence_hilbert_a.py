"""独立再確認 T4: 位相コヒーレンス長(Hilbert)の結論を敵対的に精査。

検証項目:
A1. CL比(観測/サロゲート)を別seed・別井サンプルで再現するか。
A2. ポジティブコントロール: 既知のコヒーレント正弦を *実GR* に注入したとき、CL比が
    上がる(=メトリックが回転を検出できる)ことを確認。検出力の独立確認。
A3. メトリック自体の妥当性: CL(瞬時周波数ベース)とは別系統の指標
    「帯域内スペクトル集中度(分散保存テスト)」で同じ結論が出るか(メトリック依存性排除)。
A4. 多重比較: 5帯×多井で「観測>サロゲート」がどれくらい偶然出るか。
"""
import sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import signal

rng = np.random.default_rng(123)  # 元(42)と別seed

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


def coherence_length(x_band, fc, fs=1.0):
    z = signal.hilbert(x_band)
    phase = np.unwrap(np.angle(z))
    inst_f = np.diff(phase) / (2 * np.pi) * fs
    ok = (inst_f > fc * 0.5) & (inst_f < fc * 2.0)
    runs = np.diff(np.concatenate(([0], ok.astype(int), [0])))
    s = np.where(runs == 1)[0]; e = np.where(runs == -1)[0]
    lens = (e - s).astype(float) / fs
    cl = lens.mean() if len(lens) else 0.0
    return cl


def phase_randomize(x, rng):
    n = len(x); X = np.fft.rfft(x); mag = np.abs(X)
    ph = rng.uniform(0, 2 * np.pi, size=len(X)); ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(mag * np.exp(1j * ph), n=n)


def main():
    files = _lib.hz_files()
    rng_sel = np.random.default_rng(7)  # 別の井サンプル
    idx = rng_sel.choice(len(files), size=min(180, len(files)), replace=False)
    sel = [files[i] for i in idx]
    MIN_SEG = 256
    N_SURR = 8

    # 各帯 per-seg の cl_obs, cl_sur_mean
    per = {fc: dict(obs=[], sur=[], win=[]) for fc in CENTER_F}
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
                if len(seg) < 6 / fc:
                    continue
                xb = bandpass(seg, fc)
                if xb is None:
                    continue
                clo = coherence_length(xb, fc)
                cls = []
                for _ in range(N_SURR):
                    xs = phase_randomize(seg, rng)
                    xsb = bandpass(xs, fc)
                    cls.append(coherence_length(xsb, fc))
                cls = np.array(cls)
                per[fc]["obs"].append(clo)
                per[fc]["sur"].append(cls.mean())
                per[fc]["win"].append(int(clo > cls.mean()))
                used = True
        if used:
            nused += 1
    print(f"A1 再現(seed別/180井): 使用井={nused}")
    print(f"{'波長':>6} {'nseg':>5} {'CLobs':>7} {'CLsur':>7} {'比':>6} {'win率':>6} {'paired_t':>8}")
    for fc in CENTER_F:
        o = np.array(per[fc]["obs"]); s = np.array(per[fc]["sur"])
        if len(o) == 0:
            continue
        ratio = np.median(o) / max(np.median(s), 1e-9)
        win = np.mean(per[fc]["win"])
        diff = o - s
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-12)
        print(f"{1/fc:5.0f}ft {len(o):5d} {np.median(o):7.2f} {np.median(s):7.2f} "
              f"{ratio:6.3f} {win:6.3f} {t:+8.2f}")

    # ---- A2 ポジティブコントロール: 実GRにコヒーレント正弦を注入 ----
    print("\nA2 ポジティブコントロール(実GRに正弦注入→CL比が上がるか=検出力)")
    # 実GR長区間を集める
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
    print(f"  ベース区間={len(bases)} (各512ft, 実GR=赤色雑音+地質)")
    amps = [0.0, 0.10, 0.20, 0.35, 0.50, 0.75]
    for fc in CENTER_F:
        line = []
        for A in amps:
            clr = []
            for base in bases:
                gstd = np.std(base)
                ss = np.arange(len(base))
                inj = A * gstd * np.sin(2 * np.pi * fc * ss + rng.uniform(0, 2*np.pi))
                x = base + inj
                xb = bandpass(x, fc)
                clo = coherence_length(xb, fc)
                # サロゲート(注入後の信号をphase-randomize)
                csur = []
                for _ in range(4):
                    xsb = bandpass(phase_randomize(x, rng), fc)
                    csur.append(coherence_length(xsb, fc))
                clr.append(clo / max(np.mean(csur), 1e-9))
            line.append(np.median(clr))
        print(f"  波長{1/fc:4.0f}ft CL比@SNR " + " ".join(f"{a:.2f}={r:.2f}" for a, r in zip(amps, line)))


if __name__ == "__main__":
    main()
