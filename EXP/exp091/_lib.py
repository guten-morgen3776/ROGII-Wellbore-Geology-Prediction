"""exp091 共有ヘルパー: 「GRセンサー回転(=ボアホール・スパイラル)」仮説の検定用。
全テストエージェントが import して使う。データ依存を1か所に集約しエラーを減らす。
"""
import glob, os
import numpy as np
import pandas as pd
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "..", "input", "train")
VENV_PY = os.path.join(HERE, "..", "exp008", ".venv", "bin", "python")


def hz_files():
    return sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))


def tw_files():
    return sorted(glob.glob(os.path.join(TRAIN, "*__typewell.csv")))


def well_id(path):
    return os.path.basename(path).split("__")[0]


def fill_short_gaps(v, max_gap=3):
    """<=max_gap の NaN を線形補間。長ギャップは NaN のまま。"""
    v = np.asarray(v, float).copy()
    isn = np.isnan(v)
    if isn.all() or (~isn).sum() < 2:
        return v
    idx = np.arange(len(v))
    ia = np.interp(idx, idx[~isn], v[~isn])
    runs = np.diff(np.concatenate(([0], isn.astype(int), [0])))
    for a, b in zip(np.where(runs == 1)[0], np.where(runs == -1)[0]):
        if (b - a) <= max_gap and a > 0 and b < len(v):
            v[a:b] = ia[a:b]
    return v


def runs_of_valid(v, minlen):
    """非NaN連続区間 (start,end) を返す。"""
    g = ~np.isnan(np.asarray(v, float))
    runs = np.diff(np.concatenate(([0], g.astype(int), [0])))
    s = np.where(runs == 1)[0]
    e = np.where(runs == -1)[0]
    return [(a, b) for a, b in zip(s, e) if (b - a) >= minlen]


def load_hz(path, fill_gap=3):
    df = pd.read_csv(path)
    eval_mask = df["TVT_input"].isna().to_numpy()
    return dict(
        wid=well_id(path),
        md=df["MD"].to_numpy(float),
        X=df["X"].to_numpy(float),
        Y=df["Y"].to_numpy(float),
        Z=df["Z"].to_numpy(float),
        GR_raw=df["GR"].to_numpy(float),
        GR=fill_short_gaps(df["GR"].to_numpy(float), fill_gap),
        TVT=df["TVT"].to_numpy(float),
        eval_mask=eval_mask,
        inc=incl_deg(df["X"].to_numpy(float), df["Y"].to_numpy(float), df["Z"].to_numpy(float)),
    )


def load_tw(path):
    df = pd.read_csv(path)
    return dict(wid=well_id(path), tvt=df["TVT"].to_numpy(float),
                GR=df["GR"].to_numpy(float))


def incl_deg(X, Y, Z):
    """各点の傾斜角(度)。90=水平。端は隣に合わせる。"""
    ds = np.sqrt(np.diff(X) ** 2 + np.diff(Y) ** 2 + np.diff(Z) ** 2)
    inc = np.degrees(np.arccos(np.clip(-np.diff(Z) / np.maximum(ds, 1e-9), -1, 1)))
    return np.concatenate([inc[:1], inc])


def cross_track(X, Y, Z, smooth_win=151):
    """軌道を平滑(センターライン)し、横ぶれ残差を局所フレームで2成分に分解。
    戻り: (s_arc, r_a, r_b)  s_arc=弧長(≈MD), r_a/r_b=直交2方向の横ぶれ[ft]。
    らせんなら r_a,r_b は同波長で位相90度差(quadrature)を示す。"""
    P = np.vstack([X, Y, Z]).T
    n = len(P)
    win = min(smooth_win, (n // 2) * 2 - 1)
    if win < 11:
        win = 11
    # Savitzky-Golay で滑らかなセンターライン
    C = np.vstack([signal.savgol_filter(P[:, k], win, 3, mode="interp") for k in range(3)]).T
    R = P - C  # 横ぶれ残差(3D)
    # 局所接線
    T = np.gradient(C, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    # 接線方向成分を除いた純横ぶれ
    Rperp = R - (np.sum(R * T, axis=1, keepdims=True)) * T
    # 全区間の主軸2方向(PCAで横ぶれ平面の基底)を求め投影
    U, Sv, Vt = np.linalg.svd(Rperp - Rperp.mean(0), full_matrices=False)
    a = Rperp @ Vt[0]
    b = Rperp @ Vt[1]
    s = np.concatenate([[0], np.cumsum(np.sqrt(np.diff(X) ** 2 + np.diff(Y) ** 2 + np.diff(Z) ** 2))])
    return s, a, b


def welch_psd(x, fs=1.0, nperseg=256):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    nperseg = min(nperseg, len(x))
    if nperseg < 16:
        return np.array([]), np.array([])
    f, p = signal.welch(signal.detrend(x), fs=fs, nperseg=nperseg)
    return f, p


def powerlaw_residual(f, p, lo=0.02, hi=0.45):
    """PSDからべき乗則を除去した残差比(1付近=べき通り, >1=超過ピーク)。"""
    m = (f > lo) & (f < hi) & (p > 0)
    if m.sum() < 5:
        return f, np.ones_like(f)
    c = np.polyfit(np.log(f[m]), np.log(p[m]), 1)
    fit = np.exp(np.polyval(c, np.log(f)))
    return f, p / fit


if __name__ == "__main__":
    fs = hz_files()
    print("hz wells:", len(fs))
    w = load_hz(fs[0])
    print("wid", w["wid"], "n", len(w["md"]), "水平割合", round((w["inc"] > 85).mean(), 2))
    s, a, b = cross_track(w["X"], w["Y"], w["Z"])
    print("横ぶれ std a,b =", round(np.std(a), 3), round(np.std(b), 3), "ft")
    f, p = welch_psd(a[w["inc"] > 85])
    print("横ぶれPSD点数", len(f))
