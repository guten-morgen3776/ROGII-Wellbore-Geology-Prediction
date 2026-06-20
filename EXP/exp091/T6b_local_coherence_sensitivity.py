"""T6b: 局所位相コヒーレント matched filter + 高精度感度床。

物理: 実らせん/whirlはピッチが緩やかに変動し位相が局所コヒーレント。
単一の全長DFTビンより、スライディング窓matched filter(各窓で複素射影→|射影|を積算)
の方が感度が高い。窓長=2-3λ。これでnullに対する超過を再評価し、注入で感度床を細かく出す。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats

rng = np.random.default_rng(7)
LAMBDAS = np.arange(5.0, 40.5, 2.5)
N_SURR = 200
MIN_RUN = 256
INC_MIN = 85.0


def phase_randomize(x, n, rng):
    N = len(x); Xf = np.fft.rfft(x); amp = np.abs(Xf); nf = len(Xf)
    out = np.empty((n, N))
    for i in range(n):
        ph = rng.uniform(0, 2*np.pi, nf); ph[0] = 0.0
        if N % 2 == 0: ph[-1] = 0.0
        out[i] = np.fft.irfft(amp*np.exp(1j*ph), n=N)
    return out


def local_matched(x, lam, win_cycles=3):
    """局所位相コヒーレント整合振幅。窓長=win_cycles*lam の複素射影包絡を積算→平均振幅。"""
    N = len(x); xd = x - x.mean()
    win = int(round(win_cycles * lam))
    if win >= N:  # セグメントが短い→全長1窓
        z = np.arange(N)
        return 2.0/N*np.abs(np.sum(xd*np.exp(-2j*np.pi*z/lam)))
    z = np.arange(win)
    basis = np.exp(-2j*np.pi*z/lam)
    step = max(1, win//2)
    amps = []
    for s in range(0, N-win+1, step):
        seg = xd[s:s+win]
        amps.append(2.0/win*np.abs(np.sum(seg*basis)))
    return np.mean(amps)  # 位相がドリフトしても各窓で拾える


def collect(paths):
    segs = []
    for p in paths:
        w = _lib.load_hz(p); gr = w["GR"]
        valid = (w["inc"] >= INC_MIN) & ~np.isnan(gr)
        for s, e in _lib.runs_of_valid(np.where(valid, 0.0, np.nan), MIN_RUN):
            seg = gr[s:e].astype(float)
            if not np.isnan(seg).any():
                segs.append(seg)
    return segs


def main():
    paths = _lib.hz_files()
    sel = sorted(rng.choice(len(paths), 200, replace=False))
    segs = collect([paths[i] for i in sel])
    L = np.array([len(s) for s in segs])
    print(f"井={len(sel)} セグ={len(segs)} 総ft={L.sum()} 中央={np.median(L):.0f}ft")

    nL = len(LAMBDAS)
    z = np.zeros((len(segs), nL))
    for j, seg in enumerate(segs):
        surr = phase_randomize(seg-seg.mean(), N_SURR, rng)
        for k, lam in enumerate(LAMBDAS):
            se = np.array([local_matched(surr[i], lam) for i in range(N_SURR)])
            re = local_matched(seg, lam)
            z[j, k] = (re - se.mean())/(se.std()+1e-9)
    z_stf = z.mean(0)*np.sqrt(len(segs))
    p = 2*stats.norm.sf(np.abs(z_stf)); p_bonf = np.clip(p*nL, 0, 1)
    print("\n=== 局所コヒーレント Stouffer z ===")
    for k in range(nL):
        print(f"  λ={LAMBDAS[k]:5.1f}ft  z={z_stf[k]:+7.2f}  p_bonf={p_bonf[k]:.2e}")
    kmax = int(np.argmax(z_stf))  # 正の最大(回転支持方向)
    print(f"\n正方向最大z: λ={LAMBDAS[kmax]:.1f}ft z={z_stf[kmax]:+.2f} p_bonf={p_bonf[kmax]:.2e}")

    # 高精度感度: 細かい振幅グリッド、検出基準= z>=3(正方向)
    amps = np.array([0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0,1.5,2.0])
    sub = [segs[i] for i in rng.choice(len(segs), 30, replace=False)]
    floor = np.full(nL, np.nan)
    for k, lam in enumerate(LAMBDAS):
        for A in amps:
            det = 0
            for seg in sub:
                N = len(seg); zc = np.arange(N); phi = rng.uniform(0, 2*np.pi)
                inj = seg + A*np.cos(2*np.pi*zc/lam+phi)
                surr = phase_randomize(seg-seg.mean(), 120, rng)
                se = np.array([local_matched(surr[i], lam) for i in range(120)])
                zz = (local_matched(inj, lam)-se.mean())/(se.std()+1e-9)
                if zz >= 3.0: det += 1
            if det/len(sub) >= 0.8:
                floor[k] = A; break
    print("\n=== 高精度 感度床(検出率80%, z>=3) ===")
    for k in range(nL):
        print(f"  λ={LAMBDAS[k]:5.1f}ft  床={floor[k]:.2f} API")
    grstd = np.median([np.std(s) for s in segs])
    fmed = np.nanmedian(floor)
    print(f"\n感度床 中央={fmed:.2f}API  GR-std={grstd:.1f}API → {fmed/grstd*100:.1f}%")
    print(f"最良感度(最小床)={np.nanmin(floor):.2f}API @λ={LAMBDAS[int(np.nanargmin(floor))]:.1f}ft")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    zthr = stats.norm.isf(0.05/2/nL)
    ax[0].plot(LAMBDAS, z_stf, "o-")
    ax[0].axhline(3, color="r", ls="--", lw=.8, label="z=3")
    ax[0].axhline(zthr, color="purple", ls=":", label=f"Bonf z={zthr:.2f}")
    ax[0].axhline(-zthr, color="purple", ls=":")
    ax[0].axhline(0, color="k", lw=.5)
    ax[0].set_xlabel("らせんピッチ λ [ft]"); ax[0].set_ylabel("局所コヒーレント Stouffer z")
    ax[0].set_title("T6b: 局所位相コヒーレント matched filter\n(回転支持なら正のピーク)")
    ax[0].legend(fontsize=8)
    ax[1].plot(LAMBDAS, floor, "o-", color="C2")
    ax[1].set_xlabel("らせんピッチ λ [ft]"); ax[1].set_ylabel("検出可能最小振幅 [API]")
    ax[1].axhline(fmed, color="gray", ls=":")
    ax[1].set_title(f"高精度感度床 中央{fmed:.2f}API ({fmed/grstd*100:.0f}% of GR-std)\n最良{np.nanmin(floor):.2f}API")
    fig.tight_layout()
    fp = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T6b_local_coherence.png"
    fig.savefig(fp, dpi=130); print("図:", fp)

    json.dump(dict(n_wells=len(sel), n_segs=len(segs),
        pos_max_z=float(z_stf[kmax]), lambda_pos_max=float(LAMBDAS[kmax]),
        p_bonf_pos_max=float(p_bonf[kmax]),
        floor_median=float(fmed), floor_best=float(np.nanmin(floor)),
        lambda_best=float(LAMBDAS[int(np.nanargmin(floor))]),
        grstd=float(grstd), floor_pct=float(fmed/grstd*100),
        z_bonf_thr=float(zthr)),
        open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T6b_result.json","w"),
        indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
