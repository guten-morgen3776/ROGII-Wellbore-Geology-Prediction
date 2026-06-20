"""T6c: 検証済み global-DFT matched_energy 推定器で感度床を高精細化し、
正方向(回転支持)に超過があるか最終確認。T6で variance完全保存・注入正常検出を確認済の推定器を使う。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats
from T6_forward_matched_filter import phase_randomize, matched_energy

rng = np.random.default_rng(11)
LAMBDAS = np.arange(5.0, 40.5, 2.5)
N_SURR = 300
MIN_RUN = 256
INC_MIN = 85.0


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
    print(f"井={len(sel)} セグ={len(segs)} 総ft={L.sum()}")

    # 高精細 感度床: 細かい振幅、各λ、検出= z>=3 (正方向)、80%
    amps = np.array([0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.8,1.0,1.5,2.0])
    sub = [segs[i] for i in rng.choice(len(segs), 50, replace=False)]
    floor = np.full(len(LAMBDAS), np.nan)
    for k, lam in enumerate(LAMBDAS):
        for A in amps:
            det = 0
            for seg in sub:
                N = len(seg); zc = np.arange(N); phi = rng.uniform(0, 2*np.pi)
                inj = seg + A*np.cos(2*np.pi*zc/lam+phi)
                surr = phase_randomize(seg-seg.mean(), 150, rng)
                se = np.array([matched_energy(surr[i], lam) for i in range(150)])
                zz = (matched_energy(inj, lam)-se.mean())/(se.std()+1e-9)
                if zz >= 3.0: det += 1
            if det/len(sub) >= 0.8:
                floor[k] = A; break
        print(f"  λ={lam:5.1f}ft 床={floor[k] if not np.isnan(floor[k]) else float('nan'):.2f}API")

    grstd = np.median([np.std(s) for s in segs])
    fmed = np.nanmedian(floor); fbest = np.nanmin(floor)
    print(f"\n感度床 中央={fmed:.2f}API ({fmed/grstd*100:.1f}% of GR-std={grstd:.1f})  最良={fbest:.2f}API @λ={LAMBDAS[int(np.nanargmin(floor))]:.1f}ft")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(LAMBDAS, floor, "o-", color="C2")
    ax.axhline(fmed, color="gray", ls=":", label=f"中央 {fmed:.2f}API")
    ax.set_xlabel("らせんピッチ λ [ft]"); ax.set_ylabel("検出可能最小変調振幅 [API]")
    ax.set_title(f"T6c 高精細 感度床(検出率80%, z>=3)\n中央{fmed:.2f}API={fmed/grstd*100:.0f}% GR-std, 最良{fbest:.2f}API")
    ax.legend()
    fig.tight_layout()
    fp = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T6c_sensitivity.png"
    fig.savefig(fp, dpi=130); print("図:", fp)
    json.dump(dict(floor_median=float(fmed), floor_best=float(fbest),
        lambda_best=float(LAMBDAS[int(np.nanargmin(floor))]), grstd=float(grstd),
        floor_pct=float(fmed/grstd*100), floor_best_pct=float(fbest/grstd*100)),
        open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T6c_result.json","w"),
        indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
