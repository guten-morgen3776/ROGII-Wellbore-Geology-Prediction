"""独立再確認: T6 前方モデル+matched filter 結論の敵対的検証。
論点:
 (A) 全長DFT matched_energy(非整数ビン)は窓関数なし→スペクトル漏れ。実/サロゲートとも同一漏れか?
 (B) 全λで負z という主張は推定器バイアス(平均除去の自由度)か、真のデータ性質か?
     → 平均除去自由度を正しく扱う「補空間直交基底」推定器でも負zが出るか比較。
 (C) 感度: 全長DFTで本当に0.8-2APIが検出できるか独立に注入確認(seed違い)。
     特にheadlineは0.8-2APIと言うがT6本体jsonはfloor_median=3.0API。どちらが正しいか。
 (D) 局所位相コヒーレント(現実のらせんはピッチ変動)で本当に検出力があるか、
     注入したコヒーレント信号を local_matched が拾えるか(T6bは「注入さえ拾えない」と棄却)を独立に再現。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
from scipy import stats

rng = np.random.default_rng(2024)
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


def me_global(x, lam):
    """T6本体と同一の全長DFT matched_energy(窓なし、非整数ビン)。"""
    N = len(x); z = np.arange(N); xd = x - x.mean()
    return 2.0/N*np.abs(np.sum(xd*np.exp(-2j*np.pi*z/lam)))


def me_proj(x, lam):
    """補空間直交基底版: [1, cos, sin] を最小二乗で当て、cos/sin係数の振幅を取る。
    平均除去の自由度を正しく扱い、leakageのうちDC成分の影響を消す。"""
    N = len(x); z = np.arange(N)
    A = np.column_stack([np.ones(N), np.cos(2*np.pi*z/lam), np.sin(2*np.pi*z/lam)])
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return np.hypot(coef[1], coef[2])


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
    sel = sorted(rng.choice(len(paths), 220, replace=False))
    segs = collect([paths[i] for i in sel])
    L = np.array([len(s) for s in segs])
    print(f"井={len(sel)} セグ={len(segs)} 総ft={L.sum()} 中央={np.median(L):.0f}ft")

    LAM = np.arange(5.0, 40.5, 2.5)
    N_SURR = 200

    # ---- (A)(B): 全長DFT と 直交射影 の両方で Stouffer z を比較 ----
    print("\n=== (A/B) 実 vs 位相ランダムサロゲート: 全長DFT(me_global) と 直交射影(me_proj) ===")
    print(f"{'λft':>6} | {'z_glob':>8} {'ratio_g':>8} | {'z_proj':>8} {'ratio_p':>8}")
    zg = np.zeros((len(segs), len(LAM)))
    zp = np.zeros((len(segs), len(LAM)))
    rg = np.zeros((len(segs), len(LAM)))
    rp = np.zeros((len(segs), len(LAM)))
    for j, seg in enumerate(segs):
        surr = phase_randomize(seg-seg.mean(), N_SURR, rng)
        for k, lam in enumerate(LAM):
            seg_g = me_global(seg, lam); seg_p = me_proj(seg, lam)
            sg = np.array([me_global(surr[i], lam) for i in range(N_SURR)])
            sp = np.array([me_proj(surr[i], lam) for i in range(N_SURR)])
            zg[j, k] = (seg_g - sg.mean())/(sg.std()+1e-12)
            zp[j, k] = (seg_p - sp.mean())/(sp.std()+1e-12)
            rg[j, k] = seg_g/(sg.mean()+1e-12)
            rp[j, k] = seg_p/(sp.mean()+1e-12)
    zg_s = zg.mean(0)*np.sqrt(len(segs))
    zp_s = zp.mean(0)*np.sqrt(len(segs))
    for k, lam in enumerate(LAM):
        print(f"{lam:6.1f} | {zg_s[k]:+8.2f} {np.median(rg[:,k]):8.3f} | {zp_s[k]:+8.2f} {np.median(rp[:,k]):8.3f}")
    print(f"\n全λで負か(glob): {np.all(zg_s<0)}  最大正z(glob)={zg_s.max():+.2f}@λ={LAM[np.argmax(zg_s)]:.1f}")
    print(f"全λで負か(proj): {np.all(zp_s<0)}  最大正z(proj)={zp_s.max():+.2f}@λ={LAM[np.argmax(zp_s)]:.1f}")
    # Bonferroni: 正方向ピークがあるか
    zthr = stats.norm.isf(0.05/2/len(LAM))
    print(f"Bonferroni両側z閾={zthr:.2f}: 正方向で超過するλ(glob)={LAM[zg_s>zthr]}, (proj)={LAM[zp_s>zthr]}")

    # ---- (C) 感度の独立確認: 全長DFTで注入正弦を検出できる最小A(seed違い) ----
    print("\n=== (C) 感度床 独立確認(全長DFT, z>=3, 検出率80%) ===")
    amps = np.array([0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0,5.0])
    sub_idx = rng.choice(len(segs), 40, replace=False)
    sub = [segs[i] for i in sub_idx]
    floor = np.full(len(LAM), np.nan)
    for k, lam in enumerate(LAM):
        for A in amps:
            det = 0
            for seg in sub:
                N = len(seg); zc = np.arange(N); phi = rng.uniform(0,2*np.pi)
                inj = seg + A*np.cos(2*np.pi*zc/lam+phi)
                surr = phase_randomize(seg-seg.mean(), 120, rng)
                se = np.array([me_global(surr[i], lam) for i in range(120)])
                zz = (me_global(inj, lam)-se.mean())/(se.std()+1e-12)
                if zz >= 3.0: det += 1
            if det/len(sub) >= 0.8:
                floor[k] = A; break
        print(f"  λ={lam:5.1f}ft 床={floor[k]:.2f}API")
    grstd = np.median([np.std(s) for s in segs])
    print(f"感度床 中央={np.nanmedian(floor):.2f}API ({np.nanmedian(floor)/grstd*100:.0f}% GR-std={grstd:.1f}) 最良={np.nanmin(floor):.2f}API")

    # ---- (D) 局所版で「コヒーレント注入」を拾えるか。T6bの棄却を独立検証。----
    # 現実: ピッチが緩く変動するコヒーレント信号を注入。全長DFTと局所平均でz比較。
    print("\n=== (D) ピッチ変動するコヒーレント注入を全長DFT vs 局所平均で検出 ===")
    def local_mean(x, lam, win_cycles=3):
        N=len(x); xd=x-x.mean(); win=int(round(win_cycles*lam))
        if win>=N: return me_global(x, lam)
        zz=np.arange(win); basis=np.exp(-2j*np.pi*zz/lam); step=max(1,win//2); a=[]
        for s in range(0,N-win+1,step):
            a.append(2.0/win*np.abs(np.sum(xd[s:s+win]*basis)))
        return np.mean(a)
    lam0=10.0; A_inj=1.5
    sub2 = [segs[i] for i in rng.choice(len(segs), 30, replace=False)]
    zg_inj=[]; zl_inj=[]
    for seg in sub2:
        N=len(seg); zc=np.arange(N); phi=rng.uniform(0,2*np.pi)
        # ピッチが±15%緩く変動する位相
        drift = 0.15*lam0*np.cumsum(np.sin(2*np.pi*zc/(N/1.3)))/N*2*np.pi
        inst_phase = 2*np.pi*zc/lam0 + phi + drift
        inj = seg + A_inj*np.cos(inst_phase)
        surr = phase_randomize(seg-seg.mean(), 120, rng)
        seg_g=np.array([me_global(surr[i],lam0) for i in range(120)])
        seg_l=np.array([local_mean(surr[i],lam0) for i in range(120)])
        zg_inj.append((me_global(inj,lam0)-seg_g.mean())/(seg_g.std()+1e-12))
        zl_inj.append((local_mean(inj,lam0)-seg_l.mean())/(seg_l.std()+1e-12))
    zg_inj=np.array(zg_inj); zl_inj=np.array(zl_inj)
    print(f"  λ0=10ft,A=1.5API,±15%ピッチ変動コヒーレント注入(n={len(sub2)}):")
    print(f"  全長DFT  : 検出率(z>=3)={np.mean(zg_inj>=3)*100:.0f}%  中央z={np.median(zg_inj):.2f}")
    print(f"  局所平均  : 検出率(z>=3)={np.mean(zl_inj>=3)*100:.0f}%  中央z={np.median(zl_inj):.2f}")
    print("  → 局所平均が注入さえ拾えない(<<全長DFT)ならT6bの推定器棄却は妥当")

    json.dump(dict(
        n_segs=len(segs),
        zg_all_neg=bool(np.all(zg_s<0)), zg_max=float(zg_s.max()), zg_max_lam=float(LAM[np.argmax(zg_s)]),
        zp_all_neg=bool(np.all(zp_s<0)), zp_max=float(zp_s.max()), zp_max_lam=float(LAM[np.argmax(zp_s)]),
        zthr_bonf=float(zthr),
        floor_median=float(np.nanmedian(floor)), floor_best=float(np.nanmin(floor)), grstd=float(grstd),
        inj_detect_global=float(np.mean(zg_inj>=3)), inj_detect_local=float(np.mean(zl_inj>=3)),
    ), open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/verify_t6_result.json","w"), indent=2, ensure_ascii=False)
    print("\nsaved verify_t6_result.json")


if __name__ == "__main__":
    main()
