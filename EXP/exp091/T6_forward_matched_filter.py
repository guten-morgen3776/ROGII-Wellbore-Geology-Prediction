"""T6: 前方モデル(らせんstandoff変調) + matched filter で「GR回転アーチファクト」を検定。

物理モデル:
  standoff(z) = A * cos(2π z/λ + φ)        (z=MD沿いの弧長, λ=らせんピッチ 5-40ft)
  見かけGR(z) ≈ 真GR(z) + g * standoff(z)   (g=standoff感度[API/ft of standoff], 符号は地層密度勾配依存)
従って観測GRには波長λの狭帯域・位相コヒーレント正弦成分が乗るはず。

検定:
  各λで matched filter = 局所相関エネルギー(直交基底 cos/sin への射影の包絡振幅)。
  「整合エネルギー(matched energy)」= 全水平区間での正弦成分振幅の代表値。
  位相ランダム化サロゲート(matched PSD, N>=200)でnull分布を作りzスコア/p値。
  地質(赤色雑音べき乗則)・0.01ft量子化・補間の交絡はサロゲートが同一PSDを持つことで排除。

感度:
  既知振幅Aの合成正弦をGRに注入し、サロゲートnullを有意(z>=3)に超える最小Aを各λで求める。
"""
import sys, os, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import _lib
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

rng = np.random.default_rng(42)

LAMBDAS = np.arange(5.0, 40.5, 1.0)          # らせんピッチ掃引 [ft]
N_SURR = 250                                  # サロゲート数
MIN_RUN = 256                                 # 解析する最短の連続水平区間 [pt]=ft
INC_MIN = 85.0                                # 水平とみなす傾斜閾値[deg]


def phase_randomize(x, n, rng):
    """位相ランダム化サロゲート: PSD(振幅スペクトル)保存、位相を一様乱数化。
    地質の赤色雑音べき乗則・自己相関を完全に保存したnullを生成する。"""
    N = len(x)
    Xf = np.fft.rfft(x)
    amp = np.abs(Xf)
    out = np.empty((n, N))
    nf = len(Xf)
    for i in range(n):
        ph = rng.uniform(0, 2 * np.pi, nf)
        ph[0] = 0.0
        if N % 2 == 0:
            ph[-1] = 0.0  # Nyquist は実数
        Xs = amp * np.exp(1j * ph)
        out[i] = np.fft.irfft(Xs, n=N)
    return out


def matched_energy(x, lam):
    """波長lamの整合エネルギー: detrend後、cos/sin基底へ射影し局所包絡の代表振幅を返す。
    x は単一の連続セグメント(等間隔1ft)。返り値はそのλの正弦振幅推定(API)。"""
    N = len(x)
    z = np.arange(N)
    xd = x - x.mean()
    # 局所(セグメント全体)での複素射影
    w = np.exp(-2j * np.pi * z / lam)
    # 振幅 = 2/N * |sum x * e^{-i...}|  (実正弦 A cos の振幅推定)
    A_hat = 2.0 / N * np.abs(np.sum(xd * w))
    return A_hat


def collect_segments(wells_paths):
    segs = []
    for p in wells_paths:
        w = _lib.load_hz(p)
        gr = w["GR"]            # 短ギャップ補間済
        horiz = w["inc"] >= INC_MIN
        # 水平 かつ GR有効 の連続区間
        valid = horiz & ~np.isnan(gr)
        for s, e in _lib.runs_of_valid(np.where(valid, 0.0, np.nan), MIN_RUN):
            seg = gr[s:e].astype(float)
            if np.isnan(seg).any():
                continue
            segs.append(seg)
    return segs


def analyze(segs, lambdas, n_surr, rng):
    """各セグメントで matched_energy を計算し、サロゲートnullと比較。
    返り値: real_E[n_seg, n_lam], surr_mean, surr_std (セグメント加重平均)"""
    nL = len(lambdas)
    real_E = np.zeros((len(segs), nL))
    surr_E = np.zeros((len(segs), nL))   # サロゲート平均
    surr_S = np.zeros((len(segs), nL))   # サロゲート標準偏差
    for j, seg in enumerate(segs):
        xd = seg - seg.mean()
        surr = phase_randomize(xd, n_surr, rng)
        for k, lam in enumerate(lambdas):
            real_E[j, k] = matched_energy(seg, lam)
            se = np.array([matched_energy(surr[i], lam) for i in range(n_surr)])
            surr_E[j, k] = se.mean()
            surr_S[j, k] = se.std() + 1e-9
    return real_E, surr_E, surr_S


def sensitivity(segs, lambdas, n_surr, rng, n_inject=40):
    """注入実験: 既知振幅Aの正弦を注入し、surrogate null(z>=3)を超える最小Aを推定。
    各λについて、代表セグメント群にAをスイープ注入し検出されたか判定。"""
    amps = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0])  # API
    sub = segs if len(segs) <= n_inject else [segs[i] for i in rng.choice(len(segs), n_inject, replace=False)]
    floor = np.full(len(lambdas), np.nan)
    for k, lam in enumerate(lambdas):
        detect_rate_by_amp = []
        for A in amps:
            det = 0
            for seg in sub:
                N = len(seg)
                z = np.arange(N)
                phi = rng.uniform(0, 2 * np.pi)
                inj = seg + A * np.cos(2 * np.pi * z / lam + phi)
                xd = inj - inj.mean()
                surr = phase_randomize(seg - seg.mean(), n_surr, rng)
                se = np.array([matched_energy(surr[i], lam) for i in range(n_surr)])
                Ehat = matched_energy(inj, lam)
                zsc = (Ehat - se.mean()) / (se.std() + 1e-9)
                if zsc >= 3.0:
                    det += 1
            detect_rate_by_amp.append(det / len(sub))
        detect_rate_by_amp = np.array(detect_rate_by_amp)
        # 検出率>=0.8 となる最小振幅
        idx = np.where(detect_rate_by_amp >= 0.8)[0]
        if len(idx):
            floor[k] = amps[idx[0]]
    return floor, amps


def main():
    paths = _lib.hz_files()
    # 多井: 250井サンプル(seed固定)
    sel = rng.choice(len(paths), min(250, len(paths)), replace=False)
    sel_paths = [paths[i] for i in sorted(sel)]
    print(f"選択井数: {len(sel_paths)}")

    segs = collect_segments(sel_paths)
    seg_lens = np.array([len(s) for s in segs])
    print(f"水平連続セグメント数: {len(segs)} (>= {MIN_RUN}ft), 総ft={seg_lens.sum()}, "
          f"中央長={np.median(seg_lens):.0f}ft, 由来井数<={len(sel_paths)}")

    real_E, surr_E, surr_S = analyze(segs, LAMBDAS, N_SURR, rng)

    # セグメントごとのz、それを各λでプール(セグメント長で加重)
    z_seg = (real_E - surr_E) / surr_S  # [n_seg, n_lam]
    w = seg_lens / seg_lens.sum()
    z_pooled = (z_seg * w[:, None]).sum(0)           # 加重平均z
    # 全セグメント統合(Stouffer): mean(z)*sqrt(n_eff)
    z_stouffer = z_seg.mean(0) * np.sqrt(len(segs))

    # 各λで「実エネルギー / サロゲート平均」比(>1で超過)
    ratio = (real_E / (surr_E + 1e-12))
    ratio_med = np.median(ratio, axis=0)

    # サロゲート超過率(片側): 各セグメントで real が surr 分布の何%点か近似 = z>1.64(p<0.05)割合
    frac_sig = (z_seg >= 1.64).mean(0)

    # 多重比較補正: λは35本。最大|z|に対するBonferroni。
    kmax = int(np.argmax(np.abs(z_stouffer)))
    from scipy import stats
    p_each = 2 * stats.norm.sf(np.abs(z_stouffer))           # 両側
    p_bonf = np.clip(p_each * len(LAMBDAS), 0, 1)
    print("\n=== Stouffer z (λごと) ===")
    for k in range(0, len(LAMBDAS), 3):
        print(f"  λ={LAMBDAS[k]:5.1f}ft  z={z_stouffer[k]:+7.2f}  ratio_med={ratio_med[k]:.3f}  "
              f"frac(p<.05)={frac_sig[k]:.3f}  p_bonf={p_bonf[k]:.2e}")
    print(f"\n最大|z|: λ={LAMBDAS[kmax]:.1f}ft  z={z_stouffer[kmax]:+.2f}  p_bonf={p_bonf[kmax]:.2e}")

    # 感度: 最小検出可能変調深度
    print("\n=== 感度(注入)実験 ===")
    floor, amps = sensitivity(segs, LAMBDAS, n_surr=120, rng=rng, n_inject=40)
    for k in range(0, len(LAMBDAS), 3):
        print(f"  λ={LAMBDAS[k]:5.1f}ft  検出床={floor[k]:.2f} API")
    floor_med = np.nanmedian(floor)
    print(f"\n感度床(全λ中央値): {floor_med:.2f} API  (検出率80%でこの振幅以上なら検出できたはず)")

    # GR標準偏差の文脈
    gr_std = np.median([np.std(s) for s in segs])
    print(f"水平GRの典型std: {gr_std:.1f} API → 感度床は GR-std の {floor_med/gr_std*100:.1f}%")

    # ---- 図 ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    ax.plot(LAMBDAS, z_stouffer, "o-", color="C0")
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(3, color="r", ls="--", lw=0.8, label="z=3 (検出閾)")
    ax.axhline(-3, color="r", ls="--", lw=0.8)
    # Bonferroni閾(両側p<0.05/35 → z)
    zthr = stats.norm.isf(0.05 / 2 / len(LAMBDAS))
    ax.axhline(zthr, color="purple", ls=":", lw=1.0, label=f"Bonferroni z={zthr:.2f}")
    ax.axhline(-zthr, color="purple", ls=":", lw=1.0)
    ax.set_xlabel("らせんピッチ λ [ft]")
    ax.set_ylabel("Stouffer z (実 vs 位相ランダムサロゲート)")
    ax.set_title("T6: matched filter z 掃引\n(回転支持なら鋭い正のピーク)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(LAMBDAS, ratio_med, "o-", color="C1")
    ax.axhline(1.0, color="k", ls="--", lw=0.8, label="ratio=1 (サロゲートと同等)")
    ax.set_xlabel("らせんピッチ λ [ft]")
    ax.set_ylabel("整合エネルギー比 (実/サロゲート中央)")
    ax.set_title("整合エネルギー超過比")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(LAMBDAS, floor, "o-", color="C2")
    ax.set_xlabel("らせんピッチ λ [ft]")
    ax.set_ylabel("検出可能な最小変調振幅 [API]")
    ax.set_title(f"感度床(検出率80%, z>=3)\n中央 {floor_med:.2f} API = GR-std の {floor_med/gr_std*100:.1f}%")
    ax.axhline(floor_med, color="gray", ls=":", lw=0.8)

    fig.tight_layout()
    figpath = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T6_matched_filter.png"
    fig.savefig(figpath, dpi=130)
    print(f"\n図保存: {figpath}")

    # 結果をjsonでも残す
    res = dict(
        n_wells=len(sel_paths), n_segs=len(segs), total_ft=int(seg_lens.sum()),
        lambda_max_z=float(LAMBDAS[kmax]), max_z=float(z_stouffer[kmax]),
        p_bonf_at_max=float(p_bonf[kmax]),
        ratio_med_at_max=float(ratio_med[kmax]),
        floor_median_API=float(floor_med), gr_std=float(gr_std),
        floor_pct_of_grstd=float(floor_med / gr_std * 100),
        z_thr_bonf=float(zthr),
    )
    with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/T6_result.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
