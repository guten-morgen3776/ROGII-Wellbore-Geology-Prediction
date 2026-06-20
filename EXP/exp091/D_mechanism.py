"""D機序: (1) h↔twコヒーレンスの帯域依存(共有地質帯域はどこか)。
(2) HP<48ftが効くのは「低コヒーレンスな長波長(>48ft)を除去」と整合するか。
(3) real-surrogate dominance gain の符号一致率(AUC的): real>surrogate の井割合。
"""
import sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

SEED = 20260619
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"
MAX_SHIFT = 80


def main():
    rng = np.random.default_rng(SEED)
    fs = _lib.hz_files()
    wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
    print("wells", len(wells))

    # (1) コヒーレンス曲線を平均(共通周波数グリッドへ補間)
    fgrid = np.linspace(0.005, 0.5, 80)  # cycles/ft
    coh_acc = []
    for d in wells:
        f, C = _match.band_coherence(d["h"], d["tw"])
        if len(f) < 5:
            continue
        coh_acc.append(np.interp(fgrid, f, C, left=np.nan, right=np.nan))
    coh = np.nanmedian(np.array(coh_acc), axis=0)
    wl = 1.0 / fgrid  # 波長[ft]

    # (3) HP<48ft で real dom > surrogate dom の井割合(paired, AUC的)
    lo, hi = 48, None
    real_d, surr_d = [], []
    for i, d in enumerate(wells):
        wrng = np.random.default_rng(SEED + 1 + i)
        hb = _match.bandpass(d["h"], lo, hi); twb = _match.bandpass(d["tw"], lo, hi)
        sh, c = _match.match_curve(hb, twb, max_shift=MAX_SHIFT)
        _, rd, _ = _match.dominance(sh, c)
        hs = _match.phase_surrogate(d["h"], wrng)
        hsb = _match.bandpass(hs, lo, hi)
        ss, cs = _match.match_curve(hsb, twb, max_shift=MAX_SHIFT)
        _, sd, _ = _match.dominance(ss, cs)
        real_d.append(rd); surr_d.append(sd)
    real_d = np.array(real_d); surr_d = np.array(surr_d)
    ok = ~np.isnan(real_d) & ~np.isnan(surr_d)
    auc = np.mean(real_d[ok] > surr_d[ok])  # paired勝率(=Mann-Whitney的AUC, 真贋分離)
    print(f"HP<48ft paired: real>surr の井割合 = {auc:.3f}  (n={ok.sum()})")
    print(f"  real dom 中央={np.nanmedian(real_d):.2f}, surr dom 中央={np.nanmedian(surr_d):.2f}")

    # broadband 同様
    real_b, surr_b = [], []
    for i, d in enumerate(wells):
        wrng = np.random.default_rng(SEED + 5000 + i)
        sh, c = _match.match_curve(d["h"], d["tw"], max_shift=MAX_SHIFT)
        _, rd, _ = _match.dominance(sh, c)
        hs = _match.phase_surrogate(d["h"], wrng)
        ss, cs = _match.match_curve(hs, d["tw"], max_shift=MAX_SHIFT)
        _, sd, _ = _match.dominance(ss, cs)
        real_b.append(rd); surr_b.append(sd)
    real_b = np.array(real_b); surr_b = np.array(surr_b)
    okb = ~np.isnan(real_b) & ~np.isnan(surr_b)
    aucb = np.mean(real_b[okb] > surr_b[okb])
    print(f"broadband paired: real>surr の井割合 = {aucb:.3f}")

    # ====== 図 ======
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(wl, coh, "C0-", lw=2)
    ax.axvline(48, color="r", ls="--", label="HP<48ft カット(長波長除去)")
    ax.axvline(8, color="g", ls=":", label="短波長端(8ft)")
    ax.set_xscale("log")
    ax.set_xlabel("波長 [ft] (log)")
    ax.set_ylabel("h↔tw コヒーレンス 中央値")
    ax.set_title("共有地質信号の帯域 (長波長ほど高コヒーレンス)\n"
                 "長波長は共有だが平滑でピーク鈍化→除去でピーク鋭化(localization)")
    ax.set_xlim(3, 300)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    bins = np.linspace(0.8, 5, 40)
    ax.hist(real_d[ok], bins=bins, alpha=0.6, color="C0", label=f"real (中央{np.nanmedian(real_d):.2f})")
    ax.hist(surr_d[ok], bins=bins, alpha=0.6, color="C3", label=f"surrogate (中央{np.nanmedian(surr_d):.2f})")
    ax.axvline(1.0, color="k", lw=0.7)
    ax.set_xlabel("dominance (HP<48ft)")
    ax.set_ylabel("井数")
    ax.set_title(f"真贋分離 (HP<48ft)\nreal>surr 井割合={auc:.2f} (bb={aucb:.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{HERE}/D_mechanism.png", dpi=120)
    print(f"saved {HERE}/D_mechanism.png")

    # コヒーレンス: <48ft帯 vs >48ft帯の平均
    short = wl <= 48; longw = wl > 48
    print(f"\nコヒーレンス 中央: 波長<=48ft={np.nanmedian(coh[short]):.3f}, "
          f">48ft={np.nanmedian(coh[longw]):.3f}")


if __name__ == "__main__":
    main()
