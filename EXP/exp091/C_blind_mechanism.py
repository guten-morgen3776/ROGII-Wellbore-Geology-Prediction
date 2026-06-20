"""機序 + honest blind-search 検証。
- 長波長がコヒーレンス高なのに HP が dominance を上げる機序: 長波長成分は相関ピークを「広いプラトー」にし
  near-tie を生む。除去で peak が鋭利化(一意化)。corr曲線の半値幅(FWHM)とプラトー幅で確認。
- honest claim: 真TVTを使わず ±20ft 盲探索で global-max が正解(±2ft)に来る率を band別に。
  prep_wellのshift0=正解なので |argmax|<=2 が「盲探索で正解を引く率」。surrogate でも同指標→artifact差引。
"""
import sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

SEED = 20260619
rng = np.random.default_rng(SEED)

BANDS = {
    "broadband": (None, None),
    "HP<32ft":   (32, None),
    "HP<24ft":   (24, None),
    "HP<16ft":   (16, None),
    "BP8-24ft":  (24, 8),
}

fs = _lib.hz_files()
wells = []
for p in fs:
    d = _match.prep_well(p)
    if d is not None:
        wells.append(d)
print(f"wells: {len(wells)}")


def corr_fwhm(shifts, corr):
    """global-max ピークの半値幅(プラトー幅の代理)。最良相関の半分を超える連続範囲幅[ft]."""
    c = corr.copy()
    if np.all(np.isnan(c)):
        return np.nan
    k = np.nanargmax(c)
    best = c[k]
    if best <= 0:
        return np.nan
    thr = best * 0.5
    lo = k
    while lo > 0 and not np.isnan(c[lo - 1]) and c[lo - 1] >= thr:
        lo -= 1
    hi = k
    while hi < len(c) - 1 and not np.isnan(c[hi + 1]) and c[hi + 1] >= thr:
        hi += 1
    return (hi - lo) * 0.5


print("\n=== 機序: 相関ピークFWHM(広いほどプラトー=near-tie) ===")
print(f"{'band':<12} {'FWHM_med[ft]':>13} {'best_corr_med':>14}")
fwhm_by_band = {}
for name, band in BANDS.items():
    fwhms, bests = [], []
    for d in wells:
        hb = _match.bandpass(d["h"], *band)
        twb = _match.bandpass(d["tw"], *band)
        sh, c = _match.match_curve(hb, twb)
        fwhms.append(corr_fwhm(sh, c))
        _, _, b = _match.dominance(sh, c)
        bests.append(b)
    fwhm_by_band[name] = np.array(fwhms)
    print(f"{name:<12} {np.nanmedian(fwhms):>13.1f} {np.nanmedian(bests):>14.3f}")


print("\n=== honest blind-search: ±20ft で global-max が正解±2ftに来る率 + surrogate ===")
print(f"{'band':<12} {'real_hit':>9} {'surr_hit':>9} {'real-surr':>10}")
hit_results = {}
for name, band in BANDS.items():
    real_hit, surr_hit = [], []
    for d in wells:
        hb = _match.bandpass(d["h"], *band)
        twb = _match.bandpass(d["tw"], *band)
        sh, c = _match.match_curve(hb, twb)
        e, _, _ = _match.dominance(sh, c)
        real_hit.append(e <= 2)
        # surrogate: 真の対応無し → null hit率(偶然 argmax が0付近に来る率)
        hs = _match.phase_surrogate(d["h"], rng)
        hsb = _match.bandpass(hs, *band)
        shs, cs = _match.match_curve(hsb, twb)
        es, _, _ = _match.dominance(shs, cs)
        surr_hit.append(es <= 2)
    rh = np.mean(real_hit); sh_ = np.mean(surr_hit)
    hit_results[name] = (rh, sh_)
    print(f"{name:<12} {rh:>9.1%} {sh_:>9.1%} {rh - sh_:>10.1%}")


# 図
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
names = list(BANDS.keys())
data = [fwhm_by_band[n][~np.isnan(fwhm_by_band[n])] for n in names]
bp = ax.boxplot(data, labels=names, showfliers=False, patch_artist=True)
for patch in bp["boxes"]:
    patch.set_facecolor("lightsteelblue")
ax.set_ylabel("相関ピーク FWHM [ft]")
ax.set_title("機序: 帯域別 相関ピーク半値幅\n(broadbandは広いプラトー=near-tie→dominance低)")
ax.tick_params(axis="x", rotation=30)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
x = np.arange(len(names))
rh = [hit_results[n][0] for n in names]
sh_ = [hit_results[n][1] for n in names]
ax.bar(x - 0.2, rh, 0.4, label="real (本物)", color="steelblue")
ax.bar(x + 0.2, sh_, 0.4, label="surrogate (null)", color="lightcoral")
for i, n in enumerate(names):
    ax.text(i, rh[i] + 0.01, f"{rh[i]-sh_[i]:+.0%}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=30)
ax.set_ylabel("±20ft盲探索で正解±2ft率")
ax.set_title("honest blind-search 正解率: real vs null\n(真TVT無しのglobal-max正解率)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/C_blind_mechanism.png", dpi=120)
print("\nsaved C_blind_mechanism.png")
