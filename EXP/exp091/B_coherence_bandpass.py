"""Task B + bandpass validation.
- 773井で band_coherence を平均 → 共有信号/取得ミスマッチ帯域を可視化。
- bandpass別に match品質(±2ft率, dominance)を多井で測定 + phase_surrogate で artifact差し引き。
- train/test 半分割CVで最良帯域を選び他方で検証(honest 帯域選択)。
- oracle: prep_well は真TVT整列(shift0正解)。主張は「マッチの一意性/盲探索global-max正解率」に限定。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

SEED = 20260619
rng = np.random.default_rng(SEED)

# ---- bandpass 定義 (波長 ft) ----
# lo_wl=長波長カット(高域通過), hi_wl=短波長カット(低域通過)
BANDS = {
    "broadband":  (None, None),
    "HP<32ft":    (32,   None),
    "HP<24ft":    (24,   None),
    "HP<16ft":    (16,   None),
    "HP<12ft":    (12,   None),
    "HP<8ft":     (8,    None),
    "BP8-24ft":   (24,   8),
    "BP6-16ft":   (16,   6),
    "BP4-12ft":   (12,   4),
    "LP>16ft":    (None, 16),
}

print("collecting matchable wells...")
fs = _lib.hz_files()
wells = []
cohs = []  # (f, Cxy)
for p in fs:
    d = _match.prep_well(p)
    if d is None:
        continue
    wells.append(d)
    f, c = _match.band_coherence(d["h"], d["tw"])
    if len(f):
        cohs.append((f, c))
print(f"matchable wells: {len(wells)} / {len(fs)}")

# ============== B: 平均コヒーレンス ==============
# 共通周波数グリッドへ補間して平均
fg = np.linspace(0.0, 1.0, 200)  # cycles/ft (nyq=1.0)
C_interp = []
for f, c in cohs:
    if f[-1] < 0.1:
        continue
    C_interp.append(np.interp(fg, f, c, left=np.nan, right=np.nan))
C_interp = np.array(C_interp)
coh_mean = np.nanmean(C_interp, axis=0)
coh_sd = np.nanstd(C_interp, axis=0)
# 波長(ft) = 1/f
with np.errstate(divide="ignore"):
    wl = 1.0 / fg

print("\n=== 平均コヒーレンス(波長別) ===")
for wl_lo, wl_hi in [(48, 100), (24, 48), (16, 24), (12, 16), (8, 12), (4, 8), (2, 4)]:
    sel = (wl >= wl_lo) & (wl < wl_hi)
    if sel.any():
        print(f"  {wl_lo:>3}-{wl_hi:>3}ft : coh={np.nanmean(coh_mean[sel]):.3f}")


# ============== match品質 + surrogate ==============
def eval_band(wells, band, n_surr=1, rng=None):
    """各井で real match + n_surr surrogate match。戻り dict of arrays."""
    lo_wl, hi_wl = band
    re_err, re_dom = [], []
    su_dom = []
    for d in wells:
        hb = _match.bandpass(d["h"], lo_wl, hi_wl)
        twb = _match.bandpass(d["tw"], lo_wl, hi_wl)
        sh, c = _match.match_curve(hb, twb)
        e, dom, best = _match.dominance(sh, c)
        re_err.append(e); re_dom.append(dom)
        # surrogate: h の対応を壊す(位相ランダム化) → 同band処理
        for _ in range(n_surr):
            hs = _match.phase_surrogate(d["h"], rng)
            hsb = _match.bandpass(hs, lo_wl, hi_wl)
            shs, cs = _match.match_curve(hsb, twb)
            _, doms, _ = _match.dominance(shs, cs)
            su_dom.append(doms)
    return (np.array(re_err), np.array(re_dom), np.array(su_dom))


print("\n=== bandpass別 match品質 (全マッチ可能井) ===")
print(f"{'band':<12} {'±2ft率':>7} {'|err|med':>9} {'dom_real':>9} {'dom_surr':>9} {'real-surr':>10} {'ratio':>7}")
results = {}
for name, band in BANDS.items():
    re_err, re_dom, su_dom = eval_band(wells, band, n_surr=2, rng=rng)
    p2 = np.mean(re_err <= 2)
    em = np.nanmedian(re_err)
    dr = np.nanmedian(re_dom)
    ds = np.nanmedian(su_dom)
    diff = dr - ds
    ratio = dr / ds if ds else np.nan
    results[name] = dict(p2=p2, err_med=em, dom_real=dr, dom_surr=ds,
                         diff=diff, ratio=ratio, band=band)
    print(f"{name:<12} {p2:>7.0%} {em:>9.1f} {dr:>9.2f} {ds:>9.2f} {diff:>10.2f} {ratio:>7.2f}")

json.dump(results, open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/B_results.json", "w"), indent=2, default=float)

# ============== CV: train/test 半分割で帯域選択 ==============
print("\n=== honest CV: 井をtrain/test半分割、trainで最良band選び他方で検証 ===")
idx = np.arange(len(wells))
rng_cv = np.random.default_rng(SEED + 7)
rng_cv.shuffle(idx)
half = len(idx) // 2
foldsA, foldsB = idx[:half], idx[half:]


def metric_on(subset, name):
    band = BANDS[name]
    wl_sub = [wells[i] for i in subset]
    re_err, re_dom, su_dom = eval_band(wl_sub, band, n_surr=2, rng=np.random.default_rng(SEED + 99))
    return dict(p2=np.mean(re_err <= 2), dom_diff=np.nanmedian(re_dom) - np.nanmedian(su_dom),
                dom_real=np.nanmedian(re_dom))


# selection criterion = real-surrogate dominance gap (artifact-corrected uniqueness)
for fold_train, fold_test, tag in [(foldsA, foldsB, "A→B"), (foldsB, foldsA, "B→A")]:
    scores = {n: metric_on(fold_train, n)["dom_diff"] for n in BANDS}
    best = max(scores, key=scores.get)
    bb_train = scores["broadband"]
    test_best = metric_on(fold_test, best)
    test_bb = metric_on(fold_test, "broadband")
    print(f"  {tag}: train最良band={best} (train dom_diff={scores[best]:.2f} vs bb {bb_train:.2f})")
    print(f"        test: {best} dom_diff={test_best['dom_diff']:.2f} p2={test_best['p2']:.0%} | "
          f"broadband dom_diff={test_bb['dom_diff']:.2f} p2={test_bb['p2']:.0%}")

# ============== 図 ==============
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

ax = axes[0]
m = fg > 0.01
ax.plot(wl[m], coh_mean[m], "b-", lw=2, label="平均コヒーレンス")
ax.fill_between(wl[m], coh_mean[m] - coh_sd[m] / np.sqrt(len(C_interp)),
                coh_mean[m] + coh_sd[m] / np.sqrt(len(C_interp)), alpha=0.2, color="b")
ax.set_xscale("log")
ax.set_xlabel("波長 [ft] (対数)")
ax.set_ylabel("h↔tw コヒーレンス")
ax.set_title(f"平均band-coherence ({len(C_interp)}井)\n高=共有地質信号, 低=取得ミスマッチ")
ax.axvspan(8, 24, alpha=0.15, color="green", label="BP8-24(中波長)")
ax.axvspan(24, 100, alpha=0.12, color="red", label="長波長(>24ft)")
ax.axvline(16, color="orange", ls="--", lw=1, label="HP<16ftカット")
ax.set_xlim(2, 100)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
names = list(results.keys())
x = np.arange(len(names))
dr = [results[n]["dom_real"] for n in names]
ds = [results[n]["dom_surr"] for n in names]
ax.bar(x - 0.2, dr, 0.4, label="real (本物マッチ)", color="steelblue")
ax.bar(x + 0.2, ds, 0.4, label="surrogate (偽マッチnull)", color="lightcoral")
for i, n in enumerate(names):
    ax.text(i, max(dr[i], ds[i]) + 0.02, f"{results[n]['diff']:+.2f}", ha="center", fontsize=7)
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("dominance (中央値)")
ax.set_title("帯域別 dominance: real vs phase-surrogate\n(数字=real-surr=artifact差引後の純改善)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/B_coherence_bandpass.png", dpi=120)
print("\nsaved B_coherence_bandpass.png")
