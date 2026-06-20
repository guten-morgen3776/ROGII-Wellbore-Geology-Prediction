"""独立再確認: bandpassはblind localizationを改善するか?
精査する主張:
 (1) blind global-max hit (±2ft) : broadband 94.8% > HP (declines). robustか? bootstrap CI.
 (2) artifact: surrogate dominanceはbandpassで上がる(自明). real-surr gapは残るか? → 再計算.
 (3) verdictの機序主張: surrogate blind-hitがHPで上がる(spurious near-zero peak)→artifact-corrected blind gapはbbが最良?
 (4) 一意性(dom)↑ と 正確性(±2ft)↓ のトレードオフを正直に両方出す.
全マッチ可能井。seed固定。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match

SEED = 777
rng = np.random.default_rng(SEED)
MAX_SHIFT = 40  # ±20ft blind search

BANDS = {
    "broadband": (None, None),
    "HP<32": (32, None),
    "HP<24": (24, None),
    "HP<16": (16, None),
    "HP<12": (12, None),
    "BP8-24": (24, 8),
}

print("loading wells...", flush=True)
fs = _lib.hz_files()
wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
print(f"matchable wells: {len(wells)}", flush=True)

# precompute surrogates once per well (reproducible)
surr_rng = np.random.default_rng(SEED + 1)
surr_h = [_match.phase_surrogate(d["h"], surr_rng) for d in wells]

def eval_band(lo, hi):
    re_err, re_dom = [], []
    su_err, su_dom = [], []
    for d, hsur in zip(wells, surr_h):
        hb = _match.bandpass(d["h"], lo, hi)
        twb = _match.bandpass(d["tw"], lo, hi)
        sh, c = _match.match_curve(hb, twb, max_shift=MAX_SHIFT)
        e, dom, best = _match.dominance(sh, c)
        re_err.append(e); re_dom.append(dom)
        # surrogate: 真の対応を壊した偽マッチ。同band。
        hsb = _match.bandpass(hsur, lo, hi)
        shs, cs = _match.match_curve(hsb, twb, max_shift=MAX_SHIFT)
        es, doms, _ = _match.dominance(shs, cs)
        su_err.append(es); su_dom.append(doms)
    return (np.array(re_err, float), np.array(re_dom, float),
            np.array(su_err, float), np.array(su_dom, float))

def boot_ci(x, fn, B=2000):
    n = len(x)
    br = np.random.default_rng(SEED + 5)
    vals = [fn(x[br.integers(0, n, n)]) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5])

print("\n band        n   blind_hit(±2ft)[CI]         surr_hit   real-surr_hit  dom_real dom_surr dom_gap", flush=True)
out = {}
for name, (lo, hi) in BANDS.items():
    re_err, re_dom, su_err, su_dom = eval_band(lo, hi)
    hit = np.mean(re_err <= 2)
    ci = boot_ci(re_err, lambda a: np.mean(a <= 2))
    shit = np.mean(su_err <= 2)
    dom_r = np.nanmedian(re_dom)
    dom_s = np.nanmedian(su_dom)
    out[name] = dict(n=len(re_err), hit=float(hit), hit_ci=[float(ci[0]), float(ci[1])],
                     surr_hit=float(shit), real_surr_hit=float(hit - shit),
                     dom_real=float(dom_r), dom_surr=float(dom_s), dom_gap=float(dom_r - dom_s))
    print(f" {name:<10} {len(re_err):>4} {hit:>7.1%} [{ci[0]:.1%},{ci[1]:.1%}]   {shit:>7.1%}     {hit-shit:>8.1%}     "
          f"{dom_r:>6.2f}  {dom_s:>6.2f}  {dom_r-dom_s:>5.2f}", flush=True)

# paired test: broadband vs HP<16 blind-hit (McNemar-ish on per-well err)
print("\n=== paired blind-hit: broadband vs HP系 (同一井) ===", flush=True)
re_bb = eval_band(None, None)[0]
bb_ok = re_bb <= 2
for name, (lo, hi) in BANDS.items():
    if name == "broadband":
        continue
    re_b = eval_band(lo, hi)[0]
    b_ok = re_b <= 2
    only_bb = np.sum(bb_ok & ~b_ok)   # bbだけ当たる
    only_b = np.sum(~bb_ok & b_ok)    # bandだけ当たる
    n = only_bb + only_b
    # McNemar two-sided binomial p (exact)
    from scipy import stats
    if n > 0:
        p = stats.binomtest(min(only_bb, only_b), n, 0.5).pvalue
    else:
        p = 1.0
    print(f"  broadband vs {name:<8}: bbのみ正解={only_bb}, {name}のみ正解={only_b}, "
          f"net(bb-band)={only_bb-only_b:+d}, McNemar p={p:.4f}", flush=True)

json.dump(out, open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/verify_B_indep.json", "w"), indent=2)
print("\nsaved verify_B_indep.json", flush=True)
