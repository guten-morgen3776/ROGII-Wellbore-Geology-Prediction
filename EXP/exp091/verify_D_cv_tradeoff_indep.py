"""独立再確認 D_cv_tradeoff。
懐疑点:
 1) artifact差引: paired real>surrogate 勝率を独立サンプルで再計算。+
    surrogateの作り方を変えても(tw側phase randomize)結論不変か。
 2) oracle/blind: 真TVT付近の鋭さでなく、blind ±40ft 探索で global-max が正解(shift0)に
    残る率(hit2)を独立確認。HP<48ftで material に悪化しないか。
 3) cherry-pick/多重: train選択帯域がseedを変えても HP<48ft 系か。
 4) dominanceの定義依存: 除外窓を変える/runner-up比でなく peak-prominence でも改善残るか。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match

MAX_SHIFT = 80
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"

BANDS = [
    ("broadband", None, None),
    ("HP<48ft", 48, None),
    ("HP<32ft", 32, None),
    ("HP<16ft", 16, None),
    ("BP8-32", 32, 8),
    ("LP>48ft", None, 48),
]


def prep_all():
    fs = _lib.hz_files()
    wells = []
    for p in fs:
        d = _match.prep_well(p)
        if d is not None:
            wells.append(d)
    return wells


def dom_alt(shifts, corr, excl=6):
    """dominance別定義: 除外窓パラメータ化 + global-max が shift0(±2ft)か。"""
    c = corr.copy()
    if np.all(np.isnan(c)):
        return np.nan, np.nan, np.nan
    k = np.nanargmax(c)
    best = c[k]; err = abs(shifts[k])
    mask = np.ones(len(c), bool)
    lo = max(0, k - excl); hi = min(len(c), k + excl + 1)
    mask[lo:hi] = False
    runner = np.nanmax(c[mask]) if mask.any() and not np.all(np.isnan(c[mask])) else np.nan
    dom = best / runner if runner and runner > 0 else np.nan
    return err, dom, best


def main():
    wells = prep_all()
    print(f"matchable wells: {len(wells)}")
    N_SURR = 6

    # ---- per-well, per-band: real dom/err, surrogate dom list (h-side and tw-side) ----
    rows = {name: dict(rdom=[], rerr=[], rhit=[], sdom_h=[], sdom_tw=[],
                       real_gt_surr_h=[]) for name, _, _ in BANDS}
    for i, d in enumerate(wells):
        rng = np.random.default_rng(424242 + i)  # 別seed系列(元はSEED+1+i)
        for name, lo, hi in BANDS:
            hb = _match.bandpass(d["h"], lo, hi)
            twb = _match.bandpass(d["tw"], lo, hi)
            sh, c = _match.match_curve(hb, twb, max_shift=MAX_SHIFT)
            err, dom, best = _match.dominance(sh, c)
            rows[name]["rdom"].append(dom)
            rows[name]["rerr"].append(err)
            rows[name]["rhit"].append(err <= 2)
            # surrogate h-side
            sdh = []
            for _ in range(N_SURR):
                hs = _match.phase_surrogate(d["h"], rng)
                hsb = _match.bandpass(hs, lo, hi)
                ss, cs = _match.match_curve(hsb, twb, max_shift=MAX_SHIFT)
                _, sd, _ = _match.dominance(ss, cs)
                sdh.append(sd)
            sdh_m = np.nanmean(sdh)
            rows[name]["sdom_h"].append(sdh_m)
            rows[name]["real_gt_surr_h"].append(dom > sdh_m)
            # surrogate tw-side (別nullの作り方: typewell側をランダム化)
            sdt = []
            for _ in range(N_SURR):
                ts = _match.phase_surrogate(d["tw"], rng)
                tsb = _match.bandpass(ts, lo, hi)
                ss, cs = _match.match_curve(hb, tsb, max_shift=MAX_SHIFT)
                _, sd, _ = _match.dominance(ss, cs)
                sdt.append(sd)
            rows[name]["sdom_tw"].append(np.nanmean(sdt))
        if (i + 1) % 150 == 0:
            print(f"  {i+1}/{len(wells)}")

    print("\n=== FULL (independent seed series) ===")
    out = {}
    for name, _, _ in BANDS:
        r = rows[name]
        rdom = np.array(r["rdom"]); rerr = np.array(r["rerr"])
        sdom_h = np.array(r["sdom_h"]); sdom_tw = np.array(r["sdom_tw"])
        hit2 = np.nanmean(np.array(r["rhit"], float))
        # paired win-rate (per-well real dom > its own surrogate mean dom)
        pair_h = np.nanmean(np.array(r["real_gt_surr_h"], float))
        # paired tw-side
        valid = ~np.isnan(rdom) & ~np.isnan(sdom_tw)
        pair_tw = np.mean((rdom > sdom_tw)[valid])
        med_real = np.nanmedian(rdom)
        med_sh = np.nanmedian(sdom_h)
        med_stw = np.nanmedian(sdom_tw)
        out[name] = dict(
            dom=med_real, s_dom_h=med_sh, s_dom_tw=med_stw,
            dom_gain_h=med_real - med_sh, dom_gain_tw=med_real - med_stw,
            hit2=hit2, paired_h=pair_h, paired_tw=pair_tw,
        )
        print(f"{name:10s} dom={med_real:.2f} sH={med_sh:.2f} sTW={med_stw:.2f} "
              f"gainH={med_real-med_sh:+.2f} gainTW={med_real-med_stw:+.2f} "
              f"hit2={hit2:.3f} pairH={pair_h:.3f} pairTW={pair_tw:.3f}")

    # ---- multi-seed CV: train選択が安定して HP系か ----
    print("\n=== CV選択安定性 (5 seed) ===")
    rdom_mat = {name: np.array(rows[name]["sdom_h"]) for name, _, _ in BANDS}  # surrogate
    real_mat = {name: np.array(rows[name]["rdom"]) for name, _, _ in BANDS}
    n = len(wells)
    picks = []
    for s in range(5):
        rng = np.random.default_rng(7000 + s)
        idx = np.arange(n); rng.shuffle(idx)
        tr = idx[: n // 2]
        gains = {name: np.nanmedian(real_mat[name][tr]) - np.nanmedian(rdom_mat[name][tr])
                 for name, _, _ in BANDS}
        pick = max(gains, key=gains.get)
        picks.append(pick)
        print(f"  seed{s}: train選択={pick} (gain={gains[pick]:+.2f})")
    print("選択分布:", {p: picks.count(p) for p in set(picks)})

    with open(f"{HERE}/verify_D_indep.json", "w") as f:
        json.dump(dict(full=out, picks=picks), f, indent=2, default=float)
    print(f"\nsaved {HERE}/verify_D_indep.json")


if __name__ == "__main__":
    main()
