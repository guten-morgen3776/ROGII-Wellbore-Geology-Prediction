"""A: artifact補正つき帯域スイープ。
真整列(oracle shift0)で各帯域ごとに:
  - real dominance (正解±2ftの井のみ)
  - phase_surrogate(typewell)による偽マッチ dominance (同一band)
  - 純改善 real-surrogate, 比 real/surrogate
  - global-maxが正解±2ftに残る率(=±20ft盲探索の正解率)
  - best相関
帯域グリッドで >=250井を回し、artifact差し引き後に最も真贋分離が高い帯域を特定。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

SEED = 20260619
N_SURR = 3  # サロゲート反復(井ごと)
MAX_SHIFT = 40  # bin (×0.5ft = ±20ft 盲探索)

# 帯域定義: (name, lo_wl[長波長カット=高域通過], hi_wl[短波長カット=低域通過])
BANDS = [
    ("broadband", None, None),
    ("LP>4", None, 4),
    ("LP>6", None, 6),
    ("LP>8", None, 8),
    ("HP<8", 8, None),
    ("HP<12", 12, None),
    ("HP<16", 16, None),
    ("HP<24", 24, None),
    ("HP<32", 32, None),
    ("BP4-12", 12, 4),
    ("BP6-18", 18, 6),
    ("BP8-24", 24, 8),
    ("BP12-36", 36, 12),
    ("BP16-48", 48, 16),
]


def main():
    rng = np.random.default_rng(SEED)
    fs = _lib.hz_files()
    wells = []
    for p in fs:
        d = _match.prep_well(p)
        if d is not None:
            wells.append(d)
    print(f"matchable wells: {len(wells)}", flush=True)

    # 結果格納: band -> lists
    res = {n: dict(real_err=[], real_dom=[], real_best=[],
                   surr_dom=[], surr_best=[], hit=[]) for n, _, _ in BANDS}

    for wi, d in enumerate(wells):
        for name, lo, hi in BANDS:
            hb = _match.bandpass(d["h"], lo, hi)
            tb = _match.bandpass(d["tw"], lo, hi)
            sh, c = _match.match_curve(hb, tb, max_shift=MAX_SHIFT)
            e, dom, best = _match.dominance(sh, c)
            if np.isnan(dom):
                continue
            res[name]["real_err"].append(e)
            res[name]["real_dom"].append(dom)
            res[name]["real_best"].append(best)
            res[name]["hit"].append(1.0 if e <= 2 else 0.0)
            # surrogate: typewell側の対応を壊す(同一band適用前の生twにsurrogate→band)
            sdoms, sbests = [], []
            for _ in range(N_SURR):
                tsur = _match.phase_surrogate(d["tw"], rng)
                tsb = _match.bandpass(tsur, lo, hi)
                ssh, sc = _match.match_curve(hb, tsb, max_shift=MAX_SHIFT)
                se, sdom, sbest = _match.dominance(ssh, sc)
                if not np.isnan(sdom):
                    sdoms.append(sdom); sbests.append(sbest)
            if sdoms:
                res[name]["surr_dom"].append(np.mean(sdoms))
                res[name]["surr_best"].append(np.mean(sbests))
        if (wi + 1) % 100 == 0:
            print(f"  {wi+1}/{len(wells)} done", flush=True)

    # 集計
    rows = []
    for name, _, _ in BANDS:
        r = res[name]
        re = np.array(r["real_err"]); rd = np.array(r["real_dom"])
        hit = np.array(r["hit"]); sd = np.array(r["surr_dom"])
        # dominanceは「正解±2ftの井のみ」で測る(指示)
        ok = re <= 2
        rd_ok = rd[ok]
        row = dict(
            band=name,
            n=len(rd),
            hit_rate=float(np.mean(hit)),           # global-max正解率(±20ft盲探索)
            real_dom=float(np.median(rd_ok)) if ok.any() else np.nan,
            surr_dom=float(np.median(sd)) if len(sd) else np.nan,
            real_best=float(np.median(np.array(r["real_best"])[ok])) if ok.any() else np.nan,
            surr_best=float(np.median(r["surr_best"])) if len(r["surr_best"]) else np.nan,
        )
        row["net_dom"] = row["real_dom"] - row["surr_dom"]
        row["ratio_dom"] = row["real_dom"] / row["surr_dom"] if row["surr_dom"] else np.nan
        rows.append(row)

    # 表示
    hdr = f'{"band":<11}{"n":>5}{"hit%":>7}{"realD":>7}{"surrD":>7}{"net":>7}{"ratio":>7}{"rBest":>7}{"sBest":>7}'
    print(hdr)
    for row in rows:
        print(f'{row["band"]:<11}{row["n"]:>5}{row["hit_rate"]*100:>6.0f}%'
              f'{row["real_dom"]:>7.2f}{row["surr_dom"]:>7.2f}{row["net_dom"]:>7.2f}'
              f'{row["ratio_dom"]:>7.2f}{row["real_best"]:>7.2f}{row["surr_best"]:>7.2f}')

    json.dump(rows, open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/A_bandsweep.json", "w"), indent=2)

    # 図
    names = [r["band"] for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(x, [r["real_dom"] for r in rows], "o-", label="real dominance")
    ax[0].plot(x, [r["surr_dom"] for r in rows], "s--", label="surrogate dominance (偽マッチnull)")
    ax[0].plot(x, [r["net_dom"] for r in rows], "^-", label="純改善 (real-surr)")
    ax[0].axhline(0, color="gray", lw=0.6)
    ax[0].set_ylabel("dominance (最良/次点)")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("帯域別 artifact補正 dominance (oracle整列, 正解±2ftの井)")
    ax2 = ax[1]
    ax2.plot(x, [r["hit_rate"]*100 for r in rows], "o-", color="C3", label="global-max正解率(±20ft盲探索)")
    ax2.set_ylabel("正解率 [%]", color="C3")
    ax2.tick_params(axis="y", labelcolor="C3")
    ax2.grid(alpha=0.3)
    ax3 = ax2.twinx()
    ax3.plot(x, [r["ratio_dom"] for r in rows], "d--", color="C4", label="real/surr 比")
    ax3.set_ylabel("real/surrogate 比", color="C4")
    ax3.tick_params(axis="y", labelcolor="C4")
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=45, ha="right")
    l1, lb1 = ax2.get_legend_handles_labels(); l2, lb2 = ax3.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right")
    fig.tight_layout()
    fig.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/A_bandsweep.png", dpi=120)
    print("saved A_bandsweep.png")


if __name__ == "__main__":
    main()
