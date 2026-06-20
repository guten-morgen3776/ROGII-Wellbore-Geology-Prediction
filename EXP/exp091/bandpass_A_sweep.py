"""A: 多井bandpassスイープ。real vs phase-surrogate で artifact差し引き。
各bandで: 正解±2ft率(blind recovery), dominance中央, 真/偽dominance比。
oracle整列(shift0=正解)上での「マッチ一意性/global-max正解率」を測る。
"""
import sys, json, time
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

SEED = 42
rng = np.random.default_rng(SEED)
N_SURR = 8  # サロゲート反復(井ごと)

# 帯域定義: (label, lo_wl(長波長カット=高域通過), hi_wl(短波長カット=低域通過))
BANDS = [
    ("broadband", None, None),
    ("HP<48ft", 48, None),
    ("HP<32ft", 32, None),
    ("HP<24ft", 24, None),
    ("HP<16ft", 16, None),
    ("HP<8ft", 8, None),
    ("BP8-24", 24, 8),
    ("BP8-48", 48, 8),
    ("BP4-16", 16, 4),
    ("BP16-48", 48, 16),
    ("LP>16ft", None, 16),
    ("LP>32ft", None, 32),
]


def eval_band(d, lo, hi):
    """1井1band: real err/dom/best と surrogate dom(平均)。"""
    h = _match.bandpass(d["h"], lo, hi)
    tw = _match.bandpass(d["tw"], lo, hi)
    sh, c = _match.match_curve(h, tw)
    err, dom, best = _match.dominance(sh, c)
    # surrogate: hの真の対応を壊す(位相ランダム化)→同じband適用済twとマッチ
    sdoms = []
    for _ in range(N_SURR):
        hs = _match.phase_surrogate(d["h"], rng)
        hs = _match.bandpass(hs, lo, hi)
        shs, cs = _match.match_curve(hs, tw)
        _, sd, _ = _match.dominance(shs, cs)
        if np.isfinite(sd):
            sdoms.append(sd)
    sdom = np.nanmean(sdoms) if sdoms else np.nan
    return err, dom, best, sdom


def main():
    fs = _lib.hz_files()
    wells = []
    for p in fs:
        d = _match.prep_well(p)
        if d is not None:
            wells.append(d)
    print(f"matchable wells: {len(wells)}")

    rows = {}
    t0 = time.time()
    for bi, (lab, lo, hi) in enumerate(BANDS):
        errs, doms, sdoms = [], [], []
        for d in wells:
            e, dm, b, sd = eval_band(d, lo, hi)
            errs.append(e); doms.append(dm); sdoms.append(sd)
        errs = np.array(errs); doms = np.array(doms); sdoms = np.array(sdoms)
        rows[lab] = dict(
            lo=lo, hi=hi,
            acc2=float(np.mean(errs <= 2)),
            acc4=float(np.mean(errs <= 4)),
            err_med=float(np.nanmedian(errs)),
            dom_med=float(np.nanmedian(doms)),
            sdom_med=float(np.nanmedian(sdoms)),
            dom_real_minus_surr=float(np.nanmedian(doms - sdoms)),
            dom_ratio=float(np.nanmedian(doms) / np.nanmedian(sdoms)),
            # corrected uniqueness: real-dom が surrogate-dom を上回る井の割合
            frac_real_gt_surr=float(np.mean(doms > sdoms)),
            errs=errs.tolist(), doms=doms.tolist(), sdoms=sdoms.tolist(),
        )
        print(f"[{lab:10s}] acc±2={rows[lab]['acc2']:.0%} acc±4={rows[lab]['acc4']:.0%} "
              f"dom={rows[lab]['dom_med']:.2f} surr={rows[lab]['sdom_med']:.2f} "
              f"real-surr={rows[lab]['dom_real_minus_surr']:+.2f} ratio={rows[lab]['dom_ratio']:.2f} "
              f"({time.time()-t0:.0f}s)")

    with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_A_sweep.json", "w") as f:
        json.dump(rows, f)

    # 図: band別 dominance(real/surr) と acc
    labs = list(rows.keys())
    dom = [rows[l]["dom_med"] for l in labs]
    sdom = [rows[l]["sdom_med"] for l in labs]
    acc2 = [rows[l]["acc2"] for l in labs]
    x = np.arange(len(labs))
    fig, ax = plt.subplots(2, 1, figsize=(11, 9))
    w = 0.38
    ax[0].bar(x - w/2, dom, w, label="real dominance", color="C0")
    ax[0].bar(x + w/2, sdom, w, label="surrogate dominance(偽マッチnull)", color="C3", alpha=0.7)
    ax[0].axhline(1.0, color="gray", ls=":")
    ax[0].set_xticks(x); ax[0].set_xticklabels(labs, rotation=40, ha="right")
    ax[0].set_ylabel("dominance(中央値)")
    ax[0].set_title("帯域別 マッチ卓越度: real vs phase-surrogate(artifact null)")
    ax[0].legend()
    ax[1].bar(x, acc2, color="C2")
    ax[1].axhline(rows["broadband"]["acc2"], color="k", ls="--", label="broadband 基準")
    ax[1].set_xticks(x); ax[1].set_xticklabels(labs, rotation=40, ha="right")
    ax[1].set_ylabel("global-max 正解±2ft率")
    ax[1].set_title("帯域別 blind global-max 正解率(±20ft盲探索の正解率)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_A_sweep.png", dpi=110)
    print("saved bandpass_A_sweep.png")


if __name__ == "__main__":
    main()
