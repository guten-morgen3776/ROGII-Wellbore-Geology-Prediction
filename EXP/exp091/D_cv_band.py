"""D: CV最良帯域 と 正確性↔一意性トレードオフ。

井を seed固定で train/test 半分割。
- trainで純改善(real - surrogate)が最大の帯域を選び、testで検証(過学習チェック)。
- 各帯域の「±2ft正解率(盲探索精度)」と「dominance」を2軸で正直にプロット。
- max_shift=40bin(±20ft)では弱い → ±40ft盲探索(max_shift=80)で現実性を上げる。

oracle注意: prep_wellは真TVTで整列(shift0=正解)。よってここで測るのは
「真TVT付近でのマッチの鋭さ/一意性/盲探索でglobal-maxが正解に残る率」であり
honest confidence の改善指標。blind予測のRMSE改善ではない。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

SEED = 20260619
MAX_SHIFT = 80   # ±40ft 盲探索
N_SURR = 8       # サロゲート回数(井ごと)
HERE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091"

# 帯域定義: (name, lo_wl, hi_wl)  lo_wl=長波長カット(高域通過), hi_wl=短波長カット(低域通過)
BANDS = [
    ("broadband", None, None),
    ("HP<48ft", 48, None),
    ("HP<32ft", 32, None),
    ("HP<24ft", 24, None),
    ("HP<16ft", 16, None),
    ("HP<12ft", 12, None),
    ("HP<8ft", 8, None),
    ("BP16-64", 64, 16),
    ("BP8-32", 32, 8),
    ("BP8-24", 24, 8),
    ("BP12-48", 48, 12),
    ("LP>24ft", None, 24),
    ("LP>48ft", None, 48),
]


def well_metrics(d, rng):
    """1井・全帯域: real(err,dom,best) と surrogate平均(dom,best)。"""
    out = {}
    for name, lo, hi in BANDS:
        hb = _match.bandpass(d["h"], lo, hi)
        twb = _match.bandpass(d["tw"], lo, hi)
        sh, c = _match.match_curve(hb, twb, max_shift=MAX_SHIFT)
        err, dom, best = _match.dominance(sh, c)
        # surrogate: hの位相をランダム化(対応を壊す)。同bandでマッチ。
        s_doms, s_bests, s_hit = [], [], []
        for _ in range(N_SURR):
            hs = _match.phase_surrogate(d["h"], rng)
            hsb = _match.bandpass(hs, lo, hi)
            ss, cs = _match.match_curve(hsb, twb, max_shift=MAX_SHIFT)
            se, sd, sb = _match.dominance(ss, cs)
            s_doms.append(sd); s_bests.append(sb); s_hit.append(se <= 2)
        out[name] = dict(
            err=err, dom=dom, best=best, hit=(err <= 2),
            s_dom=np.nanmean(s_doms), s_best=np.nanmean(s_bests),
            s_hit=np.nanmean(s_hit),
        )
    return out


def aggregate(wells_metrics):
    """井リスト(各dict[band]->metrics)を帯域ごとに集計。"""
    agg = {}
    for name, _, _ in BANDS:
        errs = np.array([m[name]["err"] for m in wells_metrics])
        doms = np.array([m[name]["dom"] for m in wells_metrics])
        bests = np.array([m[name]["best"] for m in wells_metrics])
        hits = np.array([m[name]["hit"] for m in wells_metrics], float)
        s_doms = np.array([m[name]["s_dom"] for m in wells_metrics])
        s_bests = np.array([m[name]["s_best"] for m in wells_metrics])
        s_hits = np.array([m[name]["s_hit"] for m in wells_metrics])
        agg[name] = dict(
            hit2=np.nanmean(hits),
            dom=np.nanmedian(doms),
            best=np.nanmedian(bests),
            s_dom=np.nanmedian(s_doms),
            s_best=np.nanmedian(s_bests),
            s_hit2=np.nanmean(s_hits),
            # 純改善: real - surrogate
            dom_gain=np.nanmedian(doms) - np.nanmedian(s_doms),
            dom_ratio=np.nanmedian(doms) / np.nanmedian(s_doms),
            hit_gain=np.nanmean(hits) - np.nanmean(s_hits),
        )
    return agg


def main():
    rng = np.random.default_rng(SEED)
    fs = _lib.hz_files()
    # 全井 prep
    wells = []
    for p in fs:
        d = _match.prep_well(p)
        if d is not None:
            wells.append(d)
    print(f"matchable wells: {len(wells)}")

    # train/test 半分割(井単位, seed固定)
    idx = np.arange(len(wells))
    rng.shuffle(idx)
    half = len(idx) // 2
    tr_idx, te_idx = idx[:half], idx[half:]

    # 各井のメトリクス計算(surrogate用に井ごと独立rng)
    all_m = []
    for i, d in enumerate(wells):
        wrng = np.random.default_rng(SEED + 1 + i)
        all_m.append(well_metrics(d, wrng))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(wells)} done")

    tr_m = [all_m[i] for i in tr_idx]
    te_m = [all_m[i] for i in te_idx]
    full_m = all_m

    tr_agg = aggregate(tr_m)
    te_agg = aggregate(te_m)
    full_agg = aggregate(full_m)

    # train で「純改善(dom_gain)」最大の帯域を選択
    sel_by_domgain = max(BANDS, key=lambda b: tr_agg[b[0]]["dom_gain"])[0]
    sel_by_domratio = max(BANDS, key=lambda b: tr_agg[b[0]]["dom_ratio"])[0]
    # honest基準: 正解率を落とさず一意性を上げる帯域があるか
    bb_hit = tr_agg["broadband"]["hit2"]

    print("\n=== TRAIN aggregate ===")
    for name, _, _ in BANDS:
        a = tr_agg[name]
        print(f"{name:11s} hit2={a['hit2']:.3f} dom={a['dom']:.2f} "
              f"s_dom={a['s_dom']:.2f} domGAIN={a['dom_gain']:+.2f} "
              f"domRATIO={a['dom_ratio']:.2f} hitGAIN={a['hit_gain']:+.3f}")
    print(f"\ntrain選択(dom_gain最大): {sel_by_domgain}")
    print(f"train選択(dom_ratio最大): {sel_by_domratio}")

    print("\n=== TEST aggregate ===")
    for name, _, _ in BANDS:
        a = te_agg[name]
        print(f"{name:11s} hit2={a['hit2']:.3f} dom={a['dom']:.2f} "
              f"s_dom={a['s_dom']:.2f} domGAIN={a['dom_gain']:+.2f} "
              f"domRATIO={a['dom_ratio']:.2f} hitGAIN={a['hit_gain']:+.3f}")

    print("\n=== TEST: train選択帯域 vs broadband ===")
    for sel in {sel_by_domgain, sel_by_domratio}:
        print(f"選択={sel}: test domGAIN={te_agg[sel]['dom_gain']:+.2f} "
              f"(bb={te_agg['broadband']['dom_gain']:+.2f}), "
              f"test hit2={te_agg[sel]['hit2']:.3f} (bb={te_agg['broadband']['hit2']:.3f})")

    # ====== 図1: train選択帯域のtest性能(domGAINとhit2のtrain↔test) ======
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = [b[0] for b in BANDS]
    x = np.arange(len(names))
    ax = axes[0]
    ax.bar(x - 0.2, [tr_agg[n]["dom_gain"] for n in names], 0.4, label="train", color="C0")
    ax.bar(x + 0.2, [te_agg[n]["dom_gain"] for n in names], 0.4, label="test", color="C1")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("純dominance改善 (real - surrogate, 中央値)")
    ax.set_title(f"純改善: train選択={sel_by_domgain} (★)")
    for i, n in enumerate(names):
        if n == sel_by_domgain:
            ax.axvline(i, color="r", ls=":", lw=1)
    ax.legend()

    ax = axes[1]
    ax.bar(x - 0.2, [tr_agg[n]["hit2"] for n in names], 0.4, label="train real", color="C0")
    ax.bar(x + 0.2, [te_agg[n]["hit2"] for n in names], 0.4, label="test real", color="C1")
    ax.plot(x, [te_agg[n]["s_hit2"] for n in names], "kx--", ms=6, label="test surrogate")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("±2ft正解率 (±40ft盲探索)")
    ax.set_title("盲探索 正解率(高いほど良い)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{HERE}/D_train_test_perf.png", dpi=120)
    print(f"\nsaved {HERE}/D_train_test_perf.png")

    # ====== 図2: 正確性 vs 一意性 散布(full集計, 各帯域1点) ======
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for name, _, _ in BANDS:
        a = full_agg[name]
        is_bb = name == "broadband"
        ax.scatter(a["hit2"], a["dom"], s=200 if is_bb else 90,
                   color="red" if is_bb else "C0",
                   edgecolor="k", zorder=5 if is_bb else 3,
                   marker="*" if is_bb else "o")
        ax.annotate(name, (a["hit2"], a["dom"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    # surrogate baseline 帯(broadband surrogate dom)
    ax.axhline(full_agg["broadband"]["s_dom"], color="gray", ls="--", lw=1,
               label="broadband surrogate dom (偽マッチ床)")
    bb = full_agg["broadband"]
    ax.axvline(bb["hit2"], color="red", ls=":", lw=1, alpha=0.6)
    ax.axhline(bb["dom"], color="red", ls=":", lw=1, alpha=0.6)
    ax.set_xlabel("±2ft正解率 (正確性, →良)")
    ax.set_ylabel("dominance 中央値 (一意性, ↑良)")
    ax.set_title("正確性 vs 一意性 (★=broadband, 右上が理想)\n"
                 "broadband 破線右上の象限に入る帯域が真の改善")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{HERE}/D_accuracy_vs_uniqueness.png", dpi=120)
    print(f"saved {HERE}/D_accuracy_vs_uniqueness.png")

    # ====== 結果JSON保存 ======
    res = dict(
        n_wells=len(wells), n_train=len(tr_idx), n_test=len(te_idx),
        seed=SEED, max_shift_ft=MAX_SHIFT * 0.5,
        sel_by_domgain=sel_by_domgain, sel_by_domratio=sel_by_domratio,
        train=tr_agg, test=te_agg, full=full_agg,
    )
    with open(f"{HERE}/D_results.json", "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"saved {HERE}/D_results.json")

    # 象限判定: broadbandを正確性落とさず一意性上回る帯域
    print("\n=== 象限判定(full): broadbandを正確性≥かつ一意性>で上回る帯域 ===")
    winners = []
    for name, _, _ in BANDS:
        if name == "broadband":
            continue
        a = full_agg[name]
        if a["hit2"] >= bb["hit2"] - 0.005 and a["dom"] > bb["dom"]:
            winners.append((name, a["hit2"], a["dom"]))
    print("勝者(正確性ほぼ維持＆一意性向上):", winners if winners else "なし")
    # 一意性は上がるが正確性犠牲のもの
    tradeoff = [(n, full_agg[n]["hit2"], full_agg[n]["dom"]) for n, _, _ in BANDS
                if n != "broadband" and full_agg[n]["dom"] > bb["dom"]
                and full_agg[n]["hit2"] < bb["hit2"] - 0.005]
    print("トレードオフ(一意性↑/正確性↓):", tradeoff)


if __name__ == "__main__":
    main()
