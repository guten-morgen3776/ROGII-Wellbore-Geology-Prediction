"""B: honest設定での意味の検証.
oracle整列(shift0=正解)は「正解付近のマッチの鋭さ/一意性」を測る。blind予測では真TVTが無い。
ここでは「dominanceの上昇が, 実際に honest confidence(一意なマッチ)→ 正しいshift選択 に効くか」を:
  (i) global-max正解率(±20ft盲探索でglobal最大が±2ftに残る率): 既にAで測ったが帯域横断で再掲
  (ii) dominanceでフィルタした時の正解率(confidence gating): dom高い井だけ採用すると正解率は上がるか
       = honest運用での「信頼できるマッチだけ使う」効用。帯域別にdom-precision曲線。
真贋分離(net dom)が「dom>閾値の井のprecision」を改善するなら, honest gatingで有用。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

SEED = 20260619
MAX_SHIFT = 40
BANDS = [
    ("broadband", None, None),
    ("HP<16", 16, None),
    ("HP<24", 24, None),
    ("HP<32", 32, None),
]


def collect(wells, lo, hi):
    """各井: dom(real, surrogate無関係), err(blind global-max誤差)."""
    doms, errs = [], []
    for d in wells:
        hb = _match.bandpass(d["h"], lo, hi)
        tb = _match.bandpass(d["tw"], lo, hi)
        sh, c = _match.match_curve(hb, tb, max_shift=MAX_SHIFT)
        e, dom, best = _match.dominance(sh, c)
        if np.isnan(dom):
            continue
        doms.append(dom); errs.append(e)
    return np.array(doms), np.array(errs)


def main():
    rng = np.random.default_rng(SEED)
    fs = _lib.hz_files()
    wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
    print(f"wells {len(wells)}", flush=True)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    summary = []
    for name, lo, hi in BANDS:
        doms, errs = collect(wells, lo, hi)
        # confidence gating: dom降順で上位k%を採用→そのprecision(err<=2)とAUC的曲線
        order = np.argsort(-doms)
        de = errs[order]
        frac = np.arange(1, len(de) + 1) / len(de)
        cum_prec = np.cumsum(de <= 2) / np.arange(1, len(de) + 1)
        ax[0].plot(frac * 100, cum_prec * 100, "-", label=name)
        # AUC: dom が err<=2(良マッチ) を識別できるか
        good = (errs <= 2).astype(float)
        # ランクAUC
        from numpy import argsort
        r = argsort(argsort(doms))
        n1 = good.sum(); n0 = len(good) - n1
        auc = (r[good == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
        # 「dom>=1.5の井」だけ採用した時の正解率と採用率
        sel = doms >= 1.5
        prec15 = np.mean(errs[sel] <= 2) if sel.any() else np.nan
        cov15 = np.mean(sel)
        summary.append(dict(band=name, n=len(doms), overall_hit=float(np.mean(errs <= 2)),
                            auc=float(auc), prec_dom1_5=float(prec15), cov_dom1_5=float(cov15),
                            med_dom=float(np.median(doms))))
        print(f"{name:<10} hit={np.mean(errs<=2):.0%} AUC(dom→良マッチ)={auc:.3f} "
              f"dom>=1.5: 採用{cov15:.0%} 正解率{prec15:.0%}", flush=True)

    ax[0].set_xlabel("dom上位採用率 [%] (confidence gating)")
    ax[0].set_ylabel("正解率 (±2ft) [%]")
    ax[0].set_title("honest gating: 高dom井ほど正しいか")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    x = np.arange(len(summary)); nm = [s["band"] for s in summary]
    ax[1].bar(x - 0.2, [s["auc"] for s in summary], 0.4, label="AUC(dom→良マッチ)")
    ax[1].bar(x + 0.2, [s["overall_hit"] for s in summary], 0.4, label="全体正解率")
    ax[1].set_xticks(x); ax[1].set_xticklabels(nm, rotation=20)
    ax[1].axhline(0.5, color="gray", ls=":", lw=0.8)
    ax[1].set_ylim(0, 1)
    ax[1].set_title("dominanceの honest 識別力 (AUC) と盲探索正解率")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/B_honest_blind.png", dpi=120)
    json.dump(summary, open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/B_honest.json", "w"), indent=2)
    print("saved B_honest_blind.png")


if __name__ == "__main__":
    main()
