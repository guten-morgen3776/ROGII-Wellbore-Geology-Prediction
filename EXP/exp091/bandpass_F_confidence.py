"""F: dominanceはhonest confidence(失敗を弾くゲート)として使えるか。
blind shift誤差が大きい井(失敗)を dominance が低く出して弾けるか = AUC。
bandpass(HP<48)で dominance の判別力が broadband より上がるか。

これが bandpass の唯一の実用的価値候補: 点推定は不変でも「信頼できるマッチか」の
判定精度が上がれば、honest blend で GR マッチを採用/棄却するゲートに使える。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

rng = np.random.default_rng(42)
BANDS = [("broadband", None, None), ("HP<48ft", 48, None), ("HP<32ft", 32, None), ("BP8-48", 48, 8)]
FAIL_FT = 4.0  # blind shift誤差 > 4ft を「失敗」とする


def auc(score, label):
    """score高=成功(良)とした AUC。label=1が成功。"""
    s = np.asarray(score); y = np.asarray(label)
    m = np.isfinite(s) & np.isfinite(y)
    s, y = s[m], y[m]
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s)+1)
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)


def main():
    fs = _lib.hz_files()
    wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
    print(f"wells: {len(wells)}")

    out = {}
    for lab, lo, hi in BANDS:
        sh_err, doms, bests = [], [], []
        for d in wells:
            h = _match.bandpass(d["h"], lo, hi); tw = _match.bandpass(d["tw"], lo, hi)
            sh, c = _match.match_curve(h, tw)
            e, dm, bst = _match.dominance(sh, c)
            sh_err.append(e); doms.append(dm); bests.append(bst)
        sh_err = np.array(sh_err); doms = np.array(doms); bests = np.array(bests)
        success = (sh_err <= FAIL_FT).astype(int)
        # dominance と best-corr の失敗判別 AUC
        a_dom = auc(doms, success)
        a_best = auc(bests, success)
        out[lab] = dict(auc_dom=float(a_dom), auc_best=float(a_best),
                        n_fail=int((success == 0).sum()),
                        dom_succ=float(np.nanmedian(doms[success == 1])),
                        dom_fail=float(np.nanmedian(doms[success == 0])) if (success==0).any() else np.nan)
        print(f"[{lab:10s}] fails={out[lab]['n_fail']:3d}/{len(wells)} | "
              f"AUC(dominance→成功判別)={a_dom:.3f} AUC(best-corr)={a_best:.3f} | "
              f"dom 成功{out[lab]['dom_succ']:.2f}/失敗{out[lab]['dom_fail']:.2f}")

    # 図: band別 confidence AUC
    labs = list(out.keys())
    ad = [out[l]["auc_dom"] for l in labs]
    ab = [out[l]["auc_best"] for l in labs]
    xx = np.arange(len(labs)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(xx - w/2, ad, w, label="dominance を信頼度に", color="C0")
    ax.bar(xx + w/2, ab, w, label="best-corr を信頼度に", color="C1")
    ax.axhline(0.5, color="gray", ls=":", label="ランダム(0.5)")
    ax.set_xticks(xx); ax.set_xticklabels(labs)
    ax.set_ylabel(f"AUC: blind失敗(>{FAIL_FT}ft)を弾く判別力")
    ax.set_title("honest confidence ゲートとしての価値\nbandpassでマッチ信頼度の判別が上がるか")
    ax.set_ylim(0.4, 1.0); ax.legend()
    plt.tight_layout()
    plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_F_confidence.png", dpi=110)
    with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_F_confidence.json", "w") as f:
        json.dump(out, f)
    print("saved bandpass_F_confidence.png")


if __name__ == "__main__":
    main()
