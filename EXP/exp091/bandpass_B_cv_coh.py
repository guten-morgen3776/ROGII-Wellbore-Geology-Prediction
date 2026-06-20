"""B: (1) CV split で best-band を train半で選び test半で検証(過学習チェック)。
   (2) コヒーレンス機序: h↔tw の周波数別コヒーレンスがどの帯域で高いか→best-bandと整合するか。
真/偽分離は artifact-corrected dominance lift で評価。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import _lib, _match
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

SEED = 42
rng = np.random.default_rng(SEED)
N_SURR = 8

BANDS = [
    ("broadband", None, None),
    ("HP<48ft", 48, None),
    ("HP<32ft", 32, None),
    ("HP<24ft", 24, None),
    ("HP<16ft", 16, None),
    ("BP8-48", 48, 8),
    ("BP16-48", 48, 16),
]


def well_metric(d, lo, hi):
    h = _match.bandpass(d["h"], lo, hi); tw = _match.bandpass(d["tw"], lo, hi)
    sh, c = _match.match_curve(h, tw)
    err, dom, _ = _match.dominance(sh, c)
    sd = []
    for _ in range(N_SURR):
        hs = _match.bandpass(_match.phase_surrogate(d["h"], rng), lo, hi)
        _, s, _ = _match.dominance(*_match.match_curve(hs, tw))
        if np.isfinite(s): sd.append(s)
    return err, dom, (np.nanmean(sd) if sd else np.nan)


def main():
    fs = _lib.hz_files()
    wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
    idx = np.arange(len(wells)); rng.shuffle(idx)
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]

    # 各bandの artifact-corrected lift(real-surr dominance) を train/test別に
    res = {}
    for lab, lo, hi in BANDS:
        m = {}
        for split, ids in (("train", tr), ("test", te)):
            errs, doms, sdoms = [], [], []
            for i in ids:
                e, dm, sd = well_metric(wells[i], lo, hi)
                errs.append(e); doms.append(dm); sdoms.append(sd)
            errs, doms, sdoms = map(np.array, (errs, doms, sdoms))
            m[split] = dict(corr_lift=float(np.nanmedian(doms - sdoms)),
                            acc2=float(np.mean(errs <= 2)),
                            dom=float(np.nanmedian(doms)))
        res[lab] = m
        print(f"[{lab:10s}] train lift={m['train']['corr_lift']:+.2f} acc{m['train']['acc2']:.0%} | "
              f"test lift={m['test']['corr_lift']:+.2f} acc{m['test']['acc2']:.0%}")

    # train で best(corr_lift最大かつ acc がbroadband-3pt以内) を選ぶ
    bb_acc = res["broadband"]["train"]["acc2"]
    cand = [(lab, res[lab]["train"]["corr_lift"]) for lab in res
            if res[lab]["train"]["acc2"] >= bb_acc - 0.03]
    best_lab = max(cand, key=lambda t: t[1])[0]
    print(f"\nCV選択(train基準, acc>=broadband-3pt): best-band = {best_lab}")
    print(f"  → test での検証: lift={res[best_lab]['test']['corr_lift']:+.2f} "
          f"(broadband test lift={res['broadband']['test']['corr_lift']:+.2f}), "
          f"acc={res[best_lab]['test']['acc2']:.0%} vs broadband {res['broadband']['test']['acc2']:.0%}")

    # (2) コヒーレンス: 全井平均の周波数別コヒーレンス
    fgrid = np.linspace(0, 1.0, 65)  # cycles/ft
    cohs = []
    for d in wells:
        f, C = _match.band_coherence(d["h"], d["tw"])
        if len(f):
            cohs.append(np.interp(fgrid, f, C))
    cohs = np.array(cohs)
    coh_mean = np.nanmean(cohs, 0)
    wl = np.where(fgrid > 0, 1.0 / np.maximum(fgrid, 1e-9), np.inf)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(fgrid, coh_mean, color="C0")
    ax[0].set_xlabel("周波数 [cycles/ft]"); ax[0].set_ylabel("コヒーレンス(全井平均)")
    ax[0].set_title("h↔typewell 周波数別コヒーレンス(真整列)\n共有地質信号の帯域")
    # 主要bandを波長で陰影
    for lab, lo, hi in [("HP<48ft の通過域", 48, None)]:
        flo = 1.0/lo if lo else fgrid.max()
        ax[0].axvspan(flo, fgrid.max(), alpha=0.12, color="C1", label="HP<48ft 通過(f>0.021)")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    labs = list(res.keys())
    tr_lift = [res[l]["train"]["corr_lift"] for l in labs]
    te_lift = [res[l]["test"]["corr_lift"] for l in labs]
    xx = np.arange(len(labs)); w = 0.4
    ax[1].bar(xx - w/2, tr_lift, w, label="train", color="C0")
    ax[1].bar(xx + w/2, te_lift, w, label="test(検証)", color="C2")
    ax[1].set_xticks(xx); ax[1].set_xticklabels(labs, rotation=40, ha="right")
    ax[1].set_ylabel("artifact補正後 dominance lift\n(real - surrogate, 中央)")
    ax[1].set_title("CV: train で選び test で検証\n(過学習なら test で消える)")
    ax[1].axhline(0, color="gray", ls=":"); ax[1].legend()
    plt.tight_layout()
    plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_B_cv_coh.png", dpi=110)

    out = dict(cv=res, best_lab=best_lab,
               coh_mean=coh_mean.tolist(), fgrid=fgrid.tolist())
    with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_B_cv_coh.json", "w") as f:
        json.dump(out, f)
    print("saved bandpass_B_cv_coh.png")
    # コヒーレンスのピーク帯域報告
    k = np.argmax(coh_mean[1:]) + 1
    print(f"コヒーレンス最大: f={fgrid[k]:.3f} cyc/ft (波長 {wl[k]:.0f}ft), 値={coh_mean[k]:.2f}")
    print(f"f>0.05(波長<20ft)平均コヒーレンス={np.nanmean(coh_mean[fgrid>0.05]):.2f}, "
          f"f<0.05平均={np.nanmean(coh_mean[(fgrid>0)&(fgrid<0.05)]):.2f}")


if __name__ == "__main__":
    main()
