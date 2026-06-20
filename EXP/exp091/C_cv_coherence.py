"""C: CV(井をtrain/test半分割で帯域選択→検証) + 物理機序(コヒーレンス).
1) 半分割CV: train半分で「artifact補正net dominance最大」の帯域を選び, test半分で再測。過学習せず効くか。
2) coherence: h↔twの真整列コヒーレンスを帯域別に平均し, 効く帯域=高コヒーレンス帯域か検証。
"""
import sys, json
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091")
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import _lib, _match

SEED = 20260619
N_SURR = 3
MAX_SHIFT = 40
BANDS = [
    ("broadband", None, None),
    ("LP>4", None, 4),
    ("HP<8", 8, None),
    ("HP<12", 12, None),
    ("HP<16", 16, None),
    ("HP<24", 24, None),
    ("HP<32", 32, None),
    ("BP8-24", 24, 8),
    ("BP12-36", 36, 12),
]


def eval_band(wells, lo, hi, rng):
    rdoms, hits, sdoms = [], [], []
    for d in wells:
        hb = _match.bandpass(d["h"], lo, hi)
        tb = _match.bandpass(d["tw"], lo, hi)
        sh, c = _match.match_curve(hb, tb, max_shift=MAX_SHIFT)
        e, dom, best = _match.dominance(sh, c)
        if np.isnan(dom):
            continue
        hits.append(1.0 if e <= 2 else 0.0)
        if e <= 2:
            rdoms.append(dom)
        sd = []
        for _ in range(N_SURR):
            tsur = _match.phase_surrogate(d["tw"], rng)
            tsb = _match.bandpass(tsur, lo, hi)
            ssh, sc = _match.match_curve(hb, tsb, max_shift=MAX_SHIFT)
            _, sdom, _ = _match.dominance(ssh, sc)
            if not np.isnan(sdom):
                sd.append(sdom)
        if sd:
            sdoms.append(np.mean(sd))
    return (np.median(rdoms), np.median(sdoms),
            np.median(rdoms) - np.median(sdoms), np.mean(hits))


def main():
    rng = np.random.default_rng(SEED)
    fs = _lib.hz_files()
    wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
    idx = np.arange(len(wells)); rng.shuffle(idx)
    half = len(idx) // 2
    train = [wells[i] for i in idx[:half]]
    test = [wells[i] for i in idx[half:]]
    print(f"wells {len(wells)}: train {len(train)} / test {len(test)}", flush=True)

    # --- CV: trainで各帯域のnet dom, testで各帯域のnet dom ---
    rows = []
    for name, lo, hi in BANDS:
        tr = eval_band(train, lo, hi, np.random.default_rng(SEED + 1))
        te = eval_band(test, lo, hi, np.random.default_rng(SEED + 2))
        rows.append(dict(band=name, tr_net=tr[2], tr_hit=tr[3], tr_real=tr[0], tr_surr=tr[1],
                         te_net=te[2], te_hit=te[3], te_real=te[0], te_surr=te[1]))
        print(f"{name:<11} train net={tr[2]:+.2f} hit={tr[3]:.0%} | test net={te[2]:+.2f} hit={te[3]:.0%}", flush=True)

    best_tr = max(rows, key=lambda r: r["tr_net"])
    print(f"\ntrainでnet最大の帯域 = {best_tr['band']} (train net {best_tr['tr_net']:+.2f})")
    print(f"  → その帯域のtest net = {best_tr['te_net']:+.2f}, test hit = {best_tr['te_hit']:.0%}")
    bb = next(r for r in rows if r["band"] == "broadband")
    print(f"  broadband test net = {bb['te_net']:+.2f} (差 {best_tr['te_net']-bb['te_net']:+.2f})")

    # --- 物理機序: 帯域別コヒーレンス ---
    cohs = []
    for d in wells:
        f, C = _match.band_coherence(d["h"], d["tw"])
        if len(f):
            cohs.append((f, C))
    # 共通グリッドに補間平均
    fref = np.linspace(0.02, 0.95, 60)  # cycles/ft
    Cm = np.nanmean([np.interp(fref, f, C) for f, C in cohs], axis=0)
    wl = 1.0 / fref  # 波長 ft

    json.dump(rows, open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/C_cv.json", "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(rows)); names = [r["band"] for r in rows]
    ax[0].plot(x, [r["tr_net"] for r in rows], "o-", label="train 純改善")
    ax[0].plot(x, [r["te_net"] for r in rows], "s-", label="test 純改善 (held-out)")
    ax[0].axhline(0, color="gray", lw=0.6)
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=45, ha="right")
    ax[0].set_ylabel("純改善 net dominance (real-surr)")
    ax[0].set_title("半分割CV: 帯域選択は held-out で再現するか")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    ax[1].plot(wl, Cm, "o-", color="C2")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("波長 [ft]"); ax[1].set_ylabel("h↔tw コヒーレンス (真整列, 全井平均)")
    ax[1].set_title("共有地質信号がある波長帯 (機序検証)")
    for w in [8, 16, 24, 32]:
        ax[1].axvline(w, color="gray", ls=":", lw=0.8)
        ax[1].text(w, ax[1].get_ylim()[1]*0.95, f"{w}ft", rotation=90, fontsize=8, va="top")
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/C_cv_coherence.png", dpi=120)
    print("saved C_cv_coherence.png")
    # コヒーレンスのピーク波長
    print(f"コヒーレンス最大波長 ≈ {wl[np.argmax(Cm)]:.0f}ft (C={Cm.max():.2f}), 短波長<8ft平均C={np.nanmean(Cm[wl<8]):.2f}, 長波長>16ft平均C={np.nanmean(Cm[wl>16]):.2f}")


if __name__ == "__main__":
    main()
