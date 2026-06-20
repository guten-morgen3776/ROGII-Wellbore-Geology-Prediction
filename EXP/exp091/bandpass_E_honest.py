"""E: honest level/offset 推定。oracle真TVTを使わず、blind global-max マッチで
得たΔshift(=TVT offset推定)の誤差を broadband vs best-band(HP<48ft)で比較。

prep_well は真TVTで shift0=正解に整列済。よって blind 推定 = global-max の argmax shift。
真の予測では真TVTが無いが、ここでの「argmax shift の絶対誤差」は
『盲マッチでTVT offset/level をどれだけ正しく当てられるか』のhonest代理指標。
分布(誤差ft)を band別に比較。さらに level(振幅) 推定として、推定shiftでの
h と tw の中央値差(level offset)誤差も見る。

基準: persistence=15.91, 幾何stack=8.258, GR単独天井~13(level回収はGR不可とされる)。
ここで測るのは『マッチ単独のoffset推定誤差』が band で下がるか。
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

BANDS = [("broadband", None, None), ("HP<48ft", 48, None), ("BP8-48", 48, 8)]


def blind_offset_err(d, lo, hi, max_shift=40):
    """blind global-max マッチ。戻り: shift誤差|ft|, level offset誤差|API|。
    真の正解 shift=0, 真の level offset=0(同一TVT軸で整列済)。"""
    h = _match.bandpass(d["h"], lo, hi); tw = _match.bandpass(d["tw"], lo, hi)
    sh, c = _match.match_curve(h, tw, max_shift=max_shift)
    if np.all(np.isnan(c)):
        return np.nan, np.nan
    k = np.nanargmax(c)
    sh_hat = sh[k]
    # level offset: 推定shiftで raw GR(帯域処理前)の中央値差。正解は0(整列済)。
    a = np.roll(d["h"], int(round(sh_hat / 0.5)))
    m = ~np.isnan(a) & ~np.isnan(d["tw"])
    lvl_err = abs(np.nanmedian(a[m] - d["tw"][m])) if m.sum() > 20 else np.nan
    # 同じく broadband(=真TVT, shift0)での level offset を基準にしたいので
    # ここでは「shift誤差由来でlevelがどれだけずれるか」を見る
    return abs(sh_hat), lvl_err


def main():
    fs = _lib.hz_files()
    wells = [d for d in (_match.prep_well(p) for p in fs) if d is not None]
    print(f"wells: {len(wells)}")

    res = {}
    for lab, lo, hi in BANDS:
        sh_errs, lvl_errs = [], []
        for d in wells:
            se, le = blind_offset_err(d, lo, hi)
            sh_errs.append(se); lvl_errs.append(le)
        sh_errs = np.array(sh_errs); lvl_errs = np.array(lvl_errs)
        res[lab] = dict(
            sh_err=sh_errs.tolist(), lvl_err=lvl_errs.tolist(),
            sh_rmse=float(np.sqrt(np.nanmean(sh_errs**2))),
            sh_med=float(np.nanmedian(sh_errs)),
            sh_acc2=float(np.nanmean(sh_errs <= 2)),
            sh_acc4=float(np.nanmean(sh_errs <= 4)),
            lvl_rmse=float(np.sqrt(np.nanmean(lvl_errs**2))),
            lvl_med=float(np.nanmedian(lvl_errs)),
        )
        r = res[lab]
        print(f"[{lab:10s}] blind shift: RMSE={r['sh_rmse']:.2f}ft med={r['sh_med']:.1f} "
              f"±2={r['sh_acc2']:.0%} ±4={r['sh_acc4']:.0%} | level offset err med={r['lvl_med']:.1f}API")

    # 図: blind shift誤差分布(band別) + level offset誤差
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    bins = np.arange(0, 21, 1)
    for lab in res:
        se = np.array(res[lab]["sh_err"])
        ax[0].hist(np.clip(se, 0, 20), bins=bins, histtype="step", lw=2, label=lab,
                   cumulative=True, density=True)
    ax[0].set_xlabel("blind global-max shift誤差 |ft|")
    ax[0].set_ylabel("累積割合")
    ax[0].set_title("honest blind マッチの TVT offset 推定誤差(累積)\n真TVT非使用・global-max のみ")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    labs = list(res.keys())
    rmse = [res[l]["sh_rmse"] for l in labs]
    acc2 = [res[l]["sh_acc2"] for l in labs]
    xx = np.arange(len(labs)); w = 0.4
    ax2 = ax[1]; ax2b = ax2.twinx()
    b1 = ax2.bar(xx - w/2, rmse, w, color="C3", label="shift RMSE[ft]")
    b2 = ax2b.bar(xx + w/2, acc2, w, color="C2", label="±2ft率")
    ax2.set_xticks(xx); ax2.set_xticklabels(labs, rotation=20, ha="right")
    ax2.set_ylabel("blind shift RMSE [ft]", color="C3")
    ax2b.set_ylabel("blind ±2ft 正解率", color="C2")
    ax2.set_title("honest blind offset 推定: band比較")
    lns = [b1, b2]; ax2.legend(lns, [l.get_label() for l in lns], loc="upper right")
    plt.tight_layout()
    plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_E_honest.png", dpi=110)

    with open("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp091/bandpass_E_honest.json", "w") as f:
        json.dump(res, f)
    print("saved bandpass_E_honest.png")


if __name__ == "__main__":
    main()
