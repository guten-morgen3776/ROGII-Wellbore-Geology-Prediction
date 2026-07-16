#!/usr/bin/env python3
"""exp242: full249(yiyu) OOF と 我々の既存アームの「誤差相関」を測る。

問い: full249 は我々の手法(特に CatBoost)と脱相関しているか? = blend 価値があるか。
yiyu 自身の §2.9 監査では、彼の候補は full249 と ρ0.92-0.98 で「独立でない」。
我々の CB/PF/WARP/CNN は別アーキなので脱相関している可能性がある(=merge の芽)。

出力:
- err_corr_matrix.csv (per-point / per-well level, Pearson & Spearman)
- blend_gain.csv (full249 を足す/差し替える最適 convex blend の pooled RMSE)
- 図: 誤差相関ヒートマップ, full249 vs cb 誤差散布, blend weight
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    import matplotlib.font_manager as fm
    for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
               "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
        if Path(_p).exists():
            fm.fontManager.addfont(_p); plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name(); break

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "EXP" / "exp242" / "artifacts" / "full"
FIG = REPO / "EXP" / "exp242"


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def load_arms():
    """canonical 順で {arm: drift-pred} と target/well を返す。全て well 一致を assert。"""
    z178 = np.load(REPO / "EXP/exp178/arms178.npz", allow_pickle=True)
    well = z178["well"].astype(str)
    target = z178["target"].astype(np.float64)
    N = len(well)

    def chk(w, name):
        assert np.array_equal(w.astype(str), well), f"{name} well 順が canonical と不一致"

    arms = {}
    # full249 (今回移植)
    zf = np.load(ART / "oof_full249.npz", allow_pickle=True)
    chk(zf["well"], "full249")
    arms["full249"] = zf["oof"].astype(np.float64)

    # cb (exp218 CatBoost, LB8.011)
    arms["cb"] = np.load(REPO / "EXP/exp218/oof_cb__aug_top50.npz")["d_sub1"].astype(np.float64)

    # pf winner211 (exp211/213)
    zpf = np.load(REPO / "EXP/exp213/oof_pf_arms.npz", allow_pickle=True)
    chk(zpf["well"], "pf")
    arms["pf"] = zpf["winner211"].astype(np.float64)
    arms["uk"] = zpf["uk"].astype(np.float64)
    arms["selector_decorr"] = zpf["selector_decorr"].astype(np.float64)

    # cseg (exp219/222)
    zc = np.load(REPO / "EXP/exp222/oof_cseg.npz")
    chk(zc["well"], "cseg")
    arms["cseg"] = zc["cseg"].astype(np.float64)

    # geo (exp233/234 幾何アーム M2 / M3, blend の主要アーム)。drift 空間そのまま
    zg = np.load(REPO / "EXP/exp234/oof_m3.npz", allow_pickle=True)
    chk(zg["well"], "geo")
    arms["geoM2"] = zg["m2_d"].astype(np.float64)
    arms["geoM3"] = zg["m3_d"].astype(np.float64)

    # cnn (exp176 U2Net refined31)
    arms["cnn"] = z178["cnn"].astype(np.float64)

    # warp (exp207 raw): delta = (pred - true) + target
    zw = np.load(REPO / "EXP/exp207/oof_raw.npz", allow_pickle=True)
    w207 = np.repeat(zw["wid"].astype(str), zw["n"])
    chk(w207, "warp")
    arms["warp"] = (zw["pred"].astype(np.float64) - zw["true"].astype(np.float64)) + target

    # hmm (exp223/224, blend の主要アーム): delta = (pred - true) + target
    zh = np.load(REPO / "EXP/exp223/cv773_hmm.npz", allow_pickle=True)
    wh = np.repeat(zh["wid"].astype(str), zh["n"])
    chk(wh, "hmm")
    arms["hmm"] = (zh["hmm"].astype(np.float64) - zh["true"].astype(np.float64)) + target

    # pers (flat)
    arms["pers"] = np.zeros(N, np.float64)

    return well, target, arms


def main():
    well, target, arms = load_arms()
    names = list(arms.keys())
    N = len(target)
    print(f"N={N:,} wells={len(np.unique(well))} arms={names}", flush=True)

    # standalone pooled RMSE
    print("\n=== standalone pooled RMSE (drift 空間) ===")
    for k in names:
        print(f"  {k:16s} {rmse(arms[k], target):7.4f}")

    # per-point residual
    err = {k: arms[k] - target for k in names}
    # per-well level residual
    dfw = pd.DataFrame({"well": well, **{f"p_{k}": arms[k] for k in names}, "t": target})
    gm = dfw.groupby("well", sort=False).mean()
    lvl_err = {k: (gm[f"p_{k}"] - gm["t"]).to_numpy() for k in names}

    def corr_mat(vecs, method):
        M = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if method == "pearson":
                    M[i, j] = np.corrcoef(vecs[a], vecs[b])[0, 1]
                else:
                    M[i, j] = spearmanr(vecs[a], vecs[b]).statistic
        return pd.DataFrame(M, index=names, columns=names)

    pp_p = corr_mat(err, "pearson")
    lv_p = corr_mat(lvl_err, "pearson")
    print("\n=== per-point 誤差 Pearson corr (vs full249) ===")
    print(pp_p["full249"].round(3).to_string())
    print("\n=== per-well LEVEL 誤差 Pearson corr (vs full249) ===")
    print(lv_p["full249"].round(3).to_string())

    pp_p.to_csv(ART / "errcorr_perpoint_pearson.csv")
    lv_p.to_csv(ART / "errcorr_level_pearson.csv")
    corr_mat(err, "spearman").to_csv(ART / "errcorr_perpoint_spearman.csv")

    # --- blend gain: full249 を我々の best 単体(cb) と 2-arm convex blend ---
    def blend_cv(a, b, target, steps=101):
        ws = np.linspace(0, 1, steps)
        rs = [rmse(w * arms[a] + (1 - w) * arms[b], target) for w in ws]
        k = int(np.argmin(rs))
        return ws[k], rs[k], rmse(arms[a], target), rmse(arms[b], target)

    print("\n=== 2-arm convex blend gain ===")
    rows = []
    for pair in [("full249", "cb"), ("full249", "pf"), ("full249", "warp"),
                 ("full249", "cnn"), ("full249", "hmm"), ("cb", "pf"),
                 ("cb", "warp"), ("cb", "hmm")]:
        w, best, ra, rb = blend_cv(*pair, target)
        base = min(ra, rb)
        rows.append({"pair": "+".join(pair), "w_first": round(w, 3),
                     "blend_rmse": round(best, 4), "best_single": round(base, 4),
                     "gain": round(best - base, 4)})
        print(f"  {pair[0]:8s}+{pair[1]:8s}: w={w:.2f} blend={best:.4f} "
              f"single={base:.4f} gain={best-base:+.4f}")
    pd.DataFrame(rows).to_csv(ART / "blend_gain.csv", index=False)

    # ---------------- figures ----------------
    plt.figure(figsize=(8, 6.5))
    im = plt.imshow(pp_p.values, vmin=0, vmax=1, cmap="RdYlGn_r")
    plt.colorbar(im, label="per-point 誤差 Pearson 相関")
    plt.xticks(range(len(names)), names, rotation=45, ha="right")
    plt.yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            plt.text(j, i, f"{pp_p.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
    plt.title("exp242: アーム間 誤差相関 (per-point)\nfull249(yiyu) vs 我々の手法")
    plt.tight_layout(); plt.savefig(FIG / "exp242_errcorr_perpoint.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 6.5))
    im = plt.imshow(lv_p.values, vmin=0, vmax=1, cmap="RdYlGn_r")
    plt.colorbar(im, label="per-well LEVEL 誤差 Pearson 相関")
    plt.xticks(range(len(names)), names, rotation=45, ha="right")
    plt.yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            plt.text(j, i, f"{lv_p.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
    plt.title("exp242: アーム間 誤差相関 (per-well LEVEL)\n※levelが律速。低いほどblend価値大")
    plt.tight_layout(); plt.savefig(FIG / "exp242_errcorr_level.png", dpi=130); plt.close()

    # full249 vs cb per-well level error scatter
    plt.figure(figsize=(6.5, 6.5))
    plt.scatter(lvl_err["cb"], lvl_err["full249"], s=4, alpha=0.3)
    lim = max(np.abs(lvl_err["cb"]).max(), np.abs(lvl_err["full249"]).max())
    plt.plot([-lim, lim], [-lim, lim], "r--", lw=1)
    plt.xlabel("cb (exp218 CatBoost) per-well level 誤差 [ft]")
    plt.ylabel("full249 (yiyu) per-well level 誤差 [ft]")
    r = np.corrcoef(lvl_err["cb"], lvl_err["full249"])[0, 1]
    plt.title(f"exp242: full249 vs CatBoost 井別level誤差\nPearson r={r:.3f}")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(FIG / "exp242_full249_vs_cb_level.png", dpi=130); plt.close()

    print(f"\nsaved csv + 3 figs to {FIG}", flush=True)


if __name__ == "__main__":
    main()
