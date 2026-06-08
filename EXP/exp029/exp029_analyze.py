"""
exp029 — 分析: (Part1)内挿/外挿で精度がどれだけ変わるか (Part2)外挿程度→最適K + 適応K honest holdout

入力: exp029_well.pkl (per-K rmse + 外挿指標), exp029_point.npz (per-point h/誤差, K=3&5)
出力: exp029_report.txt + fig1_accuracy_vs_extrap.png + fig2_optimalK_by_extrap.png
実行: EXP/exp008/.venv/bin/python EXP/exp029/exp029_analyze.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
KGRID = [3, 4, 5, 6, 8, 10, 12, 16, 20, 30]
OUT = []
def say(s=""):
    print(s); OUT.append(str(s))


def pooled(rmse_arr, n, mask=None):
    r = rmse_arr if mask is None else rmse_arr[mask]
    nn = n if mask is None else n[mask]
    return float(np.sqrt(np.sum(r ** 2 * nn) / nn.sum()))


def main():
    well = pd.read_pickle(HERE / "exp029_well.pkl")
    P = np.load(HERE / "exp029_point.npz", allow_pickle=True)
    n = well["n"].values
    say("=" * 90)
    say("exp029 — 内挿/外挿と精度、外挿程度→最適K")
    say(f"wells={len(well)}  eval_points={len(P['h_3'])}  flat pooled="
        f"{pooled(well['flat'].values, n):.4f}(期待15.9099)")
    say("=" * 90)

    # ============================================================ Part 1
    say("\n【Part1】精度 vs 外挿距離(符号付き凸包距離 h: h<0内挿/h>0外挿)。per-eval-point, 全点")
    bins = np.array([-1e9, -2000, -1000, -500, -200, 0, 200, 500, 1000, 2000, 1e9])
    labels = ["内挿<-2000", "-2000:-1000", "-1000:-500", "-500:-200", "-200:0(境界内)",
              "0:200(境界外)", "200:500", "500:1000", "1000:2000", "外挿>2000"]
    for k in (3, 5):
        h = P[f"h_{k}"]; ar = P[f"ae_raw_{k}"]; af = P[f"ae_fin_{k}"]; al = P[f"ae_flat_{k}"]
        say(f"\n  -- K={k} --")
        say(f"  {'h帯(ft)':16} {'点数':>9} {'MAE_rawuk':>9} {'MAE_final':>9} {'MAE_flat':>9} "
            f"{'raw/flat':>8} {'fin/flat':>8}")
        idx = np.digitize(h, bins) - 1
        for b in range(len(labels)):
            m = idx == b
            if m.sum() == 0:
                continue
            mr, mf, ml = ar[m].mean(), af[m].mean(), al[m].mean()
            say(f"  {labels[b]:16} {int(m.sum()):>9} {mr:>9.2f} {mf:>9.2f} {ml:>9.2f} "
                f"{mr/ml:>8.2f} {mf/ml:>8.2f}")
        frac_ex = float(np.mean(h > 0))
        say(f"  → 外挿点(h>0)割合={frac_ex*100:.1f}%。"
            f"内挿(h<-500) MAE_final={af[h<-500].mean():.2f} vs 外挿(h>500) MAE_final={af[h>500].mean():.2f} "
            f"(×{af[h>500].mean()/af[h<-500].mean():.1f})")

    # ============================================================ Part 2
    say("\n【Part2】外挿の程度別の最適K(per-well, frac_extrap3=K=3でeval点が外挿の割合で層別)")
    fe = well["frac_extrap3"].values
    strata = [("完全内挿 fe=0", fe == 0),
              ("微 0<fe≤.1", (fe > 0) & (fe <= 0.1)),
              ("小 .1<fe≤.3", (fe > 0.1) & (fe <= 0.3)),
              ("中 .3<fe≤.6", (fe > 0.3) & (fe <= 0.6)),
              ("大 fe>.6", fe > 0.6)]
    say(f"  {'stratum':14} {'井数':>5} " + " ".join(f"K{k:>2}" for k in KGRID) + "   最適K(final)")
    opt_final = {}
    for name, m in strata:
        if m.sum() == 0:
            continue
        row = [pooled(well[f"final_{k}"].values, n, m) for k in KGRID]
        bestk = KGRID[int(np.argmin(row))]; opt_final[name] = bestk
        say(f"  {name:14} {int(m.sum()):>5} " + " ".join(f"{v:5.1f}" for v in row) + f"   ★K={bestk}")
    say("  (各セル=その層のfinal pooled RMSE; rawuk版↓)")
    say(f"  {'stratum(rawuk)':14} {'井数':>5} " + " ".join(f"K{k:>2}" for k in KGRID) + "   最適K(rawuk)")
    for name, m in strata:
        if m.sum() == 0:
            continue
        row = [pooled(well[f"rawuk_{k}"].values, n, m) for k in KGRID]
        bestk = KGRID[int(np.argmin(row))]
        say(f"  {name:14} {int(m.sum()):>5} " + " ".join(f"{v:5.1f}" for v in row) + f"   ★K={bestk}")

    # ---- 適応K policy の honest holdout ----
    say("\n【Part2b】適応K(層別最適K)の honest typewell-group holdout vs 固定K")
    grp = well["tw_group"].values
    gids = sorted(set(grp[~pd.isna(grp)].tolist())); A = set(gids[::2]); B = set(gids[1::2])
    mA = well["tw_group"].isin(A).values; mB = well["tw_group"].isin(B).values

    def stratum_of(fe_val):
        for i, (_, _) in enumerate(strata):
            pass
        if fe_val == 0: return 0
        if fe_val <= 0.1: return 1
        if fe_val <= 0.3: return 2
        if fe_val <= 0.6: return 3
        return 4

    sidx = np.array([stratum_of(v) for v in fe])
    def adaptive_pooled(train_mask, test_mask, key):
        # train で各層の最適K → test に適用
        bestk = {}
        for s in range(len(strata)):
            ms = train_mask & (sidx == s)
            if ms.sum() == 0:
                bestk[s] = 3; continue
            bestk[s] = KGRID[int(np.argmin([pooled(well[f"{key}_{k}"].values, n, ms) for k in KGRID]))]
        # test 各井に層の best K
        rr = np.array([well[f"{key}_{bestk[sidx[i]]}"].values[i] for i in range(len(well))])
        return pooled(rr, n, test_mask), bestk
    for nm, tr, te in [("A->B", mA, mB), ("B->A", mB, mA)]:
        for key in ("final", "rawuk"):
            ad, bk = adaptive_pooled(tr, te, key)
            k3 = pooled(well[f"{key}_3"].values, n, te); k5 = pooled(well[f"{key}_5"].values, n, te)
            say(f"  {nm} [{key}]: 適応K={ad:.3f}  K=3={k3:.3f}  K=5={k5:.3f}  "
                f"Δ(適応-K5)={ad-k5:+.3f}  選択K={bk}")

    _figs(well, P, n, strata, KGRID)
    (HERE / "exp029_report.txt").write_text("\n".join(OUT), encoding="utf-8")
    say("\n[done] exp029_report.txt, fig1/fig2")


def _figs(well, P, n, strata, KGRID):
    # fig1: accuracy vs hull distance (K=3 vs K=5)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    centers = [-2500, -1500, -750, -350, -100, 100, 350, 750, 1500, 2500]
    bins = np.array([-1e9, -2000, -1000, -500, -200, 0, 200, 500, 1000, 2000, 1e9])
    for k, c in [(3, "tab:blue"), (5, "tab:green")]:
        h = P[f"h_{k}"]; af = P[f"ae_fin_{k}"]; idx = np.digitize(h, bins) - 1
        ys = [af[idx == b].mean() if (idx == b).sum() else np.nan for b in range(10)]
        ax[0].plot(centers, ys, "o-", color=c, label=f"final K={k}")
    h = P["h_3"]; al = P["ae_flat_3"]; idx = np.digitize(h, bins) - 1
    ax[0].plot(centers, [al[idx == b].mean() if (idx == b).sum() else np.nan for b in range(10)],
               "s--", color="gray", label="flat(anchor)")
    ax[0].axvline(0, color="k", lw=0.8, ls=":")
    ax[0].set(title="accuracy vs extrapolation (signed hull dist)",
              xlabel="h: <0 interior | >0 extrapolation (ft)", ylabel="mean |error| (ft)")
    ax[0].legend(); ax[0].grid(alpha=.3)
    # fig2: optimal K by stratum
    for name, m in strata:
        if m.sum() == 0:
            continue
        row = [pooled(well[f"final_{k}"].values, n, m) for k in KGRID]
        ax[1].plot(KGRID, np.array(row) - min(row), "o-", label=f"{name} (n={int(m.sum())})")
    ax[1].set(title="final RMSE vs K by extrapolation stratum (shifted to own min)",
              xlabel="K (neighbors)", ylabel="RMSE - min (ft)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig1_accuracy_vs_extrap.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
