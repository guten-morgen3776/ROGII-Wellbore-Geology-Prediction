"""
exp208 probe — A(emission localization 感度, λ-sweep) + C(offset 転移).
dynamics 抜きの proxy。実PFの決定的検証は pf_ab.py。

per-well offset 定義:
  Δ_eval  = median(gr_v_eval − typewell_GR(true_TVT_eval))   [オラクル・リーク有]
  Δ_known = median(GR_kn − typewell_GR(TVT_kn)) 全既知ラテラル  [exp131 ①, leak-free]
  Δ_heel  = 同上, PS近傍 last K ft のみ                       [leak-free, 局所]

emission localizer(dynamics 抜き proxy):
  各 eval 点で τ∈[lo,hi] グリッド上 cost(τ)=((gr−(tw(τ)+Δ))/gs)² + λ(τ−persist)²
  の argmin を予測 TVT とする。λ=persistence prior 強度。offset Δ を
  {0(raw), Δ_eval, Δ_known, Δ_heel} で pooled RMSE 比較 → localization headroom(上界)。
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp160"))
from pf_common import prep_well, list_train_wells, load_well, train_dir  # noqa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = 0.5


def incl_deg(df):
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))


def heel_off(kn, tw_tvt, tw_gr, ft):
    mdmax = kn.MD.max()
    sel = kn[kn.MD.values >= mdmax - ft]
    if len(sel) < 10:
        return np.nan
    return float(np.median(sel.GR.values - np.interp(sel.TVT_input.values, tw_tvt, tw_gr)))


LAMBDAS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def localize_pooled(preps, offkey_list):
    """各λ・各offset種で pooled RMSE を返す。offkey_list=list of (name, per-well Δ dict)."""
    # accumulate sse per (lambda, offname)
    sse = {(lm, nm): 0.0 for lm in LAMBDAS for nm, _ in offkey_list}
    ntot = 0
    for wid, S in preps.items():
        tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
        gr_v, true, z_v = S["gr_v"], S["true"], S["z_v"]
        gs, persist = S["gs"], S["last_tvt"]
        lo, hi = S["lo"], S["hi"]
        grid = np.arange(lo, hi + STEP, STEP)
        tw_on_grid = np.interp(grid, tw_tvt, tw_gr)          # (G,)
        prior = (grid - persist) ** 2                         # (G,)
        ntot += len(true)
        for nm, offd in offkey_list:
            Δ = offd.get(wid, np.nan)
            if not np.isfinite(Δ):
                Δ = 0.0
            emis = ((gr_v[:, None] - (tw_on_grid[None, :] + Δ)) / gs) ** 2   # (n,G)
            for lm in LAMBDAS:
                cost = emis + lm * prior[None, :]
                pred = grid[np.argmin(cost, axis=1)]
                sse[(lm, nm)] += float(np.sum((true - pred) ** 2))
    out = {}
    for (lm, nm), s in sse.items():
        out[(lm, nm)] = np.sqrt(s / ntot)
    return out, ntot


def main():
    wells = list_train_wells()
    rows = []
    preps = {}
    for wid in wells:
        S = prep_well(wid)
        if S is None or S["true"] is None:
            continue
        tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
        d_eval = float(np.median(S["gr_v"] - np.interp(S["true"], tw_tvt, tw_gr)))
        hw, _ = load_well(wid, train_dir())
        hw["incl"] = incl_deg(hw)
        kn = hw[(hw.incl.values >= 85) & hw.TVT_input.notna() & hw.GR.notna()]
        if len(kn) < 20:
            continue
        d_known = float(np.median(kn.GR.values - np.interp(kn.TVT_input.values, tw_tvt, tw_gr)))
        rows.append(dict(
            wid=wid, n=len(S["true"]), d_eval=d_eval, d_known=d_known,
            d_h150=heel_off(kn, tw_tvt, tw_gr, 150),
            d_h300=heel_off(kn, tw_tvt, tw_gr, 300),
            d_h600=heel_off(kn, tw_tvt, tw_gr, 600),
        ))
        preps[wid] = S
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(HERE, "offsets.csv"), index=False)

    print("=== exp208 C: offset 転移 (n=%d wells) ===" % len(P))
    print("|Δ| median:  eval %.2f  known %.2f  heel300 %.2f API" %
          (P.d_eval.abs().median(), P.d_known.abs().median(), P.d_h300.abs().median()))
    for col in ["d_known", "d_h150", "d_h300", "d_h600"]:
        m = np.isfinite(P[col]) & np.isfinite(P.d_eval)
        c = np.corrcoef(P[col][m], P.d_eval[m])[0, 1]
        print("  corr(%-8s, Δ_eval) = %+.3f   (n=%d)" % (col, c, m.sum()))

    # emission localizer headroom
    offlist = [
        ("raw", {}),
        ("+Δ_eval(oracle)", dict(zip(P.wid, P.d_eval))),
        ("+Δ_known", dict(zip(P.wid, P.d_known))),
        ("+Δ_heel300", dict(zip(P.wid, P.d_h300))),
    ]
    res, ntot = localize_pooled(preps, offlist)
    print("\n=== exp208 A: emission-MAP localizer pooled RMSE (dynamics 抜き, n_pts=%d) ===" % ntot)
    hdr = "λ".ljust(7) + "".join(nm.ljust(18) for nm, _ in offlist)
    print(hdr)
    for lm in LAMBDAS:
        line = ("%.3f" % lm).ljust(7)
        base = res[(lm, "raw")]
        for nm, _ in offlist:
            v = res[(lm, nm)]
            line += ("%.3f(%+.2f)" % (v, v - base)).ljust(18)
        print(line)

    json.dump({"n_wells": len(P), "n_pts": ntot,
               "corr_known": float(np.corrcoef(P.d_known, P.d_eval)[0, 1]),
               "res": {f"{lm}|{nm}": float(res[(lm, nm)]) for lm in LAMBDAS for nm, _ in offlist}},
              open(os.path.join(HERE, "probe.json"), "w"), indent=2)

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for col, lab in [("d_known", "Δ_known (全既知ラテラル)"), ("d_h300", "Δ_heel300 (PS近傍)")]:
        m = np.isfinite(P[col]) & np.isfinite(P.d_eval)
        ax[0].scatter(P[col][m], P.d_eval[m], s=8, alpha=0.4, label=lab)
    ax[0].axline((0, 0), slope=1, color="k", lw=0.6, ls="--")
    ax[0].set_xlabel("推定 offset (leak-free) [API]"); ax[0].set_ylabel("真 offset Δ_eval [API]")
    ax[0].set_title("C: offset 転移（対角=完全転移）"); ax[0].legend(); ax[0].grid(alpha=0.3)
    for nm, _ in offlist:
        ax[1].plot(LAMBDAS, [res[(lm, nm)] for lm in LAMBDAS], marker="o", label=nm)
    ax[1].set_xscale("symlog", linthresh=1e-3)
    ax[1].set_xlabel("λ (persistence prior 強度)"); ax[1].set_ylabel("pooled RMSE [ft]")
    ax[1].set_title("A: emission-MAP localizer（offset注入の効果）"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "probe.png"), dpi=120)
    print("\nsaved offsets.csv / probe.json / probe.png")


if __name__ == "__main__":
    main()
