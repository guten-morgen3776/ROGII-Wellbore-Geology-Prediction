"""
exp101 PROBE 1 — eval-zone regime of pos/Z/TVT changes (FULL 773 wells).

Mirrors exp050 (GR<->TVT) but for the PF state variable pos = TVT + Z.
We characterize, IN THE EVAL ZONE ONLY (TVT_input is NaN), how the bit moves:
  dpos = pos[MD+W] - pos[MD]     (change of structural-datum elevation, the slow PF state)
  dZ   = Z[MD+W]   - Z[MD]       (known bit-elevation change = steering)
  dTVT = TVT[MD+W] - TVT[MD]     (stratigraphic change = the PREDICT TARGET residual)
Identity: pos = TVT + Z  =>  dpos = dTVT + dZ.

Window endpoints: BOTH must be eval-zone rows (TVT_input NaN). MD is 1ft spacing,
so an index shift of W = a W-ft window.

For W in {4,8,16,32,64} ft, pool across all 773 wells and report:
  median & std of |dpos|, |dZ|, |dTVT|
  corr(dpos, dZ)
  fraction of points with |dTVT| < |dpos|
Plus signed-change stats and a per-W scaling view to see whether cumulative
pos-dip (dpos growing with W) eventually dominates dZ.
"""

import os
import glob
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(ROOT, "input", "train")
OUT_DIR = HERE

WINDOWS = [4, 8, 16, 32, 64]


def load_well(sid):
    hp = os.path.join(DATA_DIR, f"{sid}__horizontal_well.csv")
    if not os.path.exists(hp):
        return None
    h = pd.read_csv(hp)
    md = h["MD"].values.astype(float)
    Z = h["Z"].values.astype(float)
    tvt = h["TVT"].values.astype(float)          # TRUE TVT (known everywhere in train)
    tvt_input = h["TVT_input"].values.astype(float)
    eval_mask = ~np.isfinite(tvt_input)          # eval zone = TVT_input is NaN
    pos = tvt + Z                                # structural-datum elevation
    return dict(sid=sid, md=md, Z=Z, tvt=tvt, pos=pos, eval_mask=eval_mask)


def windowed_eval(w, W):
    """W-ft windowed diffs where BOTH endpoints are eval-zone rows.
    MD is 1ft-spaced & contiguous, so index shift W == W ft."""
    md = w["md"]
    n = len(md)
    if n <= W:
        return None
    # guard against any (rare) non-contiguous MD: require exact W-ft separation
    sep = md[W:] - md[:-W]
    em = w["eval_mask"]
    ok = em[W:] & em[:-W] & (np.abs(sep - W) < 1e-6)
    if ok.sum() == 0:
        return None
    dpos = (w["pos"][W:] - w["pos"][:-W])[ok]
    dZ = (w["Z"][W:] - w["Z"][:-W])[ok]
    dtvt = (w["tvt"][W:] - w["tvt"][:-W])[ok]
    return dict(dpos=dpos, dZ=dZ, dtvt=dtvt)


def load_all():
    sids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))
    wells = []
    for i, sid in enumerate(sids):
        w = load_well(sid)
        if w is not None:
            wells.append(w)
        if (i + 1) % 200 == 0:
            print(f"  loaded {i+1}/{len(sids)}")
    print(f"loaded {len(wells)} wells")
    return wells


def main():
    print("=== exp101 PROBE 1: eval-zone regime (pos/Z/TVT) full 773 ===")
    wells = load_all()

    rows = []
    pooled = {}
    for W in WINDOWS:
        parts = [windowed_eval(w, W) for w in wells]
        parts = [p for p in parts if p is not None]
        dpos = np.concatenate([p["dpos"] for p in parts])
        dZ = np.concatenate([p["dZ"] for p in parts])
        dtvt = np.concatenate([p["dtvt"] for p in parts])
        n_wells_used = len(parts)
        pooled[W] = (dpos, dZ, dtvt)

        adpos, adZ, adtvt = np.abs(dpos), np.abs(dZ), np.abs(dtvt)
        rec = dict(
            W=W,
            n_points=len(dpos),
            n_wells=n_wells_used,
            # medians of magnitudes
            med_abs_dpos=float(np.median(adpos)),
            med_abs_dZ=float(np.median(adZ)),
            med_abs_dtvt=float(np.median(adtvt)),
            # std of signed changes
            std_dpos=float(np.std(dpos)),
            std_dZ=float(np.std(dZ)),
            std_dtvt=float(np.std(dtvt)),
            # std of magnitudes (matches the "median & std of |.|" request literally)
            std_abs_dpos=float(np.std(adpos)),
            std_abs_dZ=float(np.std(adZ)),
            std_abs_dtvt=float(np.std(adtvt)),
            corr_dpos_dZ=float(np.corrcoef(dpos, dZ)[0, 1]),
            corr_dpos_dtvt=float(np.corrcoef(dpos, dtvt)[0, 1]),
            corr_dZ_dtvt=float(np.corrcoef(dZ, dtvt)[0, 1]),
            frac_abs_dtvt_lt_abs_dpos=float(np.mean(adtvt < adpos)),
            # how much of |dpos| is just the known dZ vs the unknown residual dtvt
            ratio_med_dtvt_over_dpos=float(np.median(adtvt) / (np.median(adpos) + 1e-12)),
            ratio_std_dtvt_over_dpos=float(np.std(dtvt) / (np.std(dpos) + 1e-12)),
            # fraction of pos-change variance explained by known dZ (R^2 of dpos~dZ)
            r2_dpos_from_dZ=float(np.corrcoef(dpos, dZ)[0, 1] ** 2),
        )
        rows.append(rec)
        print(f"  W={W:3d}ft  n={rec['n_points']:>8d}  "
              f"|dpos|med={rec['med_abs_dpos']:.3f} |dZ|med={rec['med_abs_dZ']:.3f} "
              f"|dtvt|med={rec['med_abs_dtvt']:.3f}  "
              f"corr(dpos,dZ)={rec['corr_dpos_dZ']:.3f}  "
              f"frac|dtvt|<|dpos|={rec['frac_abs_dtvt_lt_abs_dpos']:.3f}  "
              f"std_dtvt/std_dpos={rec['ratio_std_dtvt_over_dpos']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "probe1_metrics.csv"), index=False)
    print("\nwrote probe1_metrics.csv")

    # ---- figure ----
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    # (a) median magnitudes vs W
    ax[0, 0].plot(df.W, df.med_abs_dpos, "o-", label="|dpos| med", color="#1f77b4")
    ax[0, 0].plot(df.W, df.med_abs_dZ, "s-", label="|dZ| med (既知)", color="#2ca02c")
    ax[0, 0].plot(df.W, df.med_abs_dtvt, "^-", label="|dTVT| med (=残差/予測対象)", color="#d62728")
    ax[0, 0].set_xscale("log"); ax[0, 0].set_yscale("log")
    ax[0, 0].set_xlabel("窓 W [ft] (log)"); ax[0, 0].set_ylabel("変化量の中央値 [ft] (log)")
    ax[0, 0].set_title("eval zone: |dpos|≈|dZ| >> |dTVT| (全スケール)")
    ax[0, 0].legend(fontsize=9); ax[0, 0].grid(alpha=0.3, which="both")

    # (b) std (signed) vs W
    ax[0, 1].plot(df.W, df.std_dpos, "o-", label="std(dpos)", color="#1f77b4")
    ax[0, 1].plot(df.W, df.std_dZ, "s-", label="std(dZ)", color="#2ca02c")
    ax[0, 1].plot(df.W, df.std_dtvt, "^-", label="std(dTVT)", color="#d62728")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_yscale("log")
    ax[0, 1].set_xlabel("窓 W [ft] (log)"); ax[0, 1].set_ylabel("符号付き変化の std [ft] (log)")
    ax[0, 1].set_title("std スケーリング: dpos は dZ に張り付き、dTVT は緩成長")
    ax[0, 1].legend(fontsize=9); ax[0, 1].grid(alpha=0.3, which="both")

    # (c) corr(dpos,dZ) and frac|dtvt|<|dpos| vs W
    ax[1, 0].plot(df.W, df.corr_dpos_dZ, "o-", color="#1f77b4", label="corr(dpos,dZ)")
    ax[1, 0].plot(df.W, df.frac_abs_dtvt_lt_abs_dpos, "s-", color="#ff7f0e",
                  label="frac |dTVT|<|dpos|")
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_xlabel("窓 W [ft] (log)"); ax[1, 0].set_ylabel("値")
    ax[1, 0].set_ylim(0, 1.02)
    ax[1, 0].set_title("dpos は dZ と強相関 / dpos は dZ が大半 ⇒ GR(dip)はsteeringが支配")
    ax[1, 0].legend(fontsize=9); ax[1, 0].grid(alpha=0.3)

    # (d) ratio std_dtvt/std_dpos: does cumulative pos-dip overtake dZ at large W?
    ax[1, 1].plot(df.W, df.ratio_std_dtvt_over_dpos, "o-", color="#d62728",
                  label="std(dTVT)/std(dpos)")
    ax[1, 1].plot(df.W, df.std_dtvt / (df.std_dZ + 1e-12), "^-", color="#9467bd",
                  label="std(dTVT)/std(dZ)")
    ax[1, 1].axhline(1.0, color="k", ls=":", lw=1)
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_xlabel("窓 W [ft] (log)"); ax[1, 1].set_ylabel("比")
    ax[1, 1].set_title("残差(dTVT)/全変化(dpos): 大スケールで残差比は増えるか?")
    ax[1, 1].legend(fontsize=9); ax[1, 1].grid(alpha=0.3)

    fig.suptitle("exp101 PROBE 1: eval zone では bit は dip を追従 (dpos≈dZ), "
                 "dTVT は小残差 — スケール依存 (full 773)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(OUT_DIR, "probe1_evalzone_regime.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}")

    return df


if __name__ == "__main__":
    main()
