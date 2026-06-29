"""exp156 結果の集計・transfer screen・作図。"""
import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def load_results():
    frames = []
    for f in ["results_killgate.csv", "results_deploy.csv"]:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("name", keep="first")
    return df


def per_well_flat():
    """各井の flat persistence rmse と eval 点数。"""
    rows = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "input", "train", "*__horizontal_well.csv"))):
        w = os.path.basename(f).split("__")[0]
        d = pd.read_csv(f, usecols=["TVT", "Z", "X", "Y", "TVT_input"]).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = d.TVT_input.notna().values; ev = ~kn
        if kn.sum() == 0 or ev.sum() == 0:
            continue
        anchor = d.TVT_input.values[np.where(kn)[0][-1]]
        true = d.TVT.values[ev]
        rows[w] = {"flat": float(np.sqrt(np.mean((true - anchor) ** 2))), "nev": int(ev.sum())}
    return pd.DataFrame(rows).T


def transfer_screen(base_col, cand_col, pw, flat, nev):
    """base 比の per-well delta、bulk vs tail、healthy-harm(flat 越え新生)を測る。"""
    common = pw.index
    b = pw[base_col].reindex(common).values
    c = pw[cand_col].reindex(common).values
    nv = nev.reindex(common).values
    fl = flat.reindex(common).values
    sse_b = (b ** 2) * nv; sse_c = (c ** 2) * nv
    dsse = sse_c - sse_b
    pooled_b = np.sqrt(sse_b.sum() / nv.sum()); pooled_c = np.sqrt(sse_c.sum() / nv.sum())
    order = np.argsort(-np.abs(dsse))
    worst5 = order[: max(1, len(order) // 20)]
    frac_tail = dsse[worst5].sum() / (dsse.sum() + 1e-9)
    # healthy-harm: base が flat に勝つ井(健全)が cand で flat に負ける(壊れ)へ転落
    healthy = b < fl
    newly_broken = int(np.sum(healthy & (c > fl)))
    return dict(pooled_base=pooled_b, pooled_cand=pooled_c, d_pooled=pooled_c - pooled_b,
                n_worse=int(np.sum(dsse > 0)), n_better=int(np.sum(dsse < 0)),
                frac_tail_top5pct=float(frac_tail), newly_broken_wells=newly_broken,
                n_healthy=int(healthy.sum()))


def main():
    res = load_results().sort_values("pooled")
    base = res[res.name == "base_augK4a1"].pooled.iloc[0]
    res["delta_vs_base"] = res.pooled - base
    print("=== exp156 全 config (base augK4a1 = %.4f) ===" % base)
    print(res[["name", "mode", "extent", "pooled", "delta_vs_base", "n_own_fired", "wins"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    res.to_csv(os.path.join(HERE, "results_all.csv"), index=False)

    # per-well 突合
    fl = per_well_flat()
    pw_frames = []
    for f in ["perwell_killgate.csv", "perwell_deploy.csv"]:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            pw_frames.append(pd.read_csv(p, index_col=0))
    pw = pd.concat(pw_frames, axis=1)
    pw = pw.loc[:, ~pw.columns.duplicated()]
    flat = fl["flat"]; nev = fl["nev"]

    print("\n=== transfer screen vs base_augK4a1 ===")
    scr_rows = []
    for cand in ["oracle_eAll", "oracle_e300", "anchor_e300", "geomatch_e300", "median_e300"]:
        if cand in pw.columns:
            s = transfer_screen("base_augK4a1", cand, pw, flat, nev)
            scr_rows.append({"cand": cand, **s})
            print(f"{cand:18s} dpooled={s['d_pooled']:+.4f}  worse/better={s['n_worse']}/{s['n_better']}  "
                  f"tail5%share={s['frac_tail_top5pct']:.2f}  newly_broken={s['newly_broken_wells']}/{s['n_healthy']}")
    pd.DataFrame(scr_rows).to_csv(os.path.join(HERE, "transfer_screen.csv"), index=False)

    # ---- 図1: 全 config pooled RMSE ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    r = res.sort_values("pooled")
    colors = ["#2a9d8f" if n in ("base_augK4a1", "parity_distK4") else
              ("#e76f51" if d > 0 else "#264653") for n, d in zip(r.name, r.delta_vs_base)]
    axes[0].barh(r.name, r.pooled, color=colors)
    axes[0].axvline(base, color="k", ls="--", lw=1, label=f"base augK4a1={base:.3f}")
    axes[0].set_xlim(10.4, max(r.pooled.max() * 1.002, 11.5))
    axes[0].set_xlabel("honest 773 pooled RMSE (ft)")
    axes[0].set_title("exp156: 自坑井pre-PSをクリギング制御点に追加\n(右=悪化, 全設定がbase超え=NO-GO)")
    axes[0].invert_yaxis(); axes[0].legend(loc="lower right")
    for y, (n, p) in enumerate(zip(r.name, r.pooled)):
        axes[0].text(p + 0.005, y, f"{p:.3f}", va="center", fontsize=8)

    # ---- 図2: per-well delta (base比) for oracle_eAll & anchor_e300 ----
    for cand, col in [("oracle_eAll", "#e76f51"), ("anchor_e300", "#f4a261")]:
        if cand in pw.columns:
            b = pw["base_augK4a1"]; c = pw[cand]
            common = b.index.intersection(c.index)
            delta = (c.reindex(common) - b.reindex(common)).values
            axes[1].hist(delta, bins=np.linspace(-8, 8, 81), alpha=0.5, label=f"{cand} (median {np.median(delta):+.2f})")
    axes[1].axvline(0, color="k", lw=1)
    axes[1].set_xlabel("per-well ΔRMSE vs base (ft)  [>0=悪化]")
    axes[1].set_ylabel("井数")
    axes[1].set_title("per-well 影響: 悪化側に広く分布(bulk overshoot, thin-tailでない)")
    axes[1].legend()
    plt.tight_layout()
    out = os.path.join(HERE, "exp156_results.png")
    plt.savefig(out, dpi=110)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
