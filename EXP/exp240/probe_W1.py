"""
exp240 W1 — 精度の出所の分解: 展開済み WARP の予測(honest OOF 11.31)を
「幾何駆動 / GR駆動 / ルーラー駆動 / baselineドリフト」に定量分解し、
flat(15.91)を上回る改善のどれだけが GR 駆動か を内部(IG)で測る。

分解の骨格:
  pred_full = last + cumsum(inc_full)
            ≈ last + cumsum(inc_baseline) + cumsum(ig_geom) + cumsum(ig_gr) + cumsum(ig_tw)  (IG completeness)
  4成分 {base, geom, gr, tw} を加法成分とし、value関数 v(S)=SSE_flat - SSE(pred_S)
  (pred_S = last + Σ_{c∈S} cumsum(inc_c)) の Shapley で beat-flat 改善を厳密帰属。
  頑健性: (1)Shapley (2)順次積み上げ (3)leave-one-source-out を併記。

クロス検証: exp214 独立学習2モデル差分(geom-only 14.15 / all_notw 11.57)。
  model-diff GR補正 = P_all_notw - P_geom, geom補正 = P_geom - last。
  IG補正 cumsum(ig_gr)/cumsum(ig_geom) と per-position 相関で裏取り。

  ../exp008/.venv/bin/python probe_W1.py
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
from itertools import combinations
from math import factorial
import numpy as np

HERE = Path(__file__).resolve().parent
N_STEPS = 32
SOURCES = ["base", "geom", "gr", "tw"]   # 4 additive components

# ---------- worker globals ----------
_W = {}


def _init():
    import probe_lib2 as P2
    dev = P2.PL.get_device()
    wells = P2.PL.load_wells()
    assets = P2.PL.load_fold_assets(wells, device=dev)
    pg, tg = P2.load_exp214_ablation("geom")
    pa, ta = P2.load_exp214_ablation("all_notw")
    _W.update(P2=P2, dev=dev, wells={w["wid"]: w for w in wells},
              assets=assets, pg=pg, pa=pa)


def _shapley(sse):
    """sse: dict subset(frozenset)->SSE. value v(S)=SSE_flat - SSE_S. return phi per source."""
    n = len(SOURCES)
    sse_flat = sse[frozenset()]
    def v(S):
        return sse_flat - sse[frozenset(S)]
    phi = {c: 0.0 for c in SOURCES}
    for c in SOURCES:
        others = [s for s in SOURCES if s != c]
        for k in range(len(others) + 1):
            w = factorial(k) * factorial(n - k - 1) / factorial(n)
            for S in combinations(others, k):
                phi[c] += w * (v(list(S) + [c]) - v(list(S)))
    return phi


def _one(wid):
    P2 = _W["P2"]; dev = _W["dev"]
    w = _W["wells"][wid]; a = _W["assets"][w["fold"]]
    ig = P2.grouped_ig_increment(a["model"], w["features"], w["tw_tokens"],
                                 a["norm"], dev, n_steps=N_STEPS)
    last = float(w["last_tvt"]); true = w["target_tvt"].astype(np.float64)
    N = len(true)
    comp = {
        "base": np.cumsum(ig["inc_baseline"]),
        "geom": np.cumsum(ig["ig_geom"]),
        "gr":   np.cumsum(ig["ig_gr"]),
        "tw":   np.cumsum(ig["ig_tw"]),
    }
    # SSE for all 16 subsets
    sse = {}
    for k in range(len(SOURCES) + 1):
        for S in combinations(SOURCES, k):
            pred = last + sum(comp[c] for c in S)
            sse[frozenset(S)] = float(np.sum((pred - true) ** 2))
    sse_flat = sse[frozenset()]
    sse_full = sse[frozenset(SOURCES)]
    # actual full pred (with completeness residual)
    pred_act = last + np.cumsum(ig["inc_full"])
    sse_full_act = float(np.sum((pred_act - true) ** 2))

    phi = _shapley(sse)
    # sequential build-up order base->geom->gr->tw (SSE reduction each stage)
    seq_order = ["base", "geom", "gr", "tw"]
    seq = {}; cur = frozenset()
    prev_sse = sse[cur]
    for c in seq_order:
        cur = cur | {c}
        seq[c] = prev_sse - sse[frozenset(cur)]
        prev_sse = sse[frozenset(cur)]
    # leave-one-source-out marginal (all others present)
    full = frozenset(SOURCES)
    loo = {c: sse[full - {c}] - sse_full for c in SOURCES}

    # cross-validation vs exp214 model-diff
    md_gr = md_geom = None; r_gr = r_geom = np.nan
    cc_gr = cc_geom = None
    if wid in _W["pg"] and wid in _W["pa"]:
        pg = _W["pg"][wid].astype(np.float64); pa = _W["pa"][wid].astype(np.float64)
        if len(pg) == N:
            md_geom = pg - last              # geom-only model delta
            md_gr = pa - pg                  # marginal GR correction (retrained)
            ig_geom_c = comp["geom"]; ig_gr_c = comp["gr"]
            def _pear(x, y):
                if np.std(x) < 1e-9 or np.std(y) < 1e-9:
                    return np.nan
                return float(np.corrcoef(x, y)[0, 1])
            r_gr = _pear(ig_gr_c, md_gr)
            r_geom = _pear(ig_geom_c, md_geom)
            # pooled accumulators + subsample for scatter
            cc_gr = (ig_gr_c, md_gr)
            cc_geom = (ig_geom_c, md_geom)

    tvt_range = float(np.max(true) - np.min(true))
    beat = sse_flat - sse_full
    out = dict(
        wid=wid, fold=int(w["fold"]), n=int(N), last=last, tvt_range=tvt_range,
        sse_flat=sse_flat, sse_full=sse_full, sse_full_act=sse_full_act, beat=beat,
        completeness_rel=float(ig["completeness_rel"]),
        phi=phi, seq=seq, loo=loo,
        r_gr=r_gr, r_geom=r_geom,
    )
    # return subsampled positions for scatter + pooled accumulators
    acc = None
    if cc_gr is not None:
        x1, y1 = cc_gr; x2, y2 = cc_geom
        acc = dict(
            # pooled pearson accumulators (gr)
            gr_sx=float(x1.sum()), gr_sy=float(y1.sum()), gr_sxx=float((x1*x1).sum()),
            gr_syy=float((y1*y1).sum()), gr_sxy=float((x1*y1).sum()), gr_n=int(len(x1)),
            geom_sx=float(x2.sum()), geom_sy=float(y2.sum()), geom_sxx=float((x2*x2).sum()),
            geom_syy=float((y2*y2).sum()), geom_sxy=float((x2*y2).sum()), geom_n=int(len(x2)),
        )
        rng = np.random.RandomState(abs(hash(wid)) % (2**31))
        k = min(15, len(x1))
        sel = rng.choice(len(x1), k, replace=False)
        out["scatter"] = dict(gr_ig=x1[sel].tolist(), gr_md=y1[sel].tolist(),
                              geom_ig=x2[sel].tolist(), geom_md=y2[sel].tolist())
    out["acc"] = acc
    return out


def main():
    import multiprocessing as mp
    t0 = time.time()
    import probe_lib2 as P2
    wells = P2.PL.load_wells()
    wids = [w["wid"] for w in wells]
    flat_expect = 15.9099

    nproc = 6
    with mp.Pool(nproc, initializer=_init) as pool:
        results = pool.map(_one, wids, chunksize=8)
    print(f"[W1] computed {len(results)} wells in {time.time()-t0:.0f}s", flush=True)

    comp_rel = np.array([r["completeness_rel"] for r in results])
    print(f"[W1] completeness_rel: mean={comp_rel.mean():.4f} max={comp_rel.max():.4f} "
          f"(<0.05 target; wells>0.05: {(comp_rel>0.05).sum()})", flush=True)

    # pooled sanity: reconstructed full RMSE, flat
    N_tot = sum(r["n"] for r in results)
    sse_flat_tot = sum(r["sse_flat"] for r in results)
    sse_full_tot = sum(r["sse_full"] for r in results)
    sse_full_act_tot = sum(r["sse_full_act"] for r in results)
    rmse_flat = np.sqrt(sse_flat_tot / N_tot)
    rmse_full_recon = np.sqrt(sse_full_tot / N_tot)
    rmse_full_act = np.sqrt(sse_full_act_tot / N_tot)
    print(f"[W1] flat={rmse_flat:.4f} (expect {flat_expect}) | full_recon={rmse_full_recon:.4f} "
          f"| full_actual={rmse_full_act:.4f} (expect ~11.3089)", flush=True)

    # pooled Shapley shares (additive over wells)
    phi_tot = {c: sum(r["phi"][c] for r in results) for c in SOURCES}
    seq_tot = {c: sum(r["seq"][c] for r in results) for c in SOURCES}
    loo_tot = {c: sum(r["loo"][c] for r in results) for c in SOURCES}
    beat_tot = sse_flat_tot - sse_full_tot   # total beat-flat SSE improvement (recon)
    print(f"\n[W1] === POOLED beat-flat SSE improvement = {beat_tot:.3e} "
          f"(flat {sse_flat_tot:.3e} - full {sse_full_tot:.3e}) ===", flush=True)
    print("  source   Shapley%    Sequential%   LeaveOneOut%", flush=True)
    for c in SOURCES:
        print(f"  {c:6s}  {100*phi_tot[c]/beat_tot:8.2f}   {100*seq_tot[c]/beat_tot:9.2f}   "
              f"{100*loo_tot[c]/beat_tot:9.2f}", flush=True)
    gr_share_shap = 100 * phi_tot["gr"] / beat_tot
    geom_share_shap = 100 * phi_tot["geom"] / beat_tot
    print(f"\n[W1] ★ GR-driven share of beat-flat (Shapley, pooled) = {gr_share_shap:.1f}%", flush=True)
    print(f"[W1] ★ geom-driven share = {geom_share_shap:.1f}%  "
          f"| tw={100*phi_tot['tw']/beat_tot:.1f}%  base={100*phi_tot['base']/beat_tot:.1f}%", flush=True)

    # per-well GR share (only wells that beat flat, improvement>0)
    per_share_gr = []; per_share_geom = []
    for r in results:
        b = r["sse_flat"] - r["sse_full"]
        if b > 1e-6:
            per_share_gr.append(100 * r["phi"]["gr"] / b)
            per_share_geom.append(100 * r["phi"]["geom"] / b)
    per_share_gr = np.array(per_share_gr); per_share_geom = np.array(per_share_geom)
    n_beat = sum(1 for r in results if (r["sse_flat"] - r["sse_full"]) > 0)
    print(f"\n[W1] wells beating flat: {n_beat}/{len(results)}", flush=True)
    print(f"[W1] per-well GR share: median={np.median(per_share_gr):.1f}% "
          f"IQR=[{np.percentile(per_share_gr,25):.1f},{np.percentile(per_share_gr,75):.1f}] "
          f"frac>50%={100*np.mean(per_share_gr>50):.1f}%", flush=True)

    # pooled cross-validation correlation (IG vs model-diff)
    def pooled_r(pref):
        sx=sy=sxx=syy=sxy=0.0; n=0
        for r in results:
            a = r.get("acc")
            if a is None: continue
            sx+=a[f"{pref}_sx"]; sy+=a[f"{pref}_sy"]; sxx+=a[f"{pref}_sxx"]
            syy+=a[f"{pref}_syy"]; sxy+=a[f"{pref}_sxy"]; n+=a[f"{pref}_n"]
        cov = sxy/n - (sx/n)*(sy/n)
        vx = sxx/n - (sx/n)**2; vy = syy/n - (sy/n)**2
        return cov/np.sqrt(vx*vy), n
    r_gr_pool, n_gr = pooled_r("gr")
    r_geom_pool, n_geom = pooled_r("geom")
    rw_gr = np.array([r["r_gr"] for r in results if not np.isnan(r["r_gr"])])
    rw_geom = np.array([r["r_geom"] for r in results if not np.isnan(r["r_geom"])])
    print(f"\n[W1] === cross-validation IG vs exp214 model-diff (per-position) ===", flush=True)
    print(f"[W1] GR   correction: pooled r={r_gr_pool:.3f} (n={n_gr}) | per-well median r={np.median(rw_gr):.3f}", flush=True)
    print(f"[W1] geom correction: pooled r={r_geom_pool:.3f} (n={n_geom}) | per-well median r={np.median(rw_geom):.3f}", flush=True)

    # save results
    res = dict(
        n_steps=N_STEPS, n_wells=len(results), N_tot=N_tot,
        completeness_rel_mean=float(comp_rel.mean()), completeness_rel_max=float(comp_rel.max()),
        rmse_flat=float(rmse_flat), rmse_full_recon=float(rmse_full_recon), rmse_full_actual=float(rmse_full_act),
        beat_flat_sse=float(beat_tot),
        pooled_shapley_pct={c: float(100*phi_tot[c]/beat_tot) for c in SOURCES},
        pooled_sequential_pct={c: float(100*seq_tot[c]/beat_tot) for c in SOURCES},
        pooled_loo_pct={c: float(100*loo_tot[c]/beat_tot) for c in SOURCES},
        pooled_shapley_sse={c: float(phi_tot[c]) for c in SOURCES},
        gr_share_shapley_pct=float(gr_share_shap), geom_share_shapley_pct=float(geom_share_shap),
        n_beat_flat=int(n_beat),
        per_well_gr_share_median=float(np.median(per_share_gr)),
        per_well_gr_share_q25=float(np.percentile(per_share_gr,25)),
        per_well_gr_share_q75=float(np.percentile(per_share_gr,75)),
        per_well_gr_share_frac_gt50=float(np.mean(per_share_gr>50)),
        per_well_geom_share_median=float(np.median(per_share_geom)),
        xval_gr_pooled_r=float(r_gr_pool), xval_geom_pooled_r=float(r_geom_pool),
        xval_gr_perwell_median_r=float(np.median(rw_gr)), xval_geom_perwell_median_r=float(np.median(rw_geom)),
    )
    # per-well arrays for figs
    perwell = dict(
        wid=[r["wid"] for r in results], n=[r["n"] for r in results],
        fold=[r["fold"] for r in results], tvt_range=[r["tvt_range"] for r in results],
        sse_flat=[r["sse_flat"] for r in results], sse_full=[r["sse_full"] for r in results],
        beat=[r["sse_flat"]-r["sse_full"] for r in results],
        phi_gr=[r["phi"]["gr"] for r in results], phi_geom=[r["phi"]["geom"] for r in results],
        phi_tw=[r["phi"]["tw"] for r in results], phi_base=[r["phi"]["base"] for r in results],
        r_gr=[r["r_gr"] for r in results], r_geom=[r["r_geom"] for r in results],
    )
    json.dump(res, open(HERE / "res_W1.json", "w"), indent=2)
    np.savez_compressed(HERE / "res_W1_perwell.npz", **{k: np.array(v, dtype=object) if k=="wid" else np.array(v) for k,v in perwell.items()})
    # scatter data for fig c
    sc = dict(gr_ig=[], gr_md=[], geom_ig=[], geom_md=[])
    for r in results:
        if "scatter" in r:
            for k in sc: sc[k].extend(r["scatter"][k])
    np.savez_compressed(HERE / "res_W1_scatter.npz", **{k: np.array(v) for k,v in sc.items()})
    print("\n[W1] saved res_W1.json / res_W1_perwell.npz / res_W1_scatter.npz", flush=True)

    _make_figs(res, perwell, sc)
    return res


def _make_figs(res, perwell, sc):
    import probe_lib2 as P2
    plt = P2.PL.setup_jp_font()
    import numpy as np
    # (a) stacked/contribution bar
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    methods = ["Shapley", "順次積上げ", "LOO"]
    keys = ["pooled_shapley_pct", "pooled_sequential_pct", "pooled_loo_pct"]
    colors = {"base": "#999999", "geom": "#1f77b4", "gr": "#d62728", "tw": "#2ca02c"}
    labels = {"base": "baselineドリフト", "geom": "幾何駆動", "gr": "GR駆動", "tw": "ルーラー(typewell)駆動"}
    x = np.arange(len(methods))
    for mi, mk in enumerate(keys):
        bottom_pos = 0.0
        for c in SOURCES:
            val = res[mk][c]
            ax.bar(mi, val, bottom=bottom_pos if val >= 0 else bottom_pos, color=colors[c],
                   label=labels[c] if mi == 0 else None, edgecolor="white")
            ax.text(mi, bottom_pos + val/2, f"{val:.0f}%", ha="center", va="center", fontsize=9,
                    color="white", fontweight="bold")
            bottom_pos += val
    ax.set_xticks(x); ax.set_xticklabels(methods)
    ax.set_ylabel("beat-flat 改善の帰属 (%)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"(a) 出所別 beat-flat 改善の帰属\nflat {res['rmse_flat']:.2f}→full {res['rmse_full_recon']:.2f}"
                 f"  ★GR駆動={res['gr_share_shapley_pct']:.0f}%")
    ax.legend(fontsize=8, loc="upper right")

    # (b) per-well GR vs geom driven (phi, in SSE units -> convert to per-well RMSE-improvement-ish sign)
    ax = axes[1]
    pg = np.array(perwell["phi_gr"]); pgeo = np.array(perwell["phi_geom"])
    beat = np.array(perwell["beat"]); tr = np.array(perwell["tvt_range"])
    # sign-preserving sqrt scale for readability
    def sst(v):
        return np.sign(v) * np.sqrt(np.abs(v))
    scv = ax.scatter(sst(pgeo), sst(pg), c=np.clip(tr, 0, 60), cmap="viridis", s=14, alpha=0.6)
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    lim = max(np.abs(sst(pg)).max(), np.abs(sst(pgeo)).max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=0.8, alpha=0.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("幾何駆動 φ_geom  [sign·√SSE寄与]")
    ax.set_ylabel("GR駆動 φ_gr  [sign·√SSE寄与]")
    plt.colorbar(scv, ax=ax, label="TVTレンジ(ft)")
    ax.set_title(f"(b) 井別 GR駆動 vs 幾何駆動の寄与\nGR>幾何 の井: {100*np.mean(pg>pgeo):.0f}%")

    # (c) cross-validation scatter IG vs model-diff
    ax = axes[2]
    ax.scatter(sc["gr_md"], sc["gr_ig"], s=6, alpha=0.25, color="#d62728", label=f"GR (r={res['xval_gr_pooled_r']:.2f})")
    ax.scatter(sc["geom_md"], sc["geom_ig"], s=6, alpha=0.25, color="#1f77b4", label=f"geom (r={res['xval_geom_pooled_r']:.2f})")
    allv = sc["gr_md"] + sc["gr_ig"] + sc["geom_md"] + sc["geom_ig"]
    lo, hi = np.percentile(allv, 1), np.percentile(allv, 99)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, alpha=0.6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("exp214 model-diff 補正 (ft)")
    ax.set_ylabel("IG 内部分解 補正 cumsum(ig) (ft)")
    ax.legend(fontsize=9)
    ax.set_title("(c) IG分解 vs 独立学習model-diff\nクロス検証(per-position)")

    plt.tight_layout()
    outp = HERE / "figs" / "W1_decomposition.png"
    outp.parent.mkdir(exist_ok=True)
    plt.savefig(outp, dpi=120, bbox_inches="tight")
    print(f"[W1] saved fig {outp}", flush=True)


if __name__ == "__main__":
    main()
