"""
exp240 敵対検証 V1 — W1「精度の主源は GR 駆動(Shapley 56.2% > 幾何 34.9%)」を
IG に依存しない独立経路で再検証する。

W1 は展開済み WARP 内部の Integrated Gradients を 4源(base/geom/gr/tw)Shapley 分解して
GR 56.2% を得た。本検証はそれと独立に、exp214 の *独立学習* honest OOF 4 モデル
  flat(persistence) / gr-only / geom-only / all_notw(geom+GR)
の SSE 差分で beat-flat 改善を帰属する(baseline 恣意性が無い)。

Part A: 773 井フル model-difference 分解
  - 課題指定の逐次(幾何先) : geom寄与=SSE(flat)-SSE(geom), GR寄与=SSE(geom)-SSE(all_notw)
  - 逆順逐次(GR先)         : GR寄与=SSE(flat)-SSE(gr), geom寄与=SSE(gr)-SSE(all_notw)
  - 主効果 + 交互作用       : main_geom, main_gr, interaction
  - 対称 Shapley(順序不変) : phi_geom, phi_gr
  - well-bootstrap で GR share の CI(逐次幾何先 と 対称Shapley)
Part B: なぜ HGB は取れないか の量 = HGB の GR-on-geom 限界効果 vs WARP
Part C: IG 再確認 — completeness_rel<0.05(数井, n_steps 依存) と baseline 感度
        (global-mean baseline vs per-well-mean baseline で GR>geom が保つか)

  ../exp008/.venv/bin/python verify_W1.py
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
from itertools import combinations
from math import factorial
import numpy as np

HERE = Path(__file__).resolve().parent
EXP214 = HERE.parent / "exp214"
FLAT_EXPECT = 15.9099


# ============================== Part A: model-difference ==============================
def part_A():
    import probe_lib2 as P2
    pr = {}; tr = {}
    for k in ["gr", "geom", "all_notw"]:
        pr[k], tr[k] = P2.load_exp214_ablation(k)
    wells = P2.PL.load_wells()
    last = {w["wid"]: float(w["last_tvt"]) for w in wells}
    wids = list(pr["geom"].keys())

    # per-well SSE for each model (flat = persistence = last_tvt broadcast)
    nS = len(wids)
    sse_flat = np.zeros(nS); sse_gr = np.zeros(nS); sse_geom = np.zeros(nS); sse_all = np.zeros(nS)
    nwell = np.zeros(nS, dtype=np.int64)
    for i, w in enumerate(wids):
        t = tr["geom"][w].astype(np.float64)
        nwell[i] = len(t)
        sse_flat[i] = np.sum((np.full_like(t, last[w]) - t) ** 2)
        sse_gr[i]   = np.sum((pr["gr"][w].astype(np.float64)   - t) ** 2)
        sse_geom[i] = np.sum((pr["geom"][w].astype(np.float64) - t) ** 2)
        sse_all[i]  = np.sum((pr["all_notw"][w].astype(np.float64) - t) ** 2)

    N = int(nwell.sum())
    Sf, Sg, Sge, Sa = sse_flat.sum(), sse_gr.sum(), sse_geom.sum(), sse_all.sum()
    rmse = {k: float(np.sqrt(v / N)) for k, v in
            [("flat", Sf), ("gr", Sg), ("geom", Sge), ("all_notw", Sa)]}
    print(f"[A] N={N}")
    for k, want in [("flat", 15.9099), ("gr", 15.6444), ("geom", 14.1487), ("all_notw", 11.5705)]:
        ok = "OK" if abs(rmse[k] - want) < 0.02 else "★MISMATCH"
        print(f"[A] {k:9s} RMSE={rmse[k]:.4f} (expect {want}) {ok}")

    def decomp(Sf, Sg, Sge, Sa):
        tot = Sf - Sa
        geom_seq = Sf - Sge; gr_seq = Sge - Sa                 # geom-first sequential
        gr_seq2 = Sf - Sg;  geom_seq2 = Sg - Sa                # gr-first sequential
        main_geom = Sf - Sge; main_gr = Sf - Sg
        inter = tot - main_geom - main_gr
        phi_geom = main_geom + inter / 2; phi_gr = main_gr + inter / 2
        return dict(tot=tot, geom_seq=geom_seq, gr_seq=gr_seq, gr_seq2=gr_seq2,
                    geom_seq2=geom_seq2, main_geom=main_geom, main_gr=main_gr,
                    inter=inter, phi_geom=phi_geom, phi_gr=phi_gr)

    D = decomp(Sf, Sg, Sge, Sa)
    tot = D["tot"]
    print(f"\n[A] === beat-flat total SSE = {tot:.4e} ===")
    print(f"[A] [SEQ geom-first ] geom={100*D['geom_seq']/tot:5.1f}%  GR={100*D['gr_seq']/tot:5.1f}%  "
          f"GR>geom? {D['gr_seq']>D['geom_seq']}   (課題指定の独立経路)")
    print(f"[A] [SEQ gr-first   ] GR={100*D['gr_seq2']/tot:5.1f}%  geom={100*D['geom_seq2']/tot:5.1f}%  "
          f"GR>geom? {D['gr_seq2']>D['geom_seq2']}")
    print(f"[A] [MAIN+INTER     ] main_geom={100*D['main_geom']/tot:5.1f}%  main_gr={100*D['main_gr']/tot:5.1f}%  "
          f"interaction={100*D['inter']/tot:5.1f}%")
    print(f"[A] [SHAPLEY sym    ] geom={100*D['phi_geom']/tot:5.1f}%  GR={100*D['phi_gr']/tot:5.1f}%  "
          f"GR>geom? {D['phi_gr']>D['phi_geom']}   (順序不変)")

    # ---- well bootstrap CIs ----
    rng = np.random.RandomState(0)
    B = 2000
    gr_seq_shares = np.empty(B); gr_shap_shares = np.empty(B)
    for b in range(B):
        idx = rng.randint(0, nS, nS)
        bf, bg, bge, ba = sse_flat[idx].sum(), sse_gr[idx].sum(), sse_geom[idx].sum(), sse_all[idx].sum()
        db = decomp(bf, bg, bge, ba)
        gr_seq_shares[b] = 100 * db["gr_seq"] / db["tot"]
        gr_shap_shares[b] = 100 * db["phi_gr"] / db["tot"]
    ci_seq = (float(np.percentile(gr_seq_shares, 2.5)), float(np.percentile(gr_seq_shares, 97.5)))
    ci_shap = (float(np.percentile(gr_shap_shares, 2.5)), float(np.percentile(gr_shap_shares, 97.5)))
    print(f"\n[A] bootstrap GR share (geom-first seq)  = {100*D['gr_seq']/tot:.1f}%  CI95=[{ci_seq[0]:.1f},{ci_seq[1]:.1f}]")
    print(f"[A] bootstrap GR share (symmetric Shapley)= {100*D['phi_gr']/tot:.1f}%  CI95=[{ci_shap[0]:.1f},{ci_shap[1]:.1f}]")
    frac_shap_gr_gt_geom = float(np.mean(gr_shap_shares > 50))
    print(f"[A] P(GR>geom under symmetric Shapley) over bootstrap = {frac_shap_gr_gt_geom:.3f}")

    return dict(N=N, rmse=rmse,
                sse={"flat": float(Sf), "gr": float(Sg), "geom": float(Sge), "all_notw": float(Sa)},
                beat_flat_sse=float(tot),
                seq_geomfirst={"geom_pct": float(100*D['geom_seq']/tot), "gr_pct": float(100*D['gr_seq']/tot),
                               "gr_gt_geom": bool(D['gr_seq'] > D['geom_seq'])},
                seq_grfirst={"gr_pct": float(100*D['gr_seq2']/tot), "geom_pct": float(100*D['geom_seq2']/tot),
                             "gr_gt_geom": bool(D['gr_seq2'] > D['geom_seq2'])},
                main_interaction={"main_geom_pct": float(100*D['main_geom']/tot),
                                  "main_gr_pct": float(100*D['main_gr']/tot),
                                  "interaction_pct": float(100*D['inter']/tot)},
                shapley_sym={"geom_pct": float(100*D['phi_geom']/tot), "gr_pct": float(100*D['phi_gr']/tot),
                             "gr_gt_geom": bool(D['phi_gr'] > D['phi_geom'])},
                bootstrap={"gr_share_seq_geomfirst_CI95": ci_seq,
                           "gr_share_shapley_CI95": ci_shap,
                           "P_gr_gt_geom_shapley": frac_shap_gr_gt_geom}), \
           (sse_flat, sse_gr, sse_geom, sse_all)


# ============================== Part B: why HGB can't ==============================
def part_B(Sf_warp):
    """HGB(point-wise 15ch) の GR-on-geom 限界 vs WARP。SSE(flat)=同じ persistence。"""
    out = {}
    for k in ["gr", "geom", "all"]:
        d = np.load(EXP214 / f"oof_hgb_{k}.npz", allow_pickle=True)
        p = d["pred"].astype(np.float64); t = d["true"].astype(np.float64)
        sse = float(np.sum((p - t) ** 2)); N = len(t)
        out[k] = dict(sse=sse, rmse=float(np.sqrt(sse / N)), N=N)
    Sf = Sf_warp  # flat persistence SSE (identical target set)
    hg_geom = out["geom"]["sse"]; hg_all = out["all"]["sse"]; hg_gr = out["gr"]["sse"]
    tot = Sf - hg_all
    geom_seq = Sf - hg_geom; gr_seq = hg_geom - hg_all
    print(f"\n[B] HGB pooled RMSE: gr={out['gr']['rmse']:.4f} geom={out['geom']['rmse']:.4f} all={out['all']['rmse']:.4f}")
    print(f"[B] HGB beat-flat SSE = {tot:.4e}")
    print(f"[B] HGB [geom-first seq] geom={100*geom_seq/tot:5.1f}%  GR-on-geom={100*gr_seq/tot:5.1f}%")
    print(f"[B] HGB GR-on-geom marginal RMSE gain: geom {out['geom']['rmse']:.3f} -> all {out['all']['rmse']:.3f} "
          f"= {out['geom']['rmse']-out['all']['rmse']:.3f} ft")
    print(f"[B] (WARP GR-on-geom marginal: geom 14.149 -> all_notw 11.571 = 2.578 ft) "
          f"→ HGB は GR×geom 相互作用をほぼ取れない")
    return dict(hgb_rmse={k: out[k]["rmse"] for k in out},
                hgb_beat_flat_sse=float(tot),
                hgb_geom_pct=float(100*geom_seq/tot), hgb_gr_on_geom_pct=float(100*gr_seq/tot),
                hgb_gr_on_geom_marginal_ft=float(out["geom"]["rmse"] - out["all"]["rmse"]),
                warp_gr_on_geom_marginal_ft=float(14.1487 - 11.5705))


# ============================== Part C: IG re-check ==============================
GR_CH = list(range(0, 7)); GEO_CH = list(range(7, 15))
SOURCES = ["base", "geom", "gr", "tw"]
_W = {}


def _c_init():
    import probe_lib2 as P2
    dev = P2.PL.get_device()
    wells = P2.PL.load_wells()
    assets = P2.PL.load_fold_assets(wells, device=dev)
    _W.update(P2=P2, dev=dev, wells={w["wid"]: w for w in wells}, assets=assets)


def _ig_general(model, feat_raw, tw_raw, norm, dev, base_feat_raw, base_tw_raw, n_steps=32, h=1e-2):
    """一般 baseline から積分する grouped IG。base_*_raw は raw 空間の baseline。
    path z = b + a*(x-b), directional deriv は (x-b) を GR/geom/tw でマスク。"""
    import probe_lib2 as P2
    xf = ((feat_raw - norm["fmean"]) / norm["fstd"]).astype(np.float64)
    xt = ((tw_raw - norm["tmean"]) / norm["tstd"]).astype(np.float64)
    bf = ((base_feat_raw - norm["fmean"]) / norm["fstd"]).astype(np.float64)
    bt = ((base_tw_raw - norm["tmean"]) / norm["tstd"]).astype(np.float64)
    L, C = xf.shape
    df = xf - bf; dt = xt - bt
    mgr = np.zeros(C); mgr[GR_CH] = 1.0
    mgeo = np.zeros(C); mgeo[GEO_CH] = 1.0
    ig_gr = np.zeros(L); ig_geo = np.zeros(L); ig_tw = np.zeros(L)
    alphas = (np.arange(n_steps) + 0.5) / n_steps
    fn = P2.forward_inc_norm
    for a in alphas:
        zf = bf + a * df; zt = bt + a * dt
        vf = df * mgr
        ig_gr += (fn(model, zf + h*vf, zt, dev) - fn(model, zf - h*vf, zt, dev)) / (2*h)
        vf = df * mgeo
        ig_geo += (fn(model, zf + h*vf, zt, dev) - fn(model, zf - h*vf, zt, dev)) / (2*h)
        ig_tw += (fn(model, zf, zt + h*dt, dev) - fn(model, zf, zt - h*dt, dev)) / (2*h)
    ig_gr /= n_steps; ig_geo /= n_steps; ig_tw /= n_steps
    inc_full = fn(model, xf, xt, dev)
    inc_base = fn(model, bf, bt, dev)
    sum_ig = ig_gr + ig_geo + ig_tw
    target = inc_full - inc_base
    comp_rel = float(np.sqrt(np.mean((sum_ig - target)**2)) / (np.std(target) + 1e-9))
    return dict(ig_gr=ig_gr, ig_geom=ig_geo, ig_tw=ig_tw,
                inc_full=inc_full, inc_baseline=inc_base, completeness_rel=comp_rel)


def _shapley4(sse):
    n = 4; sse_flat = sse[frozenset()]
    def v(S): return sse_flat - sse[frozenset(S)]
    phi = {c: 0.0 for c in SOURCES}
    for c in SOURCES:
        others = [s for s in SOURCES if s != c]
        for k in range(len(others) + 1):
            wgt = factorial(k) * factorial(n - k - 1) / factorial(n)
            for S in combinations(others, k):
                phi[c] += wgt * (v(list(S) + [c]) - v(list(S)))
    return phi


def _ig_shapley_shares(model, w, norm, dev, base_feat, base_tw, n_steps):
    ig = _ig_general(model, w["features"], w["tw_tokens"], norm, dev, base_feat, base_tw, n_steps=n_steps)
    last = float(w["last_tvt"]); true = w["target_tvt"].astype(np.float64)
    comp = {"base": np.cumsum(ig["inc_baseline"]), "geom": np.cumsum(ig["ig_geom"]),
            "gr": np.cumsum(ig["ig_gr"]), "tw": np.cumsum(ig["ig_tw"])}
    sse = {}
    for k in range(len(SOURCES) + 1):
        for S in combinations(SOURCES, k):
            pred = last + sum(comp[c] for c in S)
            sse[frozenset(S)] = float(np.sum((pred - true) ** 2))
    phi = _shapley4(sse)
    beat = sse[frozenset()] - sse[frozenset(SOURCES)]
    return phi, beat, ig["completeness_rel"]


def _c_one(wid):
    P2 = _W["P2"]; dev = _W["dev"]; w = _W["wells"][wid]; a = _W["assets"][w["fold"]]
    feat = w["features"]; tw = w["tw_tokens"]
    # completeness at 2 step counts (default global-mean baseline = grouped_ig_increment)
    comp16 = P2.grouped_ig_increment(a["model"], feat, tw, a["norm"], dev, n_steps=16)["completeness_rel"]
    comp32 = P2.grouped_ig_increment(a["model"], feat, tw, a["norm"], dev, n_steps=32)["completeness_rel"]
    # baseline B0 = global mean (raw = norm['fmean']); B1 = per-well mean features
    b0_feat = np.tile(a["norm"]["fmean"], (len(feat), 1)).astype(feat.dtype)
    b0_tw = np.tile(a["norm"]["tmean"], (len(tw), 1)).astype(tw.dtype)
    b1_feat = np.tile(feat.mean(0, keepdims=True), (len(feat), 1)).astype(feat.dtype)
    b1_tw = np.tile(tw.mean(0, keepdims=True), (len(tw), 1)).astype(tw.dtype)
    phi0, beat0, cr0 = _ig_shapley_shares(a["model"], w, a["norm"], dev, b0_feat, b0_tw, 32)
    phi1, beat1, cr1 = _ig_shapley_shares(a["model"], w, a["norm"], dev, b1_feat, b1_tw, 32)
    return dict(wid=wid, comp16=comp16, comp32=comp32,
                b0=dict(phi=phi0, beat=beat0, cr=cr0),
                b1=dict(phi=phi1, beat=beat1, cr=cr1))


def part_C(n_sample=60):
    import multiprocessing as mp
    import probe_lib2 as P2
    wells = P2.PL.load_wells()
    wids_all = [w["wid"] for w in wells]
    rng = np.random.RandomState(7)
    sub = list(rng.choice(wids_all, size=n_sample, replace=False))
    t0 = time.time()
    with mp.Pool(6, initializer=_c_init) as pool:
        res = pool.map(_c_one, sub)
    print(f"\n[C] IG on {len(res)} wells in {time.time()-t0:.0f}s")
    comp16 = np.array([r["comp16"] for r in res]); comp32 = np.array([r["comp32"] for r in res])
    print(f"[C] completeness_rel n_steps=16: mean={comp16.mean():.4f} max={comp16.max():.4f} (>0.05: {(comp16>0.05).sum()})")
    print(f"[C] completeness_rel n_steps=32: mean={comp32.mean():.4f} max={comp32.max():.4f} (>0.05: {(comp32>0.05).sum()})")

    def pooled_share(key):
        # SSE-weighted pooled Shapley share across subsample (like probe_W1 pooling)
        g = sum(r[key]["phi"]["gr"] for r in res); ge = sum(r[key]["phi"]["geom"] for r in res)
        b = sum(r[key]["beat"] for r in res)
        return 100 * g / b, 100 * ge / b, b
    g0, ge0, b0 = pooled_share("b0"); g1, ge1, b1 = pooled_share("b1")
    cr0 = np.array([r["b0"]["cr"] for r in res]); cr1 = np.array([r["b1"]["cr"] for r in res])
    print(f"[C] IG-Shapley pooled (subsample n={n_sample}):")
    print(f"[C]   baseline B0 global-mean : GR={g0:5.1f}%  geom={ge0:5.1f}%  GR>geom? {g0>ge0}  (comp_rel mean={cr0.mean():.3f})")
    print(f"[C]   baseline B1 per-well-mean: GR={g1:5.1f}%  geom={ge1:5.1f}%  GR>geom? {g1>ge1}  (comp_rel mean={cr1.mean():.3f})")
    print(f"[C]   → baseline を変えて GR>geom は {'保つ' if (g0>ge0)==(g1>ge1) else '★反転する(baseline fragile)'}")
    return dict(n_sample=n_sample,
                completeness_rel_16={"mean": float(comp16.mean()), "max": float(comp16.max()),
                                     "n_gt_0p05": int((comp16 > 0.05).sum())},
                completeness_rel_32={"mean": float(comp32.mean()), "max": float(comp32.max()),
                                     "n_gt_0p05": int((comp32 > 0.05).sum())},
                ig_shapley_subsample={
                    "B0_global_mean": {"gr_pct": float(g0), "geom_pct": float(ge0), "gr_gt_geom": bool(g0 > ge0),
                                       "comp_rel_mean": float(cr0.mean())},
                    "B1_per_well_mean": {"gr_pct": float(g1), "geom_pct": float(ge1), "gr_gt_geom": bool(g1 > ge1),
                                         "comp_rel_mean": float(cr1.mean())},
                    "gr_gt_geom_preserved_across_baseline": bool((g0 > ge0) == (g1 > ge1))})


def make_fig(resA, resB, resC):
    import probe_lib2 as P2
    plt = P2.PL.setup_jp_font()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    # (a) model-diff GR share across attribution conventions
    ax = axes[0]
    convs = ["逐次\n(幾何先)\n[課題指定]", "逐次\n(GR先)", "対称\nShapley", "IG-Shapley\n(W1主張)"]
    gr = [resA["seq_geomfirst"]["gr_pct"], resA["seq_grfirst"]["gr_pct"],
          resA["shapley_sym"]["gr_pct"], 56.16]
    geo = [resA["seq_geomfirst"]["geom_pct"], resA["seq_grfirst"]["geom_pct"],
           resA["shapley_sym"]["geom_pct"], 34.92]
    x = np.arange(len(convs)); wd = 0.38
    ax.bar(x - wd/2, gr, wd, color="#d62728", label="GR駆動")
    ax.bar(x + wd/2, geo, wd, color="#1f77b4", label="幾何駆動")
    for xi, (gv, gev) in enumerate(zip(gr, geo)):
        ax.text(xi - wd/2, gv + 1, f"{gv:.0f}", ha="center", fontsize=9, color="#d62728", fontweight="bold")
        ax.text(xi + wd/2, gev + 1, f"{gev:.0f}", ha="center", fontsize=9, color="#1f77b4", fontweight="bold")
    ax.axhline(50, color="k", ls=":", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(convs, fontsize=8)
    ax.set_ylabel("beat-flat 改善の帰属 (%)")
    ax.set_title("(a) 独立学習model-diff: 帰属法で GR share が反転\nGR>幾何 は「幾何先の順序」でのみ成立")
    ax.legend(fontsize=9)

    # (b) main effect vs interaction
    ax = axes[1]
    mi = resA["main_interaction"]
    vals = [mi["main_geom_pct"], mi["main_gr_pct"], mi["interaction_pct"]]
    cols = ["#1f77b4", "#d62728", "#9467bd"]
    labs = [f"幾何 単独\n(main effect)", f"GR 単独\n(main effect)", f"GR×幾何\n相互作用"]
    ax.bar(range(3), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("beat-flat 改善の分解 (%)")
    ax.set_title("(b) GR単独は僅か7%。改善の主体は\nGR×幾何 相互作用(≈49%)")

    # (c) HGB gap
    ax = axes[2]
    names = ["flat", "geom", "geom+GR"]
    warp = [15.9099, 14.1487, 11.5705]
    hgb = [15.9099, resB["hgb_rmse"]["geom"], resB["hgb_rmse"]["all"]]
    x = np.arange(3)
    ax.plot(x, warp, "o-", color="#2ca02c", lw=2, label="WARP(逐次積分)")
    ax.plot(x, hgb, "s--", color="#ff7f0e", lw=2, label="HGB(point-wise)")
    ax.annotate("", xy=(2, hgb[2]), xytext=(2, warp[2]),
                arrowprops=dict(arrowstyle="<->", color="red"))
    ax.text(2.05, (hgb[2]+warp[2])/2, f"相互作用の差\n{hgb[2]-warp[2]:.2f}ft", color="red", fontsize=9, va="center")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("honest OOF RMSE (ft)")
    ax.set_title("(c) HGB は GR×幾何 相互作用を取れない\ngeom→+GR: WARP -2.58ft vs HGB -%.2fft" % resB["hgb_gr_on_geom_marginal_ft"])
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    plt.tight_layout()
    outp = HERE / "figs" / "verify_W1.png"; outp.parent.mkdir(exist_ok=True)
    plt.savefig(outp, dpi=120, bbox_inches="tight")
    print(f"\n[fig] saved {outp}")


def main():
    resA, per_well_sse = part_A()
    resB = part_B(resA["sse"]["flat"])
    resC = part_C(n_sample=60)
    make_fig(resA, resB, resC)
    res = dict(partA=resA, partB=resB, partC=resC)
    json.dump(res, open(HERE / "res_verify_W1.json", "w"), indent=2)
    print("\n[saved] res_verify_W1.json")
    # verdict summary
    seq_gr = resA["seq_geomfirst"]["gr_pct"]; shap_gr = resA["shapley_sym"]["gr_pct"]
    print("\n================ VERDICT INPUT ================")
    print(f"W1 IG-Shapley GR share            = 56.16%")
    print(f"model-diff seq(geom-first) GR     = {seq_gr:.1f}%  (matches IG, order-favoring)")
    print(f"model-diff symmetric-Shapley GR   = {shap_gr:.1f}%  (order-invariant → geom dominates)")
    print(f"GR standalone main effect         = {resA['main_interaction']['main_gr_pct']:.1f}%")
    print(f"GR×geom interaction               = {resA['main_interaction']['interaction_pct']:.1f}%")


if __name__ == "__main__":
    main()
