"""
exp229 idea5 — Kaggle full run(5-fold × S=3 seed)の結果解析。

results-5/oof_multiseed.npz(per_seed (3,N) / ensemble (N))を
  - exp207 raw baseline(11.3089, MPS 単seed = 現行 deploy アーム)
  - CUDA seed49(同一 device の単seed = clean A/B の対照)
  - PF(exp201 base, 10.7248)
と突き合わせ、standalone CV / corr_PF / **PF×WARP blend Δ(判断軸, 現行 −1.60)** / 帯別 / bootstrap を出す。

  ../../exp008/.venv/bin/python analyze_multiseed.py
出力: analysis.json, fig_idea5_full.png
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
MS = HERE / "results-5" / "oof_multiseed.npz"
BASE = ROOT / "EXP" / "exp207" / "oof_raw.npz"          # 現行 deploy アーム(MPS 単seed)
PF = ROOT / "EXP" / "exp201" / "blend_cache.npz"
WID_FOLD = HERE / "wid_fold.json"


def pooled(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def well_sse(pred, true, n):
    b = np.concatenate([[0], np.cumsum(n)]).astype(int)
    return np.array([float(np.sum((pred[b[i]:b[i+1]] - true[b[i]:b[i+1]]) ** 2)) for i in range(len(n))])


def blend_sweep(pred, true, pf):
    pf_pool = pooled(pf, true)
    sw = {round(float(w), 2): pooled(w * pf + (1 - w) * pred, true) for w in np.arange(0.0, 1.001, 0.05)}
    bw = min(sw, key=sw.get)
    return bw, sw[bw], sw[bw] - pf_pool, sw


def main():
    d = np.load(MS, allow_pickle=True)
    wid = list(d["wid"]); n = d["n"].astype(int)
    true = d["true"].astype(np.float64)
    seeds = [int(s) for s in d["seed_roots"]]
    P = d["per_seed"].astype(np.float64)          # (S, N)
    ens = d["ensemble"].astype(np.float64)        # (N,)

    b = np.load(BASE, allow_pickle=True); assert list(b["wid"]) == wid
    base = b["pred"].astype(np.float64)           # exp207 raw(現行 deploy, MPS)
    p = np.load(PF, allow_pickle=True); assert list(p["wid"]) == wid
    pf = p["base"].astype(np.float64)
    assert np.allclose(p["true"], true, atol=1e-2)

    fold = json.load(open(WID_FOLD))
    fold_arr = np.array([fold[w] for w in wid])

    # ===== gate =====
    last_flat = None
    cv_base = pooled(base, true); cv_pf = pooled(pf, true)
    print(f"[gate] exp207 baseline(MPS 単seed) = {cv_base:.4f} (=11.3089)  | PF = {cv_pf:.4f} (=10.7248)")

    # ===== standalone =====
    cvs = {s: pooled(P[i], true) for i, s in enumerate(seeds)}
    cum = [pooled(P[:k + 1].mean(0), true) for k in range(len(seeds))]
    cv_ens = pooled(ens, true)
    single_mean = float(np.mean(list(cvs.values())))
    cuda49 = cvs[49]                                # 同一device単seed = clean対照

    # per-fold × per-seed
    perfold = {}
    for f in range(5):
        m = fold_arr == f
        idx = np.concatenate([np.arange(np.cumsum(n)[i] - n[i], np.cumsum(n)[i]) for i in np.where(m)[0]])
        perfold[f] = dict(n_wells=int(m.sum()),
                          **{f"seed{s}": round(pooled(P[i][idx], true[idx]), 3) for i, s in enumerate(seeds)},
                          ens=round(pooled(ens[idx], true[idx]), 3),
                          base=round(pooled(base[idx], true[idx]), 3))

    # ===== corr_PF & blend =====
    def corr(pred): return float(np.corrcoef(pred - true, pf - true)[0, 1])
    arms = {"exp207_base(MPS単seed)": base, "cuda_seed49(単seed)": P[0], "S=3 ensemble": ens}
    tab = {}
    for name, pred in arms.items():
        bw, bbest, bdelta, sw = blend_sweep(pred, true, pf)
        tab[name] = dict(cv=round(pooled(pred, true), 4), corr_pf=round(corr(pred), 4),
                         blend_wpf=bw, blend_best=round(bbest, 4), blend_delta=round(bdelta, 4))

    # ===== bootstrap(ens vs exp207 base / ens vs cuda49)=====
    sse = {k: well_sse(v, true, n) for k, v in
           dict(base=base, cuda49=P[0], ens=ens, pf=pf).items()}
    bw_e = tab["S=3 ensemble"]["blend_wpf"]; bw_b = tab["exp207_base(MPS単seed)"]["blend_wpf"]
    sse["bl_ens"] = well_sse(bw_e * pf + (1 - bw_e) * ens, true, n)
    sse["bl_base"] = well_sse(bw_b * pf + (1 - bw_b) * base, true, n)
    rng = np.random.default_rng(2295); B = 3000; W = len(n); idx = np.arange(W)
    D = {k: np.empty(B) for k in ("sa_vs_base", "sa_vs_cuda49", "blend_vs_base")}
    for i in range(B):
        s = rng.choice(idx, W, replace=True); nn = n[s].sum()
        r = {k: np.sqrt(v[s].sum() / nn) for k, v in sse.items()}
        D["sa_vs_base"][i] = r["ens"] - r["base"]
        D["sa_vs_cuda49"][i] = r["ens"] - r["cuda49"]
        D["blend_vs_base"][i] = r["bl_ens"] - r["bl_base"]

    def ci(x):
        return dict(mean=round(float(x.mean()), 4), lo=round(float(np.percentile(x, 2.5)), 4),
                    hi=round(float(np.percentile(x, 97.5)), 4), p_improve=round(float((x < 0).mean()), 3))

    # ===== 帯別(flat persistence well rmse で層別)=====
    # flat rmse per well
    bidx = np.concatenate([[0], np.cumsum(n)]).astype(int)
    # last_tvt は true から復元できないので base 由来でなく exp228 wells.csv を使わず、
    # flat は「PF/base 共通の persistence」= exp201 の persist_sse から取得
    persist_sse = p["persist_sse"].astype(np.float64)
    rmse_flat_well = np.sqrt(persist_sse / n)
    bands = [(0, 8), (8, 12), (12, 18), (18, 999)]
    band_rows = []
    for lo, hi in bands:
        m = (rmse_flat_well >= lo) & (rmse_flat_well < hi)
        if m.sum() == 0: continue
        nn = n[m].sum()
        band_rows.append(dict(band=f"[{lo},{hi})", n=int(m.sum()),
                              base=round(float(np.sqrt(sse["base"][m].sum() / nn)), 3),
                              ens=round(float(np.sqrt(sse["ens"][m].sum() / nn)), 3),
                              delta=round(float(np.sqrt(sse["ens"][m].sum() / nn) -
                                                np.sqrt(sse["base"][m].sum() / nn)), 3)))

    # ===== 出力 =====
    print(f"\n=== standalone (773 honest) ===")
    for s in seeds:
        print(f"  seed{s:<5} = {cvs[s]:.4f}")
    print(f"  単seed平均 = {single_mean:.4f}")
    print(f"  累積 ens (S=1,2,3) = {[round(c,4) for c in cum]}")
    print(f"  ★S=3 ensemble = {cv_ens:.4f}")
    print(f"    vs exp207 base(11.3089) = {cv_ens - cv_base:+.4f}")
    print(f"    vs cuda seed49({cuda49:.4f}) = {cv_ens - cuda49:+.4f}  (同device clean A/B)")
    print(f"\n=== corr_PF / PF×WARP blend(判断軸)===")
    for k, v in tab.items():
        print(f"  {k:24s}: CV={v['cv']:7.4f}  corr_PF={v['corr_pf']:+.4f}  "
              f"blend w_pf={v['blend_wpf']}={v['blend_best']:.4f} (Δ{v['blend_delta']:+.4f})")
    print(f"\n=== bootstrap (B=3000, well-level) ===")
    for k, v in D.items():
        print(f"  {k:16s}: {ci(v)}")
    print(f"\n=== 帯別 (ens vs exp207 base) ===")
    for r in band_rows:
        print(f"  {r['band']:>8} n={r['n']:3d}: base={r['base']:.3f} ens={r['ens']:.3f} Δ={r['delta']:+.3f}")
    print(f"\n=== per-fold × per-seed ===")
    for f, v in perfold.items():
        print(f"  fold{f} (n={v['n_wells']:3d}): " +
              " ".join(f"s{s}={v[f'seed{s}']:.2f}" for s in seeds) +
              f"  ens={v['ens']:.2f}  base={v['base']:.2f}")

    out = dict(gate=dict(cv_base=cv_base, cv_pf=cv_pf),
               seeds=seeds, cv_per_seed={int(k): round(v, 4) for k, v in cvs.items()},
               cv_single_mean=round(single_mean, 4), cum_ens=[round(c, 4) for c in cum],
               cv_ensemble=round(cv_ens, 4),
               delta_vs_exp207=round(cv_ens - cv_base, 4), delta_vs_cuda49=round(cv_ens - cuda49, 4),
               arms=tab, bootstrap={k: ci(v) for k, v in D.items()},
               bands=band_rows, per_fold=perfold)
    json.dump(out, open(HERE / "analysis.json", "w"), indent=2, ensure_ascii=False)
    make_fig(seeds, cvs, cum, cv_ens, cv_base, cuda49, tab, D, band_rows, ens, base, pf, true)
    print("\n[idea5] -> analysis.json / fig_idea5_full.png")


def make_fig(seeds, cvs, cum, cv_ens, cv_base, cuda49, tab, D, band_rows, ens, base, pf, true):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    # (a) standalone
    labels = [f"seed{s}" for s in seeds] + ["S=2 ens", "S=3 ens"]
    vals = [cvs[s] for s in seeds] + [cum[1], cum[2]]
    ax[0, 0].bar(labels, vals, color=["#4C72B0"] * 3 + ["#DD8452", "#C44E52"])
    ax[0, 0].axhline(cv_base, ls="--", c="green", label=f"exp207 現行アーム {cv_base:.3f}")
    ax[0, 0].set_ylim(min(vals) - 0.3, max(vals) + 0.3)
    ax[0, 0].set(ylabel="773 honest CV (ft)", title="(a) standalone: 単seed vs multi-seed ens")
    ax[0, 0].legend(fontsize=8); plt.setp(ax[0, 0].get_xticklabels(), rotation=15)
    # (b) blend sweep
    ws = np.arange(0.0, 1.001, 0.05)
    for name, pred, c in (("exp207 base", base, "#55A868"), ("S=3 ensemble", ens, "#C44E52")):
        rm = [np.sqrt(np.mean((w * pf + (1 - w) * pred - true) ** 2)) for w in ws]
        ax[0, 1].plot(ws, rm, "o-", ms=3, color=c, label=name)
    ax[0, 1].axhline(np.sqrt(np.mean((pf - true) ** 2)), ls="--", c="gray", label="PF単体 10.725")
    ax[0, 1].set(xlabel="w_pf", ylabel="pooled RMSE", title="(b) PF×WARP blend sweep(判断軸)")
    ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=.3)
    # (c) bootstrap
    ax[1, 0].hist(D["sa_vs_base"], bins=50, alpha=.7, color="#4C72B0", label="standalone ens−base")
    ax[1, 0].hist(D["blend_vs_base"], bins=50, alpha=.7, color="#C44E52", label="blend ens−base")
    ax[1, 0].axvline(0, c="k", lw=.8)
    ax[1, 0].set(xlabel="Δ RMSE (ft, −=改善)", title="(c) bootstrap B=3000")
    ax[1, 0].legend(fontsize=8)
    # (d) 帯別
    bn = [r["band"] for r in band_rows]; dl = [r["delta"] for r in band_rows]
    ax[1, 1].bar(bn, dl, color=["#C44E52" if x > 0 else "#55A868" for x in dl])
    ax[1, 1].axhline(0, c="k", lw=.8)
    for x, r in enumerate(band_rows):
        ax[1, 1].text(x, r["delta"], f"n={r['n']}", ha="center",
                      va="bottom" if r["delta"] >= 0 else "top", fontsize=8)
    ax[1, 1].set(xlabel="難易度帯(flat rmse)", ylabel="Δ CV ens−base (ft)",
                 title="(d) 帯別: multi-seed ens vs exp207 base")
    plt.tight_layout(); plt.savefig(HERE / "fig_idea5_full.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
