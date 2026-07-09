"""
exp202 — exp075 pool + {exp117版UK, exp160 128-seed PF とその関連特徴} を足して
honest tw-fold OOF 単一HGB の pooled RMSE と permutation importance を算出。

ハーネスは exp075/exp143 と完全同一(exp071_run E):
  base pool = exp072 top50(parquet) + exp070 e70 29 = 77
  new       = exp202_feats.npz の 8列(exp195_d + pf_base/lik_s3/s8/s12/combined/selector/seedstd)
  学習      = E.train_hgb_oof(tw 5-fold, warm_start早停) → E.apply_pp(α1/τ85/w_pf.09)
  評価      = pooled RMSE(honest) + between/within 分解([[exp143]]) + exp041(×d41) 凸ブレンド

base_top30/top50 の OOF は exp075 の cache を再利用(bit 同一 harness)。

  EXP/exp008/.venv/bin/python EXP/exp202/exp202_run.py
"""
import os, sys, time, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075")); from build_exp070_feats import EXP070_FEATS

EXP070_NPZ = os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz")
TOP50_JSON = os.path.join(ROOT, "EXP", "exp072", "feature_sets.json")
SETS75_JSON = os.path.join(ROOT, "EXP", "exp075", "feature_sets.json")
FEATS_NPZ = os.path.join(HERE, "exp202_feats.npz")

NEW_UK = ["exp195_d"]
NEW_PF = ["pf_base_d", "pf_lik_s3_d", "pf_lik_s8_d", "pf_lik_s12_d",
          "pf_combined_d", "pf_selector_d", "pf_seedstd"]
NEW_ALL = NEW_UK + NEW_PF


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def perm_importance(df, feats, y, folds, fit_n=800_000, eval_n=150_000):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    rng = np.random.default_rng(0)
    tr = np.where(folds != 0)[0]; te = np.where(folds == 0)[0]
    fi = rng.choice(tr, min(fit_n, len(tr)), replace=False)
    ei = rng.choice(te, min(eval_n, len(te)), replace=False)
    m = HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
                                      l2_regularization=10.0, max_bins=255, max_iter=400, random_state=0)
    t0 = time.time(); m.fit(df.iloc[fi][feats], y[fi])
    log(f"  importance-fit done ({time.time()-t0:.0f}s) holdout RMSE="
        f"{np.sqrt(np.mean((m.predict(df.iloc[ei][feats])-y[ei])**2)):.3f}")
    pi = permutation_importance(m, df.iloc[ei][feats], y[ei], n_repeats=5, random_state=0, n_jobs=-1)
    return pd.Series(pi.importances_mean, index=feats)


def decomp(residual, well):
    """pooled RMSE^2 = between_MS + within_MS (point-weighted)."""
    dfd = pd.DataFrame({"w": well, "r": residual})
    mu = dfd.groupby("w")["r"].transform("mean").values
    within = residual - mu
    bms, wms = np.mean(mu ** 2), np.mean(within ** 2)
    return np.sqrt(bms), np.sqrt(wms), np.sqrt(bms + wms)


def main():
    # ---- 1) canonical points + exp041 OOF (for blend) ----
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    log(f"npz points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f} (exp001 flat=15.9099)")
    aw, bw, group_map, fmap_tw, pooled41 = E.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 OOF pooled = {r41:.4f}")

    # ---- 2) base pool (exp075 と同一) ----
    df = E.load_aligned(well, tgt)
    top50 = json.load(open(TOP50_JSON))["top50"]
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well), "e70 well order mismatch"
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    e70cols = ["e70_" + k for k in EXP070_FEATS]
    base_pool = list(top50) + e70cols

    # ---- 3) new features (exp202_feats.npz) ----
    zf = np.load(FEATS_NPZ, allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well), "exp202_feats well order != npz"
    dd = np.abs(zf["target"].astype(np.float64) - tgt)
    log(f"new-feat alignment: target max|Δ|={dd.max():.4f}")
    assert dd.max() < 0.5, "exp202_feats target misaligned"
    for c in NEW_ALL:
        df[c] = zf[c].astype(np.float32)
    nnan = {c: int(np.isnan(zf[c]).sum()) for c in NEW_ALL}
    log(f"new features added: {NEW_ALL}")
    log(f"  nan per new feat: {nnan}")

    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)
    well_arr = well
    y = tgt

    def pooled(x): return float(np.sqrt(np.mean((x - tgt) ** 2)))

    # ---- 4) permutation importance on FULL augmented pool (new features protected) ----
    rng = np.random.default_rng(0); sub = rng.choice(len(df), 100_000, replace=False)
    # base pre-dedup(|corr|>0.98) は exp075 と同じく base 内でのみ実施、new は必ず保持
    Cabs = df.iloc[sub][base_pool].corr().abs()
    base_kept = []
    for f in base_pool:
        if not any(Cabs.loc[f, k] > 0.98 for k in base_kept):
            base_kept.append(f)
    full_pool = base_kept + NEW_ALL
    log(f"pool: base {len(base_pool)}->{len(base_kept)} (dedup) + new {len(NEW_ALL)} = {len(full_pool)}")

    folds = np.array([fmap_tw[w] for w in well])
    imp = perm_importance(df, full_pool, y, folds)
    tab = pd.DataFrame({"perm_importance": imp})
    tab["is_new"] = [c in NEW_ALL for c in tab.index]
    tab["is_e70"] = [c.startswith("e70_") for c in tab.index]
    ct = {}
    for c in full_pool:
        x = df[c].to_numpy(np.float64); m = np.isfinite(x)
        ct[c] = abs(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 1000 and np.std(x[m]) > 1e-9 else 0.0
    tab["abs_corr_target"] = pd.Series(ct)
    tab = tab.sort_values(["perm_importance", "abs_corr_target"], ascending=False)
    tab.to_csv(os.path.join(HERE, "combined_importance_exp202.csv"))
    rank = {c: i + 1 for i, c in enumerate(tab.index)}
    log("\n=== importance: 新特徴の順位(全 %d 中) ===" % len(full_pool))
    for c in NEW_ALL:
        log(f"  {c:16} rank {rank[c]:2d}/{len(full_pool)}  imp={tab.loc[c,'perm_importance']:8.4f} "
            f"|corr_t|={tab.loc[c,'abs_corr_target']:.3f}")
    log("--- importance top15 ---")
    for c in tab.index[:15]:
        mk = " <<NEW" if c in NEW_ALL else (" <e70" if c.startswith("e70_") else "")
        log(f"  {c:18} imp={tab.loc[c,'perm_importance']:8.4f} |corr_t|={tab.loc[c,'abs_corr_target']:.3f}{mk}")

    # ---- 5) honest OOF RMSE for feature sets ----
    sets75 = json.load(open(SETS75_JSON))
    top30 = sets75["combined_top30"]; top50c = sets75["combined_top50"]
    imp_order = tab.index.tolist()
    # importance 刈り込み(冗長畳み込み |corr|>0.95, exp075 と同じ)
    Cfull = df.iloc[sub][full_pool].corr().abs()
    dedup = []
    for f in imp_order:
        if all(Cfull.loc[f, k] <= 0.95 for k in dedup):
            dedup.append(f)
    aug_topK = {k: dedup[:k] for k in (30, 40, 50)}

    def run_oof(name, feats, reuse=None):
        cache = os.path.join(HERE, f"oof_{name}.npz")
        if reuse and os.path.exists(reuse):
            z = np.load(reuse); d_sub1 = z["d_sub1"]; r_raw = float(z["r_raw"])
            log(f"[{name}] reuse {os.path.basename(reuse)} raw={r_raw:.4f}")
            return d_sub1, r_raw
        if os.path.exists(cache):
            z = np.load(cache); log(f"[{name}] cached raw={float(z['r_raw']):.4f}")
            return z["d_sub1"], float(z["r_raw"])
        log(f"[{name}] training n={len(feats)} ...")
        t0 = time.time()
        model_delta = E.train_hgb_oof(df, feats, well_arr, fmap_tw)
        r_raw = float(np.sqrt(np.mean((model_delta - tgt) ** 2)))
        d_sub1 = E.apply_pp(md_since, model_delta, pf_delta, **E.PP)
        np.savez_compressed(cache, d_sub1=d_sub1, r_raw=r_raw, fit_t=time.time() - t0)
        log(f"[{name}] raw={r_raw:.4f} pp={pooled(d_sub1):.4f} ({time.time()-t0:.0f}s)")
        return d_sub1, r_raw

    experiments = [
        ("base_top30", top30, os.path.join(ROOT, "EXP", "exp075", "oof_combined_top30.npz")),
        ("base_top50", top50c, os.path.join(ROOT, "EXP", "exp075", "oof_combined_top50.npz")),
        ("top30+exp195", top30 + NEW_UK, None),
        ("top30+pf", top30 + NEW_PF, None),
        ("top30+exp195+pf", top30 + NEW_ALL, None),
        ("top50+exp195+pf", top50c + NEW_ALL, None),
        ("aug_top30", aug_topK[30], None),
        ("aug_top40", aug_topK[40], None),
        ("aug_top50", aug_topK[50], None),
    ]

    ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    rows = []
    for name, feats, reuse in experiments:
        d_sub1, r_raw = run_oof(name, feats, reuse)
        pp = pooled(d_sub1)
        wb, bb = min(((w, pooled(w * d41 + (1 - w) * d_sub1)) for w in ws), key=lambda x: x[1])
        b, wi, tot = decomp(d_sub1 - tgt, well)
        rows.append(dict(set=name, n=len(feats), n_new=sum(f in NEW_ALL for f in feats),
                         raw=r_raw, pp=pp, between=b, within=wi,
                         best_blend=bb, w_best=wb))
        log(f"  -> {name:14} n={len(feats):3d} raw={r_raw:.4f} pp={pp:.4f} "
            f"between={b:.3f} within={wi:.3f} blend={bb:.4f}@w{wb:.2f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "exp202_results.csv"), index=False)
    json.dump({"new_uk": NEW_UK, "new_pf": NEW_PF, "aug_topK": aug_topK},
              open(os.path.join(HERE, "feature_sets_exp202.json"), "w"), ensure_ascii=False, indent=1)
    print("\n=== exp202 results ===")
    print(res.to_string(index=False))

    # ---- 6) figures ----
    # (a) RMSE bars
    fig, ax = plt.subplots(figsize=(11, 6))
    order = ["base_top30", "top30+exp195", "top30+pf", "top30+exp195+pf",
             "base_top50", "top50+exp195+pf", "aug_top30", "aug_top40", "aug_top50"]
    rr = res.set_index("set").loc[[o for o in order if o in res.set.values]]
    x = np.arange(len(rr))
    ax.bar(x, rr["pp"], color=["#888" if "base" in s else "#1f77b4" for s in rr.index])
    for i, (s, row) in enumerate(rr.iterrows()):
        ax.text(i, row["pp"] + 0.005, f"{row['pp']:.3f}", ha="center", fontsize=8)
    base30 = res.set_index("set").loc["base_top30", "pp"]
    ax.axhline(base30, color="crimson", ls=":", label=f"base_top30 = {base30:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(rr.index, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("honest tw-fold OOF pooled RMSE [ft]")
    ax.set_title("exp202: exp075 pool + exp195(K16-kNN) + exp160 128-seed PF → honest RMSE")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(min(rr["pp"]) - 0.15, max(rr["pp"]) + 0.1)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_exp202_rmse.png"), dpi=130); plt.close(fig)

    # (b) importance top20 (new highlighted)
    top = tab.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = ["#d1495b" if c in NEW_ALL else ("#2ca02c" if c.startswith("e70_") else "#1f77b4")
              for c in top.index]
    ax.barh(np.arange(len(top)), top["perm_importance"], color=colors)
    ax.set_yticks(np.arange(len(top))); ax.set_yticklabels(top.index, fontsize=8)
    ax.set_xlabel("permutation importance")
    ax.set_title("exp202 importance top20  (赤=新特徴 UK/PF, 緑=e70, 青=parquet)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_exp202_importance.png"), dpi=130); plt.close(fig)

    # (c) between/within
    fig, ax = plt.subplots(figsize=(11, 6))
    dset = ["base_top30", "top30+exp195", "top30+pf", "top30+exp195+pf"]
    dset = [s for s in dset if s in res.set.values]
    rr2 = res.set_index("set").loc[dset]
    x = np.arange(len(dset))
    ax.bar(x - 0.2, rr2["between"], 0.4, label="between (DCレベルoffset)", color="#d1495b")
    ax.bar(x + 0.2, rr2["within"], 0.4, label="within (井内)", color="#30638e")
    for i, s in enumerate(dset):
        ax.text(i - 0.2, rr2.loc[s, "between"] + 0.03, f"{rr2.loc[s,'between']:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, rr2.loc[s, "within"] + 0.03, f"{rr2.loc[s,'within']:.2f}", ha="center", fontsize=8)
        ax.text(i, max(rr2.loc[s, "between"], rr2.loc[s, "within"]) + 0.3, f"tot {rr2.loc[s,'pp']:.2f}",
                ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(dset, fontsize=9)
    ax.set_ylabel("RMSE 成分 (ft)"); ax.legend()
    ax.set_title("exp202: 新特徴の between/within 分解([[exp143]] 流)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_exp202_decomp.png"), dpi=130); plt.close(fig)

    log("saved fig_exp202_rmse.png / fig_exp202_importance.png / fig_exp202_decomp.png / "
        "exp202_results.csv / combined_importance_exp202.csv")


if __name__ == "__main__":
    main()
