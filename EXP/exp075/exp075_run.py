"""
exp075 — exp072 の top50 特徴に exp070 の特徴(GR/幾何/近傍幾何/地層)を加えて効果を見る。
手順(ユーザー依頼):
  1. exp072 top50(parquet)+ exp070 特徴29(全点・npz整列, build_exp070_feats.py)を **混ぜる**。
  2. **ほぼ同じ特徴(|corr|>0.98)だけ事前に除去**(top50優先で残し e70 側の重複を落とす)。
  3. 全部で **HGB 学習 → permutation importance 算出**(どの e70 特徴が効くか可視化)。
  4. exp072 と同じく **冗長畳み込み(|corr|>0.95)+ importance 下位カット(top-K)** で候補セットを作り、
     各セットを **honest tw-fold OOF(単一HGB, exp071_run 流用)で実測 RMSE 比較** → 最適セット探索。

baseline = exp072 top50(parquet のみ) honest = 10.6687(exp072 oof_top50.npz 流用)。
評価 = sub_1 単体 honest pooled RMSE(apply_pp)。参考 best blend(×exp041)も併記。

usage: python3 EXP/exp075/exp075_run.py
"""
import os, sys, time, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
from build_exp070_feats import EXP070_FEATS

PRE_DEDUP = 0.98     # 「ほぼ同じ」= 事前除去のしきい
RED_DEDUP = 0.95     # exp072 と同じ冗長畳み込み
KS = [50, 40, 30, 20]
TOP50_JSON = os.path.join(ROOT, "EXP", "exp072", "feature_sets.json")
EXP070_NPZ = os.path.join(HERE, "exp070_feats.npz")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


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
    log(f"  importance-fit done ({time.time()-t0:.0f}s) holdout RMSE={np.sqrt(np.mean((m.predict(df.iloc[ei][feats])-y[ei])**2)):.3f}")
    pi = permutation_importance(m, df.iloc[ei][feats], y[ei], n_repeats=5, random_state=0, n_jobs=-1)
    return pd.Series(pi.importances_mean, index=feats)


def main():
    # 1) canonical + exp041 OOF
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    aw, bw, group_map, fmap_tw, pooled41 = E.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 OOF = {r41:.4f}  flat={np.sqrt(np.mean(tgt**2)):.4f}")

    # 2) parquet top50 + 3) exp070 features(整列確認して結合)
    df = E.load_aligned(well, tgt)
    top50 = json.load(open(TOP50_JSON))["top50"]
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well), "exp070_feats well order != npz"
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    e70cols = ["e70_" + k for k in EXP070_FEATS]
    pool = list(top50) + e70cols
    log(f"combined pool: top50({len(top50)}) + exp070({len(e70cols)}) = {len(pool)}")

    well_arr = well
    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)

    # 2-pre) ほぼ同じ特徴を事前除去(top50 を優先保持 → e70 の重複を落とす)
    rng = np.random.default_rng(0); sub = rng.choice(len(df), 100_000, replace=False)
    Cabs = df.iloc[sub][pool].corr().abs()
    kept = []; dropped = []
    for f in pool:                                   # top50 が先頭 → 優先保持
        dup = [k for k in kept if Cabs.loc[f, k] > PRE_DEDUP]
        if dup:
            dropped.append((f, dup[0], float(Cabs.loc[f, dup[0]])))
        else:
            kept.append(f)
    log(f"pre-dedup@{PRE_DEDUP}: pool {len(pool)} -> {len(kept)} (除去 {len(dropped)})")
    for f, k, c in dropped:
        log(f"    drop {f}  (≈{k}, corr={c:.3f})")

    # 3) 全部混ぜて importance
    y = tgt
    folds = df["well"].map(fmap_tw).to_numpy()
    imp = perm_importance(df, kept, y, folds)
    tab = pd.DataFrame({"perm_importance": imp})
    tab["is_e70"] = [c.startswith("e70_") for c in tab.index]
    # |corr_target|
    ct = {}
    for c in kept:
        x = df[c].to_numpy(np.float64); m = np.isfinite(x)
        ct[c] = abs(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 1000 and np.std(x[m]) > 1e-9 else 0.0
    tab["abs_corr_target"] = pd.Series(ct)
    tab = tab.sort_values(["perm_importance", "abs_corr_target"], ascending=False)
    tab.to_csv(os.path.join(HERE, "combined_importance.csv"))
    log("\n=== combined importance: e70 特徴の順位 ===")
    for c in tab.index:
        if c.startswith("e70_") or tab.loc[c, "perm_importance"] > 0.003:
            mark = " <<E70" if c.startswith("e70_") else ""
            log(f"  {c:20} imp={tab.loc[c,'perm_importance']:8.4f} |corr_t|={tab.loc[c,'abs_corr_target']:.3f}{mark}")

    # 4) 冗長畳み込み + top-K 候補
    order = tab.index.tolist()
    Cabs2 = df.iloc[sub][kept].corr().abs()
    dedup = []
    for f in order:
        if all(Cabs2.loc[f, k] <= RED_DEDUP for k in dedup):
            dedup.append(f)
    log(f"redundancy-collapse@{RED_DEDUP}: {len(kept)} -> {len(dedup)}")
    sets = {f"combined_all{len(dedup)}": dedup}
    for k in KS:
        sets[f"combined_top{k}"] = dedup[:k]

    def pooled(dd):
        return float(np.sqrt(np.mean((dd - tgt) ** 2)))

    def blends(d_sub1):
        ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)
        wb, bb = min(((w, pooled(w * d41 + (1 - w) * d_sub1)) for w in ws), key=lambda x: x[1])
        return wb, bb, pooled(0.90 * d41 + 0.10 * d_sub1)

    rows = []
    # baseline: exp072 top50 (parquet only)
    zt = np.load(os.path.join(ROOT, "EXP", "exp072", "oof_top50.npz"))
    d_b = zt["d_sub1"]; wb, bb, b90 = blends(d_b)
    rows.append(dict(set="exp072_top50(parquetのみ)", n=50, raw_rmse=float(zt["r_raw"]),
                     pp_rmse=pooled(d_b), best_blend=bb, w_best=wb, blend_w90=b90, n_e70=0, fit_sec=float("nan")))
    log(f"[baseline exp072_top50] apply_pp={pooled(d_b):.4f}")

    for name, fs in sets.items():
        cache = os.path.join(HERE, f"oof_{name}.npz")
        n_e70 = sum(c.startswith("e70_") for c in fs)
        if os.path.exists(cache):
            z = np.load(cache); d_sub1 = z["d_sub1"]; r_raw = float(z["r_raw"]); fit_t = float(z["fit_t"])
            log(f"[{name}] n={len(fs)} e70={n_e70} (cached)")
        else:
            log(f"[{name}] n={len(fs)} e70={n_e70} training honest tw-fold OOF ...")
            t0 = time.time()
            model_delta = E.train_hgb_oof(df, fs, well_arr, fmap_tw)
            fit_t = time.time() - t0
            r_raw = float(np.sqrt(np.mean((model_delta - tgt) ** 2)))
            d_sub1 = E.apply_pp(md_since, model_delta, pf_delta, **E.PP)
            np.savez_compressed(cache, d_sub1=d_sub1, r_raw=r_raw, fit_t=fit_t)
        wb, bb, b90 = blends(d_sub1)
        rows.append(dict(set=name, n=len(fs), raw_rmse=r_raw, pp_rmse=pooled(d_sub1),
                         best_blend=bb, w_best=wb, blend_w90=b90, n_e70=n_e70, fit_sec=fit_t))
        log(f"  -> n={len(fs):3d} e70={n_e70:2d}  raw={r_raw:.4f}  apply_pp={pooled(d_sub1):.4f}  "
            f"best_blend={bb:.4f}@w{wb:.2f}  fit={fit_t:.0f}s")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "exp075_results.csv"), index=False)
    json.dump({k: v for k, v in sets.items()}, open(os.path.join(HERE, "feature_sets.json"), "w"),
              ensure_ascii=False, indent=1)
    print("\n=== exp075: top50 + exp070特徴 × honest RMSE ===")
    print(res.to_string(index=False))

    # 図
    base = res.loc[res["set"].str.startswith("exp072"), "pp_rmse"].iloc[0]
    plot_df = res[~res["set"].str.startswith("exp072")].sort_values("n")
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.plot(plot_df["n"], plot_df["pp_rmse"], "o-", color="#1f77b4", label="combined sub_1 honest (apply_pp)")
    ax.plot(plot_df["n"], plot_df["best_blend"], "^-", color="#2ca02c", alpha=0.8, label="combined best blend(×exp041)")
    ax.axhline(base, color="crimson", ls=":", label=f"exp072 top50(parquetのみ) = {base:.3f}")
    ax.axhline(r41, color="purple", ls=":", alpha=0.6, label=f"exp041 単体 = {r41:.3f}")
    for _, rr in plot_df.iterrows():
        ax.annotate(f"{rr['set'].replace('combined_','')}\n{rr['pp_rmse']:.3f}(e70={rr['n_e70']})",
                    (rr["n"], rr["pp_rmse"]), textcoords="offset points", xytext=(4, 6), fontsize=8)
    ax.set_xlabel("特徴数"); ax.set_ylabel("honest tw-fold OOF pooled RMSE [ft]")
    ax.set_title("exp075: exp072 top50 + exp070特徴 → 刈り込み × honest RMSE\n(exp070の近傍幾何/GRは top50 に上乗せするか?)", fontsize=12)
    ax.legend(fontsize=9); ax.grid(alpha=0.3); fig.tight_layout()
    p = os.path.join(HERE, "fig_exp075_rmse.png"); fig.savefig(p, dpi=130); plt.close(fig)
    log(f"saved {p} / exp075_results.csv / combined_importance.csv / feature_sets.json")


if __name__ == "__main__":
    main()
