"""
exp143 — likpf(128-seed lik-PF アンサンブル) を HGB に注入する因果テスト。

背景(exp137):
  U2Net(9.30) が HGB(10.41) を上回る ~1ft は、誤差分解で 76% が between-well(井ごとDCレベル)成分。
  PF系特徴を突き合わせると、U2Netの最重要特徴=`likpf_s12/s8/s5`(128-seed尤度加重PFアンサンブル)で、
  HGB(exp075 combined_top30)には likpf も pf_ens も無く、単一 `pf_ancc_delta` に依存。
  → 「U2Netの強さは likpf という特別に強いPF特徴のおかげ?」を、HGBに likpf を足して直接検証。

設計(クリーンA/B, 同一harness):
  - BASE = combined_top30 (exp075と同一: train_hgb_oof[tw-fold warm_start] → apply_pp[pf_ancc9%+ramp])
  - PLUS = combined_top30 + {likpf_s5_d, likpf_s8_d, likpf_s12_d}  (likpfはfeatures_cache.pklから, delta空間)
  - 変えるのは likpf 3列の有無のみ。fold/pp/HGBパラメータ/eval点 すべて固定。
  - 評価 = pooled RMSE と between/within 分解。HGBの between が 8.08→6.97(U2Net)に近づけば「特徴が主因」。

注: likpf は U2Net側パイプライン(公開SCA-U2Net NB)産。eval点整合は md_since 一致で検証(幾何量, PF実装非依存)。
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075")); from build_exp070_feats import EXP070_FEATS

CACHE = os.path.join(ROOT, "EXP", "exp137", "features_cache.pkl")
LIKPF_COLS = [33, 34, 35]                 # likpf_s5_d, likpf_s8_d, likpf_s12_d  (U2Net FEATURE_NAMES index)
LIKPF_NAMES = ["likpf_s5_d", "likpf_s8_d", "likpf_s12_d"]
TOP30 = json.load(open(os.path.join(ROOT, "EXP", "exp075", "feature_sets.json")))["combined_top30"]


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def decomp(residual, well):
    """pooled RMSE^2 = between_MS + within_MS (point-weighted, クロス項0で厳密)."""
    df = pd.DataFrame({"w": well, "r": residual})
    mu = df.groupby("w")["r"].transform("mean").values
    within = residual - mu
    bms, wms = np.mean(mu ** 2), np.mean(within ** 2)
    return np.sqrt(bms), np.sqrt(wms), np.sqrt(bms + wms), bms, wms


def main():
    # ---- 1) canonical 点集合 + aligned df ----
    d34 = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    well = d34["well"].astype(str); tgt = d34["target"].astype(np.float64)
    df = E.load_aligned(well, tgt)                       # exp059 sub1 parquet を npz点順へ
    z70 = np.load(os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz"), allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well), "exp070 well order mismatch"
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    log(f"df ready: {df.shape}")

    # ---- 2) tw-fold map (exp041 machinery) ----
    _, _, _, fmap_tw, _ = E.build_exp041_oof()

    # ---- 3) likpf を cache から整合注入 (md_since一致で検証) ----
    wd = joblib.load(CACHE)
    cache_lp = {e["wid"]: e["features"][:, LIKPF_COLS].astype(np.float32) for e in wd}
    cache_md = {e["wid"]: np.asarray(e["md_since"], np.float64) for e in wd}
    well_df = df["well"].to_numpy().astype(str)
    md_df = df["md_since"].to_numpy(np.float64)
    likpf = np.full((len(df), 3), np.nan, np.float32)
    i, nbad = 0, 0
    while i < len(df):
        w = well_df[i]; j = i
        while j < len(df) and well_df[j] == w:
            j += 1
        n = j - i
        lp, cmd = cache_lp[w], cache_md[w]
        assert lp.shape[0] == n, f"{w}: cache {lp.shape[0]} != df {n}"
        if not np.allclose(md_df[i:j], cmd, atol=1e-2):
            nbad += 1
        likpf[i:j] = lp
        i = j
    assert nbad == 0, f"md_since不一致 {nbad}井 → eval点アライン失敗"
    assert not np.isnan(likpf).any()
    for c, name in enumerate(LIKPF_NAMES):
        df[name] = likpf[:, c]
    log(f"likpf injected & aligned (md_since一致 全773井). likpf_s12 corr_target={np.corrcoef(likpf[:,2], tgt)[0,1]:.3f}")

    # ---- 4) A/B 学習 ----
    well_arr = well
    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)

    def run_variant(tag, feats):
        cache = os.path.join(HERE, f"oof_{tag}.npz")
        if os.path.exists(cache):
            z = np.load(cache); log(f"[{tag}] cached raw={float(z['r_raw']):.4f}")
            return z["d_sub1"], float(z["r_raw"])
        log(f"[{tag}] training n_feat={len(feats)} ...")
        t0 = time.time()
        model_delta = E.train_hgb_oof(df, feats, well_arr, fmap_tw)
        r_raw = float(np.sqrt(np.mean((model_delta - tgt) ** 2)))
        d_sub1 = E.apply_pp(md_since, model_delta, pf_delta, **E.PP)
        np.savez_compressed(cache, d_sub1=d_sub1, r_raw=r_raw, fit_t=time.time() - t0)
        log(f"[{tag}] raw={r_raw:.4f} pp={np.sqrt(np.mean((d_sub1-tgt)**2)):.4f} ({time.time()-t0:.0f}s)")
        return d_sub1, r_raw

    base_d, base_raw = run_variant("base_top30", TOP30)
    plus_d, plus_raw = run_variant("plus_likpf", TOP30 + LIKPF_NAMES)

    # ---- 5) 分解 (residual = d_sub1 - target = pred_tvt - true_tvt) ----
    res_persist = -tgt
    res_base = base_d - tgt
    res_plus = plus_d - tgt

    # U2Net 参照 (retrain refined OOF)
    u2 = pd.read_csv(os.path.join(ROOT, "EXP", "exp137", "retrain", "keep_pos", "oof.csv"))
    res_u2 = (u2["pred_tvt"].values - u2["true_tvt"].values)
    well_u2 = u2["wid"].values

    rows = {}
    print("\n=== between(DCレベル) / within(井内) 分解 [point-weighted] ===")
    print(f"{'model':18s} {'between':>9s} {'within':>9s} {'total':>9s} {'between%':>8s}")
    for name, res, wl in [("persistence", res_persist, well), ("HGB base(top30)", res_base, well),
                          ("HGB +likpf", res_plus, well), ("U2Net refined", res_u2, well_u2)]:
        b, w, t, bms, wms = decomp(res, wl)
        rows[name] = (b, w, t, bms, wms)
        print(f"{name:18s} {b:9.4f} {w:9.4f} {t:9.4f} {100*bms/(bms+wms):7.1f}%")

    # gap 帰属: base vs plus, base vs U2Net
    def attribute(a, b, label):
        ba, wa, ta, bmsa, wmsa = rows[a]; bb, wb, tb, bmsb, wmsb = rows[b]
        gap = ta**2 - tb**2
        print(f"\n--- {label}:  {a}({ta:.4f}) → {b}({tb:.4f})  ΔRMSE={ta-tb:+.4f} ---")
        if abs(gap) > 1e-9:
            print(f"  between寄与 {bmsa-bmsb:+.4f} ({100*(bmsa-bmsb)/gap:5.1f}%) : RMSE {ba:.3f}→{bb:.3f} ({ba-bb:+.3f})")
            print(f"  within 寄与 {wmsa-wmsb:+.4f} ({100*(wmsa-wmsb)/gap:5.1f}%) : RMSE {wa:.3f}→{wb:.3f} ({wa-wb:+.3f})")

    attribute("HGB base(top30)", "HGB +likpf", "likpf注入の効果")
    attribute("HGB base(top30)", "U2Net refined", "残るU2Netとの差(参考)")

    print(f"\n[要点] HGB base total={rows['HGB base(top30)'][2]:.4f} / +likpf={rows['HGB +likpf'][2]:.4f} / U2Net={rows['U2Net refined'][2]:.4f}")
    print(f"       HGB base between={rows['HGB base(top30)'][0]:.3f} → +likpf={rows['HGB +likpf'][0]:.3f} (U2Net={rows['U2Net refined'][0]:.3f})")

    # ---- 6) plot ----
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try: import japanize_matplotlib  # noqa
    except Exception: pass
    names = ["persistence", "HGB base(top30)", "HGB +likpf", "U2Net refined"]
    bet = [rows[n][0] for n in names]; wit = [rows[n][1] for n in names]; tot = [rows[n][2] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - 0.22, bet, 0.4, label="between (DCレベルoffset)", color="#d1495b")
    ax.bar(x + 0.22, wit, 0.4, label="within (井内変動)", color="#30638e")
    for i, n in enumerate(names):
        ax.text(i - 0.22, bet[i] + 0.08, f"{bet[i]:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.22, wit[i] + 0.08, f"{wit[i]:.2f}", ha="center", fontsize=9)
        ax.text(i, max(bet[i], wit[i]) + 0.5, f"tot {tot[i]:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("RMSE 成分 (ft)")
    ax.set_title("exp143: likpf を HGB に注入 → between/within 分解\n(HGBのbetweenがU2Netに近づけば『likpf=強い特徴』が主因)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "exp143_decomp.png"), dpi=130)
    log("saved exp143_decomp.png")


if __name__ == "__main__":
    main()
