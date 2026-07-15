"""exp234 Option A: CatBoost(exp218)の幾何特徴 `exp195_d` を exp233 M3 に差し替えて再学習し、
773井 honest CV を測る。

★exp218 CB との差は **特徴 1 列だけ**。学習器(CatBoost params)・fold(typewell 5-fold)・ES 分割
(rng seed 0)・target・apply_pp・評価パスは exp218_run.py の関数をそのまま import して使うので
**bit レベルで同一プロトコル**。ベースライン(aug_top50, CPU OOF 8.2548)はキャッシュを再評価して bit-check。

configs:
  aug_top50            : exp218 deployed(= exp195_d を含む50列, 重要度 rank 0)。キャッシュ再評価。
  aug_top50_m3swap     : 同じ50列だが **exp195_d の値を m3_d に差し替え**(★ユーザ案 A の本体)
  aug_top50_m3add      : aug_top50 + m3_d を51列目に**追加**(exp195_d も残す = 置換でなく併用)
  aug_top50_m3geo      : m3swap + **素の幾何特徴**(m3_dhat_raw/m3_dhat_sm/m3_dd/m3_rot)を追加
                         ([[exp233]] の「予測値でなく素の特徴を渡せ」案の検証)

  EXP/exp008/.venv/bin/python EXP/exp234/cb234.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp218"))
import exp071_run as E                     # noqa: E402  load_aligned / apply_pp / PP / build_exp041_oof
from build_exp070_feats import EXP070_FEATS  # noqa: E402
import exp218_run as CB                    # noqa: E402  train_oof / decomp / log (bit 同一プロトコル)

CANON = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
EXP070_NPZ = os.path.join(ROOT, "EXP", "exp075", "exp070_feats.npz")
FS202_JSON = os.path.join(ROOT, "EXP", "exp202", "feature_sets_exp202.json")
FEATS202 = os.path.join(ROOT, "EXP", "exp202", "exp202_feats.npz")
OOF_M3 = os.path.join(HERE, "oof_m3.npz")
CB218_CACHE = os.path.join(ROOT, "EXP", "exp218", "oof_cb__aug_top50.npz")

NEW_ALL = CB.NEW_UK + CB.NEW_PF          # ["exp195_d"] + 7 PF cols
M3_GEO = ["m3_dhat_raw", "m3_dhat_sm", "m3_dd", "m3_rot"]
log = CB.log


def main():
    t0 = time.time()
    d = np.load(CANON, allow_pickle=True)
    tgt = d["target"].astype(np.float64)
    well = d["well"].astype(str)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    aw, bw, group_map, fmap_tw, _ = E.build_exp041_oof()
    d41 = np.array([aw[w] for w in well]) * sel + np.array([bw[w] for w in well]) * uk
    log(f"points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f}")

    # ---- 特徴プール(exp218 と同一) ----
    df = E.load_aligned(well, tgt)
    z70 = np.load(EXP070_NPZ, allow_pickle=True)
    assert np.array_equal(z70["well"].astype(str), well)
    for k in EXP070_FEATS:
        df["e70_" + k] = z70[k].astype(np.float32)
    zf = np.load(FEATS202, allow_pickle=True)
    assert np.array_equal(zf["well"].astype(str), well)
    for c in NEW_ALL:
        df[c] = zf[c].astype(np.float32)

    # ---- exp233 M3 ----
    zm = np.load(OOF_M3, allow_pickle=True)
    assert np.array_equal(zm["well"].astype(str), well), "oof_m3 の点順が canonical と不一致"
    for c in ["m3_d", "m2_d"] + M3_GEO:
        df[c] = zm[c].astype(np.float32)
    r195 = float(np.sqrt(np.mean((zf["exp195_d"].astype(np.float64) - tgt) ** 2)))
    rm3 = float(np.sqrt(np.mean((zm["m3_d"].astype(np.float64) - tgt) ** 2)))
    log(f"geometry arm as raw feature: exp195_d {r195:.4f} → m3_d {rm3:.4f} ({rm3-r195:+.4f})")

    fs202 = json.load(open(FS202_JSON))
    aug50 = list(fs202["aug_topK"]["50"])
    assert aug50[0] == "exp195_d", "aug_top50 の rank0 が exp195_d でない(前提崩れ)"
    aug50_m3 = ["m3_d" if c == "exp195_d" else c for c in aug50]     # ★値でなく列名ごと差替
    aug50_m2 = ["m2_d" if c == "exp195_d" else c for c in aug50]     # M2 版(exp233 honest 最良)

    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)

    CONFIGS = {
        "aug_top50":        aug50,                     # exp218 deployed(キャッシュ)
        "aug_top50_m3swap": aug50_m3,                  # ★案A本体(M3)
        "aug_top50_m3add":  aug50 + ["m3_d"],          # 併用(51列)
        "aug_top50_m3geo":  aug50_m3 + M3_GEO,         # swap + 素の幾何特徴(54列)
        "aug_top50_m2swap": aug50_m2,                  # M2 差替(honest 最良の幾何アーム)
        "aug_top50_m2add":  aug50 + ["m2_d"],          # M2 併用(51列)
        "aug_top50_m3addgeo": aug50 + ["m3_d"] + M3_GEO,   # 併用(M3) + 素の幾何特徴(55列)
        "aug_top50_m2addgeo": aug50 + ["m2_d"] + M3_GEO,   # ★最良(m2add)に素の幾何特徴を追加(55列)
        "aug_top50_m23add":  aug50 + ["m2_d", "m3_d"],     # M2+M3 両方を併用(52列)
    }
    for name, feats in CONFIGS.items():
        miss = [c for c in feats if c not in df.columns]
        assert not miss, f"[{name}] missing: {miss}"
    log(f"configs: {[(k, len(v)) for k, v in CONFIGS.items()]}")

    ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)

    def pooled(x):
        return float(np.sqrt(np.mean((x - tgt) ** 2)))

    def evaluate(d_sub1):
        pp = pooled(d_sub1)
        wb, bb = min(((w, pooled(w * d41 + (1 - w) * d_sub1)) for w in ws), key=lambda x: x[1])
        b, wi, _ = CB.decomp(d_sub1 - tgt, well)
        return dict(pp=pp, between=b, within=wi, best_blend=bb, w_best=wb)

    rows = []
    for name, feats in CONFIGS.items():
        cache = os.path.join(HERE, f"oof_cb__{name}.npz")
        if name == "aug_top50" and not os.path.exists(cache):
            cache = CB218_CACHE                        # exp218 の既存キャッシュを再利用(bit-check)
        if os.path.exists(cache):
            z = np.load(cache)
            d_sub1 = z["d_sub1"]; r_raw = float(z["r_raw"])
            log(f"[cb {name:18s}] cached raw={r_raw:.4f}")
        else:
            log(f"=== cb / {name} (n={len(feats)}) ===")
            t1 = time.time()
            model_delta = CB.train_oof("cb", df, feats, well, fmap_tw)
            r_raw = float(np.sqrt(np.mean((model_delta - tgt) ** 2)))
            d_sub1 = E.apply_pp(md_since, model_delta, pf_delta, **E.PP)
            np.savez_compressed(os.path.join(HERE, f"oof_cb__{name}.npz"),
                                d_sub1=d_sub1, r_raw=r_raw, fit_t=time.time() - t1)
        ev = evaluate(d_sub1)
        rows.append(dict(config=name, n_feat=len(feats), raw=r_raw, **ev))
        log(f"  -> cb {name:18s} raw={r_raw:.4f} pp={ev['pp']:.4f} blend41={ev['best_blend']:.4f}")

    res = pd.DataFrame(rows)
    base = res.loc[res.config == "aug_top50", "pp"].iloc[0]
    res["vs_base"] = res["pp"] - base
    res.to_csv(os.path.join(HERE, "exp234_cb_results.csv"), index=False)

    print("\n=== exp234 Option A: CB 特徴 exp195_d → m3_d 差替 (773 honest tw-fold OOF) ===")
    print(res[["config", "n_feat", "raw", "pp", "vs_base", "between", "within", "best_blend"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n  baseline(aug_top50, exp218 CB CPU-OOF) = {base:.4f}  (exp218 報告 8.2548)")

    # 井単位 bootstrap(pp ベース)
    print("\n=== 井単位 bootstrap (vs baseline, B=3000) ===")
    zb = {r["config"]: np.load(os.path.join(HERE, f"oof_cb__{r['config']}.npz"))["d_sub1"]
          if os.path.exists(os.path.join(HERE, f"oof_cb__{r['config']}.npz"))
          else np.load(CB218_CACHE)["d_sub1"] for _, r in res.iterrows()}
    uw, inv = np.unique(well, return_inverse=True)
    nW = len(uw)
    sse = {c: np.bincount(inv, weights=(v - tgt) ** 2, minlength=nW) for c, v in zb.items()}
    cnt = np.bincount(inv, minlength=nW).astype(float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, nW, size=(3000, nW))
    bt = {c: np.sqrt(sse[c][idx].sum(1) / cnt[idx].sum(1)) for c in sse}
    for c in res.config:
        if c == "aug_top50":
            continue
        dd = bt[c] - bt["aug_top50"]
        print(f"  {c:18s}: Δ={np.mean(bt[c])-np.mean(bt['aug_top50']):+.4f} "
              f"95%CI[{np.percentile(dd,2.5):+.4f},{np.percentile(dd,97.5):+.4f}] "
              f"P(改善)={float((dd<0).mean()):.3f}")
    log(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
