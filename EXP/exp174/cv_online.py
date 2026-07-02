"""
exp174 — online training(cal-zone augmentation)効果の honest CV 시뮬레이션(2×2 factorial)。

test = 常に fold F の実 eval-zone base サンプル(exp170_train_aug50.parquet)。
tw 5-fold OOF、fold ごとに 4 種の学習集合で HGB(exp170 と同一 warm_start 早停止 → best_it staged 予測)を fit:

  base         : 他 fold の base のみ                    (= exp170 aug_top50, 期待 8.4275)
  +aug         : base + 他 fold の augmented              (augmentation 単体, テスト覗き無し)
  +online      : base + fold F の augmented               (online training 単体, pseudo-test 適応)
  +aug+online  : base + 他fold aug + fold F aug           (公開NB 相当)

online training の効果 = (+aug+online) − (+aug)。apply_pp(α1/τ85/w_pf.09) 後の pooled RMSE で比較 +
between/within 分解 + typewell-group bootstrap で P(改善)。

  EXP/exp008/.venv/bin/python EXP/exp174/cv_online.py
"""
import os, sys, time, json, glob, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E

PARQUET = os.path.join(ROOT, "EXP", "exp170", "exp170_train_aug50.parquet")
FEAT50 = json.load(open(os.path.join(ROOT, "EXP", "exp170", "feature_sets_exp170.json")))["aug_topK"]["50"]
HGB_KW = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
              l2_regularization=10.0, max_bins=255, random_state=0)   # exp071/075/170 と同一
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)
ES_STEP, ES_PATIENCE, ES_MAXCAP = 50, 3, 1500
EXPERIMENTS = ["base", "+aug", "+online", "+aug+online"]


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha


def decomp(residual, well):
    dfd = pd.DataFrame({"w": well, "r": residual})
    mu = dfd.groupby("w")["r"].transform("mean").values
    within = residual - mu
    bms, wms = np.mean(mu ** 2), np.mean(within ** 2)
    return np.sqrt(bms), np.sqrt(wms), np.sqrt(bms + wms)


def fit_es(Xf, yf, Xe, ye):
    """warm_start で 50 本ずつ足し well-holdout RMSE で best_iter(exp170 と同一)。"""
    m = HistGradientBoostingRegressor(warm_start=True, max_iter=ES_STEP, early_stopping=False, **HGB_KW)
    best_rmse, best_it, bad, it = np.inf, ES_STEP, 0, ES_STEP
    while it <= ES_MAXCAP:
        m.max_iter = it
        m.fit(Xf, yf)
        r = float(np.sqrt(np.mean((m.predict(Xe) - ye) ** 2)))
        if r < best_rmse - 1e-4:
            best_rmse, best_it, bad = r, it, 0
        else:
            bad += 1
            if bad >= ES_PATIENCE:
                break
        it += ES_STEP
    return m, best_it, best_rmse


def staged_at(m, X, best_it):
    for j, p in enumerate(m.staged_predict(X), start=1):
        if j == best_it:
            return p
    return m.predict(X)


def main():
    t0 = time.time()
    # ---- folds (exp170 と同一 tw 5-fold) ----
    _, _, group_map, fmap_tw, _ = E.build_exp041_oof()

    # ---- base(実 eval)= exp170_train_aug50.parquet ----
    base = pd.read_parquet(PARQUET)
    base["fold"] = base["well"].map(fmap_tw)
    assert base["fold"].notna().all(), "fold map incomplete for base wells"
    log(f"base rows={len(base):,}  wells={base['well'].nunique()}  folds={sorted(base['fold'].unique())}")

    # ---- augmented cal-zone サンプル ----
    # ★単一 scheme に固定(build_aug_feats.py の生成設定と一致させる)。glob を pfx+ns{NS}_mk{MK} にピンして混入防止。
    #   AUG_LAT=1 → lateral 版(aug_lat_*)を読む。ns 混在は si0 が常に k 開始点で重複するため。
    AUG_NS = int(os.environ.get("AUG_NS", "1"))
    AUG_MK = int(os.environ.get("AUG_MK", "20"))
    AUG_LAT = os.environ.get("AUG_LAT", "0") == "1"
    pfx = "aug_lat_" if AUG_LAT else "aug_"
    aug_files = sorted(glob.glob(os.path.join(HERE, "wf_aug", f"{pfx}si*_ns{AUG_NS}_mk{AUG_MK}.parquet")))
    aug_files = [f for f in aug_files if "_lim" not in os.path.basename(f)]   # full のみ
    assert aug_files, f"wf_aug/{pfx}si*_ns{AUG_NS}_mk{AUG_MK}.parquet が無い(build_aug_feats.py を先に走らせる)"
    log(f"aug scheme: {'LATERAL' if AUG_LAT else 'cal-zone(k=min_known)'}  ns={AUG_NS} mk={AUG_MK}")
    aug = pd.concat([pd.read_parquet(f) for f in aug_files], ignore_index=True)
    aug["fold"] = aug["well"].map(fmap_tw)
    aug = aug[aug["fold"].notna()].reset_index(drop=True)
    # target NaN(UK失敗の稀行など)を落とす
    aug = aug[aug["target"].notna()].reset_index(drop=True)
    log(f"aug rows={len(aug):,}  wells={aug['well'].nunique()}  files={[os.path.basename(f) for f in aug_files]}")

    # numpy 化
    Xb = base[FEAT50].to_numpy(np.float32); yb = base["target"].to_numpy(np.float32)
    fb = base["fold"].to_numpy(int); wb = base["well"].to_numpy(str)
    md_b = base["md_since"].to_numpy(np.float64); pf_b = base["pf_ancc_delta"].to_numpy(np.float64)
    Xa = aug[FEAT50].to_numpy(np.float32); ya = aug["target"].to_numpy(np.float32)
    fa = aug["fold"].to_numpy(int); wa = aug["well"].to_numpy(str)

    K = 5
    rng = np.random.default_rng(0)
    # test = base_F。各実験の OOF 予測(raw delta)を貯める
    preds = {e: np.zeros(len(base), np.float64) for e in EXPERIMENTS}
    for f in range(K):
        te = fb == f
        tr_b = fb != f
        tr_wells = np.unique(wb[tr_b])
        es_wells = set(rng.choice(tr_wells, max(1, len(tr_wells) // 10), replace=False))
        es_arr = np.array(list(es_wells))
        es_b = np.isin(wb, es_arr) & tr_b                        # 早停止 holdout(base のみ, 全実験共通)
        fit_b = tr_b & ~es_b
        Xe, ye = Xb[es_b], yb[es_b]                              # es は全実験で同一 base holdout
        # aug も es-holdout 井を除外 → 全 arm で es を真の holdout に(best_it 選択を honest 化)
        aug_other = (fa != f) & (~np.isin(wa, es_arr))
        aug_F = fa == f                                          # fold-F 井(es_wells は非F なので既に交わらない)
        pools = {
            "base":        (Xb[fit_b], yb[fit_b]),
            "+aug":        (np.vstack([Xb[fit_b], Xa[aug_other]]), np.concatenate([yb[fit_b], ya[aug_other]])),
            "+online":     (np.vstack([Xb[fit_b], Xa[aug_F]]),     np.concatenate([yb[fit_b], ya[aug_F]])),
            "+aug+online": (np.vstack([Xb[fit_b], Xa[aug_other], Xa[aug_F]]),
                            np.concatenate([yb[fit_b], ya[aug_other], ya[aug_F]])),
        }
        for e in EXPERIMENTS:
            Xf, yf = pools[e]
            tf = time.time()
            m, best_it, es_rmse = fit_es(Xf, yf, Xe, ye)
            preds[e][te] = staged_at(m, Xb[te], best_it)
            log(f"  fold{f} {e:12} n_fit={len(yf):>9,} best_it={best_it:4d} es={es_rmse:.4f} ({time.time()-tf:.0f}s)")

    tgt = yb.astype(np.float64)
    rows = []
    resid = {}
    for e in EXPERIMENTS:
        d = apply_pp(md_b, preds[e], pf_b, **PP)
        r = d - tgt
        resid[e] = r
        pp = float(np.sqrt(np.mean(r ** 2)))
        raw = float(np.sqrt(np.mean((preds[e] - tgt) ** 2)))
        b, wi, tot = decomp(r, wb)
        rows.append(dict(exp=e, raw=raw, pp=pp, between=b, within=wi))
        log(f"  {e:12} raw={raw:.4f} pp={pp:.4f} between={b:.3f} within={wi:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "cv_online_results.csv"), index=False)
    print("\n=== exp174 online-training 2×2 factorial (honest tw-fold OOF, apply_pp) ===")
    print(res.to_string(index=False))

    online_effect = res.set_index("exp").loc["+aug+online", "pp"] - res.set_index("exp").loc["+aug", "pp"]
    online_alone = res.set_index("exp").loc["+online", "pp"] - res.set_index("exp").loc["base", "pp"]
    aug_effect = res.set_index("exp").loc["+aug", "pp"] - res.set_index("exp").loc["base", "pp"]
    log(f"\naugmentation 効果(+aug − base)        = {aug_effect:+.4f} ft")
    log(f"online 単体   (+online − base)          = {online_alone:+.4f} ft")
    log(f"online 効果   (+aug+online − +aug)       = {online_effect:+.4f} ft   ★公開NB の A/B と同型")

    # ---- typewell-group bootstrap: P(+aug+online < +aug) ----
    wells = np.array(sorted(set(wb)))
    w_idx = {w: np.where(wb == w)[0] for w in wells}
    grp = np.array([group_map.get(w, -1) for w in wells])
    ugrp = np.unique(grp)
    B = 1000
    better = 0; deltas = []
    rb = np.random.default_rng(1)
    r_a = resid["+aug"]; r_ao = resid["+aug+online"]
    for _ in range(B):
        samp_g = rb.choice(ugrp, len(ugrp), replace=True)
        idx = np.concatenate([w_idx[w] for g in samp_g for w in wells[grp == g]])
        da = np.sqrt(np.mean(r_a[idx] ** 2)); dao = np.sqrt(np.mean(r_ao[idx] ** 2))
        deltas.append(dao - da); better += (dao < da)
    deltas = np.array(deltas)
    log(f"bootstrap(group) P(+aug+online < +aug) = {better/B:.3f}  Δpp mean={deltas.mean():+.4f} "
        f"[p5 {np.percentile(deltas,5):+.4f}, p95 {np.percentile(deltas,95):+.4f}]")

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(EXPERIMENTS))
    pp = res.set_index("exp").loc[EXPERIMENTS, "pp"].values
    ax[0].bar(x, pp, color=["#888", "#4c78a8", "#f58518", "#54a24b"])
    for i, v in enumerate(pp):
        ax[0].text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)
    ax[0].axhline(pp[0], color="crimson", ls=":", label=f"base={pp[0]:.3f}")
    ax[0].set_xticks(x); ax[0].set_xticklabels(EXPERIMENTS, rotation=15)
    ax[0].set_ylabel("honest tw-fold OOF pooled RMSE [ft]"); ax[0].legend()
    ax[0].set_title("exp174: online training 2×2 factorial")
    ax[0].set_ylim(pp.min() - 0.1, pp.max() + 0.08)
    ax[1].hist(deltas, bins=40, color="#54a24b", alpha=0.8)
    ax[1].axvline(0, color="k", ls="--")
    ax[1].set_xlabel("Δpp = (+aug+online) − (+aug)  [ft]")
    ax[1].set_title(f"group bootstrap  P(改善)={better/B:.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_exp174_online.png"), dpi=130); plt.close(fig)
    log(f"saved cv_online_results.csv / fig_exp174_online.png  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
