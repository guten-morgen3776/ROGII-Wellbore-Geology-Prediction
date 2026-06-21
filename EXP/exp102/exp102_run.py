"""
exp102 — TVT ではなく POS(=TVT+Z)を回帰するとどう変わるか(ユーザ依頼)。

仮説: pos=TVT+Z は eval zone で TVT より直線的(build_pos_data.py で実証: 直線残差 5.37→4.01ft,
69.7%の井で改善)。よって ΔPOS を回帰する方が GBDT に易しいかもしれない。
ただし Z 由来の情報(局所傾き dzdmd/slp_z)は既に特徴にある=効果無しの可能性も。

数式:
  ΔTVT = TVT - last_known_tvt              (= 既存 target)
  ΔZ   = Z   - last_known_Z   = dz_cum     (eval点で完全既知=リーク無し。だが累積版は既存特徴に無い)
  ΔPOS = (TVT+Z) - (last_known_tvt+last_known_Z) = ΔTVT + ΔZ = target + dz_cum
  → POSモデル予測 pred_pos を ΔTVT に戻す: pred_tvt = pred_pos - dz_cum
  → 以降は既存と完全同一: apply_pp(md_since, pred_tvt, pf_ancc_delta) → blend(×exp041)

設計(全て honest tw-fold OOF, 単一HGB, fold/PP/blend は exp071/exp075 と厳密同一):
  A0: feats=top50,           y=ΔTVT   → exp075 combined_top50 = 10.4059 を再現(ハーネス健全性)
  A1: feats=top50+dz_cum,    y=ΔTVT   → 累積ΔZを足すと TVTモデルは改善するか(=Zは既に掴めてるか)
  B1: feats=top50+dz_cum,    y=ΔPOS   → POS回帰。pred_pos-dz_cum で ΔTVT に戻す
  ★公平な対決 = A1 vs B1(同一特徴, target だけ違う)。A0→A1 が dz_cum の限界価値。

usage: EXP/exp008/.venv/bin/python EXP/exp102/exp102_run.py
"""
import os, sys, time, json, warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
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
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp075"))

PARQUET = os.path.join(ROOT, "EXP", "exp075", "exp075_train_top50.parquet")
TOP50_JSON = os.path.join(ROOT, "EXP", "exp075", "feature_sets.json")
POS_NPZ = os.path.join(HERE, "pos_data.npz")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def train_hgb_oof_y(df, feats, y, well_arr, fmap_tw, recover=None):
    """exp071_run.train_hgb_oof と同一プロトコル(同 fold/HGB_KW/early-stop)で、
    任意の目的 y(=ΔTVT もしくは ΔPOS)を回帰する版。raw OOF 予測(後処理前=モデル空間)を返す。

    recover=None        : early-stop は y そのものの RMSE で監視(=A0/A1/B1 既定; B1 は POS空間で監視)。
    recover=dz_cum 配列 : POS回帰でも early-stop を **復元TVT空間**(pred-dz_cum vs y-dz_cum)で監視。
                          = 監査が指摘した「B1 は POS-RMSE で best_iter を選んでおり目的関数が間違い」を是正した
                          公平版(B2)。これでもなお A1 に勝てなければ、損失支配のハンデは本質的=スケール調整で
                          は救えないことの実証(監査: target_pos の分散98%が既知 dz_cum)。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    K = 5
    X = df[feats].to_numpy(np.float32)
    y = np.asarray(y, np.float32)
    rec = None if recover is None else np.asarray(recover, np.float64)
    folds = np.array([fmap_tw[w] for w in well_arr])
    uwell = np.asarray(well_arr)
    pred = np.zeros(len(df), np.float64)
    rng = np.random.default_rng(0)
    for f in range(K):
        t0 = time.time()
        te = folds == f; tr = ~te
        tr_wells = np.unique(uwell[tr])
        es_wells = set(rng.choice(tr_wells, max(1, len(tr_wells) // 10), replace=False))
        es_mask = np.isin(uwell, np.array(list(es_wells))) & tr
        fit_mask = tr & ~es_mask
        es_idx = np.where(es_mask)[0]
        Xf, yf = X[fit_mask], y[fit_mask]
        Xe, ye = X[es_mask], y[es_mask]
        rec_e = None if rec is None else rec[es_idx]
        ye_score = ye if rec_e is None else (ye - rec_e.astype(np.float32))   # 復元TVT空間の真値
        m = HistGradientBoostingRegressor(warm_start=True, max_iter=E.ES_STEP, **E.HGB_KW)
        best_rmse, best_it, bad, it = np.inf, E.ES_STEP, 0, E.ES_STEP
        while it <= E.ES_MAXCAP:
            m.max_iter = it
            m.fit(Xf, yf)
            pe = m.predict(Xe)
            pe_score = pe if rec_e is None else (pe - rec_e)                  # POS予測→復元TVT
            r = float(np.sqrt(np.mean((pe_score - ye_score) ** 2)))
            if r < best_rmse - 1e-4:
                best_rmse, best_it, bad = r, it, 0
            else:
                bad += 1
                if bad >= E.ES_PATIENCE:
                    break
            it += E.ES_STEP
        ptest = None
        for j, p in enumerate(m.staged_predict(X[te]), start=1):
            if j == best_it:
                ptest = p; break
        if ptest is None:
            ptest = m.predict(X[te])
        pred[te] = ptest
        log(f"    fold{f}: best_iter={best_it} es_rmse={best_rmse:.4f}  ({time.time()-t0:.0f}s)")
    return pred


def main():
    # 1) npz target/well + exp041 OOF(blend 用)
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
    log(f"npz points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f} (exp001 flat=15.9099)")
    aw, bw, group_map, fmap_tw, pooled41 = E.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 OOF = {r41:.4f}")

    # 2) exp075 top50 parquet(npz点順=厳密一致を build_pos_data で確認済)
    log("loading exp075 top50 parquet ...")
    df = pq.read_table(PARQUET).to_pandas()
    assert np.array_equal(df["well"].to_numpy().astype(str), well), "parquet well != npz"
    assert np.abs(df["target"].to_numpy(np.float64) - tgt).max() == 0.0, "target mismatch"
    top50 = json.load(open(TOP50_JSON))["combined_top50"]
    assert all(c in df.columns for c in top50), "missing top50 cols"

    # 3) dz_cum を merge(pos_data.npz, 同一 parquet 由来 → 同点順)
    z = np.load(POS_NPZ, allow_pickle=True)
    assert np.array_equal(z["well"].astype(str), well), "pos_data well != npz"
    assert np.abs(z["target"].astype(np.float64) - tgt).max() == 0.0, "pos_data target mismatch"
    dz_cum = z["dz_cum"].astype(np.float64)
    target_pos = z["target_pos"].astype(np.float64)
    assert np.abs(target_pos - (tgt + dz_cum)).max() < 1e-6, "target_pos != target+dz_cum"
    df["dz_cum"] = dz_cum.astype(np.float32)
    log(f"dz_cum: std={dz_cum.std():.2f}ft range=[{dz_cum.min():.1f},{dz_cum.max():.1f}]  "
        f"target std={tgt.std():.2f}  target_pos std={target_pos.std():.2f}")

    well_arr = well
    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)

    def pooled(dd):
        return float(np.sqrt(np.mean((dd - tgt) ** 2)))

    def best_blend(d_sub1):
        ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)
        wb, bb = min(((w, pooled(w * d41 + (1 - w) * d_sub1)) for w in ws), key=lambda x: x[1])
        return wb, bb

    feats_top50 = list(top50)
    feats_top50_dz = list(top50) + ["dz_cum"]

    # ---- 各 run(キャッシュ付き)----
    RUNS = [
        ("A0_top50_tvt",    feats_top50,    "tvt",    "top50, target=ΔTVT (exp075再現=10.4059の健全性)"),
        ("A1_top50dz_tvt",  feats_top50_dz, "tvt",    "top50+dz_cum, target=ΔTVT (累積ΔZは効くか)"),
        ("B1_top50dz_pos",  feats_top50_dz, "pos",    "top50+dz_cum, target=ΔPOS→pred-dz_cum (素のPOS回帰; ES=POS空間)"),
        ("B2_top50dz_posES", feats_top50_dz, "pos_es", "POS回帰 + early-stop を復元TVT空間で監視(監査の是正版)"),
    ]
    rows = []
    for name, feats, tkind, desc in RUNS:
        is_pos = tkind in ("pos", "pos_es")
        cache = os.path.join(HERE, f"oof_{name}.npz")
        if os.path.exists(cache):
            c = np.load(cache); raw_pred = c["raw_pred"]; fit_t = float(c["fit_t"])
            log(f"[{name}] (cached) {desc}")
        else:
            log(f"[{name}] training honest tw-fold OOF ... ({desc})")
            t0 = time.time()
            y = target_pos if is_pos else tgt
            recover = dz_cum if tkind == "pos_es" else None
            raw_pred = train_hgb_oof_y(df, feats, y, well_arr, fmap_tw, recover=recover)
            fit_t = time.time() - t0
            np.savez_compressed(cache, raw_pred=raw_pred, fit_t=fit_t)
        # POS は ΔTVT に戻す
        model_delta = (raw_pred - dz_cum) if is_pos else raw_pred
        raw_tvt_rmse = pooled(model_delta)                     # 後処理前の ΔTVT RMSE
        d_sub1 = E.apply_pp(md_since, model_delta, pf_delta, **E.PP)
        pp_rmse = pooled(d_sub1)
        wb, bb = best_blend(d_sub1)
        rows.append(dict(name=name, desc=desc, n_feat=len(feats), target=tkind,
                         raw_tvt_rmse=raw_tvt_rmse, pp_rmse=pp_rmse,
                         best_blend=bb, w_best=wb, fit_sec=fit_t))
        log(f"  -> {name}: raw(ΔTVT)={raw_tvt_rmse:.4f}  apply_pp={pp_rmse:.4f}  "
            f"best_blend={bb:.4f}@w{wb:.2f}  fit={fit_t:.0f}s")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "exp102_results.csv"), index=False)
    print("\n=== exp102: TVT回帰 vs POS回帰(honest 773 tw-fold OOF)===")
    print(res[["name", "n_feat", "target", "raw_tvt_rmse", "pp_rmse", "best_blend", "w_best", "fit_sec"]].to_string(index=False))

    # sanity: A0 が exp075 combined_top50 = 10.4059 に一致するか
    a0 = res[res.name == "A0_top50_tvt"]["pp_rmse"].iloc[0]
    log(f"\n[sanity] A0 apply_pp = {a0:.4f}  (exp075 combined_top50 = 10.4059, |Δ|={abs(a0-10.4059):.4f})")

    # ---- 図 ----
    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = np.arange(len(res))
    w = 0.38
    b1 = ax.bar(x - w/2, res["pp_rmse"], w, color="#1f77b4", label="sub_1 単体 honest (apply_pp)")
    b2 = ax.bar(x + w/2, res["best_blend"], w, color="#2ca02c", alpha=0.85, label="best blend (×exp041)")
    ax.axhline(10.4059, color="crimson", ls=":", label="exp075 combined_top50 = 10.4059")
    ax.axhline(8.2582, color="purple", ls=":", alpha=0.7, label="exp075 best blend = 8.2582")
    ax.axhline(r41, color="gray", ls=":", alpha=0.6, label=f"exp041 単体 = {r41:.3f}")
    for rect in list(b1) + list(b2):
        ax.annotate(f"{rect.get_height():.3f}", (rect.get_x() + rect.get_width()/2, rect.get_height()),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("_", "\n", 1) for r in res["name"]], fontsize=9)
    ax.set_ylabel("honest tw-fold OOF pooled RMSE [ft]")
    ax.set_title("exp102: TVT回帰 vs POS(=TVT+Z)回帰\nA1 vs B1 が同一特徴での純粋な target 比較", fontsize=12)
    ax.set_ylim(7.5, max(res["pp_rmse"].max(), 10.6) + 0.3)
    ax.legend(fontsize=8.5, loc="upper left"); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    p = os.path.join(HERE, "fig_exp102_rmse.png"); fig.savefig(p, dpi=130); plt.close(fig)
    log(f"saved {p} / exp102_results.csv")


if __name__ == "__main__":
    main()
