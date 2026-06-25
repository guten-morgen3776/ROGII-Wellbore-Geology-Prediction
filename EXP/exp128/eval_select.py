"""
exp128 step2 — 「後から選ぶ」価値関数の評価。

per-well の K候補(ΔTVT)に対し各選択戦略を適用し、pooled RMSE を全点で比較:
  ensemble_lw   : 尤度加重平均(現行PFアーム相当)
  best_of_K     : 真に最も近い候補(oracle上界=保持の天井)
  closest_uk/hgb/med : 独立予測器に最も近い候補を選ぶ(経路外情報の価値関数)
  soft_med      : 一致度 exp(-agree_med/τ) で候補を加重平均
  learned_rank  : 候補特徴(尤度+独立予測器一致+滑らか等)から rmse を回帰し最小を選ぶ(well-CV, leak-free)
参照: 独立予測器 uk/hgb/e116 単体, median(uk,hgb)。
big-miss(ensemble RMSE>15) と good で層別。
"""
import sys, glob
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
SCRATCH = Path("/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/"
               "f7f322c1-b2dc-4df5-a62d-b9a4d8e3cdbf/scratchpad/exp128_cand")
OUT = ROOT / "EXP" / "exp128"
FEATS = ["gr_ll", "agree_uk", "agree_hgb", "agree_med", "smooth", "excursion", "persist_dev", "width"]


def ll_weights(ll, scale=5.0):
    w = np.exp((ll - ll.max()) / scale); return w / w.sum()


def main():
    cf = pd.read_parquet(OUT / "cand_feats.parquet")
    wids = sorted(cf.wid.unique())
    # 強い参照: exp124 deployed blend OOF(~8ft)。well で索引。
    wz = np.load(ROOT / "EXP" / "exp124" / "exp124_winner_oof.npz", allow_pickle=True)
    wwell = wz["well"]; wwin = wz["winner"]
    win_by = {wid: wwin[wwell == wid] for wid in wids}
    # learned ranker: well-CV(fold) で rmse_truth を回帰し、test foldの候補をスコア
    folds = cf.fold.values
    pred_rmse = np.full(len(cf), np.nan)
    for fo in sorted(cf.fold.unique()):
        tr = folds != fo; te = folds == fo
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05,
                                          min_samples_leaf=50, l2_regularization=1.0)
        m.fit(cf.loc[tr, FEATS], cf.loc[tr, "rmse_truth"])
        pred_rmse[te] = m.predict(cf.loc[te, FEATS])
    cf["pred_rmse"] = pred_rmse

    strat = ["ensemble_lw", "best_of_K", "closest_uk", "closest_hgb", "closest_med",
             "soft_med", "learned_rank", "closest_winner", "soft_winner",
             "ref_uk", "ref_hgb", "ref_med", "ref_e116", "ref_winner"]
    sse = {s: 0.0 for s in strat}
    cnt = 0
    wrows = []
    cfg = cf.groupby("wid")
    for wid in wids:
        p = SCRATCH / f"{wid}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        cand, uk, hgb, e116, tgt = z["cand"].astype(float), z["uk"], z["hgb"], z["e116"], z["target"]
        gr_ll = z["gr_ll"].astype(float)
        n = cand.shape[1]; med = np.median(np.stack([uk, hgb]), 0)
        sub = cfg.get_group(wid).sort_values("seed")
        # per-candidate scalar agreements (recompute for safety)
        a_uk = np.sqrt(((cand - uk) ** 2).mean(1))
        a_hgb = np.sqrt(((cand - hgb) ** 2).mean(1))
        a_med = np.sqrt(((cand - med) ** 2).mean(1))
        rt = np.sqrt(((cand - tgt) ** 2).mean(1))
        preds = {}
        preds["ensemble_lw"] = (ll_weights(gr_ll)[:, None] * cand).sum(0)
        preds["best_of_K"] = cand[np.argmin(rt)]
        preds["closest_uk"] = cand[np.argmin(a_uk)]
        preds["closest_hgb"] = cand[np.argmin(a_hgb)]
        preds["closest_med"] = cand[np.argmin(a_med)]
        tau = 3.0
        sw = np.exp(-a_med / tau); sw /= sw.sum()
        preds["soft_med"] = (sw[:, None] * cand).sum(0)
        preds["learned_rank"] = cand[np.argmin(sub.pred_rmse.values)]
        win = win_by[wid]
        a_win = np.sqrt(((cand - win) ** 2).mean(1))
        preds["closest_winner"] = cand[np.argmin(a_win)]
        sww = np.exp(-a_win / tau); sww /= sww.sum()
        preds["soft_winner"] = (sww[:, None] * cand).sum(0)
        preds["ref_uk"] = uk; preds["ref_hgb"] = hgb; preds["ref_med"] = med
        preds["ref_e116"] = e116; preds["ref_winner"] = win
        for s in strat:
            sse[s] += float(((preds[s] - tgt) ** 2).sum())
        cnt += n
        wrows.append(dict(wid=wid, n=n,
                          ens=float(np.sqrt(((preds["ensemble_lw"] - tgt) ** 2).mean())),
                          bestK=float(rt.min()),
                          cl_med=float(np.sqrt(((preds["closest_med"] - tgt) ** 2).mean())),
                          learned=float(np.sqrt(((preds["learned_rank"] - tgt) ** 2).mean())),
                          cl_win=float(np.sqrt(((preds["closest_winner"] - tgt) ** 2).mean())),
                          ref_med=float(np.sqrt(((med - tgt) ** 2).mean())),
                          ref_win=float(np.sqrt(((win - tgt) ** 2).mean()))))
    W = pd.DataFrame(wrows)
    W.to_csv(OUT / "select_well.csv", index=False)
    print(f"wells={len(W)} points={cnt}")
    print("\n=== pooled RMSE (全点) ===")
    for s in strat:
        print(f"  {s:<14} {np.sqrt(sse[s]/cnt):.4f}")
    # 層別: big-miss = ensemble RMSE>15
    big = W[W.ens > 15]; good = W[W.ens <= 15]
    print(f"\nbig-miss wells(ens>15)={len(big)}  good={len(good)}")
    for nm, sub in [("big-miss", big), ("good", good)]:
        print(f"  [{nm}] ens={sub.ens.mean():.2f}  bestK={sub.bestK.mean():.2f}  "
              f"closest_med={sub.cl_med.mean():.2f}  closest_winner={sub.cl_win.mean():.2f}  "
              f"ref_med={sub.ref_med.mean():.2f}  ref_winner={sub.ref_win.mean():.2f}")


if __name__ == "__main__":
    main()
