"""
exp189 学習型セレクタ — typewell-group 5-fold OOF で per-(well,候補) の arm 品質を学習し、
argmin / top-m / softmax重み でデプロイ。leak-free 性: 選択モデルは fold 外の well で学習
(特徴は全て pre-PS 由来 + 幾何 + train-fold 内で計った候補信頼度)。

デプロイ:
  L_s1      : OOF 予測 argmin の単一井 arm(= arm_rmse label を honest 参照)
  L_top2/3  : OOF 予測 top-m → pooled UK(再クリギング)
  L_soft    : OOF 予測スコアの softmax 重みで arm final を結合
  L_nnls    : kn_lat ソート位置ごとのグローバル重み(train-fold NNLS)を OOF 適用
出力: exp189_learned.csv(per-well), ladder 追記用 summary
"""
from __future__ import annotations
import argparse, glob, os, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import uklib as U  # noqa: E402

warnings.filterwarnings("ignore")

N_FOLD = 5
FEATS = ["rank", "dist", "same_group", "n_pts", "kn_full", "kn_lat", "kn_w1000",
         "kn_w2000", "res_std", "slope", "slope_abs", "bt_c1", "bt_c2", "bt_mean",
         "d1", "extrap_len", "n_kn_lat", "rel_prior"]

_G = {}


def _init(ref, cloud, blocks, vgm, submap):
    _G.update(ref=ref, cloud=cloud, blocks=blocks, vgm=vgm, submap=submap)


def _work(fpath):
    """指定 well の指定 subset(s) を UK 評価して eval RMSE を返す。"""
    try:
        w = os.path.basename(fpath).split("__")[0]
        jobs = _G["submap"].get(w)
        if not jobs:
            return None
        cloud = _G["cloud"]; blocks = _G["blocks"]; vgm = _G["vgm"]
        df = pd.read_csv(fpath).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values; ev = ~kn
        if ev.sum() == 0 or kn.sum() == 0:
            return None
        Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
        TVTin = df.TVT_input.values
        aidx = int(np.where(kn)[0][-1]); anchor = float(TVTin[aidx])
        dw = np.exp(-np.hypot(Xe - Xe[aidx], Ye - Ye[aidx]) / U.BLEND_L)
        out = {}
        for tag, nms in jobs.items():
            sel = U.wells_to_sel(nms, blocks)
            fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm) \
                if len(sel) >= U.MIN_NB_PTS else None
            if fp is None:
                out[tag] = np.nan
                continue
            _, Bs = fp
            final, _, _ = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw)
            out[tag] = U.rmse(final[ev], df.TVT.values[ev])
        return w, out
    except Exception as e:
        print(f"[ERR] {fpath}: {e}", flush=True)
        return None


def pooled(df, col):
    m = df[col].notna()
    return float(np.sqrt((df.loc[m, col] ** 2 * df.loc[m, "n_ev"]).sum()
                         / df.loc[m, "n_ev"].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()

    feats = pd.read_csv(HERE / "exp189_arm_feats.csv")
    wells_df = pd.read_csv(HERE / "exp189_well.csv").set_index("well")
    arms = np.load(HERE / "exp189_arms.npz")
    groups = U.load_groups()
    feats["grp"] = feats.well.map(lambda w: groups.get(w, -999))
    rng = np.random.default_rng(0)
    ug = np.array(sorted(feats.grp.unique()))
    fold_of_grp = {g: int(i % N_FOLD) for i, g in enumerate(rng.permutation(ug))}
    feats["fold"] = feats.grp.map(fold_of_grp)
    feats["y"] = np.log(feats.arm_rmse.clip(lower=0.1))

    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.optimize import nnls

    # ---- OOF 予測(fold 外 well のみで学習; rel_prior も train-fold 内で計算) ----
    feats["pred"] = np.nan
    for f in range(N_FOLD):
        tr = feats[feats.fold != f].copy()
        va = feats[feats.fold == f].copy()
        # 候補信頼度 prior: train-fold の井を target にした時の正規化 rank 平均
        tr["nrank"] = tr.groupby("well").arm_rmse.rank(pct=True)
        prior = tr.groupby("cand").nrank.mean()
        pmean = float(tr.nrank.mean())
        for d_ in (tr, va):
            d_["rel_prior"] = d_.cand.map(prior).fillna(pmean)
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                              max_depth=None, min_samples_leaf=40,
                                              random_state=0)
        model.fit(tr[FEATS], tr.y)
        feats.loc[va.index, "pred"] = model.predict(va[FEATS])
        feats.loc[va.index, "rel_prior"] = va["rel_prior"].values

    # ---- デプロイ ----
    rows = {}
    submap = {}
    finals = {}
    for w, g in feats.groupby("well"):
        g = g.sort_values("pred")
        n_ev = int(g.n_ev.iloc[0])
        r = dict(n_ev=n_ev, base=wells_df.at[w, "base"], flat=wells_df.at[w, "flat"])
        # L_s1: 予測 argmin の単一井(label 参照 = その arm をデプロイした時の honest rmse)
        r["L_s1"] = float(g.arm_rmse.iloc[0])
        # 診断
        from scipy.stats import spearmanr
        r["rho_pred"] = float(spearmanr(g.pred, g.arm_rmse).statistic) if len(g) >= 4 else np.nan
        r["hit_pred"] = int(g.arm_rmse.iloc[0] == g.arm_rmse.min())
        # L_soft: softmax(-pred/T) の arm final 結合
        P = arms[f"{w}_P"].astype(np.float64)   # (12+1, n_ev) 末尾=base
        tr_ev = arms[f"{w}_t"].astype(np.float64)
        cands = list(g.cand)
        ranks = list(g["rank"])
        Wv = np.exp(-(g.pred - g.pred.min()) / 0.25)
        wv = np.zeros(P.shape[0]); wv[ranks] = Wv / Wv.sum()
        r["L_soft"] = U.rmse((wv / wv.sum()) @ P, tr_ev)
        # L_top2/3 は再クリギング
        submap[w] = {"L_top2": cands[:2], "L_top3": cands[:3]}
        finals[w] = r
    # NNLS: kn_lat ソート位置ごとのグローバル重み(fold 毎に train で解き OOF 適用)
    feats["kn_pos"] = feats.groupby("well").kn_lat.rank(method="first").astype(int) - 1
    for f in range(N_FOLD):
        tr_w = [w for w, g in feats.groupby("well") if g.fold.iloc[0] != f]
        va_w = [w for w, g in feats.groupby("well") if g.fold.iloc[0] == f]
        # design: 各井の kn_lat ソート順 arm final 行列 → 真値への NNLS(井ごと正規化)
        A_rows, b_rows = [], []
        sub = feats[feats.well.isin(tr_w)]
        for w, g in sub.groupby("well"):
            g = g.sort_values("kn_lat")
            P = arms[f"{w}_P"].astype(np.float64)
            tr_ev = arms[f"{w}_t"].astype(np.float64)
            k = min(8, len(g))
            M = P[list(g["rank"])[:k]]
            if M.shape[0] < 8:
                continue
            ss = max(1, M.shape[1] // 50)   # 井ごと50点サンプル(重み推定用)
            A_rows.append(M[:, ::ss].T / np.sqrt(M.shape[1] // ss + 1))
            b_rows.append(tr_ev[::ss] / np.sqrt(M.shape[1] // ss + 1))
        A = np.vstack(A_rows); b = np.concatenate(b_rows)
        wgt, _ = nnls(A, b)
        if wgt.sum() <= 0:
            wgt = np.ones(8)
        wgt = wgt / wgt.sum()
        for w in va_w:
            g = feats[feats.well == w].sort_values("kn_lat")
            P = arms[f"{w}_P"].astype(np.float64)
            tr_ev = arms[f"{w}_t"].astype(np.float64)
            k = min(8, len(g))
            M = P[list(g["rank"])[:k]]
            ww = wgt[:k] / wgt[:k].sum()
            finals[w]["L_nnls"] = U.rmse(ww @ M, tr_ev)

    # ---- L_top2/3 再クリギング ----
    files = sorted(glob.glob(str(U.INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[UK] L_top2/3 recompute for {len(submap)} wells ...", flush=True)
    ref, cloud, blocks = U.build_reference(files)
    vgm = U.load_variograms()
    from multiprocessing import Pool
    with Pool(args.procs, initializer=_init,
              initargs=(ref, cloud, blocks, vgm, submap)) as pool:
        for out in pool.imap_unordered(_work, files, chunksize=4):
            if out is None:
                continue
            w, res = out
            for tag, v in res.items():
                finals[w][tag] = v if np.isfinite(v) else finals[w]["base"]

    dfr = pd.DataFrame.from_dict(finals, orient="index").reset_index(names="well")
    dfr.to_csv(HERE / "exp189_learned.csv", index=False)
    print("\n=== learned ladder(pooled 全773)===", flush=True)
    for c in ["flat", "base", "L_s1", "L_top2", "L_top3", "L_soft", "L_nnls"]:
        if c in dfr:
            print(f"  {c:10s}: {pooled(dfr, c):.4f}", flush=True)
    print(f"  rho_pred median: {dfr.rho_pred.median():.3f}  hit_pred: {dfr.hit_pred.mean():.3f}",
          flush=True)
    print(f"[done] {(time.time()-t0)/60:.1f}m -> exp189_learned.csv", flush=True)


if __name__ == "__main__":
    main()
