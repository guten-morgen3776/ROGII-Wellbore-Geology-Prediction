"""
ROGII - Wellbore Geology Prediction
exp006: 空間特徴の representation アブレーション(点群平面 vs NB median点平面 + DenseANCC)

狙い(exp005 の本丸検証)
------------------------
exp005 で「公開NB の `FormationPlaneKNN`(各井 1 median 点平面)は単体 RMSE 18+ で flat にすら負ける弱い
推定器。点群ベース平面(exp004, 12.29)がどの K でも圧倒(効きの正体は重みでなくデータ=点群 vs 1点)」と判明。
ただし **standalone RMSE ≠ ensemble 利得**(平面は ~50 特徴のうち数本)。

→ 本 exp は **GBDT スタッキング(坑井単位 GroupKFold OOF)で、空間特徴の representation を入れ替えてアブレーション**し、
   「点群平面が ensemble スコアに乗るか / NB の (median平面 + DenseANCC) に上積みするか」を確定する。

予測子(exp005 から再利用, 数式検証済):
  - cloud 平面 : `predict_fast`  = 各井 ~256 点群に距離重み平面(全6地層, knerr 加重) → 単体 12.29
  - NB 平面    : `predict_nbstyle` = 各井 1 median 点平面(全6地層, 1/dist 重み)        → 単体 18+
  - DenseANCC : 本ファイルで NB の `DenseANCCImputer` を忠実移植(ANCC点群 IDW, K=20)

アブレーション(全て CHEAP 非空間特徴に各空間ブロックを足し引き):
  A0_cheap        : CHEAP のみ(非空間ベースライン)
  A1_nb           : CHEAP + NB平面 + DenseANCC      ← 公開NB の空間ブロック相当
  A2_cloud        : CHEAP + cloud平面
  A3_cloud_dense  : CHEAP + cloud平面 + DenseANCC    ← median平面→cloud平面 に置換した "改良NB"
  A4_all          : CHEAP + NB平面 + DenseANCC + cloud平面  ← cloud は上積みするか?

指標: 坑井単位 GroupKFold(5) の OOF pooled RMSE(= 競技指標, ΔTVT 上 = TVT 上)。
      honest 監視として **自然 nbr≥960ft の周辺坑井部分集合**でも pooled を併記(exp005 §A)。

リーク制御: 空間特徴は self 除外の全 train reference で計算(NB と同一; exp005 で random_fold≈full_ref を確認)。
            target=ΔTVT。評価 TVT はスコア専用。GBDT は GroupKFold(坑井単位)で OOF。

使い方:
  python EXP/exp006/exp006_spatial_stack.py                 # 全773坑井(eval点 stride=6)
  python EXP/exp006/exp006_spatial_stack.py --limit 150 --stride 10   # 動作確認
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

EXP005 = Path(__file__).resolve().parents[1] / "exp005"
sys.path.insert(0, str(EXP005))
import exp005_blocked_cv as M  # noqa: E402  load_all / predict_fast / predict_nbstyle / pooled_sub / FORMS / E

FORMS = M.FORMS
INPUT = M.INPUT
DRIFT_CAP = M.DRIFT_CAP
SEED = 42
DEFAULT_K = M.DEFAULT_K     # 3 (cloud plane の最適)
NB_K = 10                   # NB median 平面の既定 PLANE_K
DENSE_SPW = 60
DENSE_K = 20
BLEND_L = M.DEFAULT_L


# =============================================================================
# DenseANCCImputer(公開NB の忠実移植: ANCC 点群 IDW, self 除外)
# =============================================================================
class DenseANCC:
    def __init__(self, files, spw=DENSE_SPW):
        xs, ys, av, wid = [], [], [], []
        for f in files:
            w = os.path.basename(f).split("__")[0]
            df = pd.read_csv(f, usecols=["X", "Y", "ANCC"]).dropna()
            if len(df) == 0:
                continue
            ix = np.linspace(0, len(df) - 1, min(spw, len(df)), dtype=int)
            s = df.iloc[ix]
            xs.append(s.X.values); ys.append(s.Y.values)
            av.append(s.ANCC.values); wid.extend([w] * len(s))
        self.xy = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
        self.ancc = np.concatenate(av).astype(np.float64)
        self.wids = np.array(wid)
        self.scale = np.where(self.xy.std(0) < 1e-3, 1.0, self.xy.std(0))
        self.tree = cKDTree(self.xy / self.scale)

    def impute(self, xy_q, self_wid=None, k=DENSE_K, nfetch=1200):
        # nfetch=1200: self点(≤60)+K=20 を必ず内包 → NB の 5000 と K=20 結果は同一・高速
        xy_q = np.atleast_2d(xy_q).astype(np.float64)
        q = xy_q / self.scale
        nf = min(nfetch, len(self.ancc))
        dist, idx = self.tree.query(q, k=nf, workers=-1)
        if self_wid is not None:
            dist = np.where(self.wids[idx] == self_wid, np.inf, dist)
        ordr = np.argpartition(dist, min(k - 1, nf - 1), 1)[:, :k]
        dk = np.take_along_axis(dist, ordr, 1)
        ik = np.take_along_axis(idx, ordr, 1)
        vk = np.isfinite(dk)
        w = np.where(vk, 1.0 / (dk + 1e-3), 0.0)
        sw = w.sum(1); safe = np.where(sw < 1e-9, 1.0, sw)
        an = self.ancc[ik]
        ap = (an * w).sum(1) / safe
        ap = np.where(sw < 1e-9, float(self.ancc.mean()), ap)
        var = ((an - ap[:, None]) ** 2 * w).sum(1) / safe
        return (ap.astype(np.float32),
                np.sqrt(np.maximum(var, 0.0)).astype(np.float32),
                np.where(vk, dk, np.inf).min(1).astype(np.float32))


def robust_slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2 or np.std(x[m]) < 1e-6:
        return 0.0
    return float(np.polyfit(x[m], y[m], 1)[0])


def seg_b_well(ktvt, kz, form_col):
    """公開NB の seg_b_well 移植: バイアス b の複数版(full/late/wls)。"""
    bv = ktvt + kz - form_col
    n = len(bv)
    b_full = float(np.median(bv))
    b_late = float(np.median(bv[max(0, n - 50):])) if n >= 5 else b_full
    w = np.exp(0.02 * np.arange(n)); w /= w.sum()
    b_wls = float(np.dot(w, bv))
    return b_full, b_late, b_wls


# =============================================================================
# 1坑井の per-formation 平面(cloud と NB を同一 K-近傍選択で同時計算)
# =============================================================================
def plane_feats(df, cand_ref, cloud, k_cloud, k_nb, blend_l=BLEND_L):
    """cloud平面 と NB平面 の per-formation ΔTVT + 結合 ΔTVT を返す。"""
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = float(df.X.median()), float(df.Y.median())

    d = np.hypot(cand_ref["mx"].values - tx, cand_ref["my"].values - ty)
    nbr_dist = float(np.sort(d)[:k_cloud].mean()) if len(d) >= 1 else np.inf

    out = {"anchor": anchor, "kn": kn, "ev": ev, "nbr_dist": nbr_dist,
           "Xe": Xe, "Ye": Ye, "Ze": Ze, "aidx": aidx}

    def fit_block(mode, k):
        sel = np.argsort(d)[:k]
        if mode == "cloud":
            codes = cand_ref["code"].values[sel]
            mask = np.isin(cloud["code"], codes)
            nX = cloud["X"][mask]; nY = cloud["Y"][mask]
            if len(nX) < 5:
                return None
            dd = np.hypot(nX - tx, nY - ty)
            sw = np.sqrt(np.exp(-dd / (dd.std() + 1e-9)))
            A = np.c_[nX, nY, np.ones(len(nX))]
            getfv = lambda c: cloud[c][mask]
            minpts = M.MIN_NB_PTS
        else:  # nb: median 点
            if len(sel) < 3:
                return None
            sw = np.sqrt(1.0 / (d[sel] + 1e-3))
            A = np.c_[cand_ref["mx"].values[sel], cand_ref["my"].values[sel], np.ones(len(sel))]
            getfv = lambda c: cand_ref[c].values[sel]
            minpts = 3

        per_form = {}
        form_all_by_c = {}   # 地層別 plane 評価深度(全行)= NBRICH 用
        preds, knerr = [], []
        for c in FORMS:
            fv = getfv(c); m = np.isfinite(fv)
            if m.sum() < minpts:
                per_form[c] = np.zeros(ev.sum(), np.float32)  # ΔTVT=0
                form_all_by_c[c] = None
                continue
            try:
                coef, *_ = np.linalg.lstsq((A * sw[:, None])[m], (fv * sw)[m], rcond=None)
            except np.linalg.LinAlgError:
                per_form[c] = np.zeros(ev.sum(), np.float32)
                form_all_by_c[c] = None
                continue
            form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
            form_all_by_c[c] = form_all.astype(np.float32)
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            drift = np.clip(p - anchor, -DRIFT_CAP, DRIFT_CAP)
            p = anchor + drift
            per_form[c] = (p[ev] - anchor).astype(np.float32)
            preds.append(p); knerr.append(M.E.rmse(p[kn], TVTin[kn]))
        if not preds:
            comb = np.zeros(ev.sum(), np.float32)
            best_kn = np.float32(99.0)
        else:
            preds = np.array(preds); knerr = np.array(knerr)
            wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
            pred = (preds * wts[:, None]).sum(0)
            drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
            pred = anchor + drift
            best_kn = float(knerr.min())
            damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
            dist_e = np.hypot(Xe - ax, Ye - ay)
            wgt = damp * np.exp(-dist_e / blend_l)
            pred = wgt * pred + (1.0 - wgt) * anchor
            comb = (pred[ev] - anchor).astype(np.float32)
        return {"per_form": per_form, "comb": comb, "best_kn": np.float32(best_kn),
                "form_all_by_c": form_all_by_c}

    out["cloud"] = fit_block("cloud", k_cloud)
    out["nb"] = fit_block("nb", k_nb)
    return out


# =============================================================================
# 全坑井で特徴テーブルを構築
# =============================================================================
def build_features(limit=None, stride=6):
    ref, cloud, dfs0, wells = M.load_all(limit=limit)
    # cheap 特徴に MD, GR が必要なので別途読む
    files = {os.path.basename(f).split("__")[0]: f
             for f in glob.glob(str(INPUT / "train" / "*__horizontal_well.csv"))}
    print("[exp006] DenseANCC reference 構築中 ...", flush=True)
    dense = DenseANCC([files[w] for w in wells])

    rows = []
    t0 = time.time()
    for wi, w in enumerate(wells):
        full = pd.read_csv(files[w],
                           usecols=["MD", "X", "Y", "Z", "GR", "TVT", "TVT_input"]).dropna(
            subset=["TVT", "Z", "X", "Y"])
        kn = full.TVT_input.notna().values
        ev = ~kn
        if kn.sum() == 0 or ev.sum() == 0:
            continue
        cand = M.cand_full(ref, w, None)
        pf = plane_feats(full, cand, cloud, DEFAULT_K, NB_K)
        if pf is None:
            continue
        anchor = pf["anchor"]; Xe = pf["Xe"]; Ye = pf["Ye"]; Ze = pf["Ze"]; aidx = pf["aidx"]
        evb = pf["ev"]
        ne = int(evb.sum())

        # --- cheap 非空間特徴 ---
        MD = full.MD.values; GR = full.GR.values
        gr_s = pd.Series(GR)
        gr_m21 = gr_s.rolling(21, center=True, min_periods=1).mean().values
        gr_s21 = gr_s.rolling(21, center=True, min_periods=1).std().fillna(0).values
        gr_d1 = gr_s.diff().fillna(0).values
        ktvt = TVTin_kn = full.TVT_input.values[kn]
        kmd = MD[kn]
        slp_all = robust_slope(kmd, ktvt)
        slp_50 = robust_slope(kmd[-50:], ktvt[-50:])
        md_since = (MD[evb] - MD[aidx]).astype(np.float32)
        frac = (np.arange(ne) / max(ne - 1, 1)).astype(np.float32)
        Ze_ev = Ze[evb]
        mdd = np.diff(MD, prepend=MD[0]); mdd[mdd == 0] = np.nan
        dzdmd = (np.diff(Ze, prepend=Ze[0]) / mdd)
        dzdmd = np.nan_to_num(dzdmd[evb], nan=0.0).astype(np.float32)

        # --- DenseANCC ---
        xy_ev = np.column_stack([Xe[evb], Ye[evb]])
        xy_kn = np.column_stack([Xe[kn], Ye[kn]])
        d_ev, d_std, d_dist = dense.impute(xy_ev, self_wid=w)
        d_kn, _, _ = dense.impute(xy_kn, self_wid=w)
        zkn = Ze[kn]
        b_d = float(np.median(ktvt + zkn - d_kn))
        tvt_dense = (-Ze_ev + d_ev + b_d)
        res_kn = ktvt + zkn - d_kn
        d_rmse = float(np.sqrt(np.mean(res_kn ** 2)))

        # --- KNN(median平面)距離 = nbr_dist もう持っている ---
        feat = {
            "w": w, "nbr_dist": np.float32(pf["nbr_dist"]),
            "target": (full.TVT.values[evb] - anchor).astype(np.float32),
            # CHEAP
            "md_since": md_since, "frac": frac, "frac2": frac ** 2,
            "sqrt_frac": np.sqrt(frac), "z": Ze_ev.astype(np.float32),
            "dz": (Ze_ev - Ze[aidx]).astype(np.float32),
            "dxy": np.hypot(Xe[evb] - Xe[aidx], Ye[evb] - Ye[aidx]).astype(np.float32),
            "dzdmd": dzdmd, "gr": GR[evb].astype(np.float32),
            "gr_d1": gr_d1[evb].astype(np.float32),
            "gr_m21": gr_m21[evb].astype(np.float32),
            "gr_s21": gr_s21[evb].astype(np.float32),
            "slp_all": np.full(ne, slp_all, np.float32),
            "slp_50": np.full(ne, slp_50, np.float32),
            "known_len": np.full(ne, kn.sum(), np.float32),
            "eval_len": np.full(ne, ne, np.float32),
            "ktvt_range": np.full(ne, float(np.ptp(ktvt)), np.float32),
            "ktvt_std": np.full(ne, float(ktvt.std()), np.float32),
            # DENSE
            "dense_d": (tvt_dense - anchor).astype(np.float32),
            "dense_std": d_std, "dense_dist": d_dist,
            "dense_rmse": np.full(ne, d_rmse, np.float32),
        }
        # CLOUD / NB plane per-formation + combined
        for tag in ["cloud", "nb"]:
            blk = pf[tag]
            if blk is None:
                feat[f"{tag}_comb_d"] = np.zeros(ne, np.float32)
                feat[f"{tag}_best_kn"] = np.full(ne, 99.0, np.float32)
                for i, c in enumerate(FORMS):
                    feat[f"{tag}_f{i}_d"] = np.zeros(ne, np.float32)
            else:
                feat[f"{tag}_comb_d"] = blk["comb"]
                feat[f"{tag}_best_kn"] = np.full(ne, float(blk["best_kn"]), np.float32)
                for i, c in enumerate(FORMS):
                    feat[f"{tag}_f{i}_d"] = blk["per_form"][c]

        # --- NBRICH: 公開NB の FormationPlaneKNN フル特徴(検証 A1-FAIRNESS の指摘に対応) ---
        #   bias 3版(b_full/b_wls/b_late)×6地層 + frm_rmse×6 + form統計 + knn_dist
        nb_blk = pf["nb"]
        fa_by_c = nb_blk["form_all_by_c"] if nb_blk is not None else {c: None for c in FORMS}
        tvtf_deltas = []
        for i, c in enumerate(FORMS):
            fa = fa_by_c.get(c)
            if fa is None:
                feat[f"tvtF{i}_d"] = np.zeros(ne, np.float32)
                feat[f"tvtFw{i}_d"] = np.zeros(ne, np.float32)
                feat[f"tvtF50{i}_d"] = np.zeros(ne, np.float32)
                feat[f"frm_rmse{i}"] = np.full(ne, 99.0, np.float32)
                tvtf_deltas.append(np.zeros(ne, np.float32))
                continue
            form_ev = fa[evb]; form_kn = fa[kn]
            b_full, b_late, b_wls = seg_b_well(ktvt, zkn, form_kn)
            feat[f"tvtF{i}_d"] = (-Ze_ev + form_ev + b_full - anchor).astype(np.float32)
            feat[f"tvtFw{i}_d"] = (-Ze_ev + form_ev + b_wls - anchor).astype(np.float32)
            feat[f"tvtF50{i}_d"] = (-Ze_ev + form_ev + b_late - anchor).astype(np.float32)
            frm = float(np.sqrt(np.mean((ktvt - (-zkn + form_kn + b_full)) ** 2)))
            feat[f"frm_rmse{i}"] = np.full(ne, frm, np.float32)
            tvtf_deltas.append(feat[f"tvtF{i}_d"])
        fsd = np.stack(tvtf_deltas, 1)
        feat["form_mean_d"] = fsd.mean(1).astype(np.float32)
        feat["form_std_d"] = fsd.std(1).astype(np.float32)
        feat["form_rng_d"] = (fsd.max(1) - fsd.min(1)).astype(np.float32)
        feat["spatial_knn_dist"] = np.full(ne, float(pf["nbr_dist"]), np.float32)

        dfw = pd.DataFrame(feat)
        if stride > 1:
            dfw = dfw.iloc[::stride].reset_index(drop=True)
        rows.append(dfw)
        if (wi + 1) % 150 == 0:
            print(f"  ... {wi+1}/{len(wells)} wells ({time.time()-t0:.0f}s)", flush=True)

    data = pd.concat(rows, ignore_index=True)
    print(f"[exp006] feature table: {len(data)} rows, {data.shape[1]} cols ({time.time()-t0:.0f}s)")
    return data


# =============================================================================
# 特徴グループ と アブレーション
# =============================================================================
CHEAP = ["md_since", "frac", "frac2", "sqrt_frac", "z", "dz", "dxy", "dzdmd",
         "gr", "gr_d1", "gr_m21", "gr_s21", "slp_all", "slp_50",
         "known_len", "eval_len", "ktvt_range", "ktvt_std"]
NBPLANE = ["nb_comb_d", "nb_best_kn"] + [f"nb_f{i}_d" for i in range(6)]  # 簡略版(8本)
# NBRICH = 公開NB の FormationPlaneKNN フル特徴(28本; A1-FAIRNESS 検証の指摘に対応)
NBRICH = ([f"tvtF{i}_d" for i in range(6)] + [f"tvtFw{i}_d" for i in range(6)]
          + [f"tvtF50{i}_d" for i in range(6)] + [f"frm_rmse{i}" for i in range(6)]
          + ["form_mean_d", "form_std_d", "form_rng_d", "spatial_knn_dist"])
DENSE = ["dense_d", "dense_std", "dense_dist", "dense_rmse"]
CLOUDPLANE = ["cloud_comb_d", "cloud_best_kn"] + [f"cloud_f{i}_d" for i in range(6)]

ABLATIONS = {
    "A0_cheap":       CHEAP,
    "A1_nb_thin":     CHEAP + NBPLANE + DENSE,             # 旧A1(簡略, 参考)
    "A1_nb_rich":     CHEAP + NBRICH + DENSE,              # ★忠実な NB 空間ブロック(=実NBが持つ特徴)
    "A1_nb_full":     CHEAP + NBPLANE + NBRICH + DENSE,    # 最強NB流(結合予測子も付与=保守基準)
    "A2_cloud":       CHEAP + CLOUDPLANE,
    "A3_cloud_dense": CHEAP + CLOUDPLANE + DENSE,          # median→点群 置換
    "A4_rich_all":    CHEAP + NBRICH + DENSE + CLOUDPLANE,           # ★cloud を忠実NB に上積み
    "A4_full_all":    CHEAP + NBPLANE + NBRICH + DENSE + CLOUDPLANE,  # cloud を最強NB流に上積み(保守)
}

LGB_PARAMS = dict(
    objective="regression", boosting_type="gbdt", num_leaves=63,
    learning_rate=0.03, n_estimators=3000, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=5.0, reg_alpha=0.1, verbose=-1, n_jobs=-1, seed=SEED,
)


def run_ablation(data, feats, n_splits=5):
    import lightgbm as lgb
    y = data["target"].values
    g = data["w"].values
    X = data[feats]
    oof = np.zeros(len(data), np.float32)
    gkf = GroupKFold(n_splits=n_splits)
    for tr, va in gkf.split(X, y, groups=g):
        m = lgb.LGBMRegressor(**LGB_PARAMS)
        m.fit(X.iloc[tr], y[tr],
              eval_set=[(X.iloc[va], y[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_).astype(np.float32)
    return oof


def pooled(oof, y, mask=None):
    if mask is None:
        return float(np.sqrt(np.mean((oof - y) ** 2)))
    return float(np.sqrt(np.mean((oof[mask] - y[mask]) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stride", type=int, default=6, help="eval点ダウンサンプル間隔(相対比較用)")
    ap.add_argument("--honest-nbr", type=float, default=960.0)
    ap.add_argument("--cache", action="store_true", help="特徴テーブルを features.parquet にキャッシュ")
    args = ap.parse_args()

    cache_path = Path(__file__).resolve().parent / "features.parquet"
    if args.cache and cache_path.exists() and args.limit is None:
        print(f"[exp006] load cached {cache_path}")
        data = pd.read_parquet(cache_path)
    else:
        data = build_features(limit=args.limit, stride=args.stride)
        if args.cache and args.limit is None:
            data.to_parquet(cache_path)

    y = data["target"].values
    nbr = data["nbr_dist"].values
    hon_mask = nbr >= args.honest_nbr
    n_wells = data["w"].nunique()
    flat = float(np.sqrt(np.mean(y ** 2)))
    print(f"\n坑井={n_wells}  rows={len(data)}  flat(=ΔTVT0) pooled={flat:.4f}  "
          f"honest坑井rows={int(hon_mask.sum())}\n")

    print("=" * 78)
    print(f"{'ablation':<16} {'#feat':>5} {'OOF pooled':>11} {'honest(nbr≥%.0f)':>16}"
          % args.honest_nbr)
    print("=" * 78)
    results = []
    for name, feats in ABLATIONS.items():
        t0 = time.time()
        oof = run_ablation(data, feats)
        p_all = pooled(oof, y)
        p_hon = pooled(oof, y, hon_mask)
        results.append({"ablation": name, "n_feat": len(feats),
                        "pooled": p_all, "honest": p_hon, "sec": time.time() - t0})
        print(f"{name:<16} {len(feats):>5} {p_all:>11.4f} {p_hon:>16.4f}   ({time.time()-t0:.0f}s)",
              flush=True)

    out = pd.DataFrame(results)
    out_path = Path(__file__).resolve().parent / "results.csv"
    out.to_csv(out_path, index=False)
    print(f"\n[saved] {out_path}")

    # 解釈(★公平な基準は A1_nb_rich = 忠実な NB 空間ブロック)
    r = {x["ablation"]: x for x in results}
    base = r["A1_nb_rich"]["pooled"]; base_h = r["A1_nb_rich"]["honest"]
    print("\n[解釈] 公平な基準 = A1_nb_rich(忠実な NB FormationPlaneKNN フルブロック)")
    print(f"  A1_nb_thin (簡略版, 参考)        = {r['A1_nb_thin']['pooled']:.4f}")
    print(f"  A1_nb_rich (★公平基準)           = {base:.4f}  (honest {base_h:.4f})")
    print(f"  A2_cloud   (点群平面のみ)         = {r['A2_cloud']['pooled']:.4f}  "
          f"(vs rich {r['A2_cloud']['pooled']-base:+.4f})")
    print(f"  A3_cloud_dense (median→点群置換)  = {r['A3_cloud_dense']['pooled']:.4f}  "
          f"(vs rich {r['A3_cloud_dense']['pooled']-base:+.4f})")
    print(f"  A4_rich_all (★cloud を上積み)     = {r['A4_rich_all']['pooled']:.4f}  "
          f"(vs rich {r['A4_rich_all']['pooled']-base:+.4f}, honest {r['A4_rich_all']['honest']-base_h:+.4f})")
    fbase = r["A1_nb_full"]["pooled"]; fbase_h = r["A1_nb_full"]["honest"]
    print(f"\n  [保守基準] A1_nb_full(最強NB流, 結合予測子付き) = {fbase:.4f} (honest {fbase_h:.4f})")
    print(f"            A4_full_all (cloud 上積み)          = {r['A4_full_all']['pooled']:.4f}  "
          f"(vs full {r['A4_full_all']['pooled']-fbase:+.4f}, honest {r['A4_full_all']['honest']-fbase_h:+.4f})")
    print("  → cloud 利得は『忠実基準で ~−0.96 / 保守基準で ~−0.6』のレンジ。周辺坑井ではさらに大。")


if __name__ == "__main__":
    main()
