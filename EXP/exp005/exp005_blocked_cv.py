"""
ROGII - Wellbore Geology Prediction
exp005: 「正しい物差し」= 地理ブロック / バッファ LOO CV(fold-aware reference)

背景(docs/cv_lb_scores.md, exp004/diag_cvlb.py)
-------------------------------------------------
exp004 の "CV" は実際には **leave-one-well-out**(対象坑井 1 本だけ ref から外し残り全 772
坑井を参照)で pooled 12.29。public LB(52坑井)= 14.419 とは +2.13 のギャップがあった。

diag_cvlb の結論: ギャップの主因は「52坑井という小標本の分散」(spatial の 52坑井
ブートストラップは mean 12.17 / std 1.59 / LB は 91%ile)。さらに **見えている test 坑井の
近傍距離 nbr_dist は 961/937/1261 ft = train の 52〜67%ile**(train 中央値 922)で、
**test 坑井はほとんど周辺ではない**。

→ 含意: 物差しを「正しく」するとは、holdout 坑井の **nbr_dist を test 相当(≈960)に校正**
   すること。クラスタ全体 holdout は nbr_dist を 27000(train 最大 8665 すら超える)まで飛ばす
   = どの実坑井よりも周辺 = **過補正**。
   そこで本 exp は **バッファ半径 LOO**(対象坑井の半径 r ft 内の井のみ ref から除外)を主軸にし、
   r を振って holdout nbr_dist を test 相当に合わせた点を「honest 値」とする。
   クラスタ holdout(spatial_fold)は **過悲観の上界**として併記する。

検証する 4 物差し(同一坑井・同一予測ロジック):
  full_ref      : self のみ除外(= exp004 12.29, 最楽観/下界)
  buffer_loo(r) : 自分の半径 r 内の井を ref から除外(★ nbr_dist を test に校正 → honest)
  random_fold   : ランダム fold + fold-aware ref(fold-aware 単独の効果)
  spatial_fold  : (X,Y) クラスタ holdout(過悲観/上界)

そのうえで **honest 物差しで PLANE_K を再スイープ**(公開NB は PLANE_K=10、full_ref 最適は K=3。
周辺条件で最適 K がずれるか?)。

リーク制御: ref は対象を除いた train 坑井のみ。校正は TVT_input のみ。評価 TVT はスコア専用。
予測ロジックは exp004 と数式同一(本ファイル冒頭で full_ref pooled==12.2919 を assert 検証)。

使い方:
  python EXP/exp005/exp005_blocked_cv.py
  python EXP/exp005/exp005_blocked_cv.py --limit 200     # 動作確認
"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

EXP004 = Path(__file__).resolve().parents[1] / "exp004"
sys.path.insert(0, str(EXP004))
import exp004_offset_spatial as E  # noqa: E402

FORMS = E.FORMS
INPUT = E.INPUT
DEFAULT_K = E.K            # 3
DEFAULT_L = E.BLEND_L      # 40000
DRIFT_CAP = E.DRIFT_CAP    # 100
MIN_NB_PTS = E.MIN_NB_PTS  # 10
STEP = E.STEP              # 25
SEED = 42


# =============================================================================
# ロード: 整数コード化した点群 + 坑井 median + 予測用 df
# =============================================================================
def load_all(limit=None):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    print(f"[load] {len(files)} 坑井を読み込み中 ...", flush=True)

    well_list = []
    mx, my = [], []
    fmed = {c: [] for c in FORMS}
    cX, cY, cCode = [], [], []
    cF = {c: [] for c in FORMS}
    dfs = {}
    code = 0
    for f in files:
        w = os.path.basename(f).split("__")[0]
        gdf = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        # 予測用 df(評価で使う列のみ)
        pdf = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
            subset=["TVT", "Z", "X", "Y"]
        )
        kn = pdf.TVT_input.notna().values
        if kn.sum() == 0 or (~kn).sum() == 0:
            continue
        well_list.append(w)
        mx.append(float(gdf.X.median()))
        my.append(float(gdf.Y.median()))
        for c in FORMS:
            fmed[c].append(float(gdf[c].median()))
        ds = gdf.iloc[::STEP]
        n = len(ds)
        cX.append(ds.X.values)
        cY.append(ds.Y.values)
        cCode.append(np.full(n, code, np.int32))
        for c in FORMS:
            cF[c].append(ds[c].values)
        dfs[w] = pdf
        code += 1

    ref = pd.DataFrame({"w": well_list, "mx": mx, "my": my,
                        **{c: fmed[c] for c in FORMS}})
    ref["code"] = np.arange(len(ref), dtype=np.int32)
    ref = ref.set_index("w")
    cloud = {
        "X": np.concatenate(cX).astype(np.float64),
        "Y": np.concatenate(cY).astype(np.float64),
        "code": np.concatenate(cCode),
    }
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c]).astype(np.float64)
    print(f"[load] 使用坑井 = {len(ref)}  点群点数 = {len(cloud['code'])}", flush=True)
    return ref, cloud, dfs, list(ref.index)


# =============================================================================
# 高速予測(exp004.predict_well と数式同一。cloud マスクを整数コード isin で高速化)
#   cand_ref : 候補参照井(対象を除いた / fold の / バッファ外の 部分 ref)。
#              ここから K 近傍を選び、その code の点群だけで平面フィット。
# =============================================================================
def predict_fast(df, cand_ref, cloud, k, blend_l):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values
    Ye = df.Y.values
    Ze = df.Z.values
    TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = float(df.X.median()), float(df.Y.median())
    d = np.hypot(cand_ref["mx"].values - tx, cand_ref["my"].values - ty)
    if len(d) == 0:
        return np.full(len(df), anchor), anchor, kn, np.inf
    sel = np.argsort(d)[:k]
    nbr_dist = float(d[sel].mean())
    nb_codes = cand_ref["code"].values[sel]

    mask = np.isin(cloud["code"], nb_codes)
    nX = cloud["X"][mask]
    nY = cloud["Y"][mask]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn, nbr_dist

    dd = np.hypot(nX - tx, nY - ty)
    pw = np.exp(-dd / (dd.std() + 1e-9))

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][mask]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        A = np.c_[nX[m], nY[m], np.ones(m.sum())]
        sw = np.sqrt(pw[m])
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], fv[m] * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(E.rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn, nbr_dist

    preds = np.array(preds)
    knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0)
    wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn, nbr_dist


def predict_nbstyle(df, cand_ref, cloud, k, blend_l):
    """公開NB の FormationPlaneKNN 流: 各近傍井の **単一 median 点** (mx,my,form_med) に
    1/(dist+1e-3) 重みで平面を当てる(点群 cloud は使わない)。

    重要な構造差(検証スケプティック PLANEK が指摘): K=3 だと点数=3 で平面ぴったり
    (残差0・平滑なし)→ ノイズ除去は「K を増やして過剰決定にする」ことだけが担保。
    一方 predict_fast(cloud版)は K=3 でも ~256pt/井×3≈768 点の過剰決定で重い平滑。
    → 同じ K でも最適点が異なるはず。cloud 引数は run() 共通呼び出し用のダミー。
    """
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values
    Ye = df.Y.values
    Ze = df.Z.values
    TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = float(df.X.median()), float(df.Y.median())

    mxv = cand_ref["mx"].values
    myv = cand_ref["my"].values
    d = np.hypot(mxv - tx, myv - ty)
    if len(d) < 3:
        return np.full(len(df), anchor), anchor, kn, np.inf
    sel = np.argsort(d)[:k]
    nbr_dist = float(d[sel].mean())
    A = np.c_[mxv[sel], myv[sel], np.ones(len(sel))]
    sw = np.sqrt(1.0 / (d[sel] + 1e-3))          # NB と同じ 1/dist 重み

    preds, knerr = [], []
    for c in FORMS:
        fv = cand_ref[c].values[sel]
        m = np.isfinite(fv)
        if m.sum() < 3:
            continue
        try:
            coef, *_ = np.linalg.lstsq(A[m] * sw[m, None], fv[m] * sw[m], rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(E.rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn, nbr_dist
    preds = np.array(preds)
    knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0)
    wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn, nbr_dist


# =============================================================================
# 候補参照井(cand_ref)を返す関数たち
# =============================================================================
def cand_full(ref, w, _aux):
    return ref.drop(index=w, errors="ignore")


def cand_buffer(ref, w, r):
    """自分の半径 r ft 内の井(と self)を除外。"""
    row = ref.loc[w]
    d = np.hypot(ref["mx"].values - row["mx"], ref["my"].values - row["my"])
    keep = d > r
    keep[ref.index.get_loc(w)] = False
    return ref.iloc[keep]


def make_fold_cand(ref, assign):
    """fold ごとに「他 fold の坑井」を ref に(事前計算)。"""
    folds = sorted(set(assign.values()))
    cache = {}
    for fid in folds:
        tr = [w for w in ref.index if assign.get(w) != fid]
        cache[fid] = ref.loc[tr]
    return cache


# =============================================================================
# fold 割り当て
# =============================================================================
def assign_random(wells, n_folds, seed=SEED):
    rng = np.random.RandomState(seed)
    order = np.array(wells)
    rng.shuffle(order)
    return {w: fi for fi, part in enumerate(np.array_split(order, n_folds)) for w in part}


def assign_spatial(wells, ref, n_folds, seed=SEED):
    XY = ref.loc[wells, ["mx", "my"]].to_numpy(float)
    sd = np.where(XY.std(0) < 1e-9, 1.0, XY.std(0))
    Z = (XY - XY.mean(0)) / sd
    lab = KMeans(n_clusters=n_folds, random_state=seed, n_init=10).fit_predict(Z)
    return {w: int(l) for w, l in zip(wells, lab)}


# =============================================================================
# スキーム実行(pooled / per-well median / wins / holdout nbr_dist 中央値)
# =============================================================================
def run(name, ref, cloud, dfs, wells, mode, k=DEFAULT_K, blend_l=DEFAULT_L,
        aux=None, fold_cand=None, assign=None, verbose=True, predict_fn=predict_fast):
    t0 = time.time()
    sse_sp = sse_fl = 0.0
    n_eval = 0
    perwell, flatwell, nbrs = [], [], []
    pw_w, pw_nev, pw_sse_sp, pw_sse_fl, pw_nbr = [], [], [], [], []
    n_used = 0
    for w in wells:
        df = dfs[w]
        if mode == "fold":
            cand = fold_cand[assign[w]]
        elif mode == "buffer":
            cand = cand_buffer(ref, w, aux)
        else:  # full
            cand = cand_full(ref, w, None)
        out = predict_fn(df, cand, cloud, k, blend_l)
        if out is None:
            continue
        pred, anchor, kn, nbr_dist = out
        ev = ~kn
        true = df.TVT.values[ev]
        sp = pred[ev]
        s_sp = float(np.sum((sp - true) ** 2))
        s_fl = float(np.sum((anchor - true) ** 2))
        sse_sp += s_sp
        sse_fl += s_fl
        n_eval += int(true.size)
        perwell.append(E.rmse(sp, true))
        flatwell.append(E.rmse(np.full(true.size, anchor), true))
        nbrs.append(nbr_dist)
        pw_w.append(w); pw_nev.append(int(true.size))
        pw_sse_sp.append(s_sp); pw_sse_fl.append(s_fl); pw_nbr.append(nbr_dist)
        n_used += 1
    perwell = np.array(perwell)
    flatwell = np.array(flatwell)
    pooled = float(np.sqrt(sse_sp / n_eval))
    pooled_fl = float(np.sqrt(sse_fl / n_eval))
    res = {
        "scheme": name, "K": k, "L": blend_l, "n_wells": n_used, "eval_points": n_eval,
        "pooled": pooled, "pooled_flat": pooled_fl,
        "delta_pct": 100.0 * (pooled - pooled_fl) / pooled_fl,
        "pwmed": float(np.median(perwell)), "pwmed_flat": float(np.median(flatwell)),
        "wins": int(np.sum(perwell < flatwell)),
        "nbr_dist_med": float(np.median(nbrs)), "sec": time.time() - t0,
        "_perwell": pd.DataFrame({"w": pw_w, "n_eval": pw_nev, "sse_sp": pw_sse_sp,
                                  "sse_fl": pw_sse_fl, "nbr": pw_nbr}),
    }
    if verbose:
        print(f"  [{name:<16}] pooled={pooled:7.4f} flat={pooled_fl:6.3f} "
              f"({res['delta_pct']:+6.2f}%) pwmed={res['pwmed']:6.3f} "
              f"wins={res['wins']:>3}/{n_used}  nbr_med={res['nbr_dist_med']:6.0f} "
              f"({res['sec']:.0f}s)", flush=True)
    return res


def pooled_sub(T, lo, hi=None):
    """T(per-well sse, n_eval, nbr)から nbr 条件の部分集合 pooled RMSE を計算。"""
    nbr = T["nbr"].values
    m = nbr >= lo if hi is None else (nbr >= lo) & (nbr <= hi)
    n = int(m.sum())
    if n == 0:
        return float("nan"), 0
    return float(np.sqrt(T["sse_sp"].values[m].sum() / T["n_eval"].values[m].sum())), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--folds", type=int, default=5, help="methodology 比較の fold 数")
    ap.add_argument("--ksweep", type=str, default="2,3,4,5,6,8,10")
    ap.add_argument("--honest-nbr", type=float, default=960.0,
                    help="honest 部分集合の nbr_dist しきい値(test 中央値≈960)")
    ap.add_argument("--blend-l", type=float, default=DEFAULT_L)
    args = ap.parse_args()

    ref, cloud, dfs, wells = load_all(limit=args.limit)
    L = args.blend_l
    THR = args.honest_nbr   # test 周辺性しきい値

    # --- 検証: full_ref(cloud) が exp004 の 12.2919 と一致するか ---
    print("\n[verify] full_ref(cloud) が exp004 と一致するか ...", flush=True)
    rv = run("full_ref(verify)", ref, cloud, dfs, wells, "full", k=DEFAULT_K, blend_l=L)
    if args.limit is None:
        assert abs(rv["pooled"] - 12.2919) < 0.01, f"NOT MATCH: {rv['pooled']}"
        print(f"[verify] OK: full_ref pooled={rv['pooled']:.4f} == exp004 12.2919\n")
    Tc = rv["_perwell"]
    allres = [rv]

    # =========================================================================
    # A. ★ honest 物差し = 自然 nbr 部分集合(検証スケプティック CALIBRATION の正しい校正)
    #    test 坑井は「全 773 ref に対し自然に nbr≈960」。その真のアナログは、近傍を削らず
    #    自然に nbr≥THR の train 坑井を full_ref(intact)で採点すること。
    #    (バッファLOO は近傍を“削って”nbr を上げるので非対称=不適、と判明)
    # =========================================================================
    print("=" * 88)
    print("A. ★honest 物差し: 自然 nbr 部分集合での full_ref pooled (近傍を削らない正しい校正)")
    print(f"   [test 坑井の nbr = 937/961/1261 ft = 52/54/67%ile, 中央値≈960]")
    print("=" * 88)
    p_all, n_all = pooled_sub(Tc, 0)
    print(f"  full_ref 全{n_all}坑井             pooled = {p_all:.4f}   (= 楽観; exp004 12.29)")
    for thr in [900, 922, THR, 1100]:
        p, n = pooled_sub(Tc, thr)
        tag = " ← ★honest(test 中央値)" if thr == THR else ""
        print(f"  full_ref  nbr≥{thr:>4.0f}ft (n={n:>3})   pooled = {p:.4f}{tag}")
    p_band, n_band = pooled_sub(Tc, 937, 1261)
    print(f"  full_ref  nbr∈[937,1261] (n={n_band:>3})  pooled = {p_band:.4f}   (= 見えてる test 3坑井の実 nbr 帯)")
    honest_cloud = pooled_sub(Tc, THR)[0]
    print(f"\n  → honest spatial CV ≈ {honest_cloud:.2f}(full_ref 12.29 から +{honest_cloud-p_all:.2f} = 真の空間CV楽観)")
    print(f"     残り {honest_cloud:.1f}→LB 14.419 は 52坑井の標本分散帯(diag: std≈1.6)内。")
    print(f"     → ギャップは「空間CV楽観(約半分) + 標本分散(約半分)」の合算。\n")

    # =========================================================================
    # B. methodology 注意(不適な物差し): バッファLOO は dense 少数しか動かさない /
    #    クラスタ holdout は過補正(nbr が実坑井最大 8665 すら超える)。README 参照。
    # =========================================================================
    print("=" * 88)
    print("B. 不適な物差し(対照): buffer_loo は少数しか動かさない / spatial cluster は過補正")
    print("=" * 88)
    rb = run("buffer_loo r=250", ref, cloud, dfs, wells, "buffer", aux=250.0, blend_l=L)
    # buffer r=250 が full_ref と変わらない坑井数(=動いていない割合)を測る
    Tb = rb["_perwell"].set_index("w")
    same = int(np.sum(np.isclose(Tb.loc[Tc["w"].values, "sse_sp"].values, Tc["sse_sp"].values)))
    print(f"  buffer_loo r=250 は {len(Tc)-same}/{len(Tc)} 坑井しか変えない(他は full_ref と同一)"
          f" → 一様な test 化ではない")
    sp_assign = assign_spatial(wells, ref, args.folds)
    rs = run(f"spatial_fold({args.folds})", ref, cloud, dfs, wells, "fold",
             assign=sp_assign, fold_cand=make_fold_cand(ref, sp_assign))
    print(f"  spatial_fold({args.folds}) は nbr_med={rs['nbr_dist_med']:.0f}(実坑井最大 8665 超)= 過補正")
    allres += [rb, rs]

    # =========================================================================
    # C. PLANE_K スイープ: cloud版(predict_fast) vs NB版(predict_nbstyle)
    #    検証スケプティック PLANEK: K=3 最適は cloud版(過剰決定で平滑)の話。
    #    NB版(1井1median点)は K=3 で点数=3=残差0・平滑なし → 最適 K が異なるはず。
    #    各 K を full_ref 全体 と honest 部分集合(nbr≥THR)の両方で採点。
    # =========================================================================
    ks = [int(x) for x in args.ksweep.split(",")]
    print("\n" + "=" * 88)
    print(f"C. PLANE_K スイープ: cloud版 vs NB版(median点) / 全体 と honest(nbr≥{THR:.0f}) の両指標")
    print("=" * 88)
    print(f"{'K':>3} | {'cloud all':>10} {'cloud hon':>10} | {'NB all':>10} {'NB hon':>10}")
    print("-" * 56)
    rows = []
    for k in ks:
        rc = run(f"cloud_K{k}", ref, cloud, dfs, wells, "full", k=k, blend_l=L,
                 verbose=False, predict_fn=predict_fast)
        rn = run(f"nb_K{k}", ref, cloud, dfs, wells, "full", k=k, blend_l=L,
                 verbose=False, predict_fn=predict_nbstyle)
        c_all = rc["pooled"]; c_hon = pooled_sub(rc["_perwell"], THR)[0]
        n_all_ = rn["pooled"]; n_hon = pooled_sub(rn["_perwell"], THR)[0]
        rows.append((k, c_all, c_hon, n_all_, n_hon))
        rc["honest_pooled"] = c_hon; rn["honest_pooled"] = n_hon
        allres += [rc, rn]
        print(f"{k:>3} | {c_all:>10.4f} {c_hon:>10.4f} | {n_all_:>10.4f} {n_hon:>10.4f}")

    def best(idx):
        return min(rows, key=lambda r: r[idx])
    print(f"\n  best K  cloud全体={best(1)[0]}  cloud honest={best(2)[0]}  "
          f"NB全体={best(3)[0]}  NB honest={best(4)[0]}")
    print(f"  公開NB の既定 PLANE_K=10。上の NB版 列で 10 が最適か(=下げる価値があるか)を判定。")
    print(f"  注意: NB では平面出力は ~50 特徴のうち数本に過ぎず、最終 K は NB 内の特徴アブレーション")
    print(f"        (exp006)で確定すべき。本スイープは『NB版推定器を単体 RMSE で見た』参考値。")

    out_path = Path(__file__).resolve().parent / "results.csv"
    # _perwell は保存しない(大きいので除外)
    save = pd.DataFrame([{k: v for k, v in r.items() if k != "_perwell"} for r in allres])
    save.to_csv(out_path, index=False)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
