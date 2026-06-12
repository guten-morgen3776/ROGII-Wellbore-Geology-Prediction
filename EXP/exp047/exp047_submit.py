"""
ROGII - Wellbore Geology Prediction
exp047 提出スクリプト: offset-UK (exp029 K=4) + test-peer 既知ゾーン増強(geomatch+augment+距離ゲート)

ベース = EXP/exp029/exp029_offset_uk_k4.py(K=4 UK, 凍結バリオグラム, damp/cap/blend 据え置き)。
追加 = exp047 で検証したデプロイ形のみ:
  1. geomatch  : test typewell GR を train typewell に float64 バイト厳密部分列マッチ → donor の
                 b_f(=median(TVT+Z−form_f), std<0.007ft で井定数)+シフトΔ を移送し、test peer の
                 既知ゾーンから form_f = TVT_input + Z − b_f の絶対値点を復元(LOO 検証で oracle 級)。
  2. augment   : 近傍選択は本番同様 train K=4 を不変の錨とし、peer は別枠・別キャップで点を追加
                 (対等競合は K枠押し出しで +4.13ft 害 = exp047 v1 で実証済)。
  3. 距離ゲート : 「K番目 train 近傍距離 × GATE_MULT(=0.5)」より近い peer のみ採用。
                 擬似testバッチCV: spatial(クラスタ) −1.43ft [CI −2.10,−0.80] / random(散在) +0.02(無害)。

リーク制御: peer から使うのは PS点まで既知の TVT_input・X,Y,Z・typewell GR のみ(全て test 入力)。
評価ゾーン(予測対象)は一切使わない。reference/バリオグラム/b_f donor は train のみ。

出力(/kaggle/working):
  submission.csv          : peer 増強版(これを提出)
  submission_nopeer.csv   : exp029 と同一ロジックの対照(提出しない・差分解釈用)
  exp047_submit_diag.csv  : per-well 診断(gated peer 数 / 距離比 / |Δpred| 統計)
ログ末尾の [SCENARIO] ブロックが「実testの空間配置がクラスタ寄りか散在寄りか」の観測値。
期待値: no-peer ≈ exp029 の LB 12.005。peer 版の ΔLB と [SCENARIO] を突き合わせて解釈する。

使い方:
  python EXP/exp047/exp047_submit.py                     # submit(ローカルは input/test=3井サンプル)
  python EXP/exp047/exp047_submit.py --gate-mult 0.5     # 既定
  python EXP/exp047/exp047_submit.py --no-peer           # 増強off(exp029 とビット一致するはず)
"""
from __future__ import annotations

import argparse
import glob
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")

# =============================================================================
# 環境設定(Kaggle はデータセット dir を自動検出)
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

if IS_KAGGLE:
    _cands = sorted(glob.glob("/kaggle/input/*/train/*__horizontal_well.csv"))
    if _cands:
        INPUT = Path(_cands[0]).parents[1]
    else:
        INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = HERE.parents[1]
    INPUT = ROOT / "input"
    OUTPUT_DIR = ROOT

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ---- exp029 ハイパーパラメータ(完全据え置き) ----
K = 4
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6
# ---- exp047 デプロイ形 ----
GATE_MULT = 0.5    # 距離ゲート(K番目 train 近傍距離×この倍率より近い peer のみ採用)
K_PEER = 4         # peer の最大採用井数(ゲート前の距離順)
# バリオグラム global 推定の設定(exp029 と同一; JSON があれば不使用)
VGM_N_SAMPLE = 250
VGM_CLOUD_CAP = 250
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# クリギング核(exp029 から逐語コピー)
# =============================================================================
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float)
    a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    """Universal Kriging(1次トレンド f=[1,X,Y])。targets 全点を一括ソルブ。座標中心化必須。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"])
    np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]
    p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M))
    rhs[:n, :] = g0
    rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


# =============================================================================
# global 残差バリオグラム(exp029 から逐語コピー; JSON 優先)
# =============================================================================
def _fit_one(lags, gamma, npairs, model):
    m = npairs > 0
    lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0, "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.inf}
    f = MODELS[model]
    gmax = gamma.max()
    a_grid = np.linspace(lags.min() * 0.5, lags.max() * 2.0, 40)
    c0_grid = np.linspace(0.0, gmax, 16)
    best = None
    for a in a_grid:
        for c0 in c0_grid:
            basis = f(lags, 0.0, 1.0, a)
            num = np.sum(w * (gamma - c0) * basis)
            den = np.sum(w * basis * basis) + 1e-12
            c = max(0.0, min(num / den, gmax * 1.5))
            err = np.sqrt(np.sum(w * (f(lags, c0, c, a) - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": model, "c0": float(c0), "c": float(c),
                        "a": float(a), "rmse": float(err)}
    return best


# 凍結バリオグラム(exp021 partA_variogram.json の resid_fit をインライン埋め込み)。
# exp029 の CV 10.6414 / LB 12.005 はこの値で得られたもの。外部ファイル依存を排除する。
FROZEN_VGM = {
    "ANCC": {"model": "exp", "c0": 62.88923162619719, "c": 175.09811690138363, "a": 2858.9544017227877},
    "ASTNU": {"model": "exp", "c0": 65.97893945518828, "c": 183.66544719807197, "a": 2858.8492216922195},
    "ASTNL": {"model": "exp", "c0": 63.25932797207119, "c": 177.0995086671807, "a": 2858.8492216922195},
    "EGFDU": {"model": "exp", "c0": 62.444610563004844, "c": 179.9560772057211, "a": 3036.522381255088},
    "EGFDL": {"model": "exp", "c0": 61.6625612375456, "c": 172.09009589783403, "a": 2858.851041190597},
    "BUDA": {"model": "exp", "c0": 62.65028106603979, "c": 174.28042605933652, "a": 2858.8492216922195},
}


def fit_global_variograms(ref, clouds, verbose=True):
    if FROZEN_VGM is not None:
        if verbose:
            print("[VGM] インライン凍結値を使用(exp021 partA fit, exp029 LB12.005 と同一)")
        return {c: dict(FROZEN_VGM[c]) for c in FORMS}
    if verbose:
        print("[VGM] train 点群から global 残差バリオグラムを推定(exp029 と同一手順)")
    rng = np.random.default_rng(0)
    sample = rng.choice(ref.index.values, size=min(VGM_N_SAMPLE, len(ref)), replace=False)
    nb = len(VGM_BINS) - 1
    acc = {c: [np.zeros(nb), np.zeros(nb, int), np.zeros(nb)] for c in FORMS}
    for w in sample:
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
        oth = ref.drop(index=w)
        dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nbw = oth.index.values[np.argsort(dd)[:K]]
        X = np.concatenate([clouds[n]["X"] for n in nbw])
        Y = np.concatenate([clouds[n]["Y"] for n in nbw])
        if len(X) > VGM_CLOUD_CAP:
            sel = rng.choice(len(X), VGM_CLOUD_CAP, replace=False)
            X, Y = X[sel], Y[sel]
        else:
            sel = None
        for c in FORMS:
            v = np.concatenate([clouds[n][c] for n in nbw])
            if sel is not None:
                v = v[sel]
            m = np.isfinite(v)
            if m.sum() < MIN_NB_PTS:
                continue
            Xc, Yc, vc = X[m], Y[m], v[m]
            A = np.c_[Xc, Yc, np.ones(len(Xc))]
            coef, *_ = np.linalg.lstsq(A, vc, rcond=None)
            r = vc - A @ coef
            iu, ju = np.triu_indices(len(Xc), k=1)
            if len(iu) > 400_000:
                pick = rng.choice(len(iu), 400_000, replace=False)
                iu, ju = iu[pick], ju[pick]
            h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
            sv = 0.5 * (r[iu] - r[ju]) ** 2
            idx = np.digitize(h, VGM_BINS) - 1
            for b in range(nb):
                mb = idx == b
                cnt = int(mb.sum())
                if cnt:
                    acc[c][0][b] += sv[mb].sum()
                    acc[c][1][b] += cnt
                    acc[c][2][b] += h[mb].sum()
    vg = {}
    for c in FORMS:
        s, cnt, lsum = acc[c]
        g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
        vg[c] = min((_fit_one(lag, g, cnt, mdl) for mdl in ("exp", "sph")),
                    key=lambda d: d["rmse"])
    return vg


# =============================================================================
# train 参照点群(exp029 から逐語コピー)
# =============================================================================
def build_reference(files):
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    clouds = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]
        n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float),
                     **{c: ds[c].values.astype(float) for c in FORMS}}
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud, clouds


def _cap_idx(idx_arr):
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


# =============================================================================
# geomatch(exp047 で LOO 760/773・|b誤差| median 0.000ft を検証済)
# =============================================================================
def precompute_geomatch_assets(train_files):
    """train 全井の b_f(=median(TVT+Z−form_f), 井定数)と typewell (TVT,GR)。"""
    bvec, twgr = {}, {}
    for f in train_files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["TVT", "Z"] + FORMS)
        b = {}
        for c in FORMS:
            r = df.TVT.values + df.Z.values - df[c].values
            r = r[np.isfinite(r)]
            b[c] = float(np.median(r)) if len(r) else np.nan
        bvec[w] = b
        tw = pd.read_csv(Path(f).parent / f"{w}__typewell.csv", usecols=["TVT", "GR"])
        twgr[w] = (tw.TVT.values.astype(float), tw.GR.values.astype(float))
    return bvec, twgr


def match_typewell(tvt_p, gr_p, donors, twgr, n_probes=5, probe_len=200):
    """peer typewell GR を donor 群から float64 バイト厳密部分列検索。
    返り値 (donor, Δ): tvt_p[i] と tvt_d[k] が同一物理深度 → Δ = tvt_p[i]−tvt_d[k]。"""
    n = len(gr_p)
    pl = min(probe_len, n)
    pos_list = np.unique(np.linspace(0, n - pl, n_probes).astype(int))
    probes = []
    for i0 in pos_list:
        pr = gr_p[i0:i0 + pl]
        if np.std(pr) > 1e-6:
            probes.append((int(i0), pr.tobytes()))
    if not probes:
        return None, None
    for d in donors:
        tvt_d, gr_d = twgr[d]
        bd = gr_d.tobytes()
        for i0, pb in probes:
            pos = bd.find(pb)
            while pos >= 0 and pos % 8 != 0:
                pos = bd.find(pb, pos + 1)
            if pos < 0:
                continue
            k = pos // 8
            lo = min(i0, k); ln = min(len(gr_p) - i0, len(gr_d) - k)
            if not np.array_equal(gr_p[i0 - lo:i0 + ln], gr_d[k - lo:k + ln]):
                continue
            return d, float(tvt_p[i0] - tvt_d[k])
    return None, None


def build_test_peer_reference(test_files, ref, assets, verbose=True):
    """test 井の既知ゾーンから peer 参照(ref行+cloud点)を geomatch で構築。
    使う test 入力 = X,Y,Z,TVT_input(既知ゾーンのみ)+ typewell TVT,GR。"""
    bvec, twgr = assets
    recs = []
    pX, pY, pW = [], [], []
    pF = {c: [] for c in FORMS}
    stats = []
    for f in test_files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT_input"])
        mx, my = df.X.median(), df.Y.median()
        twp = Path(f).parent / f"{w}__typewell.csv"
        rec_stat = {"w": w, "matched": False, "donor": "", "delta": np.nan, "n_pts": 0}
        dkn = df[df.TVT_input.notna()]
        ds = dkn.iloc[::STEP]
        if len(ds) < 2 or not twp.exists():
            stats.append(rec_stat); continue
        tw = pd.read_csv(twp, usecols=["TVT", "GR"])
        # donor 候補 = train 全井を peer への空間距離順(近傍同型井が多く高速)
        dd = np.hypot(ref.mx.values - mx, ref.my.values - my)
        donors = ref.index.values[np.argsort(dd)]
        dnr, delta = match_typewell(tw.TVT.values.astype(float), tw.GR.values.astype(float),
                                    donors, twgr)
        if dnr is None:
            stats.append(rec_stat); continue
        v = (ds.TVT_input.values + ds.Z.values).astype(float)
        vals = {}
        for c in FORMS:
            bc = bvec[dnr].get(c, np.nan)
            vals[c] = (v - (bc + delta)) if np.isfinite(bc) else np.full(len(ds), np.nan)
        rec = {"w": w, "mx": mx, "my": my}
        for c in FORMS:
            rec[c] = float(np.nanmedian(vals[c])) if np.isfinite(vals[c]).any() else np.nan
        recs.append(rec)
        n = len(ds)
        pX.append(ds.X.values); pY.append(ds.Y.values); pW.append(np.array([w] * n))
        for c in FORMS:
            pF[c].append(vals[c])
        rec_stat.update(matched=True, donor=dnr, delta=delta, n_pts=n)
        stats.append(rec_stat)
    stats = pd.DataFrame(stats).set_index("w")
    if verbose:
        print(f"[GEOMATCH] donor一致 {int(stats.matched.sum())}/{len(stats)} test wells")
    if not recs:
        return None, None, stats
    peer_ref = pd.DataFrame(recs).set_index("w")
    peer_cloud = {"X": np.concatenate(pX), "Y": np.concatenate(pY), "W": np.concatenate(pW)}
    for c in FORMS:
        peer_cloud[c] = np.concatenate(pF[c])
    return peer_ref, peer_cloud, stats


# =============================================================================
# 1坑井の予測(peer_set 空なら exp029 と数値同一 = exp047 で parity 検証済)
#   augment: train K=4 は不変の錨、peer は距離ゲート通過分のみ別枠・別キャップで追加
# =============================================================================
def predict_well(df, w, ref, cloud, vgm, k=K, blend_l=BLEND_L,
                 peer_set=frozenset(), gate_mult=GATE_MULT, k_peer=K_PEER):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values

    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    diag = {"n_peer_gated": 0, "d_nn_train": np.nan, "d_nn_peer": np.nan}
    if peer_set:
        isp = np.fromiter((ww in peer_set for ww in oth.index.values), bool, len(oth))
        idx_t = np.where(~isp)[0]; idx_p = np.where(isp)[0]
        ord_t = idx_t[np.argsort(d[idx_t])[:k]]
        nbw_t = set(oth.index.values[ord_t])
        d_gate = (d[ord_t].max() * gate_mult) if len(ord_t) else 0.0
        ord_p = idx_p[np.argsort(d[idx_p])[:k_peer]]
        ord_p = ord_p[d[ord_p] <= d_gate]
        nbw_p = set(oth.index.values[ord_p])
        diag["n_peer_gated"] = len(nbw_p)
        diag["d_nn_train"] = float(d[idx_t].min()) if len(idx_t) else np.nan
        diag["d_nn_peer"] = float(d[idx_p].min()) if len(idx_p) else np.nan
        mask_t = np.fromiter((ww in nbw_t for ww in cloud["W"]), bool, len(cloud["W"]))
        sel_t = _cap_idx(np.where(mask_t)[0])
        if nbw_p:
            mask_p = np.fromiter((ww in nbw_p for ww in cloud["W"]), bool, len(cloud["W"]))
            sel = np.concatenate([sel_t, _cap_idx(np.where(mask_p)[0])])
        else:
            sel = sel_t
    else:
        nbw = set(oth.index.values[np.argsort(d)[:k]])
        mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
        sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn, diag

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))

    if not preds:
        return np.full(len(df), anchor), anchor, kn, diag
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)

    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn, diag


# =============================================================================
# Submit
# =============================================================================
def run_submit(out: Path, gate_mult=GATE_MULT, use_peer=True, verbose=True):
    train_files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    test_files = sorted(glob.glob(str(INPUT / "test" / "*__horizontal_well.csv")))
    print(f"[SUBMIT] train={len(train_files)} test={len(test_files)} INPUT={INPUT}")
    print(f"[SUBMIT] reference を train から構築中 ...")
    ref, cloud, clouds = build_reference(train_files)
    vgm = fit_global_variograms(ref, clouds, verbose=verbose)

    # --- test peer 参照(geomatch) ---
    peer_set = frozenset()
    ref_aug, cloud_aug = ref, cloud
    gstats = None
    if use_peer:
        print(f"[SUBMIT] geomatch assets(b_f + typewell GR)を train から前計算中 ...")
        assets = precompute_geomatch_assets(train_files)
        peer_ref, peer_cloud, gstats = build_test_peer_reference(test_files, ref, assets)
        if peer_ref is not None:
            ref_aug = pd.concat([ref, peer_ref])
            cloud_aug = {kk: np.concatenate([cloud[kk], peer_cloud[kk]]) for kk in cloud}
            peer_set = frozenset(peer_ref.index.values)
        print(f"[SUBMIT] peer点群 {0 if peer_ref is None else len(peer_cloud['X'])} pts "
              f"from {len(peer_set)} wells (gate_mult={gate_mult})")

    ids, vals = [], []
    diags = []
    for f in test_files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f)           # 行 index は submission id に直結 -> drop/並べ替え禁止
        eval_idx = np.flatnonzero(df.TVT_input.isna().values)
        if eval_idx.size == 0:
            continue
        # 対照(no-peer)と増強版を両方計算し |Δ| をログ(対照は exp029 と同一ロジック)
        out_np = predict_well(df, w, ref, cloud, vgm)
        out_pk = predict_well(df, w, ref_aug, cloud_aug, vgm,
                              peer_set=peer_set, gate_mult=gate_mult) if use_peer else out_np
        if out_pk is None:
            continue
        pred_pk, anchor, kn, diag = out_pk
        pred_np = out_np[0] if out_np is not None else pred_pk
        p = pred_pk[eval_idx]
        p = np.where(np.isfinite(p), p, anchor)
        pnp = np.where(np.isfinite(pred_np[eval_idx]), pred_np[eval_idx], anchor)
        ids.extend(f"{w}_{i}" for i in eval_idx)
        vals.extend(p.tolist())
        diags.append({"w": w, "n_eval": int(eval_idx.size), **diag,
                      "mean_abs_dpred": float(np.mean(np.abs(p - pnp))),
                      "max_abs_dpred": float(np.max(np.abs(p - pnp))),
                      "nopeer_pred_mean": float(np.mean(pnp)),
                      "matched": bool(gstats.matched.get(w, False)) if gstats is not None else False})

    sub = pd.DataFrame({"id": ids, "tvt": vals})
    sample_path = INPUT / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        sub = sample[["id"]].merge(sub, on="id", how="left")
        missing = int(sub["tvt"].isna().sum())
        if missing:
            print(f"[WARN] {missing} 件の id が予測に存在せず欠損 -> 0 で補完")
            sub["tvt"] = sub["tvt"].fillna(0.0)
    sub.to_csv(out, index=False)
    print(f"[SUBMIT] wrote {out}  rows={len(sub)}")

    dg = pd.DataFrame(diags)
    if len(dg):
        dg.to_csv(OUTPUT_DIR / "exp047_submit_diag.csv", index=False)
        # ---- シナリオ観測ログ ----
        print("\n[SCENARIO] ============================================")
        print(f"[SCENARIO] geomatch一致率      : "
              f"{int(dg.matched.sum())}/{len(dg)} ({100*dg.matched.mean():.1f}%)")
        print(f"[SCENARIO] gated peer ≥1 の井  : "
              f"{int((dg.n_peer_gated>0).sum())}/{len(dg)} ({100*(dg.n_peer_gated>0).mean():.1f}%)")
        print(f"[SCENARIO] n_peer_gated 分布   : "
              f"{dg.n_peer_gated.value_counts().sort_index().to_dict()}")
        ratio = dg.d_nn_train / np.maximum(dg.d_nn_peer, 1.0)
        print(f"[SCENARIO] dist比(train_nn/peer_nn) median={np.nanmedian(ratio):.2f} "
              f" peerが2倍以上近い井={int((ratio>=2).sum())}/{len(dg)}")
        print(f"[SCENARIO] |Δpred| (vs no-peer) mean={dg.mean_abs_dpred.mean():.3f}ft "
              f" 井median={dg.mean_abs_dpred.median():.3f}ft  max={dg.max_abs_dpred.max():.2f}ft")
        print(f"[SCENARIO] Δpred>0.1ft の井     : "
              f"{int((dg.mean_abs_dpred>0.1).sum())}/{len(dg)}")
        print("[SCENARIO] 解釈: 一致率/peer採用率/距離比が高い → spatialシナリオ寄り(期待利得大)。")
        print("[SCENARIO]       |Δpred|≈0 なら LB は exp029(12.005)と同等のはず。")
        print("[SCENARIO] ============================================\n")
    return sub


def run_submit_nopeer_reference(out: Path):
    """exp029 と同一ロジックの対照 submission(ビット一致検証/差分解釈用)。"""
    return run_submit(out, use_peer=False)


def main():
    ap = argparse.ArgumentParser(description="exp047 submit: offset-UK K=4 + test-peer augmentation")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    ap.add_argument("--gate-mult", type=float, default=GATE_MULT)
    ap.add_argument("--no-peer", action="store_true", help="増強off(exp029 とビット一致するはず)")
    ap.add_argument("--also-nopeer", action="store_true",
                    help="対照 submission_nopeer.csv も出力(既定: Kaggle では推奨)")
    args = ap.parse_args()

    run_submit(args.out, gate_mult=args.gate_mult, use_peer=not args.no_peer)
    if args.also_nopeer and not args.no_peer:
        run_submit_nopeer_reference(OUTPUT_DIR / "submission_nopeer.csv")


if __name__ == "__main__":
    main()
