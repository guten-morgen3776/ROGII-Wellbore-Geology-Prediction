"""
ROGII - Wellbore Geology Prediction
exp024: Universal Kriging の **予測分散 σ²(x)** を抽出し、不確実性として活用できるか検証する。

土台は exp021(`EXP/exp021/exp021_offset_uk.py`)の offset-UK 予測器(honest CV pooled=10.86)。
machinery は一切いじらず、krige_uk に **クリギング分散の算出(1行)** を足し、predict_well が
最終 flat-blend 前の量(pred_dc, anchor, dist, damp)と per-point の分散集約を返すようにする。

Phase 1 — 算出可能性(数学):
  UK 連立系  A·sol = rhs   (sol=[λ;μ], rhs=[g0;f0]) の解から、バリオグラム形式の予測分散は
      σ²(x₀) = Σᵢ λᵢ·γ(xᵢ,x₀) + Σⱼ μⱼ·fⱼ(x₀) = λ·g0 + μ·f0 = (sol*rhs) を列ごとに合計。
  → `kvar = (sol * rhs).sum(0)`。sol/rhs は既に計算済みなので追加コスト ≈ 0。
  トレンド外挿項 μ·f0 を含むため「オフセット井群の重心から X,Y に離れるほど σ↑」となり、
  まさに flat ブレンドへ使いたい信号。

Phase 2 — 活用法の honest 検証(全773 CV, リーク制御は exp021 と同一):
  collect: honest CV で全評価点の (true, pred_dc, anchor, dist, damp, kvar_*) を diag.npz に保存。
           baseline pooled(=exp021 10.86)と flat(=15.91)を再現してハーネス健全性を検算。
  analyze: σ と誤差の関係。σ分位ビンで「UK vs flat」のどちらが勝つか(flat-blend が効く条件)。
           dist を統制しても σ が誤差を予測するか(増分情報の有無)。
  gate:    diag.npz 上でオフラインに分散ゲート式を grid 探索。pooled RMSE を baseline と比較。
           well 5-fold で τ を訓練→hold-out 評価し、利得が in-sample 最適化の見かけでないか確認。

使い方:
  python EXP/exp024/exp024_uk_variance.py --mode collect --procs 9   # diag.npz 生成(~30s)
  python EXP/exp024/exp024_uk_variance.py --mode analyze              # 診断テーブル
  python EXP/exp024/exp024_uk_variance.py --mode gate                 # ゲート式 grid + fold頑健性
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")

# =============================================================================
# 環境設定(exp021 と同一)。バリオグラムは exp021 の partA_variogram.json を流用。
# =============================================================================
IS_KAGGLE = Path("/kaggle").exists()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
EXP021 = HERE.parents[0] / "exp021"

if IS_KAGGLE:
    INPUT = Path("/kaggle/input/rogii-wellbore-geology-prediction")
    OUTPUT_DIR = Path("/kaggle/working")
else:
    ROOT = HERE.parents[1]
    INPUT = ROOT / "input"
    OUTPUT_DIR = HERE

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ---- exp004/exp021 ハイパーパラメータ(不変) ----
K = 3
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6
VGM_N_SAMPLE = 250
VGM_CLOUD_CAP = 250
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)

DIAG_NPZ = HERE / "diag.npz"


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# バリオグラム核(exp021 と同一)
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


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE, want_var=False):
    """exp021 の krige_uk に **クリギング分散** の算出(want_var)を追加。
    予測は完全にビット一致(同じ sol を使う)。分散は σ²=(sol*rhs).sum(0)。"""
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
    pred = (lam * vs[:, None]).sum(0)
    if not want_var:
        return pred
    # === Phase 1: UK 予測分散 σ²(x) = λ·g0 + μ·f0 = (sol*rhs) を列ごとに合計 ===
    kvar = (sol * rhs).sum(0)
    return pred, kvar


# =============================================================================
# global 残差バリオグラム(exp021 の partA_variogram.json をそのまま使用)
# =============================================================================
def load_variograms(verbose=True):
    jp = EXP021 / "partA_variogram.json"
    d = json.loads(jp.read_text())
    vg = {c: d["forms"][c]["resid_fit"] for c in FORMS}
    if verbose:
        print("[VGM] exp021/partA_variogram.json から読込: "
              + ", ".join(f"{c}(c0={vg[c]['c0']:.0f},c={vg[c]['c']:.0f},a={vg[c]['a']:.0f})"
                          for c in FORMS))
    return vg


# =============================================================================
# オフセット reference(train 坑井のみ) — exp021 と同一
# =============================================================================
def build_reference(files):
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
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
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def _cap_idx(idx_arr):
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


# =============================================================================
# 1坑井の予測(exp021 と同一。返り値を「最終ブレンド前の量 + per-point 分散」に拡張)
#   exp021 と予測がビット一致することは collect の baseline 再現で検算する。
# =============================================================================
def predict_well_diag(df, w, ref, cloud, vgm, k=K, blend_l=BLEND_L):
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
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    npts = len(df)
    if len(nX) < MIN_NB_PTS:
        return None

    preds, knerr, kvars = [], [], []
    for c in FORMS:
        fv = cloud[c][sel]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all, kv = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c], want_var=True)
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))
        kvars.append(np.maximum(kv, 0.0))   # σ²≥0(数値で僅かに負になり得るのでクリップ)

    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr); kvars = np.array(kvars)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred_forms = (preds * wts[:, None]).sum(0)

    # drift cap(これが最終 flat-blend 前の UK 予測 pred_dc)
    drift = np.clip(pred_forms - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred_dc = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)

    # --- per-point 分散の集約(3種) ---
    kvar_wmean = (kvars * wts[:, None]).sum(0)            # 寄与形重みつき平均 σ²
    best_form = int(np.argmin(knerr))
    kvar_best = kvars[best_form]                          # 最良(min knerr)形の σ²
    kvar_max = kvars.max(0)                               # 形横断の最大 σ²

    # exp021 の最終予測(baseline 再現用)
    wgt = damp * np.exp(-dist / blend_l)
    pred_final = wgt * pred_dc + (1.0 - wgt) * anchor

    return {
        "n": npts, "ev": ev, "kn": kn,
        "true": df.TVT.values, "pred_dc": pred_dc, "pred_final": pred_final,
        "anchor": anchor, "dist": dist, "damp": damp,
        "kvar_wmean": kvar_wmean, "kvar_best": kvar_best, "kvar_max": kvar_max,
        "best_kn": best_kn,
    }


# =============================================================================
# collect: honest CV で全評価点の診断量を diag.npz に保存
# =============================================================================
_G = {}


def _init(ref, cloud, vgm):
    _G["ref"], _G["cloud"], _G["vgm"] = ref, cloud, vgm


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_well_diag(df, w, _G["ref"], _G["cloud"], _G["vgm"])
    if out is None:
        return None
    ev = out["ev"]
    cols = ["true", "pred_dc", "pred_final", "dist", "kvar_wmean", "kvar_best", "kvar_max"]
    rec = {c: out[c][ev] for c in cols}
    rec["anchor"] = np.full(int(ev.sum()), out["anchor"])
    rec["damp"] = np.full(int(ev.sum()), out["damp"])
    rec["well"] = np.array([w] * int(ev.sum()))
    return rec


def run_collect(limit=None, procs=0, verbose=True):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    if verbose:
        print(f"[COLLECT] reference を {len(files)} 坑井から構築中 (K={K}, UK) ...")
    ref, cloud = build_reference(files)
    vgm = load_variograms(verbose=verbose)

    if procs and procs > 1:
        from multiprocessing import Pool
        with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            results = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm)
        results = [r for r in (_work(f) for f in files) if r]

    keys = ["true", "pred_dc", "pred_final", "dist", "kvar_wmean", "kvar_best",
            "kvar_max", "anchor", "damp", "well"]
    agg = {k: np.concatenate([r[k] for r in results]) for k in keys}
    np.savez_compressed(DIAG_NPZ, **agg)

    # --- ハーネス健全性の検算(exp021=10.86, flat=15.91 を再現するはず) ---
    true = agg["true"]; pf = agg["pred_final"]; anc = agg["anchor"]
    print(f"[COLLECT] wells={len(results)}  eval_points={true.size}  -> {DIAG_NPZ.name}")
    print(f"[CHECK] pooled RMSE (UK final, exp021再現) = {rmse(pf, true):.4f}   (期待 ~10.86)")
    print(f"[CHECK] pooled RMSE (flat anchor)          = {rmse(anc, true):.4f}   (期待 ~15.91)")
    print(f"[CHECK] pooled RMSE (UK pred_dc, blend前)  = {rmse(agg['pred_dc'], true):.4f}")


# =============================================================================
# analyze: σ と誤差の関係 / σ分位ビンで UK vs flat / dist 統制下の増分情報
# =============================================================================
def _load():
    if not DIAG_NPZ.exists():
        raise SystemExit(f"{DIAG_NPZ} が無い。先に --mode collect を実行。")
    d = np.load(DIAG_NPZ, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _binned_table(sig, true, pred_dc, pred_final, anchor, dist, nq=10, label="sigma"):
    q = np.quantile(sig, np.linspace(0, 1, nq + 1))
    q[-1] += 1e-9
    idx = np.clip(np.digitize(sig, q) - 1, 0, nq - 1)
    print(f"\n  [{label} 分位ビン]  (σ = sqrt(kvar), ft 単位)")
    print(f"  {'bin':>3} {'n':>7} {'σ_med':>7} {'dist_med':>9} "
          f"{'RMSE_UKdc':>9} {'RMSE_flat':>9} {'RMSE_final':>10} {'flat-UKdc':>9}")
    for b in range(nq):
        m = idx == b
        if not m.any():
            continue
        r_uk = rmse(pred_dc[m], true[m])
        r_fl = rmse(anchor[m], true[m])
        r_fn = rmse(pred_final[m], true[m])
        print(f"  {b:>3} {int(m.sum()):>7} {np.sqrt(np.median(sig[m]**2)):>7.2f} "
              f"{np.median(dist[m]):>9.0f} {r_uk:>9.3f} {r_fl:>9.3f} {r_fn:>10.3f} "
              f"{r_fl - r_uk:>+9.3f}")


def run_analyze():
    d = _load()
    true = d["true"]; pred_dc = d["pred_dc"]; pred_final = d["pred_final"]
    anchor = d["anchor"]; dist = d["dist"]
    sig_w = np.sqrt(d["kvar_wmean"]); sig_b = np.sqrt(d["kvar_best"]); sig_m = np.sqrt(d["kvar_max"])

    err_uk = np.abs(pred_dc - true)      # UK(blend前)の絶対誤差
    print("=" * 78)
    print("ANALYZE — UK 予測分散 σ は誤差を予測するか / flat-blend は効くか")
    print("=" * 78)
    print(f"eval_points = {true.size}")
    print(f"pooled: UK_final={rmse(pred_final,true):.4f}  UK_dc={rmse(pred_dc,true):.4f}  "
          f"flat={rmse(anchor,true):.4f}")

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    print("\n[相関] σ vs |UK誤差|  (Pearson / Spearman)")
    for nm, sig in [("kvar_wmean", sig_w), ("kvar_best", sig_b), ("kvar_max", sig_m)]:
        rs = float(pd.Series(sig).corr(pd.Series(err_uk), method="spearman"))
        print(f"  σ({nm:10s}): pearson={corr(sig, err_uk):+.3f}  spearman={rs:+.3f}")
    print(f"  比較: dist     : pearson={corr(dist, err_uk):+.3f}  "
          f"spearman={float(pd.Series(dist).corr(pd.Series(err_uk), method='spearman')):+.3f}")

    # σ分位ビン: 各帯で UK(dc) と flat のどちらが勝つか
    _binned_table(sig_w, true, pred_dc, pred_final, anchor, dist, label="kvar_wmean")

    # dist を統制した σ の増分情報: dist 分位 × σ 中央値で 2x2
    print("\n[dist 統制下の σ 増分]  dist 中央値で2分 × その中で σ_wmean 中央値で2分")
    print(f"  {'dist帯':>6} {'σ帯':>4} {'n':>7} {'RMSE_UKdc':>9} {'RMSE_flat':>9} {'flat-UKdc':>9}")
    dmed = np.median(dist)
    for dl, dname in [(dist <= dmed, "近"), (dist > dmed, "遠")]:
        smed = np.median(sig_w[dl])
        for sl, sname in [(sig_w <= smed, "低"), (sig_w > smed, "高")]:
            m = dl & sl
            if not m.any():
                continue
            print(f"  {dname:>6} {sname:>4} {int(m.sum()):>7} "
                  f"{rmse(pred_dc[m], true[m]):>9.3f} {rmse(anchor[m], true[m]):>9.3f} "
                  f"{rmse(anchor[m], true[m]) - rmse(pred_dc[m], true[m]):>+9.3f}")
    print("\n  読み: 'flat-UKdc' が負 = その帯では UK が flat より良い(flatへ寄せると損)。")
    print("        正に転じる高σ帯があれば、そこを flat へ寄せる分散ゲートに利得余地。")


# =============================================================================
# gate: diag.npz 上でオフラインに分散ゲート式を grid 探索 + well 5-fold 頑健性
# =============================================================================
def _apply_gate(d, rule, params, sig_key="kvar_wmean"):
    """pred_final' = w·pred_dc + (1-w)·anchor を返す。
    rule:
      'baseline' : w = damp·exp(-dist/BLEND_L)                         (exp021 そのまま)
      'replace'  : w = damp·exp(-kvar/tau)                             (dist を分散で置換)
      'augment'  : w = damp·exp(-dist/BLEND_L)·exp(-kvar/tau)          (dist ブレンドに分散ゲート併用)
      'std_aug'  : w = damp·exp(-dist/BLEND_L)·1/(1+(sig/s0)^2)        (std ベースの分散ゲート)
    """
    damp = d["damp"]; dist = d["dist"]; anchor = d["anchor"]; pred_dc = d["pred_dc"]
    kvar = d[sig_key]; sig = np.sqrt(kvar)
    base = damp * np.exp(-dist / BLEND_L)
    if rule == "baseline":
        w = base
    elif rule == "replace":
        w = damp * np.exp(-kvar / params["tau"])
    elif rule == "augment":
        w = base * np.exp(-kvar / params["tau"])
    elif rule == "std_aug":
        w = base * 1.0 / (1.0 + (sig / params["s0"]) ** 2)
    else:
        raise ValueError(rule)
    return w * pred_dc + (1.0 - w) * anchor


def _grids():
    return {
        "augment": [{"tau": t} for t in
                    [50, 100, 200, 400, 800, 1500, 3000, 6000, 12000, 25000, 50000, 1e9]],
        "std_aug": [{"s0": s} for s in
                    [2, 4, 6, 8, 10, 12, 15, 20, 30, 50, 100, 1e9]],
        "replace": [{"tau": t} for t in
                    [50, 100, 200, 400, 800, 1500, 3000, 6000, 12000, 25000, 50000]],
    }


def run_gate():
    d = _load()
    true = d["true"]
    base_rmse = rmse(_apply_gate(d, "baseline", {}), true)
    flat_rmse = rmse(d["anchor"], true)
    print("=" * 78)
    print("GATE — 分散ゲート式の grid 探索(pooled RMSE, 全773 honest CV)")
    print("=" * 78)
    print(f"baseline (exp021)          = {base_rmse:.4f}")
    print(f"flat                       = {flat_rmse:.4f}")

    grids = _grids()
    best_overall = ("baseline", {}, base_rmse)
    for sig_key in ["kvar_wmean", "kvar_best", "kvar_max"]:
        print(f"\n--- σ信号 = {sig_key} ---")
        for rule, plist in grids.items():
            best = None
            for params in plist:
                r = rmse(_apply_gate(d, rule, params, sig_key=sig_key), true)
                if best is None or r < best[1]:
                    best = (params, r)
            pstr = ",".join(f"{k}={v:g}" for k, v in best[0].items())
            tag = "  <= baseline以下" if best[1] <= base_rmse - 1e-4 else ""
            print(f"  {rule:8s} best: RMSE={best[1]:.4f}  ({pstr}){tag}")
            if best[1] < best_overall[2]:
                best_overall = (f"{rule}/{sig_key}", best[0], best[1])

    print(f"\n[BEST] {best_overall[0]}  {best_overall[1]}  RMSE={best_overall[2]:.4f}  "
          f"(Δ vs baseline = {best_overall[2]-base_rmse:+.4f})")

    # --- well 5-fold 頑健性: 各 rule の最良型を fold で train→hold-out 評価 ---
    print("\n" + "=" * 78)
    print("FOLD 頑健性 — well 5-fold で τ/s0 を train 折で選び hold-out 折で評価")
    print("(in-sample 最適化の見かけでないか。Δ<0 なら hold-out でも改善)")
    print("=" * 78)
    wells = d["well"]
    uniq = np.array(sorted(set(wells)))
    # well 名のハッシュで決定的に 5 分割(乱数非依存)
    fold_of = {w: (sum(map(ord, w)) % 5) for w in uniq}
    foldid = np.array([fold_of[w] for w in wells])

    for sig_key in ["kvar_wmean", "kvar_best"]:
        for rule in ["augment", "std_aug"]:
            plist = grids[rule]
            ho_base, ho_gate = [], []
            for k in range(5):
                tr = foldid != k; te = foldid == k
                dtr = {kk: d[kk][tr] for kk in d}
                dte = {kk: d[kk][te] for kk in d}
                # train 折で最良 param 選択
                best = min(plist, key=lambda p: rmse(_apply_gate(dtr, rule, p, sig_key), dtr["true"]))
                ho_base.append(rmse(_apply_gate(dte, "baseline", {}), dte["true"]))
                ho_gate.append(rmse(_apply_gate(dte, rule, best, sig_key), dte["true"]))
            # hold-out をプールではなく fold 平均(各 fold 同等重み)で比較
            import numpy as _np
            mb, mg = _np.mean(ho_base), _np.mean(ho_gate)
            print(f"  {rule:8s}/{sig_key:10s}: hold-out RMSE  base={mb:.4f}  gate={mg:.4f}  "
                  f"Δ={mg-mb:+.4f}")


def main():
    ap = argparse.ArgumentParser(description="exp024 UK kriging-variance utility study")
    ap.add_argument("--mode", choices=["collect", "analyze", "gate"], default="collect")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--procs", type=int, default=0, help="collect の並列数。ローカルは 9 推奨")
    args = ap.parse_args()
    if args.mode == "collect":
        run_collect(limit=args.limit, procs=args.procs)
    elif args.mode == "analyze":
        run_analyze()
    else:
        run_gate()


if __name__ == "__main__":
    main()
