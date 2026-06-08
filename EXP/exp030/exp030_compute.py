"""
ROGII - Wellbore Geology Prediction
exp030: offset-UK(exp029, K=4)の **self-ensemble** 検証 — 計算パート

依頼(2026-06-07):
  exp029 の手法(オフセット井 Universal Kriging, K=4, CV=10.641)について
  「seed / パラメータを少し変えた予測を平均する self-ensemble」がどれだけ効くか検証する。
    (1) seed が関係する工程を特定し、そのばらつきが**予測のばらつき**にどれだけ伝播するか。
    (2) 主要パラメータの最適点とその周辺での(予測の)ばらつき。

このスクリプトは **全 config の全773井・全eval点の予測を計算して 1つの行列に保存**する。
解析(ばらつき分解・ensemble利得)は exp030_analyze.py が npz を読んで行う。

----------------------------------------------------------------------------
seed が効く工程の特定(コード調査の結論):
  予測パイプラインで乱数を使うのは **fit_global_variograms() の経験バリオグラム推定だけ**。
    - rng = np.random.default_rng(0) で
        * 250/773 井を無作為サンプル(VGM_N_SAMPLE)
        * 各近傍の点群を 250点に間引き(VGM_CLOUD_CAP)
        * バリオグラムのペアを 40万に間引き
      → 経験バリオグラムを作り、global に 3パラメータ {c0, c, a} × 6地層 を fit。
  predict_well 自体(近傍選択・UKソルブ・anchor・damp・drift cap)は **完全に決定的**。
  したがって seed は「バリオグラムの {c0,c,a}」を通じてしか予測に影響しない。
  ★さらに UK の重み λ は **バリオグラムの絶対スケール(c0+c)に不変**で、
    nugget比 c0/(c0+c) と range a の *形状* だけで決まる(理論; analyze で実測確認)。
  ★現状の production は partA_variogram.json を凍結読込しているため seed 影響は **ゼロ**。
    self-ensemble するには variogram の再推定(seed可変)を有効化する必要がある。
----------------------------------------------------------------------------
使い方:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp030/exp030_compute.py --procs 9      # exp030_preds.npz を生成(~15分)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")

IS_KAGGLE = Path("/kaggle").exists()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = HERE.parents[1]
INPUT = (Path("/kaggle/input/rogii-wellbore-geology-prediction") if IS_KAGGLE else ROOT / "input")
E29 = ROOT / "EXP" / "exp029"

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ---- exp029 production パラメータ(最適点) ----
DEFAULTS = dict(
    K=4, BLEND_L=40000.0, STEP=25, DRIFT_CAP=100.0, MIN_NB_PTS=10,
    N_CAP=200, RIDGE=1e-6,
    DAMP_OFF=3.0, DAMP_DEN=20.0, DAMP_FLOOR=0.2, DAMP_CEIL=1.0,
)
# variogram 推定設定(exp029 と同一)
VGM_N_SAMPLE = 250
VGM_CLOUD_CAP = 250
VGM_FIT_K = 4
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# バリオグラム核(exp029 から転記。spawn 安全のため self-contained)
# =============================================================================
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=1e-6):
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n); A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


# =============================================================================
# reference / 点群(exp029 build_reference と同一)
# =============================================================================
def build_reference(files, step):
    recs = []; cX, cY, cW = [], [], []; cF = {c: [] for c in FORMS}; clouds = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::step]; n = len(ds)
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


# =============================================================================
# global 残差バリオグラム fit(exp029 と同一手順 + seed 可変・JSON無視)
# =============================================================================
def _fit_one(lags, gamma, npairs, model):
    m = npairs > 0
    lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0, "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.inf}
    f = MODELS[model]; gmax = gamma.max()
    a_grid = np.linspace(lags.min() * 0.5, lags.max() * 2.0, 40)
    c0_grid = np.linspace(0.0, gmax, 16); best = None
    for a in a_grid:
        for c0 in c0_grid:
            basis = f(lags, 0.0, 1.0, a)
            num = np.sum(w * (gamma - c0) * basis); den = np.sum(w * basis * basis) + 1e-12
            c = max(0.0, min(num / den, gmax * 1.5))
            err = np.sqrt(np.sum(w * (f(lags, c0, c, a) - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": model, "c0": float(c0), "c": float(c),
                        "a": float(a), "rmse": float(err)}
    return best


def fit_variograms_seed(ref, clouds, seed, fit_k=VGM_FIT_K, min_nb=DEFAULTS["MIN_NB_PTS"]):
    """seed を明示指定して経験バリオグラムから global fit(JSON は使わない)。"""
    rng = np.random.default_rng(seed)
    sample = rng.choice(ref.index.values, size=min(VGM_N_SAMPLE, len(ref)), replace=False)
    nb = len(VGM_BINS) - 1
    acc = {c: [np.zeros(nb), np.zeros(nb, int), np.zeros(nb)] for c in FORMS}
    for w in sample:
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
        oth = ref.drop(index=w)
        dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nbw = oth.index.values[np.argsort(dd)[:fit_k]]
        X = np.concatenate([clouds[n]["X"] for n in nbw])
        Y = np.concatenate([clouds[n]["Y"] for n in nbw])
        if len(X) > VGM_CLOUD_CAP:
            sel = rng.choice(len(X), VGM_CLOUD_CAP, replace=False); X, Y = X[sel], Y[sel]
        else:
            sel = None
        for c in FORMS:
            v = np.concatenate([clouds[n][c] for n in nbw])
            if sel is not None:
                v = v[sel]
            m = np.isfinite(v)
            if m.sum() < min_nb:
                continue
            Xc, Yc, vc = X[m], Y[m], v[m]
            A = np.c_[Xc, Yc, np.ones(len(Xc))]
            coef, *_ = np.linalg.lstsq(A, vc, rcond=None)
            r = vc - A @ coef
            iu, ju = np.triu_indices(len(Xc), k=1)
            if len(iu) > 400_000:
                pick = rng.choice(len(iu), 400_000, replace=False); iu, ju = iu[pick], ju[pick]
            h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
            sv = 0.5 * (r[iu] - r[ju]) ** 2
            idx = np.digitize(h, VGM_BINS) - 1
            for b in range(nb):
                mb = idx == b; cnt = int(mb.sum())
                if cnt:
                    acc[c][0][b] += sv[mb].sum(); acc[c][1][b] += cnt; acc[c][2][b] += h[mb].sum()
    vg = {}
    for c in FORMS:
        s, cnt, lsum = acc[c]
        g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
        vg[c] = min((_fit_one(lag, g, cnt, mdl) for mdl in ("exp", "sph")),
                    key=lambda d: d["rmse"])
    return vg


def load_json_vgm():
    """production の partA_variogram.json(K=3 fit を凍結)を読む。"""
    d = json.loads((E29 / "partA_variogram.json").read_text())
    return {c: d["forms"][c]["resid_fit"] for c in FORMS}


# =============================================================================
# 1坑井の予測(exp029 predict_well を cfg でパラメータ化。機構は同一)
# =============================================================================
def _cap_idx(idx_arr, n_cap):
    n = len(idx_arr)
    if n <= n_cap:
        return idx_arr
    return idx_arr[::int(np.ceil(n / n_cap))]


def predict_well_cfg(df, w, ref, cloud, vgm, cfg):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:cfg["K"]]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0], cfg["N_CAP"])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < cfg["MIN_NB_PTS"]:
        return np.full(len(df), anchor), anchor, kn
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < cfg["MIN_NB_PTS"]:
            continue
        form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c], ridge=cfg["RIDGE"])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -cfg["DRIFT_CAP"], cfg["DRIFT_CAP"])
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - cfg["DAMP_OFF"]) / cfg["DAMP_DEN"],
                         cfg["DAMP_FLOOR"], cfg["DAMP_CEIL"]))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / cfg["BLEND_L"])
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


# =============================================================================
# config 定義(最適点 + その周辺)
# =============================================================================
def make_cfg(**over):
    c = dict(DEFAULTS); c.update(over); return c


def build_configs():
    """(name, group, vgm_key, cfg) のリストを返す。vgm_key は 'json' or 'seedN'。"""
    cfgs = []
    # --- production anchor(JSON variogram, 最適パラメータ)= CV 10.641 ---
    cfgs.append(("prod_json", "anchor", "json", make_cfg()))
    # --- (1) SEED 系: variogram を seed 0..7 で再推定、予測パラメータは production 固定 ---
    for s in range(8):
        cfgs.append((f"seed{s}", "seed", f"seed{s}", make_cfg()))
    # --- (2) パラメータ系(variogram は JSON 固定 → param 効果を seed から分離) ---
    for k in (2, 3, 5, 6, 8):            # 最適 K=4(=prod_json)
        cfgs.append((f"K{k}", "K", "json", make_cfg(K=k)))
    for nc in (100, 150, 300, 400):      # 最適 N_CAP=200
        cfgs.append((f"ncap{nc}", "N_CAP", "json", make_cfg(N_CAP=nc)))
    for bl in (20000.0, 30000.0, 60000.0, 80000.0):   # 最適 BLEND_L=40000
        cfgs.append((f"blend{int(bl/1000)}k", "BLEND_L", "json", make_cfg(BLEND_L=bl)))
    for dc in (60.0, 80.0, 150.0, 200.0):             # 最適 DRIFT_CAP=100
        cfgs.append((f"drift{int(dc)}", "DRIFT_CAP", "json", make_cfg(DRIFT_CAP=dc)))
    for dn in (15.0, 25.0, 30.0):        # 最適 damp 分母=20
        cfgs.append((f"dampden{int(dn)}", "DAMP_DEN", "json", make_cfg(DAMP_DEN=dn)))
    return cfgs


# =============================================================================
# 並列実行(1 Pool, ref/cloud/vgms を initializer で共有, task=(cfg_id, file))
# =============================================================================
_G = {}


def _init(ref, cloud, vgms, cfgs, well_idx):
    _G["ref"], _G["cloud"], _G["vgms"], _G["cfgs"], _G["well_idx"] = ref, cloud, vgms, cfgs, well_idx


def _work(task):
    cfg_id, f = task
    name, group, vgm_key, cfg = _G["cfgs"][cfg_id]
    w = os.path.basename(f).split("__")[0]
    if w not in _G["well_idx"]:
        return None
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_well_cfg(df, w, _G["ref"], _G["cloud"], _G["vgms"][vgm_key], cfg)
    if out is None:
        return None
    pred, anchor, kn = out
    ev = ~kn
    return cfg_id, _G["well_idx"][w], pred[ev].astype(np.float32)


def truth_pass(files):
    """canonical な (well順序, eval点truth, well毎offset) を確定。valid well のみ。"""
    wells, truths, kns = [], [], []
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
            subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values; ev = ~kn
        if ev.sum() == 0 or kn.sum() == 0:
            continue
        wells.append(w); truths.append(df.TVT.values[ev].astype(np.float32))
    counts = np.array([len(t) for t in truths])
    offs = np.concatenate([[0], np.cumsum(counts)])
    truth = np.concatenate(truths)
    well_idx = {w: i for i, w in enumerate(wells)}
    return wells, well_idx, offs, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "exp030_preds.npz")
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[:args.limit]
    t0 = time.time()
    print(f"[truth] {len(files)} 井を走査して canonical 順序/truth を確定 ...")
    wells, well_idx, offs, truth = truth_pass(files)
    n_pts = int(offs[-1])
    print(f"[truth] valid wells={len(wells)}  eval_points={n_pts}  ({time.time()-t0:.1f}s)")

    print(f"[ref] reference/点群を構築(STEP={DEFAULTS['STEP']}) ...")
    ref, cloud, clouds = build_reference(files, DEFAULTS["STEP"])

    # variogram: JSON + seed0..7
    print("[vgm] JSON(production) + seed0..7 を準備 ...")
    vgms = {"json": load_json_vgm()}
    vgm_rows = []
    for s in range(8):
        t = time.time()
        vgms[f"seed{s}"] = fit_variograms_seed(ref, clouds, seed=s)
        print(f"   seed{s} fit  ({time.time()-t:.1f}s)")
    # 記録: vgm パラメータ表(json + 各seed)
    for key, vg in vgms.items():
        for c in FORMS:
            v = vg[c]
            vgm_rows.append(dict(vgm=key, form=c, model=v["model"], c0=v["c0"],
                                 c=v["c"], a=v["a"], ratio=v["c0"] / (v["c0"] + v["c"])))
    pd.DataFrame(vgm_rows).to_csv(HERE / "exp030_vgm_params.csv", index=False)
    print(f"[vgm] -> exp030_vgm_params.csv")

    cfgs = build_configs()
    n_cfg = len(cfgs)
    print(f"[run] configs={n_cfg}  (各 ~25s, 計 ~{n_cfg*25//60}分)")

    preds = np.full((n_cfg, n_pts), np.nan, np.float32)
    tasks = [(ci, f) for ci in range(n_cfg) for f in files]

    if args.procs and args.procs > 1:
        from multiprocessing import Pool
        with Pool(args.procs, initializer=_init,
                  initargs=(ref, cloud, vgms, cfgs, well_idx)) as pool:
            done = 0; last = 0
            for r in pool.imap_unordered(_work, tasks, chunksize=8):
                if r is None:
                    continue
                ci, wi, pe = r
                preds[ci, offs[wi]:offs[wi + 1]] = pe
                done += 1
                if done - last >= 2000:
                    last = done
                    print(f"   ... {done}/{len(tasks)} ({time.time()-t0:.0f}s)")
    else:
        _init(ref, cloud, vgms, cfgs, well_idx)
        for tk in tasks:
            r = _work(tk)
            if r is None:
                continue
            ci, wi, pe = r
            preds[ci, offs[wi]:offs[wi + 1]] = pe

    names = np.array([c[0] for c in cfgs]); groups = np.array([c[1] for c in cfgs])
    vgm_keys = np.array([c[2] for c in cfgs])
    # config の主要パラメータ値(解析用)
    param_of = {"K": "K", "N_CAP": "N_CAP", "BLEND_L": "BLEND_L",
                "DRIFT_CAP": "DRIFT_CAP", "DAMP_DEN": "DAMP_DEN"}
    pvals = np.array([float(cfgs[i][3][param_of.get(groups[i], "K")]) for i in range(n_cfg)])

    # per-config pooled RMSE(即時に出す)
    print("\n[result] per-config pooled RMSE:")
    for i in range(n_cfg):
        print(f"   {names[i]:<12s} [{groups[i]:<8s}] = {rmse(preds[i], truth):.4f}")

    np.savez(args.out, preds=preds, truth=truth, names=names, groups=groups,
             vgm_keys=vgm_keys, pvals=pvals, offs=offs, wells=np.array(wells))
    print(f"\n[save] {args.out}  shape={preds.shape}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
