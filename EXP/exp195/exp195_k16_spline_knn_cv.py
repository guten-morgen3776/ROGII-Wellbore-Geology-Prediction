"""exp195: 公開NB「K16 spline + kernel kNN + adaptive kappa(d) + proj gate」の
ローカル移植 + 773井 honest LOO CV 計測。

元NB: pub_nb/rogii-k16-spline-kernel-knn-adaptive-kappa.py
  TVT(row) = TVT_input(PS) + cumsum( kappa_seg * ( -dZ + c_hat_seg ) )
  c_hat = D_hat * cos(az - THETA0),  D_hat = Gaussian-kernel kNN(k=15,h=500) を
          全訓練井のセグメント別「脱投影ドリフト場」上で内挿
  kappa = ドナー距離ビンごとの収縮係数(buffered-LOO で同時フィット)
  gate  = |cos(az - THETA0)| < 0.35 のセグメントは増分0(flat)

★honest CV の作り方(2つのリークを両方潰す):
  (1) ドナー場の内挿: 対象井を field から除外(kernel_knn の own_wi 除外)= leak-free。
  (2) kappa の同時フィット: A=ΣG^TG, y=ΣG^Ty は井ごとに加法的なので、
      対象井 w の寄与 (A_w, y_w) を全体から引いて solve(A-A_w, y-y_w) すれば
      w を含まない nested-LOO kappa になる。追加コストほぼ0で完全 leak-free。
  → headline = honest(nested kappa)。参考に global kappa(元NB式=僅かにリーク)も併記。

使い方:
  python EXP/exp195/exp195_k16_spline_knn_cv.py          # 773 honest CV
  python EXP/exp195/exp195_k16_spline_knn_cv.py --submit # test から submission.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
IS_KAGGLE = Path("/kaggle").exists()
if IS_KAGGLE:
    DATA = "/kaggle/input/rogii-wellbore-geology-prediction"
    OUT = "/kaggle/working/submission.csv"
else:
    ROOT = Path(__file__).resolve().parents[2]
    DATA = str(ROOT / "input")
    OUT = str(ROOT / "EXP" / "exp195" / "submission.csv")

# ---------------------------------------------------------------- hyperparams (元NBと同一)
THETA0 = 118.4          # regional up-dip heading (deg)
K = 16                  # spline segments per lateral
KNN_K, KNN_H = 15, 500.0
GATE = 0.35
FIELD_MIN_PROJ = 0.3
KBINS = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
KAPPA_REGIMES = [0.0, 1000.0, 1500.0, 2000.0]
NBIN = len(KBINS) - 1


def segment_geometry(X, Y, s, n):
    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2))
    proj = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        az = np.degrees(np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])) % 360
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(np.radians(az - THETA0))
    return segid, mid, proj


def kernel_knn(field, own_wi, mid, min_dist=0.0):
    """own_wi != -1 のとき対象井を除外して leak-free 内挿。"""
    keep = field[:, 3] != own_wi
    fx, fy, fD = field[keep, 0], field[keep, 1], field[keep, 2]
    Dh = np.empty(K)
    dd = np.empty(K)
    for j in range(K):
        d2 = (fx - mid[j, 0]) ** 2 + (fy - mid[j, 1]) ** 2
        cand = np.where(d2 >= min_dist * min_dist)[0] if min_dist else np.arange(len(d2))
        kk = min(KNN_K, len(cand) - 1)
        sel = cand[np.argpartition(d2[cand], kk)[:KNN_K]]
        w = np.exp(np.maximum(-d2[sel] / (2 * KNN_H ** 2), -700))
        Dh[j] = np.sum(w * fD[sel]) / np.sum(w)
        dd[j] = np.sqrt(np.median(d2[sel]))
    return Dh, dd


def load_well(fp, need_true):
    cols = ["X", "Y", "Z", "TVT", "TVT_input"] if need_true else ["X", "Y", "Z", "TVT_input"]
    w = pd.read_csv(fp, usecols=cols)
    X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
    ti = w["TVT_input"].to_numpy()
    s = int(np.where(np.isfinite(ti))[0].max())
    ndz = -np.diff(Z)[s:]
    n = len(ndz)
    segid, mid, proj = segment_geometry(X, Y, s, n)
    d = dict(X=X, Y=Y, Z=Z, ti=ti, s=s, ndz=ndz, n=n, segid=segid, mid=mid, proj=proj)
    if need_true:
        tvt = w["TVT"].to_numpy()
        d["tvt"] = tvt
        d["R0"] = tvt[s + 1:] - tvt[s]         # 真のTVT累積変化(ターゲット)
        d["anchor"] = ti[s]                    # = tvt[s]
    return d


def fit_spline_c(wd):
    """R0 - U を弧長の区分線形スプライン(K本)へ分解した係数 c。"""
    n = wd["n"]
    U = np.cumsum(wd["ndz"])
    t = np.arange(1, n + 1.0)
    edges = np.linspace(0, n, K + 1)
    phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])
    c = np.linalg.lstsq(phi, wd["R0"] - U, rcond=None)[0]
    assert np.isfinite(c).all()
    return c


def build_field(train):
    return np.array([(wd["mid"][j, 0], wd["mid"][j, 1], wd["c"][j] / wd["proj"][j], wd["wi"])
                     for wd in train for j in range(K)
                     if abs(wd["proj"][j]) > FIELD_MIN_PROJ])


def solve_kappa(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


# =============================================================================
#  honest 773 LOO CV
# =============================================================================
def run_cv():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(DATA, "train", "*__horizontal_well.csv")))
    train = []
    for i, fp in enumerate(files):
        wd = load_well(fp, need_true=True)
        wd["wi"] = i
        wd["c"] = fit_spline_c(wd)
        train.append(wd)
    field = build_field(train)
    print(f"[load] training wells: {len(train)}  field points: {len(field)}  ({time.time()-t0:.1f}s)")

    # --- per-well: A_w, y_w(全 regime 集約) と 予測用 g/dd(R=0 regime) を1パスで ---
    A_full = np.zeros((NBIN, NBIN))
    y_full = np.zeros(NBIN)
    per = []
    for wd in train:
        A_w = np.zeros((NBIN, NBIN))
        y_w = np.zeros(NBIN)
        g_pred = dd_pred = None
        for R in KAPPA_REGIMES:
            Dh, dd = kernel_knn(field, wd["wi"], wd["mid"], min_dist=R)
            g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
            g = np.where(np.abs(wd["proj"][wd["segid"]]) < GATE, 0.0, g)
            bstep = np.digitize(dd, KBINS[1:-1])[wd["segid"]]
            G = np.column_stack([np.cumsum(np.where(bstep == b, g, 0.0)) for b in range(NBIN)])
            A_w += G.T @ G
            y_w += G.T @ wd["R0"]
            if R == 0.0:                       # min_dist=0 == leak-free 予測ジオメトリ
                g_pred, dd_pred = g, dd
        A_full += A_w
        y_full += y_w
        per.append(dict(wd=wd, A_w=A_w, y_w=y_w, g_pred=g_pred, dd_pred=dd_pred))
    print(f"[fit ] per-well contributions done  ({time.time()-t0:.1f}s)")

    kappa_global = solve_kappa(A_full, y_full)
    print("kappa (global, 元NB式・僅かにリーク):", np.round(kappa_global, 3))

    # --- 予測と誤差プール ---
    err_h, err_g, err_p = [], [], []        # honest / global-kappa / persistence
    dd_pt = []                              # 各評価点のドナー距離(セグメント dd を評価行へ展開)
    per_well = []
    for rec in per:
        wd = rec["wd"]
        segid, R0 = wd["segid"], wd["R0"]
        binid = np.digitize(rec["dd_pred"], KBINS[1:-1])
        # honest: 対象井を除いた kappa
        kap_h = solve_kappa(A_full - rec["A_w"], y_full - rec["y_w"])
        pred_h = np.cumsum(kap_h[binid][segid] * rec["g_pred"])
        pred_g = np.cumsum(kappa_global[binid][segid] * rec["g_pred"])
        eh = pred_h - R0
        eg = pred_g - R0
        ep = -R0                            # persistence: dtvt=0
        err_h.append(eh); err_g.append(eg); err_p.append(ep)
        dd_pt.append(rec["dd_pred"][segid])
        per_well.append((os.path.basename(files[wd["wi"]]).split("__")[0],
                         float(np.sqrt(np.mean(eh ** 2))),
                         float(np.sqrt(np.mean(ep ** 2))),
                         float(np.median(rec["dd_pred"]))))
    eh = np.concatenate(err_h); eg = np.concatenate(err_g); ep = np.concatenate(err_p)
    ddp = np.concatenate(dd_pt)

    def rmse(e):
        return float(np.sqrt(np.mean(e ** 2)))

    print("\n================= 773 honest CV (pooled RMSE) =================")
    print(f"  eval points        : {eh.size}")
    print(f"  persistence(flat)  : {rmse(ep):.4f}   (exp001=15.9099 と一致すれば集計正当)")
    print(f"  K16 kNN  honest    : {rmse(eh):.4f}   ★nested-LOO kappa(完全 leak-free)")
    print(f"  K16 kNN  global-kap: {rmse(eg):.4f}   (元NB式 global kappa, 参考)")
    print("==============================================================")

    # --- ドナー距離ビン別 RMSE(元NB主張 9.67@~500 / 11.53@>=1500 の honest 版) ---
    print("\n[donor-distance stratified RMSE (honest)]")
    strat_edges = [0, 500, 750, 1000, 1500, 2500, 1e18]
    strat = []
    for lo, hi in zip(strat_edges[:-1], strat_edges[1:]):
        m = (ddp >= lo) & (ddp < hi)
        if m.sum():
            strat.append((lo, hi, int(m.sum()), rmse(eh[m])))
            print(f"  {lo:>5.0f}..{hi:<6.0f} ft : n={m.sum():>7d}  RMSE={rmse(eh[m]):.3f}")

    # save artifacts
    outdir = Path(__file__).resolve().parent
    pd.DataFrame(per_well, columns=["well", "rmse_honest", "rmse_persist", "median_donor_dist"]
                 ).to_csv(outdir / "exp195_per_well_cv.csv", index=False)
    summary = dict(n_eval=int(eh.size), persistence=rmse(ep), honest=rmse(eh),
                   global_kappa=rmse(eg), kappa_global=kappa_global.tolist())
    print(f"\n[done] {time.time()-t0:.1f}s")
    _plot(eh, ep, ddp, per_well, kappa_global, strat, outdir / "exp195_cv_results.png")
    return summary


def _plot(eh, ep, ddp, per_well, kappa_global, strat, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "Hiragino Kaku Gothic Pro", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam
            break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False

    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    pw = np.array([r[1] for r in per_well]); pwp = np.array([r[2] for r in per_well])
    pwd = np.array([r[3] for r in per_well])

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # (1) pooled RMSE 比較
    labels = ["persistence\n(flat)", "K16 kNN\nhonest", "exp117 UK\n(参考)", "likpf+HGB\n(参考)"]
    vals = [rmse(ep), rmse(eh), 10.6217, 9.54]
    colors = ["#999", "#d62728", "#bbb", "#bbb"]
    ax[0, 0].bar(labels, vals, color=colors)
    for i, v in enumerate(vals):
        ax[0, 0].text(i, v + 0.1, f"{v:.3f}", ha="center", fontsize=10)
    ax[0, 0].set_title("773 honest pooled RMSE 比較")
    ax[0, 0].set_ylabel("RMSE (ft)")

    # (2) ドナー距離ビン別 RMSE
    xs = [f"{int(lo)}-{int(hi) if hi < 1e9 else '∞'}" for lo, hi, _, _ in strat]
    ys = [r for _, _, _, r in strat]
    ns = [n for _, _, n, _ in strat]
    ax[0, 1].bar(xs, ys, color="#1f77b4")
    for i, (r, n) in enumerate(zip(ys, ns)):
        ax[0, 1].text(i, r + 0.1, f"{r:.2f}\n(n={n})", ha="center", fontsize=8)
    ax[0, 1].axhline(rmse(eh), color="#d62728", ls="--", label=f"全体 {rmse(eh):.2f}")
    ax[0, 1].set_title("ドナー距離ビン別 RMSE (honest)\n元NB主張: ~500ft=9.67 / >=1500ft=11.53")
    ax[0, 1].set_xlabel("評価点のドナー距離 (ft)"); ax[0, 1].set_ylabel("RMSE (ft)")
    ax[0, 1].tick_params(axis="x", rotation=30); ax[0, 1].legend()

    # (3) per-well RMSE 分布
    ax[1, 0].hist(pw, bins=60, color="#d62728", alpha=0.7, label=f"K16 kNN (median {np.median(pw):.2f})")
    ax[1, 0].hist(pwp, bins=60, color="#999", alpha=0.5, label=f"persistence (median {np.median(pwp):.2f})")
    ax[1, 0].set_title("per-well RMSE 分布 (773井)")
    ax[1, 0].set_xlabel("per-well RMSE (ft)"); ax[1, 0].set_ylabel("井数"); ax[1, 0].legend()
    ax[1, 0].set_xlim(0, min(60, np.percentile(pw, 99.5)))

    # (4) per-well RMSE vs ドナー距離
    ax[1, 1].scatter(pwd, pw, s=8, alpha=0.4, color="#1f77b4")
    ax[1, 1].set_title("per-well RMSE vs 井のドナー距離(中央値)")
    ax[1, 1].set_xlabel("median donor distance (ft)"); ax[1, 1].set_ylabel("per-well RMSE (ft)")
    ax[1, 1].set_ylim(0, min(60, np.percentile(pw, 99.5)))

    fig.suptitle(f"exp195  K16 spline + kernel kNN + adaptive kappa  |  honest 773 CV = {rmse(eh):.4f} ft",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"[plot] {path}")


# =============================================================================
#  submit (元NBの test 予測を移植)
# =============================================================================
def run_submit():
    files = sorted(glob.glob(os.path.join(DATA, "train", "*__horizontal_well.csv")))
    train = []
    for i, fp in enumerate(files):
        wd = load_well(fp, need_true=True)
        wd["wi"] = i
        wd["c"] = fit_spline_c(wd)
        train.append(wd)
    field = build_field(train)

    A = np.zeros((NBIN, NBIN)); y = np.zeros(NBIN)
    for R in KAPPA_REGIMES:
        for wd in train:
            Dh, dd = kernel_knn(field, wd["wi"], wd["mid"], min_dist=R)
            g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
            g = np.where(np.abs(wd["proj"][wd["segid"]]) < GATE, 0.0, g)
            bstep = np.digitize(dd, KBINS[1:-1])[wd["segid"]]
            G = np.column_stack([np.cumsum(np.where(bstep == b, g, 0.0)) for b in range(NBIN)])
            A += G.T @ G; y += G.T @ wd["R0"]
    kappa = solve_kappa(A, y)
    print("kappa:", np.round(kappa, 3))

    preds = {}
    for fp in sorted(glob.glob(os.path.join(DATA, "test", "*__horizontal_well.csv"))):
        wid = os.path.basename(fp).split("__")[0]
        wd = load_well(fp, need_true=False)
        Dh, dd = kernel_knn(field, -1, wd["mid"])
        g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
        g = np.where(np.abs(wd["proj"][wd["segid"]]) < GATE, 0.0, g)
        kstep = kappa[np.digitize(dd, KBINS[1:-1])][wd["segid"]]
        preds[wid] = dict(s=wd["s"], tvt=wd["ti"][wd["s"]] + np.cumsum(kstep * g))

    sub = pd.read_csv(os.path.join(DATA, "sample_submission.csv"))
    parts = sub["id"].str.rsplit("_", n=1)
    wids = parts.str[0].to_numpy(); ris = parts.str[1].astype(int).to_numpy()
    out = np.empty(len(sub))
    for wid, p in preds.items():
        m = wids == wid
        out[m] = p["tvt"][ris[m] - (p["s"] + 1)]
    sub["tvt"] = out
    sub.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(sub)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true", help="test から submission.csv を生成")
    args = ap.parse_args()
    if args.submit:
        run_submit()
    else:
        run_cv()
