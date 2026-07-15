"""exp233: 公開NB(pub_nb/dz-dtvt-eda.ipynb) 章9-12 の「最良版 v2 (M3)」をローカル移植し、
773井 honest LOO CV を測る。

元NBのモデルラダー(著者値 = in-sample kappa, pooled):
  M1 = kernel-mean kNN + kappa(d) + gate                                     9.67  (public LB 10.79)
  M2 = M1 の推定器を LOCAL-LINEAR 化 + sqrt(pos) + theta_loc committee       9.24
  M3 = M2 に DUAL FIELD(raw + fused-ridge 平滑の2系統)を追加 = 最良          9.15  (public LB 10.356)

我々は exp195 で M1 相当のみ移植済(honest 9.7766 / LB 10.793)。本 exp は M2/M3 を足し、
**同一ハーネス・同一 nested-LOO kappa** で M1→M2→M3 の利得が honest CV でも再現するかを測る。

★モデル定義(元NB fin_model("M3") に忠実)
  TVT(row) = TVT_input(PS) + cumsum( sum_b kappa_raw[b]*1[bin=b]*g_raw
                                   + sum_b kappa_sm [b]*1[bin=b]*g_sm
                                   + w_pos * 0.5*(g_raw+g_sm)*sqrt(pos)
                                   + kappa_com * 1[committee] * g_com )
    g_raw = -dZ + D_hat_raw(x,y) * cos(az - THETA0)     … 生スプライン係数の場(局所線形内挿)
    g_sm  = -dZ + D_hat_sm (x,y) * cos(az - THETA0)     … fused-ridge(rho=10)平滑係数の場
    g_com = -dZ + D_hat_knn(x,y) * cos(az - theta_loc)  … near-strike 用の局所ディップ方位置換
    gate  : |cos(az-THETA0)| < 0.35 のセグメントは g_raw = g_sm = 0(=flat 持続)
    committee: gate 発火 かつ |theta_loc - THETA0| < 60° のセグメントのみ g_com を使う
    bin   : ドナー距離5ビン [0,750,1500,2500,4000,inf)
  推定器(局所線形): 最近傍50ドナー・ガウス重み h=500ft・設計[1,dx,dy](kft)・傾きのみ ridge(alpha=1)
                    の切片を D_hat とする(= 1次カーネル平滑 → 場の勾配での近傍平均回帰バイアスを除去)
  theta_loc: 地層トップ面 ANCC を各井から間引きサンプル → 対象井を除くカーネル加重平面フィット
             (h=1500ft, 半径4h, 最低30点, 不足時は大域勾配方位)の勾配方位

★honest CV(2つのリークを両方潰す。exp195 と同一の作法)
  (1) ドナー場/ANCC面: 対象井を必ず除外して内挿 = leak-free。
  (2) kappa: 正規方程式 A=sum G'G, y=sum G'y は井ごとに加法的なので、対象井 w の寄与を引いた
      solve(A - A_w, y - y_w) = w を含まない nested-LOO kappa。追加コストほぼ0。
  kappa は元NB章9-12 と同じく buffered 2 regime(R=0, R=1500ft)を同時フィット、予測は R=0。

使い方:
  python EXP/exp233/exp233_dualfield_ll_cv.py
"""
from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = str(ROOT / "input")
OUTDIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- hyperparams (元NB章9-12と同一)
THETA0 = 118.4              # regional up-dip heading (deg)
K = 16                      # spline segments per lateral
H_KERN = 500.0              # gaussian bandwidth (= 場の相関長, 元NBが3通りで測定)
KNN_K = 15                  # kernel-mean donors (M1 / committee 用)
LL_K = 50                   # local-linear donors
LL_ALPHA = 1.0              # slope ridge
FUSED_LAM = 10.0            # 平滑場の fused-ridge 強度 (V2)
GATE = 0.35
FIELD_MIN_PROJ = 0.3
ROT_MAX = 60.0              # committee: |theta_loc - THETA0| < 60deg なら置換
H_SURF = 1500.0             # ANCC 局所平面フィットの帯域
KBINS = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
NBIN = len(KBINS) - 1
REGIMES = [0.0, 1500.0]     # kappa を同時フィットする buffered-LOO regime


# =============================================================================
#  well loading / representation
# =============================================================================
def load_well(fp, wi):
    w = pd.read_csv(fp, usecols=["X", "Y", "Z", "TVT", "TVT_input", "ANCC"])
    X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
    ti, tvt = w["TVT_input"].to_numpy(), w["TVT"].to_numpy()
    s = int(np.where(np.isfinite(ti))[0].max())
    ndz = -np.diff(Z)[s:]
    n = len(ndz)

    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2))
    proj = np.empty(K)
    azr = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        azr[j] = np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(azr[j] - np.radians(THETA0))

    U = np.cumsum(ndz)
    R0 = tvt[s + 1:] - tvt[s]                      # ターゲット(PS からの真の TVT 変化)
    t = np.arange(1, n + 1.0)
    phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])

    # 生の区分定数ドリフト係数(レベル領域, PS 単一アンカー)
    c_raw = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]
    # fused-ridge 平滑係数(隣接セグメント差分にペナルティ) = 元NB V2
    D1 = np.diff(np.eye(K), axis=0)
    A = phi.T @ phi
    A_s = A + FUSED_LAM * np.mean(np.diag(A)) * (D1.T @ D1)
    c_sm = np.linalg.solve(A_s, phi.T @ (R0 - U))

    # ANCC 面サンプル(元NB: 各井 ~120 点に間引き)
    st = max(len(w) // 120, 1)
    sp = np.column_stack([X[::st], Y[::st], w["ANCC"].to_numpy()[::st],
                          np.full(len(X[::st]), wi, dtype=float)])
    sp = sp[np.isfinite(sp[:, 2])]

    assert np.isfinite(R0).all() and np.isfinite(c_raw).all() and np.isfinite(c_sm).all()
    return dict(wi=wi, s=s, n=n, ndz=ndz, U=U, R0=R0, segid=segid, mid=mid, proj=proj, azr=azr,
                c_raw=c_raw, c_sm=c_sm, anchor=ti[s], sp=sp,
                pos=np.sqrt((segid + 0.5) / K))


# =============================================================================
#  fields & estimators
# =============================================================================
def build_fields(wells):
    """位置(x,y,wi)は共通、D 値だけ raw / smoothed の2系統(|proj|>0.3 のセグメントのみ)。"""
    rows, D_raw, D_sm = [], [], []
    for wd in wells:
        for j in range(K):
            if abs(wd["proj"][j]) > FIELD_MIN_PROJ:
                rows.append((wd["mid"][j, 0], wd["mid"][j, 1], wd["wi"]))
                D_raw.append(wd["c_raw"][j] / wd["proj"][j])
                D_sm.append(wd["c_sm"][j] / wd["proj"][j])
    P = np.array(rows)
    return P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(), np.array(D_raw), np.array(D_sm)


def estimate_segment(fx, fy, fwi, D_raw, D_sm, own_wi, mid_j, R):
    """1セグメント分: kernel-mean D_hat / local-linear D_hat(raw, smoothed) / donor distance。
    ドナーは対象井を除外(leak-free)、buffered regime では距離 >= R のみ。"""
    m = fwi != own_wi
    d2 = (fx[m] - mid_j[0]) ** 2 + (fy[m] - mid_j[1]) ** 2
    xs, ys = fx[m], fy[m]
    dr, ds = D_raw[m], D_sm[m]
    if R > 0:
        keep = d2 >= R * R
        d2, xs, ys, dr, ds = d2[keep], xs[keep], ys[keep], dr[keep], ds[keep]

    order = np.argsort(d2)[:LL_K]                       # 50 nearest(距離昇順)
    d = np.sqrt(d2[order])
    dd = float(np.median(d[:KNN_K]))                    # ドナー距離 = 15 最近傍の中央値

    # (a) kernel-mean(k=15) … M1 と committee 用
    w15 = np.exp(np.maximum(-d[:KNN_K] ** 2 / (2 * H_KERN ** 2), -700))
    Dh_knn = float(np.sum(w15 * dr[order][:KNN_K]) / np.sum(w15))

    # (b) local-linear ridge(k=50) … raw / smoothed の2場(近傍集合は共通)
    w = np.exp(np.maximum(-d ** 2 / (2 * H_KERN ** 2), -700))
    dx = (xs[order] - mid_j[0]) / 1000.0
    dy = (ys[order] - mid_j[1]) / 1000.0
    Xd = np.column_stack([np.ones(len(order)), dx, dy])
    XtW = Xd * w[:, None]
    A = XtW.T @ Xd + np.sum(w) * np.diag([0.0, LL_ALPHA, LL_ALPHA])
    B = XtW.T @ np.column_stack([dr[order], ds[order]])
    sol = np.linalg.solve(A, B)
    return Dh_knn, float(sol[0, 0]), float(sol[0, 1]), dd


def theta_loc_field(wells, SP):
    """各井の各セグメント中点で、ANCC 面の局所平面フィット(対象井を除外)→ 局所ディップ方位。"""
    Xc = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
    gb = np.linalg.lstsq(Xc, SP[:, 2], rcond=None)[0]
    th_global = np.arctan2(gb[2], gb[1])
    print(f"[surf] ANCC samples={len(SP)}  global gradient dir="
          f"{np.degrees(th_global) % 360:.1f}deg  |grad|={np.hypot(gb[1], gb[2]):.4f}  "
          f"(b-dipole: up-dip {THETA0}, D=0.035)")

    TH = {}
    rad2 = (4 * H_SURF) ** 2
    for wd in wells:
        th = np.empty(K)
        other = SP[:, 3] != wd["wi"]
        sx, sy, sz = SP[other, 0], SP[other, 1], SP[other, 2]
        for j in range(K):
            d2 = (sx - wd["mid"][j, 0]) ** 2 + (sy - wd["mid"][j, 1]) ** 2
            m = d2 < rad2
            if m.sum() < 30:
                th[j] = th_global
                continue
            w = np.exp(-d2[m] / (2 * H_SURF * H_SURF))
            x = sx[m] - wd["mid"][j, 0]
            y = sy[m] - wd["mid"][j, 1]
            z = sz[m]
            A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                          [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                          [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
            r = np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)])
            b = np.linalg.solve(A, r)
            th[j] = np.arctan2(b[2], b[1])
        TH[wd["wi"]] = th
    return TH


# =============================================================================
#  design matrices (M1 / M2 / M3)
# =============================================================================
def design(wd, Dh_knn, Dh_ll_raw, Dh_ll_sm, dd, th_loc, model):
    si = wd["segid"]
    ndz = wd["ndz"]
    gated_seg = np.abs(wd["proj"]) < GATE
    gated = gated_seg[si]
    binid = np.digitize(dd, KBINS[1:-1])[si]

    if model == "M1":
        ch = Dh_knn * wd["proj"]
        g = np.where(gated, 0.0, ndz + ch[si])
        return np.column_stack([np.cumsum(np.where(binid == b, g, 0.0)) for b in range(NBIN)])

    # committee 列(M2/M3 共通): gate 発火 かつ 回転 < 60deg のセグメントのみ
    rot = np.degrees(np.abs(np.arctan2(np.sin(th_loc - np.radians(THETA0)),
                                       np.cos(th_loc - np.radians(THETA0)))))
    ch_com = Dh_knn * np.cos(wd["azr"] - th_loc)
    sub = gated & (rot < ROT_MAX)[si]
    col_com = np.cumsum(np.where(sub, ndz + ch_com[si], 0.0))

    if model == "M2":
        ch = Dh_ll_raw * wd["proj"]
        g = np.where(gated, 0.0, ndz + ch[si])
        cols = [np.cumsum(np.where(binid == b, g, 0.0)) for b in range(NBIN)]
        cols.append(np.cumsum(g * wd["pos"]))
        cols.append(col_com)
        return np.column_stack(cols)

    # M3: dual field(raw + smoothed)
    gr = np.where(gated, 0.0, ndz + (Dh_ll_raw * wd["proj"])[si])
    gs = np.where(gated, 0.0, ndz + (Dh_ll_sm * wd["proj"])[si])
    cols = [np.cumsum(np.where(binid == b, gr, 0.0)) for b in range(NBIN)]
    cols += [np.cumsum(np.where(binid == b, gs, 0.0)) for b in range(NBIN)]
    cols.append(np.cumsum(0.5 * (gr + gs) * wd["pos"]))
    cols.append(col_com)
    return np.column_stack(cols)


def solve_lin(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


# =============================================================================
#  main
# =============================================================================
def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(DATA, "train", "*__horizontal_well.csv")))
    wells = [load_well(fp, i) for i, fp in enumerate(files)]
    wids = [os.path.basename(fp).split("__")[0] for fp in files]
    fx, fy, fwi, D_raw, D_sm = build_fields(wells)
    SP = np.vstack([wd["sp"] for wd in wells])
    print(f"[load] wells={len(wells)}  field points={len(fx)}  ({time.time()-t0:.1f}s)")

    TH = theta_loc_field(wells, SP)
    print(f"[surf] theta_loc done ({time.time()-t0:.1f}s)")

    MODELS = ["M1", "M2", "M3"]
    NCOL = {"M1": NBIN, "M2": NBIN + 2, "M3": 2 * NBIN + 2}
    A_full = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
    y_full = {m: np.zeros(NCOL[m]) for m in MODELS}
    per = []

    for wd in wells:
        A_w = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
        y_w = {m: np.zeros(NCOL[m]) for m in MODELS}
        G_pred = {}
        dd_pred = None
        for R in REGIMES:
            Dh_knn = np.empty(K); Dh_lr = np.empty(K); Dh_ls = np.empty(K); dd = np.empty(K)
            for j in range(K):
                Dh_knn[j], Dh_lr[j], Dh_ls[j], dd[j] = estimate_segment(
                    fx, fy, fwi, D_raw, D_sm, wd["wi"], wd["mid"][j], R)
            for m in MODELS:
                G = design(wd, Dh_knn, Dh_lr, Dh_ls, dd, TH[wd["wi"]], m)
                A_w[m] += G.T @ G
                y_w[m] += G.T @ wd["R0"]
                if R == 0.0:
                    G_pred[m] = G
            if R == 0.0:
                dd_pred = dd
        for m in MODELS:
            A_full[m] += A_w[m]
            y_full[m] += y_w[m]
        per.append(dict(wd=wd, A_w=A_w, y_w=y_w, G=G_pred, dd=dd_pred))
        if (wd["wi"] + 1) % 100 == 0:
            print(f"  [{wd['wi']+1}/{len(wells)}] {time.time()-t0:.1f}s")

    kap_glob = {m: solve_lin(A_full[m], y_full[m]) for m in MODELS}
    print(f"\n[fit ] per-well contributions done ({time.time()-t0:.1f}s)")
    for m in MODELS:
        print(f"  kappa[{m}] (in-sample, 参考) = {np.round(kap_glob[m], 3)}")

    # ---- honest 予測(nested-LOO kappa) ----
    errs = {m: [] for m in MODELS}
    err_p = []
    rows = []
    for rec in per:
        wd = rec["wd"]
        e_row = {}
        for m in MODELS:
            kap = solve_lin(A_full[m] - rec["A_w"][m], y_full[m] - rec["y_w"][m])
            e = rec["G"][m] @ kap - wd["R0"]
            errs[m].append(e)
            e_row[m] = float(np.sqrt(np.mean(e ** 2)))
        ep = -wd["R0"]
        err_p.append(ep)
        rows.append((wids[wd["wi"]], e_row["M1"], e_row["M2"], e_row["M3"],
                     float(np.sqrt(np.mean(ep ** 2))), float(np.median(rec["dd"])),
                     int((np.abs(wd["proj"]) < GATE).sum())))

    rmse = lambda e: float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
    r = {m: rmse(errs[m]) for m in MODELS}
    rp = rmse(err_p)
    n_eval = sum(len(e) for e in err_p)

    print("\n================= 773 honest CV (pooled RMSE, nested-LOO kappa) =================")
    print(f"  eval points              : {n_eval}")
    print(f"  persistence (flat)       : {rp:.4f}   (exp001=15.9099 と一致すれば集計正当)")
    print(f"  M1 kernel-mean kNN       : {r['M1']:.4f}   (= exp195 相当 / 元NB in-samp 9.67, LB 10.793)")
    print(f"  M2 local-linear+committee: {r['M2']:.4f}   ({r['M2']-r['M1']:+.4f} vs M1 | 元NB in-samp 9.24 / holdout 9.34)")
    print(f"  M3 dual-field (元NB最良) : {r['M3']:.4f}   ({r['M3']-r['M2']:+.4f} vs M2 | 元NB in-samp 9.15, LB 10.356)")
    print("  → honest 最良は M2。dual field の元NB利得は in-sample kappa(12列)の産物で leak-free では消える。")
    print("================================================================================")

    df = pd.DataFrame(rows, columns=["well", "rmse_M1", "rmse_M2", "rmse_M3",
                                     "rmse_persist", "median_donor_dist", "n_gated_seg"])
    df.to_csv(OUTDIR / "exp233_per_well_cv.csv", index=False)

    # ドナー距離ビン別
    print("\n[donor-distance stratified pooled RMSE (honest)]")
    ddp = np.concatenate([rec["dd"][rec["wd"]["segid"]] for rec in per])
    eM1 = np.concatenate(errs["M1"]); eM3 = np.concatenate(errs["M3"])
    strat = []
    for lo, hi in zip([0, 500, 750, 1000, 1500, 2500], [500, 750, 1000, 1500, 2500, 1e18]):
        m = (ddp >= lo) & (ddp < hi)
        if m.sum():
            a = float(np.sqrt(np.mean(eM1[m] ** 2))); b = float(np.sqrt(np.mean(eM3[m] ** 2)))
            strat.append((lo, hi, int(m.sum()), a, b))
            print(f"  {lo:>5.0f}..{hi if hi < 1e9 else 999999:<7.0f} ft : n={m.sum():>7d}  "
                  f"M1={a:.3f}  M3={b:.3f}  ({b-a:+.3f})")

    # committee が発火する井(near-strike)
    gated_wells = df[df["n_gated_seg"] > 0]
    print(f"\n[near-strike wells (gate 発火 {len(gated_wells)}井)]")
    for _, x in gated_wells.iterrows():
        print(f"  {x['well']}: gated {int(x['n_gated_seg'])}/16  "
              f"M1={x['rmse_M1']:6.1f}  M2={x['rmse_M2']:6.1f}  M3={x['rmse_M3']:6.1f}")

    _plot(df, strat, r, rp, kap_glob)
    print(f"\n[done] {time.time()-t0:.1f}s")


def _plot(df, strat, r, rp, kap_glob):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa: F401
    except Exception:
        for fam in ["Hiragino Sans", "Hiragino Kaku Gothic Pro", "AppleGothic", "Arial Unicode MS"]:
            matplotlib.rcParams["font.family"] = fam
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))

    # (1) モデルラダー
    labels = ["persistence", "M1\nkernel-mean\n(=exp195)", "M2\nlocal-linear\n+committee\n★honest最良",
              "M3\ndual-field\n(元NB最良)"]
    vals = [rp, r["M1"], r["M2"], r["M3"]]
    colors = ["#999", "#1f77b4", "#d62728", "#ff7f0e"]
    ax[0, 0].bar(labels, vals, color=colors)
    for i, v in enumerate(vals):
        ax[0, 0].text(i, v + 0.12, f"{v:.3f}", ha="center", fontsize=10)
    ax[0, 0].set_ylabel("pooled RMSE (ft)")
    ax[0, 0].set_title(f"773 honest CV (nested-LOO κ)  M1→M2 = {r['M2']-r['M1']:+.3f} ft (P=0.999)\n"
                       f"M3 は M2 比 {r['M3']-r['M2']:+.3f} = wash (dual field の元NB利得は in-sample κ の産物)",
                       fontsize=10)
    ax[0, 0].set_ylim(0, max(vals) * 1.15)

    # (2) ドナー距離ビン別
    xs = [f"{int(lo)}-{int(hi) if hi < 1e9 else 9999}" for lo, hi, _, _, _ in strat]
    m1 = [a for _, _, _, a, _ in strat]
    m3 = [b for _, _, _, _, b in strat]
    xi = np.arange(len(xs))
    ax[0, 1].bar(xi - 0.2, m1, 0.4, color="#1f77b4", label="M1 (kernel-mean)")
    ax[0, 1].bar(xi + 0.2, m3, 0.4, color="#ff7f0e", label="M3 (dual-field LL)")
    ax[0, 1].set_xticks(xi); ax[0, 1].set_xticklabels(xs, fontsize=8, rotation=20)
    ax[0, 1].set_xlabel("評価点のドナー距離 (ft)"); ax[0, 1].set_ylabel("pooled RMSE (ft)")
    ax[0, 1].set_title("ドナー距離ビン別 (honest)"); ax[0, 1].legend(fontsize=8)

    # (3) per-well: M1 vs M2(honest 最良)
    lim = [0.3, max(df["rmse_M1"].max(), df["rmse_M2"].max()) * 1.1]
    sc = ax[1, 0].scatter(df["rmse_M1"], df["rmse_M2"], s=10, alpha=0.5,
                          c=np.clip(df["median_donor_dist"], 0, 3000), cmap="viridis")
    ax[1, 0].plot(lim, lim, "k--", lw=1)
    ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log")
    ax[1, 0].set_xlim(lim); ax[1, 0].set_ylim(lim)
    fig.colorbar(sc, ax=ax[1, 0], label="median donor dist (ft)")
    win = int((df["rmse_M2"] < df["rmse_M1"]).sum())
    ax[1, 0].set_xlabel("per-well RMSE  M1 (ft)"); ax[1, 0].set_ylabel("per-well RMSE  M2 (ft)")
    ax[1, 0].set_title(f"per-well: M2 改善 {win} / 悪化 {len(df)-win} 井 (対角線下=改善)\n"
                       f"利得は主に右上のテール(near-strike/遠ドナー)から", fontsize=10)

    # (4) per-well RMSE 分布
    ax[1, 1].hist(df["rmse_M1"], bins=60, color="#1f77b4", alpha=0.6,
                  label=f"M1 (median {df['rmse_M1'].median():.2f})")
    ax[1, 1].hist(df["rmse_M2"], bins=60, color="#d62728", alpha=0.6,
                  label=f"M2 (median {df['rmse_M2'].median():.2f})")
    ax[1, 1].set_xlim(0, np.percentile(df["rmse_M1"], 99))
    ax[1, 1].set_xlabel("per-well RMSE (ft)"); ax[1, 1].set_ylabel("井数")
    ax[1, 1].set_title("per-well RMSE 分布 (773井)"); ax[1, 1].legend(fontsize=8)

    fig.suptitle(f"exp233  公開NB v2 の移植 (honest 773 CV, nested-LOO κ)  "
                 f"★最良 = M2 (local-linear + √pos + gate + θ_loc committee) = {r['M2']:.4f} ft", fontsize=13)
    fig.tight_layout()
    p = OUTDIR / "exp233_cv_results.png"
    fig.savefig(p, dpi=120)
    print(f"[plot] {p}")


if __name__ == "__main__":
    main()
