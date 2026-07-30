#!/usr/bin/env python3
"""exp283 deploy — exp233 M2/M3 アーム(純幾何 path-integral, GR不使用)の推論ライブラリ。

提供するもの(いずれも **drift 空間** = PS からの TVT 変化):
  fit_m2(comp_dir)            … 773 訓練井から ドリフト場 / ANCC面 / κ(M2, M3) をフィット
  predict_well(fit, fp)       … 1井分の M2/M3 予測 + **B層材料15列**(exp283 v6mat/v6arm 用)

★訓練時(EXP/exp283/build_m2_features.py)との対応:
  - 訓練の OOF は nested-LOO(自井のみ除外, ドナー 772井)。
  - test 井はどの井も除外しない(ドナー 773井)= **LOO と密度がほぼ同じ**。これが
    fold-out(618井)でなく LOO を既定に選んだ理由(計画書 §5-1)。
  - κ は deploy では全773井で1本(A_full を素直に解く)。訓練の nested-LOO κ と同型。

自己検証:
  python3 m2_arm.py --selftest      # 773 訓練井を LOO で回して M2=9.3354 / M3=9.3580 を再現する
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

# ---- ハイパラ(exp233 = 公開NB 章9-12 と同一。1文字も変えない) ----
THETA0 = 118.4
K = 16
H_KERN = 500.0
KNN_K = 15
LL_K = 50
LL_ALPHA = 1.0
FUSED_LAM = 10.0
GATE = 0.35
FIELD_MIN_PROJ = 0.3
ROT_MAX = 60.0
H_SURF = 1500.0
KBINS = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
NBIN = len(KBINS) - 1
REGIMES = [0.0, 1500.0]
NCOL = {"M2": NBIN + 2, "M3": 2 * NBIN + 2}

# ★exp283 B層。build_m2_features.py の B_COLS と順序込みで一致していること
B_COLS = [
    "m2_dhat_ll_raw", "m2_dhat_ll_sm", "m2_dhat_knn", "m2_dhat_ll_minus_knn",
    "m2_dhat_raw_minus_sm", "m2_donor_dist", "m2_donor_bin", "m2_proj", "m2_gated",
    "m2_theta_loc_rot", "m2_committee", "m2_pos", "m2_g_raw", "m2_cum_g_raw", "m2_cum_g_sm",
]


def load_well(fp, wi, is_train):
    cols = ["X", "Y", "Z", "TVT", "TVT_input", "ANCC"] if is_train else ["X", "Y", "Z", "TVT_input"]
    w = pd.read_csv(fp, usecols=cols)
    X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
    ti = w["TVT_input"].to_numpy()
    s = int(np.where(np.isfinite(ti))[0].max())
    ndz = -np.diff(Z)[s:]
    n = len(ndz)

    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2)); proj = np.empty(K); azr = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        azr[j] = np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(azr[j] - np.radians(THETA0))

    d = dict(wi=wi, s=s, n=n, ndz=ndz, segid=segid, mid=mid, proj=proj, azr=azr,
             anchor=ti[s], pos=np.sqrt((segid + 0.5) / K))
    if is_train:
        tvt = w["TVT"].to_numpy()
        U = np.cumsum(ndz)
        R0 = tvt[s + 1:] - tvt[s]
        t = np.arange(1, n + 1.0)
        phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])
        c_raw = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]
        D1 = np.diff(np.eye(K), axis=0)
        A = phi.T @ phi
        c_sm = np.linalg.solve(A + FUSED_LAM * np.mean(np.diag(A)) * (D1.T @ D1), phi.T @ (R0 - U))
        st = max(len(w) // 120, 1)
        sp = np.column_stack([X[::st], Y[::st], w["ANCC"].to_numpy()[::st],
                              np.full(len(X[::st]), wi, dtype=float)])
        d.update(U=U, R0=R0, c_raw=c_raw, c_sm=c_sm, sp=sp[np.isfinite(sp[:, 2])])
    return d


def build_fields(wells):
    rows, D_raw, D_sm = [], [], []
    for wd in wells:
        for j in range(K):
            if abs(wd["proj"][j]) > FIELD_MIN_PROJ:
                rows.append((wd["mid"][j, 0], wd["mid"][j, 1], wd["wi"]))
                D_raw.append(wd["c_raw"][j] / wd["proj"][j])
                D_sm.append(wd["c_sm"][j] / wd["proj"][j])
    P = np.array(rows)
    return P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(), np.array(D_raw), np.array(D_sm)


def estimate_segment(F, own_wi, mid_j, R):
    """own_wi>=0 で対象井を除外(訓練 LOO)。test は own_wi=-1 = 除外なし(773井)。"""
    fx, fy, fwi, D_raw, D_sm = F
    m = fwi != own_wi
    d2 = (fx[m] - mid_j[0]) ** 2 + (fy[m] - mid_j[1]) ** 2
    xs, ys, dr, ds = fx[m], fy[m], D_raw[m], D_sm[m]
    if R > 0:
        keep = d2 >= R * R
        d2, xs, ys, dr, ds = d2[keep], xs[keep], ys[keep], dr[keep], ds[keep]
    order = np.argsort(d2)[:LL_K]
    d = np.sqrt(d2[order])
    dd = float(np.median(d[:KNN_K]))
    w15 = np.exp(np.maximum(-d[:KNN_K] ** 2 / (2 * H_KERN ** 2), -700))
    Dh_knn = float(np.sum(w15 * dr[order][:KNN_K]) / np.sum(w15))
    w = np.exp(np.maximum(-d ** 2 / (2 * H_KERN ** 2), -700))
    dx = (xs[order] - mid_j[0]) / 1000.0
    dy = (ys[order] - mid_j[1]) / 1000.0
    Xd = np.column_stack([np.ones(len(order)), dx, dy])
    XtW = Xd * w[:, None]
    A = XtW.T @ Xd + np.sum(w) * np.diag([0.0, LL_ALPHA, LL_ALPHA])
    B = XtW.T @ np.column_stack([dr[order], ds[order]])
    sol = np.linalg.solve(A, B)
    return Dh_knn, float(sol[0, 0]), float(sol[0, 1]), dd


def theta_loc(SP, th_global, own_wi, mid):
    th = np.empty(K)
    other = SP[:, 3] != own_wi
    sx, sy, sz = SP[other, 0], SP[other, 1], SP[other, 2]
    rad2 = (4 * H_SURF) ** 2
    for j in range(K):
        d2 = (sx - mid[j, 0]) ** 2 + (sy - mid[j, 1]) ** 2
        m = d2 < rad2
        if m.sum() < 30:
            th[j] = th_global
            continue
        w = np.exp(-d2[m] / (2 * H_SURF * H_SURF))
        x = sx[m] - mid[j, 0]; y = sy[m] - mid[j, 1]; z = sz[m]
        A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                      [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                      [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
        r = np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)])
        b = np.linalg.solve(A, r)
        th[j] = np.arctan2(b[2], b[1])
    return th


def design(wd, Dh_knn, Dh_lr, Dh_ls, dd, th_loc, model):
    si = wd["segid"]; ndz = wd["ndz"]
    gated = (np.abs(wd["proj"]) < GATE)[si]
    binid = np.digitize(dd, KBINS[1:-1])[si]
    rot = np.degrees(np.abs(np.arctan2(np.sin(th_loc - np.radians(THETA0)),
                                       np.cos(th_loc - np.radians(THETA0)))))
    ch_com = Dh_knn * np.cos(wd["azr"] - th_loc)
    sub = gated & (rot < ROT_MAX)[si]
    col_com = np.cumsum(np.where(sub, ndz + ch_com[si], 0.0))
    if model == "M2":
        g = np.where(gated, 0.0, ndz + (Dh_lr * wd["proj"])[si])
        cols = [np.cumsum(np.where(binid == b, g, 0.0)) for b in range(NBIN)]
        cols.append(np.cumsum(g * wd["pos"]))
        cols.append(col_com)
        return np.column_stack(cols)
    gr = np.where(gated, 0.0, ndz + (Dh_lr * wd["proj"])[si])
    gs = np.where(gated, 0.0, ndz + (Dh_ls * wd["proj"])[si])
    cols = [np.cumsum(np.where(binid == b, gr, 0.0)) for b in range(NBIN)]
    cols += [np.cumsum(np.where(binid == b, gs, 0.0)) for b in range(NBIN)]
    cols.append(np.cumsum(0.5 * (gr + gs) * wd["pos"]))
    cols.append(col_com)
    return np.column_stack(cols)


def materials(wd, Dh_knn, Dh_lr, Dh_ls, dd, th_loc) -> dict:
    """B層15列(行レベル)。build_m2_features.material_rows と同一の式・同一の順序。"""
    si = wd["segid"]; ndz = wd["ndz"]; proj = wd["proj"]
    gated = (np.abs(proj) < GATE)[si]
    binid = np.digitize(dd, KBINS[1:-1])[si]
    rot = np.degrees(np.abs(np.arctan2(np.sin(th_loc - np.radians(THETA0)),
                                       np.cos(th_loc - np.radians(THETA0)))))
    g_raw = np.where(gated, 0.0, ndz + (Dh_lr * proj)[si])
    g_sm = np.where(gated, 0.0, ndz + (Dh_ls * proj)[si])
    return {
        "m2_dhat_ll_raw": Dh_lr[si], "m2_dhat_ll_sm": Dh_ls[si], "m2_dhat_knn": Dh_knn[si],
        "m2_dhat_ll_minus_knn": (Dh_lr - Dh_knn)[si], "m2_dhat_raw_minus_sm": (Dh_lr - Dh_ls)[si],
        "m2_donor_dist": dd[si], "m2_donor_bin": binid.astype(np.float64), "m2_proj": proj[si],
        "m2_gated": gated.astype(np.float64), "m2_theta_loc_rot": rot[si],
        "m2_committee": (gated & (rot < ROT_MAX)[si]).astype(np.float64), "m2_pos": wd["pos"],
        "m2_g_raw": g_raw, "m2_cum_g_raw": np.cumsum(g_raw), "m2_cum_g_sm": np.cumsum(g_sm),
    }


def solve_lin(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


def fit_m2(comp_dir: str, verbose: bool = True) -> dict:
    """773 訓練井から場と κ をフィット。返り値を predict_well に渡す。"""
    train_files = sorted(glob.glob(os.path.join(comp_dir, "train", "*__horizontal_well.csv")))
    assert train_files, f"train が見つからない: {comp_dir}"
    wells = [load_well(fp, i, True) for i, fp in enumerate(train_files)]
    F = build_fields(wells)
    SP = np.vstack([wd["sp"] for wd in wells])
    Xc = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
    gb = np.linalg.lstsq(Xc, SP[:, 2], rcond=None)[0]
    th_global = float(np.arctan2(gb[2], gb[1]))

    A_full = {m: np.zeros((NCOL[m], NCOL[m])) for m in ("M2", "M3")}
    y_full = {m: np.zeros(NCOL[m]) for m in ("M2", "M3")}
    per = []
    for wd in wells:
        th = theta_loc(SP, th_global, wd["wi"], wd["mid"])
        A_w = {m: np.zeros((NCOL[m], NCOL[m])) for m in ("M2", "M3")}
        y_w = {m: np.zeros(NCOL[m]) for m in ("M2", "M3")}
        G0 = {}
        for R in REGIMES:
            Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
            for j in range(K):
                Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment(F, wd["wi"], wd["mid"][j], R)
            for m in ("M2", "M3"):
                G = design(wd, Dk, Dr, Ds, dd, th, m)
                A_w[m] += G.T @ G; y_w[m] += G.T @ wd["R0"]
                if R == 0.0:
                    G0[m] = G
        for m in ("M2", "M3"):
            A_full[m] += A_w[m]; y_full[m] += y_w[m]
        per.append((wd, A_w, y_w, G0))
    kappa = {m: solve_lin(A_full[m], y_full[m]) for m in ("M2", "M3")}
    if verbose:
        print(f"[m2_arm] wells={len(wells)} field={len(F[0])} ANCC={len(SP)} "
              f"global_dir={np.degrees(th_global) % 360:.1f}deg")
        for m in ("M2", "M3"):
            print(f"[m2_arm] kappa[{m}] = {np.round(kappa[m], 3)}")
    return dict(F=F, SP=SP, th_global=th_global, kappa=kappa, per=per, n_train=len(wells))


def predict_well(fit: dict, fp: str, own_wi: int = -1) -> dict:
    """1井分の M2/M3 drift 予測 + B層材料15列。own_wi=-1(既定)= 除外なし(= test 井)。"""
    wd = load_well(fp, own_wi, False)
    Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
    for j in range(K):
        Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment(fit["F"], own_wi, wd["mid"][j], 0.0)
    th = theta_loc(fit["SP"], fit["th_global"], own_wi, wd["mid"])
    out = {"s": wd["s"], "n": wd["n"], "anchor": wd["anchor"],
           "materials": materials(wd, Dk, Dr, Ds, dd, th)}
    for m in ("M2", "M3"):
        out[m] = design(wd, Dk, Dr, Ds, dd, th, m) @ fit["kappa"][m]
    return out


def attach_to_test_df(test_df, fit: dict, data_root, *, add_arm=True, add_materials=True,
                      add_m3=False, verbose=True):
    """test_df(評価ゾーン行・列 id/well)に m2_base_d / m3_base_d / B層15列を付ける。

    ★行の対応は `id = "{well}_{0始まりの行index}"` から決める(井内の並び順の仮定に依存しない)。
      m2 の配列 index = row_index - (s+1)。exp233 提出NBの充填と同一の規則。
    """
    import pathlib
    wells = pd.Index(test_df["well"].astype(str)).unique().tolist()
    rid = test_df["id"].astype(str).str.rsplit("_", n=1)
    ri = rid.str[1].astype(int).to_numpy()
    wcol = test_df["well"].astype(str).to_numpy()
    assert (rid.str[0].to_numpy() == wcol).all(), "id の well 部分が well 列と一致しない"

    n_rows = len(test_df)
    buf = {c: np.full(n_rows, np.nan) for c in (B_COLS if add_materials else [])}
    if add_arm:
        buf["m2_base_d"] = np.full(n_rows, np.nan)
    if add_m3:
        buf["m3_base_d"] = np.full(n_rows, np.nan)

    root = pathlib.Path(data_root)
    for wid in wells:
        cands = sorted(glob.glob(str(root / "test" / f"{wid}__horizontal_well.csv")))
        if not cands:
            cands = sorted(glob.glob(str(root / "*" / f"{wid}__horizontal_well.csv")))
        assert cands, f"test well csv が見つからない: {wid}"
        r = predict_well(fit, cands[0], own_wi=-1)
        m = wcol == wid
        pos = ri[m] - (r["s"] + 1)
        if pos.min() < 0 or pos.max() >= r["n"]:
            raise RuntimeError(f"{wid}: 行 index が M2 の評価ゾーン外 "
                               f"(pos {pos.min()}..{pos.max()} / n={r['n']}, s={r['s']})")
        if add_arm:
            buf["m2_base_d"][m] = r["M2"][pos]
        if add_m3:
            buf["m3_base_d"][m] = r["M3"][pos]
        if add_materials:
            for c in B_COLS:
                buf[c][m] = r["materials"][c][pos]

    for c, v in buf.items():
        if not np.isfinite(v).all():
            raise RuntimeError(f"{c} に未充填/非有限がある ({int((~np.isfinite(v)).sum())} 行)")
        test_df[c] = v.astype(np.float32)
    if verbose:
        print(f"[m2_arm] attached {list(buf)} to test_df rows={n_rows} wells={len(wells)}", flush=True)
    return list(buf)


def _selftest(comp_dir: str) -> int:
    """773 訓練井を nested-LOO κ で回し、exp233/exp283 の 9.3354 / 9.3580 を再現する。"""
    import time
    t0 = time.time()
    fit = fit_m2(comp_dir)
    A_full = {m: sum(A_w[m] for _, A_w, _, _ in fit["per"]) for m in ("M2", "M3")}
    y_full = {m: sum(y_w[m] for _, _, y_w, _ in fit["per"]) for m in ("M2", "M3")}
    sq = {m: 0.0 for m in ("M2", "M3")}; sqp = 0.0; npt = 0
    for wd, A_w, y_w, G0 in fit["per"]:
        for m in ("M2", "M3"):
            kap = solve_lin(A_full[m] - A_w[m], y_full[m] - y_w[m])
            sq[m] += float(np.sum((G0[m] @ kap - wd["R0"]) ** 2))
        sqp += float(np.sum(wd["R0"] ** 2)); npt += len(wd["R0"])
    exp = {"M2": 9.3354, "M3": 9.3580}
    ok = abs(np.sqrt(sqp / npt) - 15.9099) < 1e-3
    print(f"\n[selftest] persistence = {np.sqrt(sqp/npt):.4f} (期待 15.9099)")
    for m in ("M2", "M3"):
        got = float(np.sqrt(sq[m] / npt))
        d = got - exp[m]
        ok &= abs(d) < 1e-3
        print(f"[selftest] {m} = {got:.4f} (期待 {exp[m]:.4f}, Δ={d:+.5f})")
    print(f"[selftest] {'PASS — deploy ライブラリは訓練側と同一' if ok else '★FAIL'} "
          f"({time.time()-t0:.1f}s)")
    return 0 if ok else 2


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp-dir", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    cd = a.comp_dir or ("/kaggle/input/competitions/rogii-wellbore-geology-prediction"
                        if os.path.isdir("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
                        else str(__import__("pathlib").Path(__file__).resolve().parents[3] / "input"))
    raise SystemExit(_selftest(cd) if a.selftest else 0)
