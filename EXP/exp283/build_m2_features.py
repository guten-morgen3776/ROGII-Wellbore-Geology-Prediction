#!/usr/bin/env python3
"""exp283 STEP0 — exp233 M2/M3 の「予測値(A層)」と「材料15列(B層)」を canonical 行順で生成する。

出力(既定 = LOO):
  artifacts/m2_oof.npy                 … M2 予測(drift, float32, 3,783,989)
  artifacts/m3_oof.npy                 … M3 予測(同上)
  artifacts/m1_oof.npy                 … M1(=exp195 相当, 参考)
  artifacts/m2_row_features.parquet    … B層15列 + well(突合用) float32
  artifacts/m2_meta.json               … ゲート値

--leave-fold-out を付けると exp276/foldmap_geo.json の fold f の井を
  「ドナー場・ANCC面・κ」の全部から除外した版を作り、接尾辞 _foldout で保存する。
  (計画書 §5-1 の LOO vs fold-out A/B 用。既定は LOO。)

★honest 性(計画書 §5-2)— M2 が正解 TVT に触るのは3箇所だけで、全部が対象を除外する:
  (1) ドナー場   : build_fields の座標に付いた wi で `fwi != own_wi`(fold-out 版は fold 単位)
  (2) ANCC 面    : SP[:,3] != own_wi          (fold-out 版は fold 単位)
  (3) κ          : solve(A_full - A_own, y_full - y_own)
  → 列名に target/truth が入らないので train_modelb.py の名前ベース check_features では守れない。
    本スクリプト側で実行時 assert を置く(_assert_exclusion)。

使い方:
  python3 build_m2_features.py                # LOO(既定)
  python3 build_m2_features.py --leave-fold-out
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
ART = EXP_DIR / "artifacts"
XY = REPO / "EXP" / "exp242" / "artifacts" / "full" / "Xy.parquet"
FOLDMAP = REPO / "EXP" / "exp276" / "foldmap_geo.json"

sys.path.insert(0, str(REPO / "EXP" / "exp233"))
import exp233_dualfield_ll_cv as E  # noqa: E402  (THETA0/K/H_KERN/... と load_well/design を再利用)

MODELS = ["M1", "M2", "M3"]
NCOL = {"M1": E.NBIN, "M2": E.NBIN + 2, "M3": 2 * E.NBIN + 2}

# 再現ゲート(exp233 README / exp283 §2 の実測値)
GATE = {"persistence": 15.9099, "M1": 9.7576, "M2": 9.3354, "M3": 9.3580}


def log(m: str) -> None:
    print(m, flush=True)


# ---------------------------------------------------------------- 材料つき推定器


def estimate_segment_mat(fx, fy, fwi, D_raw, D_sm, keep_mask, mid_j, R):
    """exp233.estimate_segment と同一の数値を返しつつ、除外マスクを外から渡せるようにした版。

    keep_mask : ドナーとして使ってよい場をブール配列で指定(LOO なら fwi != own_wi、
                fold-out なら fold_of_field != own_fold)。exp233 は前者をハードコードしていた。
    """
    m = keep_mask
    d2 = (fx[m] - mid_j[0]) ** 2 + (fy[m] - mid_j[1]) ** 2
    xs, ys = fx[m], fy[m]
    dr, ds = D_raw[m], D_sm[m]
    if R > 0:
        keep = d2 >= R * R
        d2, xs, ys, dr, ds = d2[keep], xs[keep], ys[keep], dr[keep], ds[keep]

    order = np.argsort(d2)[: E.LL_K]
    d = np.sqrt(d2[order])
    dd = float(np.median(d[: E.KNN_K]))

    w15 = np.exp(np.maximum(-d[: E.KNN_K] ** 2 / (2 * E.H_KERN ** 2), -700))
    Dh_knn = float(np.sum(w15 * dr[order][: E.KNN_K]) / np.sum(w15))

    w = np.exp(np.maximum(-d ** 2 / (2 * E.H_KERN ** 2), -700))
    dx = (xs[order] - mid_j[0]) / 1000.0
    dy = (ys[order] - mid_j[1]) / 1000.0
    Xd = np.column_stack([np.ones(len(order)), dx, dy])
    XtW = Xd * w[:, None]
    A = XtW.T @ Xd + np.sum(w) * np.diag([0.0, E.LL_ALPHA, E.LL_ALPHA])
    B = XtW.T @ np.column_stack([dr[order], ds[order]])
    sol = np.linalg.solve(A, B)
    return Dh_knn, float(sol[0, 0]), float(sol[0, 1]), dd


def theta_loc_field_masked(wells, SP, group_of_well):
    """exp233.theta_loc_field と同型。除外単位を well でなく group(LOO なら well 自身)にした版。"""
    Xc = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
    gb = np.linalg.lstsq(Xc, SP[:, 2], rcond=None)[0]
    th_global = np.arctan2(gb[2], gb[1])
    sp_group = group_of_well[SP[:, 3].astype(int)]
    log(f"[surf] ANCC samples={len(SP)} global dir={np.degrees(th_global) % 360:.1f}deg "
        f"|grad|={np.hypot(gb[1], gb[2]):.4f}")

    TH = {}
    rad2 = (4 * E.H_SURF) ** 2
    for wd in wells:
        th = np.empty(E.K)
        other = sp_group != group_of_well[wd["wi"]]
        assert not other[SP[:, 3].astype(int) == wd["wi"]].any(), "自井の ANCC が面に残っている"
        sx, sy, sz = SP[other, 0], SP[other, 1], SP[other, 2]
        for j in range(E.K):
            d2 = (sx - wd["mid"][j, 0]) ** 2 + (sy - wd["mid"][j, 1]) ** 2
            m = d2 < rad2
            if m.sum() < 30:
                th[j] = th_global
                continue
            w = np.exp(-d2[m] / (2 * E.H_SURF * E.H_SURF))
            x = sx[m] - wd["mid"][j, 0]
            y = sy[m] - wd["mid"][j, 1]
            z = sz[m]
            A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                          [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                          [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
            r = np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)])
            th[j] = np.arctan2(*np.linalg.solve(A, r)[[2, 1]])
        TH[wd["wi"]] = th
    return TH


# ---------------------------------------------------------------- B層 15列


B_COLS = [
    "m2_dhat_ll_raw", "m2_dhat_ll_sm", "m2_dhat_knn", "m2_dhat_ll_minus_knn",
    "m2_dhat_raw_minus_sm", "m2_donor_dist", "m2_donor_bin", "m2_proj", "m2_gated",
    "m2_theta_loc_rot", "m2_committee", "m2_pos", "m2_g_raw", "m2_cum_g_raw", "m2_cum_g_sm",
]


def material_rows(wd, Dh_knn, Dh_lr, Dh_ls, dd, th_loc) -> dict:
    """1井分の B層15列(行レベル)。exp233.design と同じ broadcast 規則(セグメント→行)を使う。"""
    si = wd["segid"]
    ndz = wd["ndz"]
    proj = wd["proj"]
    gated_seg = np.abs(proj) < E.GATE
    gated = gated_seg[si]
    binid = np.digitize(dd, E.KBINS[1:-1])[si]
    rot = np.degrees(np.abs(np.arctan2(np.sin(th_loc - np.radians(E.THETA0)),
                                       np.cos(th_loc - np.radians(E.THETA0)))))
    g_raw = np.where(gated, 0.0, ndz + (Dh_lr * proj)[si])
    g_sm = np.where(gated, 0.0, ndz + (Dh_ls * proj)[si])
    return {
        "m2_dhat_ll_raw": Dh_lr[si],
        "m2_dhat_ll_sm": Dh_ls[si],
        "m2_dhat_knn": Dh_knn[si],
        "m2_dhat_ll_minus_knn": (Dh_lr - Dh_knn)[si],
        "m2_dhat_raw_minus_sm": (Dh_lr - Dh_ls)[si],
        "m2_donor_dist": dd[si],
        "m2_donor_bin": binid.astype(np.float64),
        "m2_proj": proj[si],
        "m2_gated": gated.astype(np.float64),
        "m2_theta_loc_rot": rot[si],
        "m2_committee": (gated & (rot < E.ROT_MAX)[si]).astype(np.float64),
        "m2_pos": wd["pos"],
        "m2_g_raw": g_raw,
        "m2_cum_g_raw": np.cumsum(g_raw),
        "m2_cum_g_sm": np.cumsum(g_sm),
    }


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description="exp283 STEP0: M2/M3 OOF + B層材料15列")
    ap.add_argument("--leave-fold-out", action="store_true",
                    help="foldmap_geo の fold 単位で除外する(既定は LOO = 自井のみ除外)")
    ap.add_argument("--foldmap", type=Path, default=FOLDMAP)
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()

    suffix = a.out_suffix if a.out_suffix is not None else ("_foldout" if a.leave_fold_out else "")
    ART.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    files = sorted(glob.glob(str(REPO / "input" / "train" / "*__horizontal_well.csv")))
    wids = [os.path.basename(f).split("__")[0] for f in files]
    wells = [E.load_well(fp, i) for i, fp in enumerate(files)]
    fx, fy, fwi, D_raw, D_sm = E.build_fields(wells)
    SP = np.vstack([wd["sp"] for wd in wells])
    log(f"[load] wells={len(wells)} field pts={len(fx)} ({time.time()-t0:.1f}s)")

    # 除外単位 group_of_well: LOO なら井 index そのもの、fold-out なら geo fold id
    if a.leave_fold_out:
        fold_of = json.loads(Path(a.foldmap).read_text())["fold_of"]
        missing = [w for w in wids if w not in fold_of]
        assert not missing, f"foldmap に無い well: {missing[:5]}"
        group_of_well = np.array([fold_of[w] for w in wids], dtype=np.int64)
        log(f"[mode] LEAVE-FOLD-OUT  foldmap={a.foldmap.name} "
            f"分布={ {int(f): int((group_of_well==f).sum()) for f in range(5)} }")
    else:
        group_of_well = np.arange(len(wells), dtype=np.int64)
        log("[mode] LOO (自井のみ除外) — deploy のドナー密度 773 と最も近い 772井")

    field_group = group_of_well[fwi.astype(int)]
    TH = theta_loc_field_masked(wells, SP, group_of_well)
    log(f"[surf] theta_loc done ({time.time()-t0:.1f}s)")

    # ---- 井ごとに材料 + 正規方程式の寄与 ----
    A_full = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
    y_full = {m: np.zeros(NCOL[m]) for m in MODELS}
    per = []
    n_excl_check = 0
    for wd in wells:
        own_g = group_of_well[wd["wi"]]
        keep = field_group != own_g
        # ★リーク assert(1): 自井のセグメントが1つもドナー場に残っていないこと
        assert not keep[fwi.astype(int) == wd["wi"]].any(), "自井がドナー場に残っている"
        n_excl_check += 1
        A_w = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
        y_w = {m: np.zeros(NCOL[m]) for m in MODELS}
        G_pred, mat = {}, None
        for R in E.REGIMES:
            Dk = np.empty(E.K); Dr = np.empty(E.K); Ds = np.empty(E.K); dd = np.empty(E.K)
            for j in range(E.K):
                Dk[j], Dr[j], Ds[j], dd[j] = estimate_segment_mat(
                    fx, fy, fwi, D_raw, D_sm, keep, wd["mid"][j], R)
            for m in MODELS:
                G = E.design(wd, Dk, Dr, Ds, dd, TH[wd["wi"]], m)
                A_w[m] += G.T @ G
                y_w[m] += G.T @ wd["R0"]
                if R == 0.0:
                    G_pred[m] = G
            if R == 0.0:
                mat = (Dk, Dr, Ds, dd)
        for m in MODELS:
            A_full[m] += A_w[m]
            y_full[m] += y_w[m]
        per.append(dict(wd=wd, A_w=A_w, y_w=y_w, G=G_pred, mat=mat, g=own_g))
        if (wd["wi"] + 1) % 200 == 0:
            log(f"  [{wd['wi']+1}/{len(wells)}] {time.time()-t0:.1f}s")
    assert n_excl_check == len(wells)
    log(f"[fit] contributions done ({time.time()-t0:.1f}s)")

    # ---- κ: 自 group の寄与を引く(LOO は自井、fold-out は自 fold 全部) ----
    groups = sorted(set(group_of_well.tolist()))
    A_g = {g: {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS} for g in groups}
    y_g = {g: {m: np.zeros(NCOL[m]) for m in MODELS} for g in groups}
    for rec in per:
        for m in MODELS:
            A_g[rec["g"]][m] += rec["A_w"][m]
            y_g[rec["g"]][m] += rec["y_w"][m]
    kap = {g: {m: E.solve_lin(A_full[m] - A_g[g][m], y_full[m] - y_g[g][m]) for m in MODELS}
           for g in groups}
    kap_in = {m: E.solve_lin(A_full[m], y_full[m]) for m in MODELS}
    for m in MODELS:
        log(f"  kappa[{m}] in-sample(参考) = {np.round(kap_in[m], 3)}")

    # ---- 予測 + 材料の連結 ----
    preds = {m: [] for m in MODELS}
    mats = {c: [] for c in B_COLS}
    wcol = []
    for rec in per:
        wd = rec["wd"]
        for m in MODELS:
            preds[m].append(rec["G"][m] @ kap[rec["g"]][m])
        Dk, Dr, Ds, dd = rec["mat"]
        mr = material_rows(wd, Dk, Dr, Ds, dd, TH[wd["wi"]])
        for c in B_COLS:
            mats[c].append(np.asarray(mr[c], dtype=np.float64))
        wcol.append(np.full(len(wd["R0"]), wids[wd["wi"]], dtype=object))
    P = {m: np.concatenate(preds[m]) for m in MODELS}
    well = np.concatenate(wcol)

    # ---- 突合ゲート ----
    import pyarrow.dataset as pds
    tb = pds.dataset(str(XY), format="parquet").to_table(columns=["well", "target"])
    xy_well = tb.column("well").to_numpy(zero_copy_only=False).astype(str)
    y = tb.column("target").to_numpy(zero_copy_only=False).astype(np.float64)
    assert len(y) == len(P["M2"]), f"行数 {len(P['M2'])} != Xy {len(y)}"
    assert (xy_well == well.astype(str)).all(), "well 列が Xy.parquet と一致しない(行順契約違反)"
    R0 = np.concatenate([wd["R0"] for wd in wells])
    dmax = float(np.max(np.abs(R0 - y)))
    assert dmax < 1e-4, f"target != R0 (max|Δ|={dmax})"

    rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e, np.float64) ** 2)))
    got = {"persistence": rmse(y), **{m: rmse(P[m] - y) for m in MODELS}}
    log("\n=== gates ===")
    ok = True
    for k, exp in GATE.items():
        d = got[k] - exp
        # fold-out ではドナーが 20% 疎になるので M1/M2/M3 は一致しない(persistence のみ厳密)
        strict = (k == "persistence") or (not a.leave_fold_out)
        tag = "PASS" if abs(d) < 1e-3 else ("(fold-out は不一致で正常)" if not strict else "★FAIL")
        if strict and abs(d) >= 1e-3:
            ok = False
        log(f"  {k:12s} got={got[k]:.4f} expected={exp:.4f} delta={d:+.4f}  {tag}")
    log(f"  row-align   rows={len(y)} wells={len(wells)} well順一致 / max|target-R0|={dmax:.2e}  PASS")
    if not ok:
        raise SystemExit("★再現ゲート FAIL — 移植が壊れている")

    # ---- 保存 ----
    for m, nm in (("M1", "m1"), ("M2", "m2"), ("M3", "m3")):
        np.save(ART / f"{nm}_oof{suffix}.npy", P[m].astype(np.float32))
    df = pd.DataFrame({c: np.concatenate(mats[c]).astype(np.float32) for c in B_COLS})
    df.insert(0, "well", well.astype(str))
    assert list(df.columns) == ["well"] + B_COLS, df.columns.tolist()
    assert np.isfinite(df[B_COLS].to_numpy(np.float32)).all(), "B層に非有限値がある"
    df.to_parquet(ART / f"m2_row_features{suffix}.parquet", index=False)
    meta = {
        "mode": "leave_fold_out" if a.leave_fold_out else "loo",
        "rows": int(len(y)), "wells": len(wells), "b_cols": B_COLS,
        "gates": got, "kappa_in_sample": {m: kap_in[m].tolist() for m in MODELS},
        "donor_wells_per_prediction": (
            int(len(wells) - max(np.bincount(group_of_well))) if a.leave_fold_out else len(wells) - 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (ART / f"m2_meta{suffix}.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"\n[out] m2_oof{suffix}.npy / m3_oof{suffix}.npy / m2_row_features{suffix}.parquet "
        f"({df.shape[0]}×{df.shape[1]})  donors/pred={meta['donor_wells_per_prediction']}")
    log(f"[done] {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
