"""exp256: exp233 の M2/M3 honest OOF 点別予測(絶対 TVT)を再生成して保存する。

exp233 の exp233_dualfield_ll_cv.py は per-well RMSE しか保存しないため、
救済ブレンド(exp207 WARP × exp233 M2)を組むのに必要な「M2 の点別予測」が無い。
本スクリプトは exp233 の関数を**そのまま import** して nested-LOO κ を再計算し、
予測値 pred = anchor + G @ κ_LOO を絶対 TVT 空間で保存する(WARP OOF と同一空間・同一評価点)。

出力: EXP/exp256/m2_oof.npz  { wid, pred_M1, pred_M2, pred_M3, true, n, donor_med }
  - eval 点の並びは exp207/oof_raw.npz と bit 一致(検証済: 同順 773 井・総点 3783989)。
  - pred = anchor(=TVT_input at PS) + cumsum ドリフト、true = anchor + R0。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EXP" / "exp233"))
import exp233_dualfield_ll_cv as E  # 関数を再利用してビット一致を保証

OUT = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    import glob
    files = sorted(glob.glob(os.path.join(E.DATA, "train", "*__horizontal_well.csv")))
    wells = [E.load_well(fp, i) for i, fp in enumerate(files)]
    wids = [os.path.basename(fp).split("__")[0] for fp in files]
    fx, fy, fwi, D_raw, D_sm = E.build_fields(wells)
    SP = np.vstack([wd["sp"] for wd in wells])
    print(f"[load] wells={len(wells)} field={len(fx)} ({time.time()-t0:.1f}s)")
    TH = E.theta_loc_field(wells, SP)
    print(f"[surf] theta_loc done ({time.time()-t0:.1f}s)")

    MODELS = ["M1", "M2", "M3"]
    NCOL = {"M1": E.NBIN, "M2": E.NBIN + 2, "M3": 2 * E.NBIN + 2}
    A_full = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
    y_full = {m: np.zeros(NCOL[m]) for m in MODELS}
    per = []
    for wd in wells:
        A_w = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
        y_w = {m: np.zeros(NCOL[m]) for m in MODELS}
        G_pred = {}
        dd_pred = None
        for R in E.REGIMES:
            Dh_knn = np.empty(E.K); Dh_lr = np.empty(E.K); Dh_ls = np.empty(E.K); dd = np.empty(E.K)
            for j in range(E.K):
                Dh_knn[j], Dh_lr[j], Dh_ls[j], dd[j] = E.estimate_segment(
                    fx, fy, fwi, D_raw, D_sm, wd["wi"], wd["mid"][j], R)
            for m in MODELS:
                G = E.design(wd, Dh_knn, Dh_lr, Dh_ls, dd, TH[wd["wi"]], m)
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

    # nested-LOO κ → 絶対 TVT 予測
    pred = {m: [] for m in MODELS}
    true = []
    donor_med = np.empty(len(wells))
    npw = np.empty(len(wells), dtype=np.int64)
    for rec in per:
        wd = rec["wd"]
        anchor = wd["anchor"]
        true.append(anchor + wd["R0"])
        npw[wd["wi"]] = len(wd["R0"])
        donor_med[wd["wi"]] = float(np.median(rec["dd"]))
        for m in MODELS:
            kap = E.solve_lin(A_full[m] - rec["A_w"][m], y_full[m] - rec["y_w"][m])
            pred[m].append(anchor + rec["G"][m] @ kap)

    out = dict(wid=np.array(wids), n=npw, donor_med=donor_med,
               true=np.concatenate(true).astype(np.float32))
    for m in MODELS:
        out[f"pred_{m}"] = np.concatenate(pred[m]).astype(np.float32)
    np.savez(OUT / "m2_oof.npz", **out)

    # sanity: pooled RMSE 再現(exp233 = M1 9.7576 / M2 9.3354 / M3 9.3580)
    tr = out["true"]
    for m in MODELS:
        r = float(np.sqrt(np.mean((out[f"pred_{m}"] - tr) ** 2)))
        print(f"  pooled RMSE {m} = {r:.4f}")
    rp = float(np.sqrt(np.mean((np.repeat([w["anchor"] for w in wells], npw) - tr) ** 2)))
    print(f"  persistence = {rp:.4f}  (exp001=15.9099 と一致で集計正当)")
    print(f"[done] saved {OUT/'m2_oof.npz'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
