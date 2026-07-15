"""exp234 step1: exp233 の M1/M2/M3 の **honest per-point 予測**(nested-LOO κ, leak-free)を
exp034 canonical 点順(3,783,989点)で dump する。

用途:
  - Option A: CB(exp218) の特徴 `exp195_d`(aug_top50 の重要度 rank 0)を **m3_d** に差し替える
  - Option B: M3 を exp226 ブレンドの独立アームとして追加する

同時に、GBDT に「素の幾何特徴」として渡す候補も出す(exp233 README の提案):
  m3_dhat_raw / m3_dhat_sm (局所線形 D̂), m3_chat(=D̂·proj = ドリフト率), m3_dd(ドナー距離),
  m3_proj(=cos(az−θ₀)), m3_rot(=|θ_loc−θ₀|), m3_gate, m3_kap(その点に効いた実効 κ)

leak-free 性:
  - ドナー場 / ANCC 面 = 対象井を除外して内挿(exp233 と同一)
  - κ = 対象井の寄与を引いた nested-LOO κ(A−A_w, y−y_w)
  → exp195_d(= exp195 の honest 予測)と**完全に同じ作法**なので、CB 特徴として apples-to-apples。

  EXP/exp008/.venv/bin/python EXP/exp234/build_m3_oof.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp233"))
import exp233_dualfield_ll_cv as E   # noqa: E402

CANON = os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz")
FEATS202 = os.path.join(ROOT, "EXP", "exp202", "exp202_feats.npz")
OUT = os.path.join(HERE, "oof_m3.npz")

K, NBIN, GATE, KBINS, THETA0, ROT_MAX = E.K, E.NBIN, E.GATE, E.KBINS, E.THETA0, E.ROT_MAX
MODELS = ["M1", "M2", "M3"]
NCOL = {"M1": NBIN, "M2": NBIN + 2, "M3": 2 * NBIN + 2}


def main():
    t0 = time.time()
    d34 = np.load(CANON, allow_pickle=True)
    well_c = d34["well"].astype(str)
    tgt_c = d34["target"].astype(np.float64)

    import glob
    files = sorted(glob.glob(os.path.join(ROOT, "input", "train", "*__horizontal_well.csv")))
    wells = [E.load_well(fp, i) for i, fp in enumerate(files)]
    wids = [os.path.basename(fp).split("__")[0] for fp in files]
    fx, fy, fwi, D_raw, D_sm = E.build_fields(wells)
    SP = np.vstack([wd["sp"] for wd in wells])
    TH = E.theta_loc_field(wells, SP)
    print(f"[load] wells={len(wells)} field={len(fx)} ({time.time()-t0:.1f}s)")

    # --- 推定器を1回計算してキャッシュ(全モデル共通) ---
    cache = {}
    for wd in wells:
        for R in E.REGIMES:
            Dk = np.empty(K); Dr = np.empty(K); Ds = np.empty(K); dd = np.empty(K)
            for j in range(K):
                Dk[j], Dr[j], Ds[j], dd[j] = E.estimate_segment(
                    fx, fy, fwi, D_raw, D_sm, wd["wi"], wd["mid"][j], R)
            cache[(wd["wi"], R)] = (Dk, Dr, Ds, dd)
    print(f"[est ] estimators cached ({time.time()-t0:.1f}s)")

    # --- 各モデルの A_full/y_full と R=0 の設計行列 ---
    A_full = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
    y_full = {m: np.zeros(NCOL[m]) for m in MODELS}
    per = []
    for wd in wells:
        A_w = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
        y_w = {m: np.zeros(NCOL[m]) for m in MODELS}
        G0 = {}
        for R in E.REGIMES:
            Dk, Dr, Ds, dd = cache[(wd["wi"], R)]
            for m in MODELS:
                G = E.design(wd, Dk, Dr, Ds, dd, TH[wd["wi"]], m)
                A_w[m] += G.T @ G
                y_w[m] += G.T @ wd["R0"]
                if R == 0.0:
                    G0[m] = G
        for m in MODELS:
            A_full[m] += A_w[m]; y_full[m] += y_w[m]
        per.append((wd, A_w, y_w, G0))

    # --- honest 予測(nested-LOO κ) + 特徴ブロック ---
    preds = {m: [] for m in MODELS}
    feats = {k: [] for k in ["m3_dhat_raw", "m3_dhat_sm", "m3_chat", "m3_dd",
                             "m3_proj", "m3_rot", "m3_gate", "m3_kap"]}
    well_out = []
    for wd, A_w, y_w, G0 in per:
        si = wd["segid"]
        Dk, Dr, Ds, dd = cache[(wd["wi"], 0.0)]
        kap = {}
        for m in MODELS:
            kap[m] = E.solve_lin(A_full[m] - A_w[m], y_full[m] - y_w[m])
            preds[m].append(G0[m] @ kap[m])
        well_out.append(np.full(wd["n"], wids[wd["wi"]]))

        th = TH[wd["wi"]]
        rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(THETA0)),
                                           np.cos(th - np.radians(THETA0)))))
        binid = np.digitize(dd, KBINS[1:-1])
        k3 = kap["M3"]
        # M3 の実効 κ(その点に効いた合計): 生場ビン + 平滑場ビン + √pos 列
        kap_eff = (k3[binid][si] + k3[NBIN + binid][si] + k3[2 * NBIN] * wd["pos"])
        feats["m3_dhat_raw"].append(Dr[si])
        feats["m3_dhat_sm"].append(Ds[si])
        feats["m3_chat"].append((Dr * wd["proj"])[si])
        feats["m3_dd"].append(dd[si])
        feats["m3_proj"].append(wd["proj"][si])
        feats["m3_rot"].append(rot[si])
        feats["m3_gate"].append((np.abs(wd["proj"]) < GATE)[si].astype(np.float64))
        feats["m3_kap"].append(kap_eff)

    well_out = np.concatenate(well_out)
    out = {f"{m.lower()}_d": np.concatenate(preds[m]) for m in MODELS}
    out.update({k: np.concatenate(v) for k, v in feats.items()})

    # --- 検証 ---
    assert np.array_equal(well_out, well_c), "点順が exp034 canonical と不一致"
    print("\n[check] canonical 点順一致 OK  n =", len(well_out))
    for m in MODELS:
        r = float(np.sqrt(np.mean((out[f"{m.lower()}_d"] - tgt_c) ** 2)))
        print(f"  {m}_d pooled RMSE vs target = {r:.4f}   (exp233 実測: "
              f"{'9.7576' if m=='M1' else '9.3354' if m=='M2' else '9.3580'})")
    z202 = np.load(FEATS202, allow_pickle=True)
    e195 = z202["exp195_d"].astype(np.float64)
    r195 = float(np.sqrt(np.mean((e195 - tgt_c) ** 2)))
    print(f"  exp195_d (既存CB特徴) pooled RMSE = {r195:.4f}  (exp195 honest 9.7766)")
    print(f"  corr(exp195_d, m1_d) = {np.corrcoef(e195, out['m1_d'])[0,1]:.5f}  "
          f"(同一手法・κ regime 集合のみ差 → ≈1 のはず)")
    print(f"  corr(exp195_d, m3_d) = {np.corrcoef(e195, out['m3_d'])[0,1]:.5f}")
    print(f"  残差相関 ρ(exp195_d−tgt, m3_d−tgt) = "
          f"{np.corrcoef(e195-tgt_c, out['m3_d']-tgt_c)[0,1]:.4f}  (高い=同族=CB では置換であって追加でない)")

    np.savez_compressed(OUT, well=well_out, target=tgt_c, **out)
    print(f"\n[save] {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)  total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
