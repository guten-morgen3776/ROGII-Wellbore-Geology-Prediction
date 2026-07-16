#!/usr/bin/env python3
"""exp248: full249(exp242 base)に足す「強い level 特徴」を canonical 順で組み立てる。

exp247 で分かったこと: UPF-level(生GRマッチPF)は level 精度が低く(corr(move,needed)0.37)、
重テール井だけ改善し良い井(=public 52)を悪化させ LB 非転移(7.474)。
→ ユーザ案: level 特徴として **exp221(PF亜種+exp195救済, PF系LB最良8.040)とその中間出力、geo M2/M3** を
   full249 に足して再学習すれば、まともな level 信号なので転移するのでは。

本スクリプトは canonical(exp034=arms178, 3,783,989点)順で以下の drift 特徴を作り parquet 保存:
  exp221系: f221(=exp219 winner の UK→exp195 救済), anchor(0.65 sel_dc+0.35 cseg),
            sel_dc, cseg, uk, exp195(k16), winner211(exp219 uk救済), combined, stiff, gate(g)
  geo:      m2_d, m3_d
  + 主要アームの per-well level(broadcast mean)= 純 level 特徴

exp242 Xy の well 順 == canonical(exp242 correlate.py が assert 済)を再検証。
parity: rmse(f221,target)≈9.24(exp221) / rmse(winner211,target)≈9.35(exp219) / rmse(k16,target)≈9.78(exp195)。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
PF = REPO / "EXP/exp213/oof_pf_arms.npz"
CSEG = REPO / "EXP/exp222/oof_cseg.npz"
GEO = REPO / "EXP/exp234/oof_m3.npz"
ARMS178 = REPO / "EXP/exp178/arms178.npz"
EXP195 = REPO / "EXP/exp221/exp195_honest_preds.npz"
OUT = REPO / "EXP/exp248/artifacts/level_feats.parquet"
LAM_CSEG = 0.35


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    # canonical well 順(arms178) と exp242 Xy well 順の一致を確認
    z178 = np.load(ARMS178, allow_pickle=True)
    cwell = z178["well"].astype(str)
    target = z178["target"].astype(np.float64)
    N = len(cwell)

    xy_well = pd.read_parquet(XY, columns=["well"])["well"].astype(str).to_numpy()
    assert np.array_equal(xy_well, cwell), "exp242 Xy well 順 != canonical(arms178)"
    print(f"[ok] Xy well 順 == canonical  N={N:,}")

    zpf = np.load(PF, allow_pickle=True)
    assert np.array_equal(zpf["well"].astype(str), cwell)
    sel_dc = zpf["selector_decorr"].astype(np.float64)
    cseg = np.load(CSEG)["cseg"].astype(np.float64)
    uk = zpf["uk"].astype(np.float64)
    combined = zpf["combined"].astype(np.float64)
    stiff = zpf["stiff"].astype(np.float64)
    winner211 = zpf["winner211"].astype(np.float64)

    # gate g_r(per-well)→ per-point broadcast
    gmap = {w: g for w, g in zip(zpf["wid"].astype(str), zpf["g_r"].astype(np.float64))}
    gpp = np.array([gmap[w] for w in cwell], np.float64)

    # exp195(k16): per-well pred_h → canonical per-point 展開
    z195 = np.load(EXP195, allow_pickle=True)
    pred_map = {w: np.asarray(p, np.float64) for w, p in zip(z195["wells"].astype(str), z195["pred_h"])}
    k16 = np.empty(N, np.float64)
    pos = 0
    # canonical は well ごとに連続。境界を検出して各 well ブロックへ pred_h を割当
    uniq, starts = np.unique(cwell, return_index=True)
    order = np.argsort(starts)
    bounds = list(starts[order]) + [N]
    wells_in_order = cwell[np.sort(starts)]
    for i, w in enumerate(wells_in_order):
        s, e = bounds[i], bounds[i + 1]
        ph = pred_map[w]
        assert len(ph) == e - s, f"{w}: k16 len {len(ph)} != block {e-s}"
        k16[s:e] = ph
    print(f"[k16] parity rmse(k16,target)={rmse(k16,target):.4f} (exp195 9.7766 参照)")

    anchor = (1.0 - LAM_CSEG) * sel_dc + LAM_CSEG * cseg
    f221 = (1.0 - gpp) * anchor + gpp * k16
    print(f"[f221] rmse={rmse(f221,target):.4f} (exp221 9.238参照)  "
          f"[winner211] rmse={rmse(winner211,target):.4f} (exp219 9.352参照)  "
          f"gate>0 井={int((np.array(list(gmap.values()))>0).sum())}")

    zg = np.load(GEO, allow_pickle=True)
    assert np.array_equal(zg["well"].astype(str), cwell)
    m2 = zg["m2_d"].astype(np.float64); m3 = zg["m3_d"].astype(np.float64)
    print(f"[geo] rmse(m2)={rmse(m2,target):.4f} rmse(m3)={rmse(m3,target):.4f}")

    feats = {
        "f221_d": f221, "f221_anchor_d": anchor, "sel_dc_d": sel_dc, "cseg_d": cseg,
        "uk_d": uk, "exp195_d": k16, "winner211_d": winner211, "combined_d": combined,
        "stiff_d": stiff, "f221_gate": gpp, "m2_d": m2, "m3_d": m3,
    }
    # per-well level(broadcast mean)= 純 level 特徴
    dfw = pd.DataFrame({"well": cwell})
    for nm, arr in [("f221", f221), ("m2", m2), ("m3", m3), ("uk", uk), ("exp195", k16), ("anchor", anchor)]:
        dfw[nm] = arr
    lvl = dfw.groupby("well", sort=False).transform("mean")
    for nm in ["f221", "m2", "m3", "uk", "exp195", "anchor"]:
        feats[f"{nm}_level"] = lvl[nm].to_numpy(np.float64)

    out = pd.DataFrame({k: v.astype(np.float32) for k, v in feats.items()})
    out.to_parquet(OUT, index=False)
    print(f"[saved] {OUT} shape={out.shape} cols={list(out.columns)}")


if __name__ == "__main__":
    main()
