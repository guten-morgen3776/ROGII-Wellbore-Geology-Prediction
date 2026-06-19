"""
exp087 — 真のTVT値域が既知の時「MD軸でmin/maxを線分で繋ぐだけ」の予測 honest 773フル + 可視化
=============================================================================================

ユーザ提案: TVT値域(min,max)が分かるなら、横軸MDで maxTVT/minTVT を線分で繋ぐだけの方が
GR-warp(DTWで範囲内を誤って埋める, exp086=16.10)よりマシでは。

検証する予測(評価ゾーン, oracleでmin/max/平均等を使用):
  pers       : persistence(last_known平坦) — 公式15.91基準
  flat_mean  : 真平均で平坦 — within床(exp086=9.04)
  ramp_best  : MD線形 [min→max] と [max→min] の良い方(oracleで向き選択)
  line_extr  : (MD@min, minTVT) と (MD@max, maxTVT) を通る直線(値域clip)
  endp       : 最初/最後のeval点の真TVTを結ぶ直線(端点oracle)
  linfit     : 真TVT vs MD の最小二乗直線(=線形予測の天井, withinの線形成分)

比較対象: exp086 真値域+DDTW=16.10。線分系がこれを上回るか、within床9.04にどこまで迫るか。
自己完結(CSV直読)。
"""
import sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent


def one(case, want=False):
    h = pd.read_csv(INPUT / "train" / f"{case}__horizontal_well.csv")
    tin = h["TVT_input"].to_numpy(); ttrue = h["TVT"].to_numpy(); md = h["MD"].to_numpy()
    known = ~np.isnan(tin)
    if known.sum() < 2 or known.all():
        return None
    ps = int(np.flatnonzero(known)[-1]); last = float(tin[ps])
    ev = np.isnan(tin)
    emd = md[ev]; et = ttrue[ev]
    ok = np.isfinite(et) & np.isfinite(emd)
    emd, et = emd[ok], et[ok]
    if len(et) < 2:
        return None
    # MD順
    o = np.argsort(emd); emd, et = emd[o], et[o]
    tmin, tmax = float(et.min()), float(et.max())
    mean = float(et.mean())
    md0, md1 = emd[0], emd[-1]
    span_md = (md1 - md0) if md1 > md0 else 1.0

    def rmse(p):
        return float(np.sqrt(np.mean((p - et) ** 2)))
    frac = (emd - md0) / span_md

    preds = {}
    preds["pers"] = np.full_like(et, last)
    preds["flat_mean"] = np.full_like(et, mean)
    asc = tmin + (tmax - tmin) * frac
    desc = tmax - (tmax - tmin) * frac
    preds["ramp_best"] = asc if rmse(asc) <= rmse(desc) else desc
    # line through extremes (MD位置)
    imin, imax = int(np.argmin(et)), int(np.argmax(et))
    if emd[imax] != emd[imin]:
        slope = (tmax - tmin) / (emd[imax] - emd[imin])
        le = tmin + slope * (emd - emd[imin])
        le = np.clip(le, tmin, tmax)
    else:
        le = np.full_like(et, mean)
    preds["line_extr"] = le
    # 端点(最初/最後の真TVT)を結ぶ
    preds["endp"] = et[0] + (et[-1] - et[0]) * frac
    # 最小二乗直線(線形天井)
    A = np.polyfit(emd, et, 1)
    preds["linfit"] = np.polyval(A, emd)

    out = {k: rmse(v) for k, v in preds.items()}
    out["case"] = case; out["n"] = len(et); out["span"] = tmax - tmin
    if want:
        out["_emd"] = emd; out["_et"] = et; out["_preds"] = preds; out["_last"] = last
        out["_tmin"] = tmin; out["_tmax"] = tmax
    return out


METHODS = ["pers", "flat_mean", "ramp_best", "line_extr", "endp", "linfit"]


def main():
    cases = sorted(p.name.split("__")[0] for p in (INPUT / "train").glob("*__horizontal_well.csv"))
    t0 = time.time()
    with Pool(9) as pool:
        res = [r for r in pool.map(one, cases) if r]
    print(f"computed {len(res)} wells in {time.time()-t0:.1f}s")

    def pooled(k):
        num = sum(r[k] ** 2 * r["n"] for r in res); den = sum(r["n"] for r in res)
        return (num / den) ** 0.5
    print("\n=== honest 773フル pooled RMSE (n重み) ===")
    print(f"  {'method':12} {'RMSE':>8}   説明")
    desc = {"pers": "persistence(公式15.91)", "flat_mean": "真平均で平坦(within床)",
            "ramp_best": "MD線形 min↔max 良い向き(oracle)", "line_extr": "min/max点を通る直線",
            "endp": "最初/最後の真TVTを結ぶ直線", "linfit": "最小二乗直線(線形予測の天井)"}
    for k in METHODS:
        print(f"  {k:12} {pooled(k):8.4f}   {desc[k]}")
    print(f"\n  参考: exp086 真値域+DDTW(GR-warp) = 16.10 / mean±8 = 11.20")
    import json
    (OUT / "summary.json").write_text(json.dumps({k: pooled(k) for k in METHODS}, indent=2))

    # ===== 可視化(span大きい代表6井 = 線分が効きそうな井) =====
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    try: import japanize_matplotlib
    except Exception: pass
    res.sort(key=lambda r: -r["span"])
    big = [r for r in res if r["n"] >= 200][:6]
    P = [one(r["case"], want=True) for r in big]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    col = {"flat_mean": "gray", "ramp_best": "orange", "line_extr": "red", "linfit": "purple"}
    for k, r in enumerate(P):
        ax = axes[k // 3][k % 3]
        ax.plot(r["_emd"], r["_et"], color="green", lw=1.4, label="真TVT")
        for m in ("flat_mean", "ramp_best", "line_extr", "linfit"):
            ax.plot(r["_emd"], r["_preds"][m], color=col[m], lw=1.0,
                    label=f"{m}({r[m]:.1f})")
        ax.axhline(r["_last"], color="black", ls=":", lw=0.8, label="persistence")
        ax.set_title(f"{r['case']} span={r['_tmax']-r['_tmin']:.0f}ft n={r['n']}", fontsize=9)
        ax.set_xlabel("MD (ft)", fontsize=8); ax.set_ylabel("TVT (ft)", fontsize=8)
        ax.tick_params(labelsize=7)
        if k == 0: ax.legend(fontsize=7)
    fig.suptitle("exp087 真値域既知時の『線分』予測 — 真TVT(緑) / flat_mean(灰) / ramp min↔max(橙) / "
                 "min-max点直線(赤) / 最小二乗直線(紫)\nGR-warp(DTW)が範囲内を誤って埋めたのに対し直線系はどうか",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "fig_line.png", dpi=120)
    print(f"-> {OUT/'fig_line.png'}")


if __name__ == "__main__":
    main()
