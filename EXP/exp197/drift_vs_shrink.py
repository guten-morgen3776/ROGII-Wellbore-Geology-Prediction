"""exp197 再分析: exp197b(UK ドリフト+exp195 κ) LB=11.094 が exp195(kNN ドリフト+同κ) LB=10.793 に
届かない理由。信用度(κ)の問題か、地層ドリフト予測の問題か。

★鍵: exp197b と exp195 は κ が完全同一(=[0.812,0.722,0.618,0.372,0.109])。違いは
   ドリフト源だけ(UK 絶対面クリギング vs kNN 脱投影レート)。→ 差は 100% ドリフト予測。

LB 分解: exp197(11.367) →[−0.273 信用度↓]→ exp197b(11.094) →[−0.301 ドリフト源 UK→kNN]→ exp195(10.793)。

本スクリプト(全て同一 κ=KAP195 を両ドリフトに適用):
 (1) train honest LOO で UK+κ195 vs kNN+κ195 の per-well 誤差を計算。
 (2) 52井 bootstrap で LB差(0.30)が 52井ドローノイズか実信号か判定。
 (3) ドナー距離帯別に UK vs kNN の優劣。
 (4) 2ドリフトの構造(振幅/裾)比較 → UK の大域線形trend は unbounded で転移脆いか。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
sys.path.insert(0, str(ROOT / "EXP" / "exp196"))
sys.path.insert(0, str(HERE))
import group_uk as guk
import attribution as at
import trust_sweep as ts  # uk_raw(df,w,exclude,ref,cloud,vgm) -> (drift_cum, dd, R0)

KBINS = np.array([0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18])
KAP195 = np.array([0.812, 0.722, 0.618, 0.372, 0.109])   # exp197b と exp195 で完全同一の κ
TRAIN = at.TRAIN


def apply_kappa(drift_cum, dd):
    incr = np.diff(drift_cum, prepend=0.0)
    b = np.digitize(dd, KBINS[1:-1])
    return np.cumsum(KAP195[b] * incr)


def main():
    t0 = time.time()
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    train195 = at._load_train(16)
    field = np.array([(w["mid"][j, 0], w["mid"][j, 1], w["c"][j] / w["proj"][j], w["wi"])
                      for w in train195 for j in range(16) if abs(w["proj"][j]) > 0.3])
    wi = {w["well"]: w["wi"] for w in train195}
    print(f"[build] ({time.time()-t0:.0f}s)  per-well LOO UK+κ195 vs kNN+κ195 ...", flush=True)

    rows = []
    for i, fp in enumerate(TRAIN):
        w = os.path.basename(fp).split("__")[0]
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        o = ts.uk_raw(df, w, {w}, ref, cloud, vgm)     # UK 生ドリフト(LOO)
        if o is None:
            continue
        drift_uk, dd_uk, R0 = o
        pred_uk = apply_kappa(drift_uk, dd_uk)
        # kNN(exp195) 同 κ
        wd = train195[wi[w]]
        Dh, dd_kn = at._knn(field, wd["wi"], wd["mid"], 16, 15, 500.0, 0.0)
        g = wd["ndz"] + (Dh * wd["proj"])[wd["segid"]]
        g = np.where(np.abs(wd["proj"][wd["segid"]]) < 0.35, 0.0, g)
        b = np.digitize(dd_kn, KBINS[1:-1])[wd["segid"]]
        pred_kn = np.cumsum(KAP195[b] * g)
        e_uk = pred_uk - R0; e_kn = pred_kn - wd["R0"]
        rows.append(dict(well=w, n=len(R0),
                         sse_uk=float(np.sum(e_uk ** 2)), sse_kn=float(np.sum(e_kn ** 2)),
                         dd=float(np.median(dd_uk)),
                         mag_uk=float(np.mean(np.abs(pred_uk))), mag_kn=float(np.mean(np.abs(pred_kn)))))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(TRAIN)} ({time.time()-t0:.0f}s)", flush=True)
    D = pd.DataFrame(rows)

    def pooled(sse, n, m):
        return float(np.sqrt(sse[m].sum() / n[m].sum()))
    n = D.n.to_numpy(); su = D.sse_uk.to_numpy(); sk = D.sse_kn.to_numpy()
    all_m = np.ones(len(D), bool)
    rmse_uk = pooled(su, n, all_m); rmse_kn = pooled(sk, n, all_m)

    print("\n" + "=" * 70)
    print("同一 κ=exp195 を両ドリフトに適用した train honest LOO")
    print("=" * 70)
    print(f"  UK ドリフト + κ195 (=exp197b) : {rmse_uk:.4f}")
    print(f"  kNN ドリフト + κ195 (=exp195) : {rmse_kn:.4f}")
    print(f"  train 差 (UK−kNN) = {rmse_uk-rmse_kn:+.4f}")
    print(f"  ★実測 LB: exp197b(UK+κ195)=11.094  exp195(kNN+κ195)=10.793  差=+0.301")
    print(f"  LB分解: exp197(11.367)→[−0.273 信用度↓]→exp197b(11.094)→[−0.301 ドリフト源]→exp195(10.793)")

    # (2) 52井 bootstrap: LB差 0.30 は 52井ノイズか
    rng = np.random.RandomState(0)
    idx = np.arange(len(D)); diffs = []
    for _ in range(5000):
        s = rng.choice(idx, 52, replace=True)
        diffs.append(pooled(su, n, s) - pooled(sk, n, s))
    diffs = np.array(diffs)
    print(f"\n[bootstrap 52井] pooled RMSE 差(UK−kNN): mean={diffs.mean():+.3f} sd={diffs.std():.3f}"
          f"  [2.5%,97.5%]=[{np.percentile(diffs,2.5):+.3f},{np.percentile(diffs,97.5):+.3f}]")
    print(f"  P(UK−kNN>0)={np.mean(diffs>0):.3f}  P(差>0.30)={np.mean(diffs>0.30):.3f}"
          f"  → 実測LB差+0.30 が 52井ノイズ帯 [{np.percentile(diffs,2.5):+.2f},{np.percentile(diffs,97.5):+.2f}] 内か")

    # (3) ドナー距離帯別
    print("\n[ドナー距離帯別 pooled RMSE]  UK / kNN / 差(UK−kNN)")
    for lo, hi in [(0, 500), (500, 750), (750, 1000), (1000, 1500), (1500, 2500), (2500, 1e18)]:
        m = (D.dd.to_numpy() >= lo) & (D.dd.to_numpy() < hi)
        if m.sum() < 5:
            continue
        print(f"  {lo:>5.0f}..{hi:<7.0f} n_well={m.sum():>4d}  {pooled(su,n,m):.3f} / {pooled(sk,n,m):.3f} / {pooled(su,n,m)-pooled(sk,n,m):+.3f}")

    # (4) ドリフト振幅(unbounded trend か)
    print(f"\n[ドリフト振幅 |pred|] UK mean={D.mag_uk.mean():.2f} p95={D.mag_uk.quantile(.95):.1f} max={D.mag_uk.max():.1f}"
          f"  /  kNN mean={D.mag_kn.mean():.2f} p95={D.mag_kn.quantile(.95):.1f} max={D.mag_kn.max():.1f}")
    D.to_csv(HERE / "drift_vs_shrink_perwell.csv", index=False)
    _plot(D, diffs)
    print(f"\n[done] {time.time()-t0:.0f}s")


def _plot(D, diffs):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam; break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].hist(diffs, bins=50, color="#4c78a8", alpha=0.8)
    ax[0].axvline(0.30, color="#e45756", lw=2, label="実測LB差 +0.30")
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].set_title("52井 bootstrap: train per-well誤差での\nUK−kNN pooled RMSE差の分布")
    ax[0].set_xlabel("pooled RMSE 差 (UK−kNN, ft)"); ax[0].legend()
    ax[1].scatter(D.mag_kn, D.mag_uk, s=8, alpha=0.4, color="#1f77b4")
    lim = max(D.mag_uk.quantile(.99), D.mag_kn.quantile(.99))
    ax[1].plot([0, lim], [0, lim], "k--", lw=1)
    ax[1].set_xlim(0, lim); ax[1].set_ylim(0, lim)
    ax[1].set_title("per-well ドリフト振幅 |pred-anchor|\n対角線上=UK が大振幅(unbounded trend)")
    ax[1].set_xlabel("kNN ドリフト振幅 (ft)"); ax[1].set_ylabel("UK ドリフト振幅 (ft)")
    fig.tight_layout(); fig.savefig(HERE / "fig_drift_vs_shrink.png", dpi=120)
    print(f"[plot] {HERE / 'fig_drift_vs_shrink.png'}")


if __name__ == "__main__":
    main()
