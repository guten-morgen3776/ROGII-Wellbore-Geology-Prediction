"""
exp025 追加調査: 「6地層がほぼ同一」なのは **地質の性質** か **データ生成(計測)方法** か。

3つの決定的テスト:
  P1 provenance : 坑井内の地層間スペーシング(b_fg)は、その坑井**自身の typewell**(Geology列の
                  レイヤーケーキ)のスペーシングと一致するか → 一致なら「typewell をワイヤに沿って
                  ドレープした生成物」=アーティファクト。
  P2 rounding   : 坑井内 (form_g - form_f) のばらつきは 0.01ft 格納丸めで説明し切れるか
                  (range が常に ≤0.01ft / 構造R²≈0)→ 坑井内に実地質の差動なし。
  P3 isopach    : 坑井**間**の地層厚は spatial に構造化(本物の isopach)か、相互に逆相関か。

結論(本スクリプトで再現):
  坑井内=アーティファクト(typewell ドレープ+丸め)/ 坑井間=本物の地質(厚みの地域変化)。

使い方: PY=EXP/exp008/.venv/bin/python ; $PY EXP/exp025/exp025_provenance.py
"""
from __future__ import annotations
import glob, os, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / "input"
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def typewell_tops(tw):
    """typewell の Geology 列(TVT 0.5ft刻みラベル)から各地層トップ TVT を境界中点で推定。"""
    g = tw.Geology.astype("string").fillna("").values
    tvt = tw.TVT.values
    order = np.argsort(tvt)
    g, tvt = g[order], tvt[order]
    tops = {}
    for f in FORMS:
        idx = np.where(g == f)[0]
        if len(idx):
            i0 = idx[0]
            tops[f] = 0.5 * (tvt[i0] + tvt[i0 - 1]) if i0 > 0 else tvt[i0]
    return tops


def main():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    rng = np.random.default_rng(42)

    # ---- P1 provenance + P2 rounding(同一ループ) ----
    samp = rng.choice(len(files), 120, replace=False)
    pair_absdiff = []           # |HW厚 - typewell厚| per adjacent pair
    rng_maxminus = []           # 坑井内 (form_g-form_f) の range(max-min)
    within_std = []
    n_p1 = 0
    examples = []
    for i in samp:
        f = files[i]; w = os.path.basename(f).split("__")[0]
        tf = f.replace("__horizontal_well.csv", "__typewell.csv")
        hw = pd.read_csv(f, usecols=FORMS)
        # P2: 隣接ペアの坑井内 range / std
        for k in range(5):
            d = (hw[FORMS[k + 1]] - hw[FORMS[k]]).values
            d = d[np.isfinite(d)]
            if len(d) >= 10:
                rng_maxminus.append(d.max() - d.min())
                within_std.append(d.std())
        if not os.path.exists(tf):
            continue
        tw = pd.read_csv(tf)
        tops = typewell_tops(tw)
        hw_th = {k: abs((hw[FORMS[k + 1]] - hw[FORMS[k]]).mean()) for k in range(5)}
        ds = []
        for k in range(5):
            a, b = FORMS[k], FORMS[k + 1]
            if a in tops and b in tops:
                tw_th = tops[b] - tops[a]
                ds.append(abs(hw_th[k] - tw_th))
        if ds:
            pair_absdiff.extend(ds); n_p1 += 1
            if len(examples) < 3:
                examples.append(f"{w}: HW厚={[round(hw_th[k],2) for k in range(5)]} "
                                f"typewell厚={[round(tops[FORMS[k+1]]-tops[FORMS[k]],2) if FORMS[k] in tops and FORMS[k+1] in tops else None for k in range(5)]}")
    pair_absdiff = np.array(pair_absdiff); rng_maxminus = np.array(rng_maxminus); within_std = np.array(within_std)

    print("=" * 78); print("P1 provenance: 坑井内スペーシング vs その坑井の typewell レイヤーケーキ"); print("=" * 78)
    print(f"  比較坑井 {n_p1} / ペア {len(pair_absdiff)}")
    print(f"  |HW厚 - typewell厚|: median={np.median(pair_absdiff):.3f} ft  mean={pair_absdiff.mean():.3f} ft")
    print(f"  一致率: <0.5ft={np.mean(pair_absdiff<0.5):.3f}  <1ft={np.mean(pair_absdiff<1.0):.3f}  <0.05ft={np.mean(pair_absdiff<0.05):.3f}")
    print(f"  (残差は typewell の 0.5ft ラベル量子化で説明: 理論 std≈0.5/√6≈0.204 ft)")
    for e in examples: print("   例", e)

    print("\n" + "=" * 78); print("P2 rounding: 坑井内 (form_g-form_f) は 0.01ft 丸めだけか"); print("=" * 78)
    print(f"  range(max-min) の最大 = {rng_maxminus.max():.4f} ft / "
          f">0.01ft の割合 = {np.mean(rng_maxminus>0.0101):.4f}  (=0.01格納量子のみ)")
    print(f"  坑井内 std: median={np.median(within_std):.5f} ft  max={within_std.max():.5f} ft "
          f"(理論 2定数丸め std=0.00408 ft)")
    print(f"  → 坑井内に実地質の差動なし(全変動は格納丸め)")

    # ---- P3 isopach: 坑井間の厚み変化と空間構造・相互相関 ----
    rows = []
    for f in files:
        hw = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        r = {"mx": hw.X.median(), "my": hw.Y.median()}
        ok = True
        for k in range(5):
            d = (hw[FORMS[k + 1]] - hw[FORMS[k]]).mean()
            if not np.isfinite(d):
                ok = False
            r[f"t{k}"] = abs(d)
        if ok:
            rows.append(r)
    T = pd.DataFrame(rows)
    names = [f"{FORMS[k]}-{FORMS[k+1]}" for k in range(5)]
    print("\n" + "=" * 78); print("P3 isopach: 坑井間の地層厚 変動・空間構造・相互相関"); print("=" * 78)
    print(f"  使用坑井 {len(T)}")
    for k in range(5):
        v = T[f"t{k}"]
        print(f"  {names[k]:12s} 坑井間: mean={v.mean():7.2f} std={v.std():6.2f} CV={v.std()/v.mean():.3f} "
              f"[{v.min():.1f},{v.max():.1f}]")
    tot = sum(T[f"t{k}"] for k in range(5))
    print(f"  {'TOTAL':12s} 坑井間: mean={tot.mean():7.2f} std={tot.std():6.2f} CV={tot.std()/tot.mean():.3f}")
    # 相互相関(厚み同士)
    M = np.column_stack([T[f"t{k}"].values for k in range(5)])
    C = np.corrcoef(M.T)
    iu = np.triu_indices(5, 1)
    print(f"  区間厚み 相互相関: off-diag 平均={C[iu].mean():+.3f} 最小={C[iu].min():+.3f} "
          f"(負=厚みのトレードオフ=実差動堆積の符号)")
    # 空間構造: 近接ペアと遠方ペアの厚み差(Moran 近似)
    XY = T[["mx", "my"]].values
    t0 = T["t0"].values
    n = len(T); rng2 = np.random.default_rng(0)
    ii = rng2.choice(n, 4000); jj = rng2.choice(n, 4000)
    h = np.hypot(XY[ii, 0] - XY[jj, 0], XY[ii, 1] - XY[jj, 1])
    dt = (t0[ii] - t0[jj]) ** 2
    near = dt[h < 3000].mean(); far = dt[h > 30000].mean()
    print(f"  空間構造({names[0]}): semivar 近接(<3000ft)={near:.1f} vs 遠方(>30000ft)={far:.1f} "
          f"→ 比 {near/far:.2f}(<1=空間相関=本物の isopach)")

    print("\n" + "=" * 78); print("総合: 坑井内=アーティファクト(typewell ドレープ+0.01ft丸め)/ 坑井間=本物の地質"); print("=" * 78)
    out = {"P1_provenance": {"n_wells": n_p1, "median_abs_diff_ft": float(np.median(pair_absdiff)),
                             "frac_within_0_5ft": float(np.mean(pair_absdiff < 0.5))},
           "P2_rounding": {"max_range_ft": float(rng_maxminus.max()),
                           "within_std_median_ft": float(np.median(within_std))},
           "P3_isopach": {"interval_std_ft": {names[k]: float(T[f"t{k}"].std()) for k in range(5)},
                          "total_cv": float(tot.std() / tot.mean()),
                          "thickness_xcorr_offdiag_mean": float(C[iu].mean()),
                          "near_far_semivar_ratio": float(near / far)}}
    (HERE / "provenance_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("[done] provenance_result.json 保存")


if __name__ == "__main__":
    main()
