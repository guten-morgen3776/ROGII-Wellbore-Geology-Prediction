"""exp197 hull-test: 教科書的な外挿検知 = 凸包(convex hull) 内挿/外挿判定 が、
ドナー距離(exp195 軸)を信用ゲートとして超えるか を検証する。

extrap_gate.py の結論: dd(=最近傍ドナー距離)が UK の per-well 外挿破綻を最もよく当て、
one_sided / leverage / krig_var は距離と冗長(偏相関|dd で消える)。唯一試していない
「データ領域の literal な内側(内挿)か外側(外挿)か」= 凸包 membership をここでテストする。

各 (well, holdout条件) で 利用可能ドナー井(ref - 除外集合) の (mx,my) から凸包を作り、
各 eval 点 (Xe,Ye) について
  hull_sd  : 符号付き距離 (<0 内側=内挿, >0 外側=外挿) [ConvexHull.equations, leak-free 幾何]
  hull_out = max(hull_sd, 0)  (0=内側, >0=外側にどれだけ)
  hull_in  = (hull_sd <= 0)   (二値: 内挿/外挿)
を計算する。extrap_gate と同一の 3 holdout(LOO / block 4x4 / directional half)を使用。

(A) hull 検知量が per-well UK 誤差(block/half)を予測するか(dd との偏相関)。
(B) honest well-2-fold で κ を hull ゲート / dd×hull 2D ゲート で学習し LOO/block/half を dd ゲートと比較。
(C) VERDICT: 凸包 membership は距離ゲートを transfer proxy 上で超えるか。
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp117"))
sys.path.insert(0, str(ROOT / "EXP" / "exp196"))
sys.path.insert(0, str(HERE))
import group_uk as guk
import attribution as at
import extrap_gate as eg          # uk_raw / KBINS / NX,NY / fold_of を再利用(main は走らない)

TRAIN = at.TRAIN
KBINS = eg.KBINS
NX, NY = eg.NX, eg.NY
uk_raw = eg.uk_raw
fold_of = eg.fold_of


# ---------------------------------------------------------------- 凸包検知量(leak-free)
def hull_signed_dist(donor_xy, Xe, Ye):
    """利用可能ドナー井 donor_xy(N,2) の凸包に対する各 eval 点の符号付き距離(ft)。
    <0: 内側(内挿, |値|=最近facetまでの距離)  >0: 外側(外挿, =はみ出し距離)。
    ConvexHull.equations は単位法線+offset で normal.x+offset<=0 が内側 ⇒
    facet 全体の最大値がそのまま符号付き距離になる。"""
    Xe = np.asarray(Xe, float); Ye = np.asarray(Ye, float)
    pts = np.asarray(donor_xy, float)
    try:
        hull = ConvexHull(pts)
        eqs = hull.equations                         # (nfacet, 3) = [a, b, offset], |[a,b]|=1
        vals = np.column_stack([Xe, Ye]) @ eqs[:, :2].T + eqs[:, 2][None, :]
        return vals.max(axis=1)                      # 符号付き距離
    except Exception:
        c = pts.mean(0)                              # 退化: 重心距離で外側扱い
        return np.hypot(Xe - c[0], Ye - c[1])


def main():
    t0 = time.time()
    ref, cloud, clouds = guk.build_reference(TRAIN)
    vgm = guk.fit_global_variograms(ref, clouds, verbose=False)
    groups = guk.load_groups(); ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    mx = ref["mx"].to_numpy(); my = ref["my"].to_numpy(); n = len(mx)
    # ----- block(4x4 グリッド) = extrap_gate と同一 -----
    ox = np.argsort(mx); xb = np.empty(n, int); xb[ox] = np.arange(n) * NX // n
    blk = np.empty(n, int)
    for xi in range(NX):
        idx = np.where(xb == xi)[0]; o = idx[np.argsort(my[idx])]
        blk[o] = xi * NY + (np.arange(len(o)) * NY // len(o))
    ref["block"] = blk; w2blk = ref["block"].to_dict()
    idxvals = ref.index.values; MXV = ref["mx"].to_numpy(); MYV = ref["my"].to_numpy()
    print(f"[build] ({time.time()-t0:.0f}s)  UK drift + 凸包検知量(hull_sd) ...", flush=True)

    recs = []
    for i, fp in enumerate(TRAIN):
        w = os.path.basename(fp).split("__")[0]; b = w2blk.get(w, -1)
        df = pd.read_csv(fp).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values; ev = ~kn
        Xe = df.X.values; Ye = df.Y.values
        # directional half(近いが片側だけ) = extrap_gate と同一
        txw, tyw = ref.at[w, "mx"], ref.at[w, "my"]
        ang = np.degrees(np.arctan2(MYV - tyw, MXV - txw)) % 360
        theta = (sum(ord(ch) for ch in w) * 137) % 360
        half = set(idxvals[((ang - theta) % 360) < 180]) | {w}
        for cond, exN in [("LOO", {w}), ("block", set(ref.index[ref.block == b])), ("half", half)]:
            o = uk_raw(df, w, exN, ref, cloud, vgm)
            if o is None:
                continue
            # 同一 df/ev で凸包検知量(uk_raw の dd/R0/drift と行対応)
            oth = ref.drop(index=[x for x in exN if x in ref.index], errors="ignore")
            hsd = hull_signed_dist(np.column_stack([oth.mx.values, oth.my.values]), Xe[ev], Ye[ev])
            o.update(well=w, cond=cond, fold=fold_of(w),
                     hull_sd=hsd, hull_out=np.maximum(hsd, 0.0),
                     hull_in=(hsd <= 0).astype(float),
                     hull_frac=float(np.mean(hsd > 0)))   # per-well 外挿点割合(最良の独立信号)
            recs.append(o)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(TRAIN)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[cache] {len(recs)} records ({time.time()-t0:.0f}s)")

    # ================= (A) 予測力: hull vs dd ==================
    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    def pcorr(a, b, ctrl):
        ra = a - np.polyval(np.polyfit(ctrl, a, 1), ctrl)
        rb = b - np.polyval(np.polyfit(ctrl, b, 1), ctrl)
        return corr(ra, rb)

    # per-well 検知量: hull は複数の集約を試す
    def well_det(cr):
        return {
            "dd":            np.array([np.mean(r["dd"]) for r in cr]),
            "hull_out(mean)":np.array([np.mean(r["hull_out"]) for r in cr]),
            "hull_frac_out": np.array([np.mean(r["hull_sd"] > 0) for r in cr]),
            "hull_sd(mean)": np.array([np.mean(r["hull_sd"]) for r in cr]),
        }

    detA = {}
    for cond in ["block", "half"]:
        cr = [r for r in recs if r["cond"] == cond]
        werr = np.array([np.sqrt(np.mean((r["drift"] - r["R0"]) ** 2)) for r in cr])
        wd = well_det(cr); detA[cond] = (werr, wd)
        tag = "block(遠+片側=test相似)" if cond == "block" else "half(近いが片側だけ)"
        print(f"\n[A] {tag} holdout: per-well UK誤差 の予測力(corr) / dd 統制の偏相関")
        for a, v in wd.items():
            pc = "" if a == "dd" else f"   偏相関|dd={pcorr(v, werr, wd['dd']):+.3f}"
            cd = "" if a == "dd" else f"   (corr with dd={corr(v, wd['dd']):+.3f})"
            print(f"  {a:16s} corr={corr(v, werr):+.3f}{pc}{cd}")

    # ================= (B) κ ゲート(honest well-2-fold) ==================
    def qedges(axis, nb):
        allv = np.concatenate([r[axis] for r in recs])
        e = np.quantile(allv, np.linspace(0, 1, nb + 1)); e[0] = -1e18; e[-1] = 1e18
        return e

    def eval_gate(bin_of, nb, label):
        kap = {}
        for test in (0, 1):
            A = np.zeros((nb, nb)); y = np.zeros(nb)
            for r in recs:
                if r["fold"] == test:
                    continue
                incr = np.diff(r["drift"], prepend=0.0); bi = bin_of(r)
                G = np.column_stack([np.cumsum(np.where(bi == k, incr, 0.0)) for k in range(nb)])
                A += G.T @ G; y += G.T @ r["R0"]
            kap[test] = np.linalg.solve(A + 1e-6 * np.eye(nb), y)
        err = defaultdict(list)
        for r in recs:
            incr = np.diff(r["drift"], prepend=0.0); bi = bin_of(r)
            G = np.column_stack([np.cumsum(np.where(bi == k, incr, 0.0)) for k in range(nb)])
            err[r["cond"]].append(G @ kap[r["fold"]] - r["R0"])
        rL = float(np.sqrt(np.mean(np.concatenate(err["LOO"]) ** 2)))
        rB = float(np.sqrt(np.mean(np.concatenate(err["block"]) ** 2)))
        rH = float(np.sqrt(np.mean(np.concatenate(err["half"]) ** 2)))
        print(f"  {label:34s} LOO(内挿)={rL:.4f}  block(外挿)={rB:.4f}  half(片側)={rH:.4f}")
        return rL, rB, rH

    print("\n[B] κ ゲート比較(honest well-2-fold)")
    dd5 = qedges("dd", 5); hs5 = qedges("hull_sd", 5)
    res = {}
    # --- 距離ゲート(比較基準) ---
    res["dd (exp195 KBINS)"] = eval_gate(lambda r: np.digitize(r["dd"], KBINS[1:-1]), 5,
                                         "κ(dd, exp195固定bins)")
    res["dd (5-quantile)"]   = eval_gate(lambda r: np.digitize(r["dd"], dd5[1:-1]), 5,
                                         "κ(dd, 5分位)")
    # --- 凸包ゲート ---
    res["hull (in/out 2bin)"] = eval_gate(lambda r: (r["hull_sd"] > 0).astype(int), 2,
                                          "κ(hull inside/outside 二値)")
    res["hull_sd (5-quant)"]  = eval_gate(lambda r: np.digitize(r["hull_sd"], hs5[1:-1]), 5,
                                          "κ(hull_sd, 5分位)")
    # --- 2D: dd × hull ---
    dd3 = qedges("dd", 3); hs3 = qedges("hull_sd", 3)
    res["dd × hull (2D 9bin)"] = eval_gate(
        lambda r: np.digitize(r["dd"], dd3[1:-1]) * 3 + np.digitize(r["hull_sd"], hs3[1:-1]), 9,
        "κ(dd × hull_sd) 2D 3x3")
    res["dd × in/out (2D 6bin)"] = eval_gate(
        lambda r: np.digitize(r["dd"], dd3[1:-1]) * 2 + (r["hull_sd"] > 0).astype(int), 6,
        "κ(dd × inside/outside) 2D 3x2")
    # --- hull_frac_out(per-well 外挿点割合 = 偏相関|dd 最大の独立信号)を明示ゲート化 ---
    fr = np.array([r["hull_frac"] for r in recs]); fr5 = np.quantile(fr, np.linspace(0, 1, 6))
    fr5[0] = -1e18; fr5[-1] = 1e18
    res["hull_frac_out (5-q)"] = eval_gate(
        lambda r: np.full(len(r["drift"]), np.digitize(r["hull_frac"], fr5[1:-1])), 5,
        "κ(hull_frac_out, per-well 5分位)")
    fr3 = np.quantile(fr, np.linspace(0, 1, 4)); fr3[0] = -1e18; fr3[-1] = 1e18
    res["dd × frac_out (2D 9bin)"] = eval_gate(
        lambda r: np.digitize(r["dd"], dd3[1:-1]) * 3
                  + np.full(len(r["drift"]), np.digitize(r["hull_frac"], fr3[1:-1])), 9,
        "κ(dd × hull_frac_out) 2D 3x3")

    print("\n  参考(extrap_gate 実測): dd ゲート→ block14.07±/LOO9.52 付近, "
          "one_sided/leverage/krig_var は dd を超えず")
    print("  実測LB: exp117 UK 11.52 / exp197 11.37 / exp195(dd κ) 10.79 / persist 15.88")

    # ================= (C) VERDICT ==================
    dd_ref = res["dd (exp195 KBINS)"]
    print("\n[C] VERDICT (transfer proxy = block/half の pooled RMSE, 小さいほど良い)")
    print(f"  dd ゲート基準:  block={dd_ref[1]:.4f}  half={dd_ref[2]:.4f}  LOO={dd_ref[0]:.4f}")
    best_hull = min(["hull (in/out 2bin)", "hull_sd (5-quant)"], key=lambda k: res[k][1])
    bh = res[best_hull]
    d2 = res["dd × hull (2D 9bin)"]
    verdict_block = "hull が勝つ" if bh[1] < dd_ref[1] - 1e-3 else ("同等" if abs(bh[1]-dd_ref[1]) <= 1e-3 else "dd が勝つ")
    verdict_2d = "2D が勝つ" if d2[1] < dd_ref[1] - 1e-3 else ("同等" if abs(d2[1]-dd_ref[1]) <= 1e-3 else "追加利得なし")
    print(f"  最良 hull 単独({best_hull}): block={bh[1]:.4f} → dd比 {bh[1]-dd_ref[1]:+.4f}  [{verdict_block}]")
    print(f"  dd × hull 2D:            block={d2[1]:.4f} → dd比 {d2[1]-dd_ref[1]:+.4f}  [{verdict_2d}]")

    _plot(detA, res)
    print(f"[done] {time.time()-t0:.0f}s")


def _plot(detA, res):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for fam in ["Hiragino Sans", "AppleGothic", "Arial Unicode MS"]:
        try:
            matplotlib.rcParams["font.family"] = fam; break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    werr, wd = detA["block"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
    ax[0].scatter(wd["dd"] / wd["dd"].std(), werr, s=14, alpha=0.5, color="#4c78a8",
                  label=f"dd(標準化) r={np.corrcoef(wd['dd'],werr)[0,1]:.2f}")
    ax[0].scatter(wd["hull_out(mean)"] / (wd["hull_out(mean)"].std() + 1e-9), werr, s=14, alpha=0.5,
                  color="#e45756", label=f"hull_out(標準化) r={np.corrcoef(wd['hull_out(mean)'],werr)[0,1]:.2f}")
    ax[0].set_xlabel("検知量(標準化)"); ax[0].set_ylabel("block per-well UK誤差(ft)")
    ax[0].set_title("凸包外挿量 vs 距離: どちらが UK 破綻を当てるか"); ax[0].legend()
    names = list(res.keys()); L = [res[k][0] for k in names]; B = [res[k][1] for k in names]
    x = np.arange(len(names)); w = 0.36
    ax[1].bar(x - w / 2, L, w, label="LOO(内挿)", color="#4c78a8")
    ax[1].bar(x + w / 2, B, w, label="block(外挿=test相似)", color="#e45756")
    ax[1].axhline(res["dd (exp195 KBINS)"][1], color="#e45756", ls="--", lw=1)
    ax[1].axhline(res["dd (exp195 KBINS)"][0], color="#4c78a8", ls="--", lw=1)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=25, fontsize=8, ha="right")
    ax[1].set_ylabel("pooled RMSE (ft)"); ax[1].legend(fontsize=8)
    ax[1].set_title("κ ゲート軸: 凸包 membership は距離を超えるか(点線=dd)")
    fig.tight_layout(); fig.savefig(HERE / "fig_hull.png", dpi=120)
    print(f"[plot] {HERE / 'fig_hull.png'}")


if __name__ == "__main__":
    main()
