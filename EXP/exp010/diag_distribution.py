"""
exp010 — train 空間分布の構造診断 / 仮説①(飛地・外れ)vs ②(範囲内クラスタ)の切り分け

背景
----
exp004(offset spatial, K=3 点群平面)は local CV(773坑井 pooled)= 12.29 に対し
public LB(≈52坑井)= 14.419 と +2.13 悪化した。一方:
  - flat persistence は CV 15.91 ≈ LB 15.88(差 0.03)= **完全転移**
  - 公開NB(GR主体)は CV 10.40 → LB 9.8(LB の方が良い)

重要な制約: ローカルの test/ 3坑井は train と完全同一の「提出形式サンプル」であり、
隠れ test(200坑井 / public 52)の座標は **直接観測できない**。よって本診断は
「train の空間構造」+「スコア挙動」+「exp004 の手法構造」からの **推論** を行う。

切り分けたい 2 仮説(ともに train と test の (X,Y,Z) 分布が異なる、が機序が違う):
  ① test が train 分布から少し外れた「飛地/エッジ」にある
     → K 近傍オフセット井が **片側に偏る**(one-sided)→ 平面が外挿になり
       drift 予測がバイアス/不安定 → 空間手法の利得が目減り。
  ② test が train の範囲内だが「一部の地域に偏って」分布
     → 内部に密に囲まれる(surrounded)なら近傍は全方位 → 内挿 → 平面は健全
       → 空間手法は CV 同等に効くはず(ギャップを説明しない)。

判別ロジック
------------
flat が完全転移する = test の固有難度(TVT wander)は train と同等 ⇒ ギャップは
「test が地質的に難しい」ではなく **空間手法に固有**。空間手法が劣化する機序は
(a) 近傍が遠い/疎(距離) と (b) 近傍が片側に偏る(方向=エッジ/外挿)の 2 つ。

そこで train の各坑井について:
  - nbr_dist     : K 近傍までの平均距離(=疎さ。exp005 の指標)
  - onesided(R)  : K 近傍の方位ベクトル合成長 ∈[0,1]。1=全部同方向(エッジ/外側)、
                   0=全方位に囲まれる(内部)。← (b) エッジ性の代理
  - max_gap      : K 近傍方位の最大角度ギャップ(deg)。大=片側が空く
  - hull_ext     : 他坑井の凸包の外側か(true=外縁/飛地的)
  - maha         : 重心からの Mahalanobis 距離
を計算し、LOO の spatial / flat の per-well RMSE を **これらで層別**する。

期待される判別:
  仮説① が主因なら、onesided / hull_ext が高い層で **spatial だけ**が悪化し
  (flat は location 非依存でほぼ一定)、その層が LB の signature(spatial≈14.4,
  flat≈15.9)を再現する。距離(nbr_dist)よりも方向(onesided)が効くなら「エッジ外挿」。
  仮説② が主因なら、内部の密クラスタ(onesided 低・nbr_dist 低)で LB を再現できる
  はずだが、内部層は spatial が良い(~11-12)ので 14.4 を再現できない。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp010/diag_distribution.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree

# exp004 の実装を再利用
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp004"))
import exp004_offset_spatial as E  # noqa: E402

TRAIN_FILES = sorted(glob.glob(str(E.INPUT / "train" / "*__horizontal_well.csv")))
KDIR = 8  # 方向性(onesided/max_gap)を測る近傍数(平面 K=3 より広く局所被覆を見る)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def main():
    print(f"[exp010] reference 構築 ({len(TRAIN_FILES)} train 坑井) ...", flush=True)
    REF, CLOUD = E.build_reference(TRAIN_FILES)

    # --- 各坑井の median(X,Y), Z, eval-zone の spatial/flat sse を集める ----------
    print("[exp010] per-well 予測と統計を計算中 ...", flush=True)
    rows = []
    for f in TRAIN_FILES:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"]).dropna(
            subset=["TVT", "Z", "X", "Y"]
        )
        out = E.predict_well(df, w, REF, CLOUD)
        if out is None:
            continue
        pred, anchor, kn = out
        ev = ~kn
        if ev.sum() == 0:
            continue
        true = df.TVT.values[ev]
        sp = pred[ev]
        n = int(true.size)
        rows.append({
            "w": w,
            "mx": float(df.X.median()),
            "my": float(df.Y.median()),
            "mz": float(df.Z.median()),
            "n_eval": n,
            "sse_sp": float(np.sum((sp - true) ** 2)),
            "sse_fl": float(np.sum((anchor - true) ** 2)),
            "rmse_sp": rmse(sp, true),
            "rmse_fl": rmse(np.full(n, anchor), true),
            "abs_drift": float(np.mean(np.abs(sp - anchor))),
        })
    T = pd.DataFrame(rows).reset_index(drop=True)
    N = len(T)
    P = T[["mx", "my"]].values

    pooled = lambda d: float(np.sqrt(d.sse_sp.sum() / d.n_eval.sum()))
    pooled_fl = lambda d: float(np.sqrt(d.sse_fl.sum() / d.n_eval.sum()))
    print(f"[exp010] 全{N}坑井  spatial pooled={pooled(T):.3f}  flat pooled={pooled_fl(T):.3f}\n", flush=True)

    # --- 近傍構造(距離・方向性)----------------------------------------------
    tree = cKDTree(P)
    dist, idx = tree.query(P, k=KDIR + 1)  # 列0は self
    nbr_dist3 = dist[:, 1:4].mean(axis=1)  # exp004 と同じ K=3 距離
    onesided = np.empty(N)
    max_gap = np.empty(N)
    for i in range(N):
        nb = idx[i, 1:]                      # KDIR 個
        v = P[nb] - P[i]
        ang = np.arctan2(v[:, 1], v[:, 0])
        u = np.c_[np.cos(ang), np.sin(ang)]
        onesided[i] = np.hypot(u[:, 0].mean(), u[:, 1].mean())  # 合成長 R∈[0,1]
        a = np.sort(ang)
        gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
        max_gap[i] = np.degrees(gaps.max())
    T["nbr_dist"] = nbr_dist3
    T["onesided"] = onesided
    T["max_gap"] = max_gap

    # 凸包の外縁か(他坑井の凸包の頂点 = 外側に位置)
    hull = ConvexHull(P)
    hull_v = np.zeros(N, bool)
    hull_v[hull.vertices] = True
    T["hull_ext"] = hull_v

    # 重心からの Mahalanobis 距離
    mu = P.mean(0)
    cov = np.cov(P.T)
    ci = np.linalg.inv(cov)
    d = P - mu
    T["maha"] = np.sqrt(np.einsum("ij,jk,ik->i", d, ci, d))

    # --- 相関(Spearman): 各指標 vs spatial誤差 / spatial不利(sp-fl)--------------
    from scipy.stats import spearmanr
    T["adv"] = T["rmse_sp"] - T["rmse_fl"]  # 正=spatialが不利
    print("=== Spearman 相関(per-well, n={}) ===".format(N))
    print(f"{'metric':>10} | {'vs rmse_sp':>11} | {'vs (sp-fl)不利':>14}")
    for m in ["nbr_dist", "onesided", "max_gap", "maha"]:
        r1 = spearmanr(T[m], T["rmse_sp"]).correlation
        r2 = spearmanr(T[m], T["adv"]).correlation
        print(f"{m:>10} | {r1:>11.3f} | {r2:>14.3f}")
    print()

    # --- 層別 pooled(各指標の四分位 + 上位decile)--------------------------------
    def stratify(col, label, ascending=True):
        print(f"=== {label} で層別した pooled RMSE ===")
        q = T[col].quantile([0, .25, .5, .75, .9, 1.0]).values
        edges = [(q[0], q[1], "Q1(内側/近)"), (q[1], q[2], "Q2"), (q[2], q[3], "Q3"),
                 (q[3], q[4], "Q4下"), (q[4], q[5], "上位decile(外側/遠)")]
        print(f"{'bin':>20} {'n':>5} {'spatial':>8} {'flat':>8} {'sp-fl':>7} {'nbr_d':>7} {'onesid':>7}")
        for lo, hi, name in edges:
            if name.startswith("上位"):
                sub = T[T[col] >= lo]
            else:
                sub = T[(T[col] >= lo) & (T[col] < hi)]
            if len(sub) == 0:
                continue
            print(f"{name:>20} {len(sub):>5} {pooled(sub):>8.3f} {pooled_fl(sub):>8.3f} "
                  f"{pooled(sub)-pooled_fl(sub):>7.3f} {sub.nbr_dist.mean():>7.0f} {sub.onesided.mean():>7.2f}")
        print()

    stratify("onesided", "onesided R(方向の片側偏り=エッジ性)")
    stratify("nbr_dist", "nbr_dist(疎さ=距離)")
    stratify("maha", "Mahalanobis(重心からの遠さ)")

    print("=== 凸包 外縁 vs 内部 ===")
    for name, sub in [("凸包頂点(最外縁)", T[T.hull_ext]), ("内部", T[~T.hull_ext])]:
        print(f"{name:>14} n={len(sub):>4}  spatial={pooled(sub):.3f}  flat={pooled_fl(sub):.3f}  "
              f"sp-fl={pooled(sub)-pooled_fl(sub):+.3f}  nbr_d={sub.nbr_dist.mean():.0f}  onesid={sub.onesided.mean():.2f}")
    print()

    # --- 距離と方向の交絡を分離: nbr_dist 中央値で2分 × onesided 中央値で2分 -----
    print("=== 距離×方向 の 2x2(spatial pooled / flat pooled / n)===")
    md, mo = T.nbr_dist.median(), T.onesided.median()
    print(f"  (nbr_dist 中央={md:.0f}, onesided 中央={mo:.2f})")
    print(f"{'':>14}{'onesided 低(囲まれ)':>22}{'onesided 高(片側)':>22}")
    for dl, dname in [(True, "近(密)"), (False, "遠(疎)")]:
        cells = []
        for ol in [True, False]:
            sub = T[((T.nbr_dist < md) == dl) & ((T.onesided < mo) == ol)]
            cells.append(f"sp{pooled(sub):.2f}/fl{pooled_fl(sub):.2f}/n{len(sub)}")
        print(f"{'dist '+dname:>14}{cells[0]:>22}{cells[1]:>22}")
    print()

    # --- LB signature(spatial≈14.4, flat≈15.9)を再現する層はどれか --------------
    print("=== LB signature 再現(目標: spatial≈14.4 かつ flat≈15.9)===")
    LB_SP, LB_FL = 14.419, 15.883
    cand = []
    for col in ["onesided", "nbr_dist", "maha"]:
        thr = T[col].quantile(0.75)
        sub = T[T[col] >= thr]
        cand.append((f"{col}≥Q3", sub))
    cand.append(("hull外縁", T[T.hull_ext]))
    cand.append(("onesided上位decile", T[T.onesided >= T.onesided.quantile(0.9)]))
    print(f"{'層':>22} {'n':>4} {'spatial':>8} {'flat':>8} {'|Δsp|':>7} {'|Δfl|':>7}")
    for name, sub in cand:
        sp, fl = pooled(sub), pooled_fl(sub)
        print(f"{name:>22} {len(sub):>4} {sp:>8.3f} {fl:>8.3f} {abs(sp-LB_SP):>7.2f} {abs(fl-LB_FL):>7.2f}")
    print()

    # --- ★固有難度を一定にした層別: flat が「正常」な坑井だけで spatial を比較 ------
    # LB は flat≈15.9(正常)なのに spatial だけ 14.4 に悪化 = 「固有難度は普通だが
    # 空間手法が効かない」signature。train で flat を中央帯に固定し、内部 vs エッジで
    # spatial がどれだけ違うかを見れば、①(位置が効く)か②(位置は無関係)か判る。
    flo, fhi = T.rmse_fl.quantile([0.25, 0.75]).values
    Tn = T[(T.rmse_fl >= flo) & (T.rmse_fl <= fhi)]  # flat が中央帯 = 固有難度ふつう
    print("=== ★固有難度を一定化(flat RMSE が中央帯 [{:.1f},{:.1f}] の {} 坑井)===".format(flo, fhi, len(Tn)))
    print("   (この層は flat pooled が train 平均並み = LB の flat≈15.9 に対応する母集団)")
    print(f"   全体: spatial={pooled(Tn):.3f}  flat={pooled_fl(Tn):.3f}")
    mo = T.onesided.median()
    md = T.nbr_dist.median()
    grp = {
        "内部(囲まれ&近)": Tn[(Tn.onesided < mo) & (Tn.nbr_dist < md)],
        "エッジ(片側 or 遠)": Tn[(Tn.onesided >= mo) | (Tn.nbr_dist >= md)],
        "  └ 片側 high": Tn[Tn.onesided >= T.onesided.quantile(0.75)],
        "  └ 遠 high": Tn[Tn.nbr_dist >= T.nbr_dist.quantile(0.75)],
        "  └ 片側&遠(飛地的)": Tn[(Tn.onesided >= mo) & (Tn.nbr_dist >= md)],
    }
    print(f"{'層(flat正常に限定)':>22} {'n':>4} {'spatial':>8} {'flat':>8} {'sp-fl(利得)':>11}")
    for name, sub in grp.items():
        if len(sub) == 0:
            continue
        print(f"{name:>22} {len(sub):>4} {pooled(sub):>8.3f} {pooled_fl(sub):>8.3f} {pooled(sub)-pooled_fl(sub):>11.3f}")
    print("   → flat を正常に固定しても エッジ/飛地 で spatial が悪化するなら、ギャップの主因は")
    print("     『固有難度』ではなく『空間配置(エッジ外挿)』= 仮説① の機序。\n")

    # --- ASCII 密度マップ(train の X,Y 占有)+ 外縁/片側坑井の位置 ----------------
    print("=== train (X,Y) 占有マップ(36x18, 数字=坑井数, '#'=10+) ===")
    gx, gy = 36, 18
    xr, yr = np.ptp(P[:, 0]), np.ptp(P[:, 1])
    xs = (P[:, 0] - P[:, 0].min()) / (xr + 1e-9)
    ys = (P[:, 1] - P[:, 1].min()) / (yr + 1e-9)
    ix = np.clip((xs * (gx - 1)).astype(int), 0, gx - 1)
    iy = np.clip((ys * (gy - 1)).astype(int), 0, gy - 1)
    grid = np.zeros((gy, gx), int)
    for a, b in zip(iy, ix):
        grid[a, b] += 1
    for r in range(gy - 1, -1, -1):
        line = "".join("." if v == 0 else ("#" if v >= 10 else str(v)) for v in grid[r])
        print("  " + line)
    print(f"  X range: {P[:,0].min():.0f} .. {P[:,0].max():.0f}  ({xr:.0f} ft)")
    print(f"  Y range: {P[:,1].min():.0f} .. {P[:,1].max():.0f}  ({yr:.0f} ft)")
    print(f"  Z range: {T.mz.min():.0f} .. {T.mz.max():.0f}  (median {T.mz.median():.0f} ft)")
    print(f"  hull 面積≈{hull.volume:.3e} ft^2  / 坑井密度≈{N/hull.volume*1e6:.2f} per Mft^2")
    print()
    print("[note] 隠れ test の座標は不明。上記は train 自身の LOO を空間構造で層別したもの。")
    print("       仮説①(エッジ外挿)/②(内部クラスタ)のどちらが LB を再現するかで判別する。")


if __name__ == "__main__":
    main()
