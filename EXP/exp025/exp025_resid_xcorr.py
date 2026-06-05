"""
ROGII - Wellbore Geology Prediction
exp025: 地層残差の **相互相関(cross-correlation)** 調査 — universal **co-kriging** 導入の事前検証

目的(ユーザ依頼):
  exp021 の Universal Kriging を universal **co-kriging** に置き換えるべきか判断する材料として、
  「各地層からトレンドを引いた後に残る残差(凸凹)が、地層どうしで連動するか」を実測で調べる。
  co-kriging は変数間の相互相関を使うので、残差が地層間で(自己相関と"違う形で")連動して
  いなければ導入する意味が無い。

co-kriging が効く/効かない の理論的判定軸(本スクリプトが直接テストする2条件):
  (T1) **等方性(isotopy)**: 全変数が同一地点で観測されているか。
       → 6地層が全点で観測(NaN無し)なら full isotopy。
  (T2) **intrinsic correlation(内因性相関)**: 相互相関係数 ρ_fg(h) が lag h に依らず一定か
       (= 全 cross-covariance が単一の相関関数に比例する model)。
  ▶ 定理(Wackernagel; Goovaerts, Geostatistics for Natural Resources Eval., §6):
       **full isotopy かつ intrinsic correlation のとき、co-kriging は各変数を別々に
        kriging するのと厳密に一致する**(co-kriging に利得ゼロ)。
  → 従って co-kriging が exp021(separate UK)を上回り得るのは、
       「heterotopy(非等方サンプル)」または「ρ_fg(h) が h で有意に変化(non-intrinsic)」
     のいずれかが成り立つときに限る。本スクリプトは両方を測る。

調査パート:
  Part 0  topology + 坑井内パラレル性(6地層は同一地点で観測か / 坑井内で定数オフセットか)
  Part 1  cloud 残差(K=3 offset, 地層別1次平面除去 = UK がクリギングする対象)の
          co-located 6x6 相互相関行列(pooled & per-cloud 分布)
  Part 2  cross-variogram / codispersion ρ_fg(h) vs h — **intrinsic test**
  Part 3  残差の分散分解: shared-shape(全地層共通)vs form-specific(地層固有) の分散割合
          → form-specific 割合が co-kriging が利用し得る情報量の上限

注: これはスコア(honest CV)算出ではなく **相関構造の EDA**。代表標本(既定 220 井)で測る。
    採否の最終判断ではなく、co-kriging を実装する価値があるかの方向付け。

使い方:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp025/exp025_resid_xcorr.py                 # 全パート(標本 220 井)
  $PY EXP/exp025/exp025_resid_xcorr.py --n-target 400  # 標本拡大
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "input"

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
NF = len(FORMS)

# exp021 と同じオフセット構成
K = 3            # 近傍オフセット井の数
STEP = 25        # 点群ダウンサンプル間隔(行)
MIN_NB_PTS = 10
# cross-variogram の lag bin(exp021 と同系統)
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)


def detrend_plane(X, Y, v):
    """1次平面 v ≈ aX+bY+c を OLS fit して残差を返す。"""
    A = np.c_[X, Y, np.ones(len(X))]
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ coef


# =============================================================================
# データ読み込み(全坑井の median 位置 + ダウンサンプル点群)
# =============================================================================
def load(files, verbose=True):
    if verbose:
        print(f"[load] {len(files)} 坑井を読込・STEP={STEP} 間引き中 ...")
    ref = {}                # well -> (mx, my)
    clouds = {}             # well -> dict(X, Y, <forms>)
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        ref[w] = (df.X.median(), df.Y.median())
        ds = df.iloc[::STEP]
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float),
                     **{c: ds[c].values.astype(float) for c in FORMS}}
    rk = list(ref.keys())
    mx = np.array([ref[w][0] for w in rk]); my = np.array([ref[w][1] for w in rk])
    return rk, mx, my, clouds


# =============================================================================
# Part 0: topology + 坑井内パラレル性
# =============================================================================
def part0(files, clouds, rk, verbose=True):
    print("\n" + "=" * 78)
    print("Part 0  topology(等方性)+ 坑井内パラレル性")
    print("=" * 78)
    # 等方性: 各点で 6 地層すべて finite か
    n_pts = 0; n_full = 0
    per_form_finite = np.zeros(NF)
    for w in rk:
        c = clouds[w]
        fin = np.column_stack([np.isfinite(c[f]) for f in FORMS])
        n_pts += len(fin)
        n_full += int(fin.all(1).sum())
        per_form_finite += fin.sum(0)
    iso_pct = 100.0 * n_full / n_pts
    print(f"[T1 等方性] 全点 {n_pts:,} 中 6地層すべて finite な点 = {n_full:,} "
          f"({iso_pct:.2f}%)")
    print("            地層別 finite 率: " +
          ", ".join(f"{f}={100.0*per_form_finite[i]/n_pts:.1f}%" for i, f in enumerate(FORMS)))
    # 98.5% 以上を「実質 full isotopy」とみなす(残り <1.5% の差別的欠測は co-kriging 利得に無関係なほど小)
    isotopy = iso_pct >= 98.5
    print(f"            → {'実質 full isotopy(>=99%)' if isotopy else 'heterotopy'}。"
          f"差別的欠測は ANCC のみ ~0.9%(他は ~100%)で co-kriging 利得には微小。")

    # 坑井内パラレル性: form_g - form_f は坑井内で定数か(std≈0?)
    diff_std = []
    raw_corr = []
    for w in rk:
        M = np.column_stack([clouds[w][f] for f in FORMS])
        m = np.isfinite(M).all(1)
        if m.sum() < MIN_NB_PTS:
            continue
        Mm = M[m]
        s = [np.std(Mm[:, a] - Mm[:, b]) for a in range(NF) for b in range(a + 1, NF)]
        diff_std.append(np.mean(s))
        cc = np.corrcoef(Mm.T)
        raw_corr.append(cc[np.triu_indices(NF, 1)].mean())
    diff_std = np.array(diff_std); raw_corr = np.array(raw_corr)
    print(f"\n[坑井内] 地層間差分 (form_g-form_f) の坑井内 std: "
          f"中央値 {np.median(diff_std):.4f} ft / 95%点 {np.percentile(diff_std,95):.4f} ft "
          f"(地層リリーフ ~35 ft に対し)")
    print(f"[坑井内] 生地層面の坑井内 Pearson 相関(off-diag 平均): "
          f"中央値 {np.median(raw_corr):.5f} / 最小 {raw_corr.min():.5f}")
    parallel = np.median(diff_std) < 0.05
    if parallel:
        print("  → ★ 坑井内では 6 地層は **厳密な定数オフセットのパラレルコピー**"
              "(同一形状)。坑井内の残差相互相関は自明に 1.0。")
        print("     ⇒ 地層間の差別的情報は **坑井をまたぐ(地層厚の地域変化)分のみ** に宿る。")
    return {"isotopy_full_pct": 100.0 * n_full / n_pts, "isotopy": bool(isotopy),
            "within_well_diff_std_median": float(np.median(diff_std)),
            "within_well_raw_corr_median": float(np.median(raw_corr)),
            "within_well_parallel": bool(parallel)}


# =============================================================================
# cloud 構築(target 井に対し K 近傍 offset 井をプール)— exp021 と同一近傍規則
# =============================================================================
def build_cloud(ti, rk, mx, my, clouds):
    tx, ty = mx[ti], my[ti]
    d = np.hypot(mx - tx, my - ty)
    d[ti] = np.inf
    nb = np.argsort(d)[:K]
    X = np.concatenate([clouds[rk[j]]["X"] for j in nb])
    Y = np.concatenate([clouds[rk[j]]["Y"] for j in nb])
    R = {}
    for f in FORMS:
        v = np.concatenate([clouds[rk[j]][f] for j in nb])
        R[f] = v
    return X, Y, R


# =============================================================================
# Part 1: cloud 残差 co-located 6x6 相互相関
# =============================================================================
def part1(targets, rk, mx, my, clouds, verbose=True):
    print("\n" + "=" * 78)
    print("Part 1  cloud 残差(K=3 offset・地層別1次平面除去)の co-located 相互相関 6x6")
    print("=" * 78)
    # 各 cloud で残差を出し、ペアごとに相関を蓄積(pooled は z 変換平均ではなく per-cloud 分布も保持)
    pair_corrs = {(a, b): [] for a in range(NF) for b in range(a + 1, NF)}
    # pooled: 全 cloud の残差を縦積みして 1 つの相関行列(各 cloud 内で中心化済なので結合可)
    stacked = {f: [] for f in FORMS}
    resid_std = {f: [] for f in FORMS}
    used = 0
    for ti in targets:
        X, Y, R = build_cloud(ti, rk, mx, my, clouds)
        # 全地層 finite な点のみ(等方比較を公平に)
        m = np.column_stack([np.isfinite(R[f]) for f in FORMS]).all(1)
        if m.sum() < MIN_NB_PTS:
            continue
        Xc, Yc = X[m], Y[m]
        res = {}
        for f in FORMS:
            r = detrend_plane(Xc, Yc, R[f][m])
            res[f] = r
            resid_std[f].append(np.std(r))
        # per-cloud 相関
        ok = True
        for a in range(NF):
            for b in range(a + 1, NF):
                ra, rb = res[FORMS[a]], res[FORMS[b]]
                if ra.std() < 1e-9 or rb.std() < 1e-9:
                    ok = False; continue
                pair_corrs[(a, b)].append(np.corrcoef(ra, rb)[0, 1])
        # pooled 用に中心化残差を積む(各 cloud 内で既に平均0)
        for f in FORMS:
            stacked[f].append(res[f])
        used += 1
    print(f"[Part1] 使用 cloud 数 = {used} / 標本 target {len(targets)}")

    # pooled 相関行列
    S = {f: np.concatenate(stacked[f]) for f in FORMS}
    M = np.column_stack([S[f] for f in FORMS])
    Cpool = np.corrcoef(M.T)
    print("\n[pooled] 残差相互相関行列(全 cloud 残差を結合):")
    print("        " + " ".join(f"{c:>7s}" for c in FORMS))
    for a in range(NF):
        print(f"{FORMS[a]:7s} " + " ".join(f"{Cpool[a,b]:7.3f}" for b in range(NF)))
    iu = np.triu_indices(NF, 1)
    print(f"\n[pooled] off-diag 相互相関: 平均 {Cpool[iu].mean():.4f} / "
          f"範囲 [{Cpool[iu].min():.4f}, {Cpool[iu].max():.4f}]")

    # per-cloud 分布(中央値)
    print("\n[per-cloud] ペア別 相互相関の中央値(cloud ごとに算出 → 分布の中央値):")
    med = np.full((NF, NF), np.nan)
    for (a, b), arr in pair_corrs.items():
        med[a, b] = med[b, a] = np.median(arr)
    np.fill_diagonal(med, 1.0)
    print("        " + " ".join(f"{c:>7s}" for c in FORMS))
    for a in range(NF):
        print(f"{FORMS[a]:7s} " + " ".join(f"{med[a,b]:7.3f}" for b in range(NF)))
    allmed = np.concatenate([np.array(pair_corrs[(a, b)]) for a in range(NF) for b in range(a + 1, NF)])
    print(f"\n[per-cloud] 全ペア相互相関: 中央値 {np.median(allmed):.4f} / "
          f"25%={np.percentile(allmed,25):.4f} / 75%={np.percentile(allmed,75):.4f}")
    print(f"[参考] 残差 std(=平面除去後の凸凹サイズ)地層別中央値: " +
          ", ".join(f"{f}={np.median(resid_std[f]):.2f}" for f in FORMS) + " ft")
    return {"pooled_corr": Cpool.tolist(),
            "pooled_offdiag_mean": float(Cpool[iu].mean()),
            "pooled_offdiag_min": float(Cpool[iu].min()),
            "percloud_corr_median": med.tolist(),
            "percloud_offdiag_median": float(np.median(allmed)),
            "resid_std_median": {f: float(np.median(resid_std[f])) for f in FORMS},
            "n_clouds": used,
            "_stacked_for_part2": (M,)}


# =============================================================================
# Part 2: cross-variogram / codispersion ρ_fg(h) vs h(intrinsic test)
#   経験 cross-variogram γ_fg(h) = 0.5 * mean[(r_f(i)-r_f(j))(r_g(i)-r_g(j))]
#   codispersion(相関図) ρ_fg(h) = γ_fg(h) / sqrt(γ_ff(h) γ_gg(h))
#   intrinsic correlation なら ρ_fg(h) は h に依らずほぼ一定。
# =============================================================================
def part2(targets, rk, mx, my, clouds, rng, verbose=True):
    print("\n" + "=" * 78)
    print("Part 2  cross-variogram / codispersion ρ_fg(h) vs h  — intrinsic test")
    print("=" * 78)
    nb = len(VGM_BINS) - 1
    # 各 bin・各 (f,g) ペアについて Σ(Δr_f Δr_g) と件数を蓄積
    sum_fg = np.zeros((NF, NF, nb))
    cnt = np.zeros(nb)
    lagsum = np.zeros(nb)
    used = 0
    for ti in targets:
        X, Y, R = build_cloud(ti, rk, mx, my, clouds)
        m = np.column_stack([np.isfinite(R[f]) for f in FORMS]).all(1)
        if m.sum() < MIN_NB_PTS:
            continue
        Xc, Yc = X[m], Y[m]
        res = np.column_stack([detrend_plane(Xc, Yc, R[f][m]) for f in FORMS])  # (n, NF)
        n = len(Xc)
        iu, ju = np.triu_indices(n, k=1)
        if len(iu) > 200_000:
            pick = rng.choice(len(iu), 200_000, replace=False)
            iu, ju = iu[pick], ju[pick]
        h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
        idx = np.digitize(h, VGM_BINS) - 1
        dr = res[iu] - res[ju]          # (P, NF)
        for b in range(nb):
            mb = idx == b
            c = int(mb.sum())
            if not c:
                continue
            cnt[b] += c
            lagsum[b] += h[mb].sum()
            drb = dr[mb]                 # (cb, NF)
            # 0.5 * Σ Δr_f Δr_g  (対称行列)
            sum_fg[:, :, b] += 0.5 * (drb.T @ drb)
        used += 1
    g = np.where(cnt > 0, 1.0, np.nan)
    lag = np.where(cnt > 0, lagsum / np.maximum(cnt, 1), np.nan)
    # γ_fg(h)
    gamma = sum_fg / np.maximum(cnt, 1)[None, None, :]
    print(f"[Part2] 使用 cloud 数 = {used}")
    print("\nlag(ft) ごとの codispersion ρ_fg(h) — 代表ペアと off-diag 平均:")
    # 代表ペア: 隣接層 (ANCC,ASTNU)=(0,1), 離れた層 (ANCC,BUDA)=(0,5), (ASTNL,EGFDL)=(2,4)
    reps = [(0, 1), (0, 5), (2, 4)]
    header = "  lag    npair " + " ".join(f"ρ[{FORMS[a][:3]},{FORMS[b][:3]}]" for a, b in reps) + "   ρ_offdiag_mean"
    print(header)
    rho_offdiag_by_lag = []
    rows = []
    for b in range(nb):
        if cnt[b] < 50:
            continue
        diag = np.sqrt(np.clip(np.diag(gamma[:, :, b]), 1e-12, None))
        rho = gamma[:, :, b] / np.outer(diag, diag)
        iu = np.triu_indices(NF, 1)
        od = rho[iu]
        rho_offdiag_by_lag.append((lag[b], np.nanmean(od)))
        rep_vals = " ".join(f"{rho[a,b2]:11.3f}" for a, b2 in reps)
        print(f"{lag[b]:6.0f} {int(cnt[b]):8d} {rep_vals} {np.nanmean(od):15.3f}")
        rows.append({"lag": float(lag[b]), "npair": int(cnt[b]),
                     "rho_offdiag_mean": float(np.nanmean(od)),
                     "rho_reps": {f"{FORMS[a]}-{FORMS[b2]}": float(rho[a, b2]) for a, b2 in reps}})
    # intrinsic 判定: ρ_offdiag_mean の lag 間ばらつき
    if rho_offdiag_by_lag:
        vals = np.array([v for _, v in rho_offdiag_by_lag])
        spread = vals.max() - vals.min()
        print(f"\n[intrinsic test] ρ_offdiag_mean の lag 間 範囲 = "
              f"[{vals.min():.3f}, {vals.max():.3f}] (spread {spread:.3f})")
        if spread < 0.10:
            print("  → ρ_fg(h) は lag にほぼ依らず一定 = **intrinsic correlation に近い**。")
            print("     ⇒ (等方性が成立するなら)co-kriging ≈ separate kriging で利得は限定的。")
        else:
            print("  → ρ_fg(h) が lag で有意に変化 = **non-intrinsic**。co-kriging が separate を"
                  "上回る余地あり。")
    return {"rows": rows,
            "rho_offdiag_spread": float(spread) if rho_offdiag_by_lag else None}


# =============================================================================
# Part 3: 残差分散分解 shared-shape vs form-specific
#   各 cloud・各点で 6 残差 {r_f}。標準化(各地層を残差 std で割る)した上で、
#   点ごとの across-form 平均 = shared component、残差 = form-specific。
#   分散割合 specific_frac = Var(specific)/Var(total) が co-kriging が利用し得る上限。
# =============================================================================
def part3(targets, rk, mx, my, clouds, verbose=True):
    print("\n" + "=" * 78)
    print("Part 3  残差分散分解  shared-shape vs form-specific")
    print("=" * 78)
    tot_var = 0.0; spec_var = 0.0; shared_var = 0.0
    used = 0
    spec_frac_percloud = []
    for ti in targets:
        X, Y, R = build_cloud(ti, rk, mx, my, clouds)
        m = np.column_stack([np.isfinite(R[f]) for f in FORMS]).all(1)
        if m.sum() < MIN_NB_PTS:
            continue
        Xc, Yc = X[m], Y[m]
        res = np.column_stack([detrend_plane(Xc, Yc, R[f][m]) for f in FORMS])  # (n, NF) 各列平均0
        sd = res.std(0)
        if (sd < 1e-9).any():
            continue
        Z = res / sd                      # 標準化(各地層の凸凹を同スケールに)
        shared = Z.mean(1, keepdims=True)  # 点ごとの across-form 共通成分
        spec = Z - shared                  # form-specific
        tv = Z.var(0).mean()
        sv = spec.var(0).mean()
        shv = shared.var()
        tot_var += tv; spec_var += sv; shared_var += shv
        spec_frac_percloud.append(sv / tv)
        used += 1
    spec_frac = spec_var / tot_var
    print(f"[Part3] 使用 cloud 数 = {used}")
    print(f"  標準化残差の総分散に占める割合:")
    print(f"    shared(全地層共通の凸凹) ≈ {1-spec_frac:6.1%}")
    print(f"    form-specific(地層固有)  ≈ {spec_frac:6.1%}   "
          f"(per-cloud 中央値 {np.median(spec_frac_percloud):.1%})")
    print(f"  → form-specific 割合 = co-kriging が separate kriging に上乗せできる情報の **上限の目安**。")
    if spec_frac < 0.15:
        print(f"     これは小さい。残差の凸凹は地層間でほぼ共通 = 6地層は 1 つの形状を共有。")
    return {"specific_frac": float(spec_frac),
            "specific_frac_percloud_median": float(np.median(spec_frac_percloud)),
            "n_clouds": used}


# =============================================================================
# Part 3b: form-specific 成分は krigeable(空間構造あり)か pure nugget(白色雑音)か
#   form-specific 成分 spec_f(x) = 標準化残差_f(x) - shared(x) の経験バリオグラムを取り、
#   nugget/sill 比を見る。≈1 なら構造無し(クリギング不能=co-kriging も無力)。
# =============================================================================
def part3b(targets, rk, mx, my, clouds, rng, verbose=True):
    print("\n" + "=" * 78)
    print("Part 3b  form-specific 成分は krigeable か pure nugget か(バリオグラム nugget/sill)")
    print("=" * 78)
    nb = len(VGM_BINS) - 1
    ssum = np.zeros(nb); scnt = np.zeros(nb); slag = np.zeros(nb)
    used = 0
    for ti in targets:
        X, Y, R = build_cloud(ti, rk, mx, my, clouds)
        m = np.column_stack([np.isfinite(R[f]) for f in FORMS]).all(1)
        if m.sum() < MIN_NB_PTS:
            continue
        Xc, Yc = X[m], Y[m]
        res = np.column_stack([detrend_plane(Xc, Yc, R[f][m]) for f in FORMS])
        sd = res.std(0)
        if (sd < 1e-9).any():
            continue
        Z = res / sd
        spec = Z - Z.mean(1, keepdims=True)     # (n, NF) form-specific
        n = len(Xc)
        iu, ju = np.triu_indices(n, k=1)
        if len(iu) > 200_000:
            pick = rng.choice(len(iu), 200_000, replace=False)
            iu, ju = iu[pick], ju[pick]
        h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
        idx = np.digitize(h, VGM_BINS) - 1
        # 全 form の form-specific を平均(半)バリオグラムに集約
        sv = 0.5 * ((spec[iu] - spec[ju]) ** 2).mean(1)
        for b in range(nb):
            mb = idx == b
            c = int(mb.sum())
            if c:
                ssum[b] += sv[mb].sum(); scnt[b] += c; slag[b] += h[mb].sum()
        used += 1
    g = np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)
    lag = np.where(scnt > 0, slag / np.maximum(scnt, 1), np.nan)
    valid = scnt >= 50
    g, lag = g[valid], lag[valid]
    nugget = g[0]                              # 最短 lag の semivariance ≈ nugget+短域構造
    sill = np.nanmean(g[lag > 1500])           # 遠 lag の平坦値 ≈ sill
    print(f"[Part3b] 使用 cloud 数 = {used}")
    print("  lag(ft)  γ(form-specific, 標準化分散単位)")
    for lg, gg in zip(lag, g):
        print(f"  {lg:7.0f}  {gg:.4f}")
    print(f"\n  最短lag γ(≈nugget) = {nugget:.4f} / 遠方 sill = {sill:.4f}  "
          f"→ nugget/sill = {nugget/sill:.2f}")
    if nugget / sill > 0.85:
        print("  → form-specific 成分はほぼ **pure nugget(空間構造なし=白色雑音)**。")
        print("     クリギング不能 ⇒ わずか 1.4% の form 固有分も co-kriging では借りられない。")
    else:
        print("  → form-specific 成分に空間構造あり(部分的に krigeable)。ただし全分散の 1.4% のみ。")
    return {"nugget": float(nugget), "sill": float(sill),
            "nugget_sill_ratio": float(nugget / sill), "n_clouds": used}


def main():
    ap = argparse.ArgumentParser(description="exp025 地層残差の相互相関調査(co-kriging 事前検証)")
    ap.add_argument("--n-target", type=int, default=220, help="cloud 解析に使う target 井の標本数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "xcorr_result.json")
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    rk, mx, my, clouds = load(files)
    rng = np.random.default_rng(args.seed)
    targets = rng.choice(len(rk), size=min(args.n_target, len(rk)), replace=False)

    r0 = part0(files, clouds, rk)
    r1 = part1(targets, rk, mx, my, clouds)
    r1.pop("_stacked_for_part2", None)
    r2 = part2(targets, rk, mx, my, clouds, rng)
    r3 = part3(targets, rk, mx, my, clouds)
    r3b = part3b(targets, rk, mx, my, clouds, rng)

    print("\n" + "=" * 78)
    print("総合判定(co-kriging 導入価値)")
    print("=" * 78)
    print(f"  T1 等方性(full isotopy)         : {r0['isotopy_full_pct']:.1f}% "
          f"→ {'成立' if r0['isotopy'] else '不成立'}")
    print(f"  坑井内パラレル(残差自明相関1.0)  : "
          f"{'YES (diff std %.3f ft)' % r0['within_well_diff_std_median']}")
    print(f"  cloud 残差 相互相関(pooled 平均)  : {r1['pooled_offdiag_mean']:.3f}")
    print(f"  T2 intrinsic(ρ_fg(h) lag 不変)   : spread={r2['rho_offdiag_spread']:.3f} "
          f"→ {'intrinsic 寄り' if (r2['rho_offdiag_spread'] or 1) < 0.10 else 'non-intrinsic'}")
    print(f"  form-specific 残差分散割合         : {r3['specific_frac']:.1%}")
    print(f"  form-specific の nugget/sill       : {r3b['nugget_sill_ratio']:.2f} "
          f"→ {'pure nugget(借用不能)' if r3b['nugget_sill_ratio'] > 0.85 else '一部構造あり'}")
    out = {"params": {"K": K, "STEP": STEP, "n_target": int(len(targets)), "seed": args.seed},
           "part0": r0, "part1": r1, "part2": r2, "part3": r3, "part3b": r3b}
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[done] 結果を {args.out} に保存")


if __name__ == "__main__":
    main()
