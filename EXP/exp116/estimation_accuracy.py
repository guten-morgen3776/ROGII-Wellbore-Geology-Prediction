"""
exp116: a と b それぞれの「train での推定精度」を定量化。

各 train 井の「真の最適 (a,b)」(eval 真値で fit)に対し、近傍からの推定がどれだけ当たるか(LOO)。
- b の推定 = 掘削方位 D·u (近傍K井の既知 b_am1 を方位投影)
- a は提出手法では推定しない(固定 a_eff=-c)。ここでは「per-well の真の a がそもそも当てられるか」を測る。

測る量:
 (1) b 推定精度: 目標 b_am1(=a=-1の最適b=地層ディップ率) vs b_pred=D·u。R²/corr/RMSE/bias、K別。
 (2) a 予測可能性: 目標 a_free(自由joint fit) vs 近傍IDW平均。OOS R²。
 (3) なぜ a は当たらないか: 各井 joint fit の回帰標準誤差 SE_a/SE_b(共線性で a は井内ですら不定)。
 (4) レバー腕: b 誤差 × dN が TVT 誤差にどれだけ効くか。
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))

rows = []
EV = {}  # 井ごとの dN(レバー腕用)
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f)
    md, X, Y, Z, TVT, TI = df.MD.values, df.X.values, df.Y.values, df.Z.values, df.TVT.values, df.TVT_input.values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; dt = TVT[ev] - TVT[ps]
    npt = len(dt)
    if np.sum(dN * dN) <= 0 or npt < 5:
        continue
    # joint free fit (a,b) no-intercept + 回帰SE
    Xm = np.c_[dZ, dN]
    XtX = Xm.T @ Xm
    coef = np.linalg.solve(XtX, Xm.T @ dt)
    resid = dt - Xm @ coef
    sigma2 = float(resid @ resid) / max(npt - 2, 1)
    cov = sigma2 * np.linalg.inv(XtX)
    a_free, b_free = float(coef[0]), float(coef[1])
    se_a, se_b = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    # b_am1 (a=-1 固定の最適 b)
    b_am1 = float(np.sum(dN * (dt + dZ)) / np.sum(dN * dN))
    # 共線性: ΔZ と dN の方向余弦
    cosang = float(abs(Xm[:, 0] @ Xm[:, 1]) / (np.linalg.norm(Xm[:, 0]) * np.linalg.norm(Xm[:, 1])))
    dx, dy = X[-1] - X[0], Y[-1] - Y[0]; nn = np.hypot(dx, dy)
    u = np.array([dx / nn, dy / nn]) if nn > 1e-9 else np.array([1.0, 0.0])
    rows.append(dict(case=case, a_free=a_free, b_free=b_free, se_a=se_a, se_b=se_b,
                     b_am1=b_am1, cosang=cosang, n=npt, dN_med=float(np.median(dN)),
                     dN_p90=float(np.percentile(dN, 90)), psx=X[ps], psy=Y[ps], ux=u[0], uy=u[1]))
    EV[case] = dN

D = pd.DataFrame(rows)
N = len(D)
pos = D[["psx", "psy"]].values; U = D[["ux", "uy"]].values
b_am1 = D["b_am1"].values; a_free = D["a_free"].values; b_free = D["b_free"].values
tree = cKDTree(pos)
print(f"n wells = {N}")


def loo_b_drill(K):
    bp = np.empty(N)
    for i in range(N):
        d, idx = tree.query(pos[i], k=K + 1); idx = np.array([j for j in idx if j != i][:K])
        dd = np.hypot(*(pos[idx] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
        Uw = U[idx] * np.sqrt(w)[:, None]
        Dv, *_ = np.linalg.lstsq(Uw, b_am1[idx] * np.sqrt(w), rcond=None)
        bp[i] = Dv @ U[i]
    return bp


def loo_idw(vals, K):
    vp = np.empty(N)
    for i in range(N):
        d, idx = tree.query(pos[i], k=K + 1); idx = np.array([j for j in idx if j != i][:K])
        dd = np.hypot(*(pos[idx] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
        vp[i] = np.sum(w * vals[idx])
    return vp


def stats(true, pred, name):
    err = pred - true
    ss = np.sum(err ** 2); st = np.sum((true - true.mean()) ** 2)
    r2 = 1 - ss / st
    corr = np.corrcoef(true, pred)[0, 1]
    print(f"  {name:22s}: R²={r2:+.3f}  corr={corr:+.3f}  RMSE={np.sqrt(ss/len(err)):.4f}  "
          f"bias={err.mean():+.4f}  MAE={np.mean(np.abs(err)):.4f}")
    return r2

print("\n=== (1) b の推定精度  目標=b_am1(a=-1の最適b=地層ディップ率) ===")
print(f"  b_am1 分布: mean={b_am1.mean():+.4f} std={b_am1.std():.4f} (|b|中央={np.median(np.abs(b_am1)):.4f})")
for K in [8, 30, 80]:
    bp = loo_b_drill(K)
    r2 = stats(b_am1, bp, f"b_drill K={K}")
    if K == 80:
        b_pred80 = bp

print("\n=== (2) a の予測可能性  目標=a_free(自由joint fit) ===")
print(f"  a_free 分布: mean={a_free.mean():+.3f} median={np.median(a_free):+.3f} std={a_free.std():.3f} "
      f"(IQR {np.percentile(a_free,25):+.2f}..{np.percentile(a_free,75):+.2f})")
for K in [8, 30, 80]:
    ap = loo_idw(a_free, K)
    stats(a_free, ap, f"a_free IDW K={K}")
print("  (参考) b_free も同様に:")
for K in [80]:
    stats(b_free, loo_idw(b_free, K), f"b_free IDW K={K}")
    stats(b_am1, loo_idw(b_am1, K), f"b_am1 IDW K={K} (方位なし)")

print("\n=== (3) なぜ a は当たらないか: 井内では精密だが井間でランダム(空間予測不能) ===")
print(f"  ΔZ と dN の方向余弦 |cos|: 中央={D['cosang'].median():.3f} (≈1=井内で強共線)")
print(f"  井内回帰SE: SE_a 中央={D['se_a'].median():.4f} ≪ a_free 井間std {a_free.std():.3f}"
      f" (比 {D['se_a'].median()/a_free.std():.3f}) = a は各井で精密に決まる(井間変動は本物の信号)")
print(f"             SE_b 中央={D['se_b'].median():.4f} ≪ b_free 井間std {b_free.std():.4f}")
print("  → 結論: a も b も『各井では精密に確定』。差は空間予測可能性:")
print("    ・b_am1(a=-1の dip) は地質ディップ=空間的に滑らか → 近傍+方位で当たる(R²0.98)")
print("    ・a_free は井固有の Z-wander 結合を表す idiosyncratic 量で空間的に滑らかでない")
print(f"      → 近傍から当たらない(OOS R²≈0)。共線(cos0.998)ゆえ a,b の分離は井のwanderに支配され井ごとにバラバラ")
print("    だから手法は a を推定せず固定(収縮)し、滑らかで当たる b だけ近傍推定する。")

print("\n=== (4) レバー腕: b 誤差 × dN が TVT 誤差に効く ===")
berr = np.abs(b_pred80 - b_am1)
# eval点ごとの |berr|*dN を全点で集計
contrib = []
for i, case in enumerate(D["case"]):
    contrib.append(berr[i] * EV[case])
contrib = np.concatenate(contrib)
print(f"  b 推定誤差 |Δb| (K=80): 中央={np.median(berr):.4f} p90={np.percentile(berr,90):.4f}")
print(f"  |Δb|×dN (収縮c前のTVT誤差寄与, 全eval点): 中央={np.median(contrib):.2f}ft "
      f"p90={np.percentile(contrib,90):.2f}ft max={contrib.max():.1f}ft")
print(f"  収縮 c=0.6 適用後の寄与: 中央={0.6*np.median(contrib):.2f}ft p90={0.6*np.percentile(contrib,90):.2f}ft")
print("  → b は R²0.98 でも、僅かな残差×長い評価区間で数ft の誤差。これが RMSE12.15 の主因の一つ。")

D["b_pred80"] = b_pred80
D.to_csv(os.path.join(OUT, "estimation_accuracy.csv"), index=False)
print("\nsaved estimation_accuracy.csv")
