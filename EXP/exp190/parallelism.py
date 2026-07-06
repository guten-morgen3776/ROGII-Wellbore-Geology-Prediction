"""
exp190 Phase A — 平行度メトリクスの信号診断(既存 exp189 ラベル再利用, UK再計算なし)

ターゲット評価ゾーン方向 vs 参照井水平区間方向の平行度が、真の arm 品質(exp189_arm_feats.arm_rmse)を
距離・knerr より良くランクできるか(per-well Spearman ρ)、選択したら pooled がどうなるかを測る。

leak-free: 平行度は post-PS 幾何(X,Y,Z)のみ = TVT 不使用。arm_rmse は真値だが「診断ラベル」であり
選択には平行度しか使わない(exp189 の診断枠組みと同一)。

出力: exp190_parallelism.csv(per (well,cand) 平行度+arm_rmse), コンソールに ρ 比較 + 選択 pooled。
"""
from __future__ import annotations
import sys, glob, os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP189 = HERE.parents[0] / "exp189"
sys.path.insert(0, str(EXP189))
import uklib as U  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

N_CAND = 12
HOR = 85.0


def well_dirs(df):
    """評価ゾーン(ev)方向と水平区間(incl≥85 の全既知+未知)方向の 3D/XY 単位ベクトル+dip を返す。"""
    kn = df.TVT_input.notna().values
    ev = ~kn
    incl = U.incl_deg(df).values
    hz = incl >= HOR

    def _dir(mask):
        if mask.sum() < 5:
            return None
        P = np.c_[df.X.values[mask], df.Y.values[mask], df.Z.values[mask]].astype(float)
        P = P - P.mean(0)
        try:
            _, _, Vt = np.linalg.svd(P, full_matrices=False)
        except Exception:
            return None
        u = Vt[0]
        u = u / (np.linalg.norm(u) + 1e-12)
        h = np.hypot(u[0], u[1])
        uxy = np.array([u[0], u[1]]) / (h + 1e-12)
        dip = u[2] / (h + 1e-12)          # Z勾配(水平1あたりのZ変化)
        return dict(u3=u, uxy=uxy, dip=float(dip))

    return dict(ev=_dir(ev), hz=_dir(hz), n_ev=int(ev.sum()),
                X=df.X.values, Y=df.Y.values, Z=df.Z.values, hz_mask=hz)


def main():
    files = sorted(glob.glob(str(U.INPUT / "train" / "*__horizontal_well.csv")))
    fmap = {os.path.basename(f).split("__")[0]: f for f in files}
    print(f"[BUILD] 方向ベクトル(全{len(files)}井) ...", flush=True)
    D = {}
    geom = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT_input"]).dropna(
            subset=["X", "Y", "Z"])
        D[w] = well_dirs(df)
        geom[w] = df

    feats = pd.read_csv(EXP189 / "exp189_arm_feats.csv")
    rows = []
    for (w, cand), sub in feats.groupby(["well", "cand"]):
        tw = D.get(w); cw = D.get(cand)
        if tw is None or cw is None or tw["ev"] is None or cw["hz"] is None:
            continue
        ev = tw["ev"]; hz = cw["hz"]
        par3d = abs(float(np.dot(ev["u3"], hz["u3"])))
        parxy = abs(float(np.dot(ev["uxy"], hz["uxy"])))
        dipdiff = abs(ev["dip"] - hz["dip"])
        # 局所版: 評価ゾーン各点で参照井最近点の局所接線との平行度(サブサンプル)
        gt = geom[w]; gc = geom[cand]
        kn = gt.TVT_input.notna().values; evm = ~kn
        Pe = np.c_[gt.X.values[evm], gt.Y.values[evm]][::50]
        Pc = np.c_[gc.X.values, gc.Y.values]
        # 参照井の局所接線(隣接差分)
        tang = np.diff(Pc, axis=0)
        tang = tang / (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12)
        # 評価ゾーン局所接線
        Pe_full = np.c_[gt.X.values[evm], gt.Y.values[evm]]
        te = np.diff(Pe_full, axis=0)
        te = te / (np.linalg.norm(te, axis=1, keepdims=True) + 1e-12)
        te_sub = te[::50][:len(Pe)]
        par_loc = np.nan
        if len(Pe) > 1 and len(tang) > 1:
            # 各評価点の最近参照点 index
            nn = np.argmin(((Pe[:, None, :] - Pc[None, :-1, :]) ** 2).sum(-1), axis=1)
            m = min(len(te_sub), len(nn))
            if m > 0:
                par_loc = float(np.mean(np.abs((te_sub[:m] * tang[nn[:m]]).sum(1))))
        rows.append(dict(well=w, cand=cand, rank=int(sub["rank"].iloc[0]),
                         dist=float(sub.dist.iloc[0]),
                         kn_lat=float(sub.kn_lat.iloc[0]),
                         arm_rmse=float(sub.arm_rmse.iloc[0]),
                         n_ev=int(sub.n_ev.iloc[0]),
                         par3d=par3d, parxy=parxy, dipdiff=dipdiff, par_loc=par_loc))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "exp190_parallelism.csv", index=False)

    # ---- ρ 診断: 各信号 → 真の arm 品質(小さいほど良い arm) ----
    print("\n=== per-well Spearman ρ(信号 → arm_rmse) mean/median ===", flush=True)
    print("  (arm_rmse は小さいほど良い。dist/kn_lat/dipdiff は昇順=小さいほど良い信号,")
    print("   par3d/parxy/par_loc は大きいほど平行=良いはず→ 符号反転して比較)", flush=True)
    sig_asc = {"dist": 1, "kn_lat": 1, "dipdiff": 1,
               "par3d": -1, "parxy": -1, "par_loc": -1}
    g = df.groupby("well")
    res = {}
    for s, sign in sig_asc.items():
        rr = g.apply(lambda x: spearmanr(sign * x[s], x.arm_rmse).statistic
                     if x[s].notna().sum() >= 4 else np.nan)
        res[s] = rr
        print(f"  {s:9s}: mean={rr.mean():+.3f}  median={rr.median():+.3f}", flush=True)

    # argmin 一致率(最良 arm を当てる)
    print("\n=== argmin 一致率(最良 arm を選べるか, random=1/12=0.083) ===", flush=True)
    def hit(x, col, sign):
        v = sign * x[col]
        if v.notna().sum() < 2:
            return np.nan
        pick = x.loc[v.idxmin()].arm_rmse
        return int(pick == x.arm_rmse.min())
    for s, sign in sig_asc.items():
        h = g.apply(lambda x: hit(x, s, sign))
        print(f"  {s:9s}: {h.mean():.3f}", flush=True)

    # ---- 単一選択の pooled(arm_rmse で測定, UK再計算不要) ----
    def pooled_single(col, sign):
        picks = []
        for w, x in g:
            v = sign * x[col]
            if v.notna().sum() < 1:
                continue
            r = x.loc[v.idxmin()]
            picks.append((r.arm_rmse, r.n_ev))
        picks = np.array(picks)
        return float(np.sqrt((picks[:, 0] ** 2 * picks[:, 1]).sum() / picks[:, 1].sum()))

    print("\n=== 単一井選択の pooled RMSE ===", flush=True)
    print(f"  参照(exp188/189): base dist4=10.6414 / 最近傍単独 arm_r0=13.76 / "
          f"knerr単一=18.59 / oracle単一 o12=8.08", flush=True)
    for s, sign in sig_asc.items():
        print(f"  {s:9s} argmin: {pooled_single(s, sign):.4f}", flush=True)
    # oracle 単一(検算)
    orc = []
    for w, x in g:
        orc.append((x.arm_rmse.min(), x.n_ev.iloc[0]))
    orc = np.array(orc)
    print(f"  [検算] oracle単一: "
          f"{np.sqrt((orc[:,0]**2*orc[:,1]).sum()/orc[:,1].sum()):.4f} (o12=8.08)", flush=True)

    # ---- 独立性: 平行度は距離と別情報か ----
    print("\n=== 平行度 vs 距離 の per-well ρ(冗長性チェック) ===", flush=True)
    for s in ["par3d", "parxy", "dipdiff", "par_loc"]:
        rr = g.apply(lambda x: spearmanr(x[s], x.dist).statistic
                     if x[s].notna().sum() >= 4 else np.nan)
        print(f"  ρ({s:8s}, dist): median={rr.median():+.3f}", flush=True)
    print(f"\n[done] -> exp190_parallelism.csv (rows={len(df)})", flush=True)


if __name__ == "__main__":
    main()
