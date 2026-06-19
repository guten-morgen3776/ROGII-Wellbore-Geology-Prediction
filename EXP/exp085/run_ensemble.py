"""
exp085 — 「近傍井からのlevel(幾何) × GR形状DTW」をアンサンブル要因にできるか honest 773フル
=============================================================================================

ユーザ要望: (1)level区間を近傍井から推定できないか → 既存=exp070 geom_drift(幾何, exp075 d_sub1)。
           (2)GR形状(今回の手法)をアンサンブル要因に組み込めるレベルまで持っていきたい。

exp083の発見: 真level+形状DTW=11.2ft(=level が鍵, 近傍幾何で代替できる)。だが warp は within を救えず
ノイズ寄り。→ GR形状の価値は「単独精度」でなく「幾何と脱相関した多様性」にあるはず。それを実測する。

検証(honest 773フル, exp075の幾何OOFと点整合):
  A. 整合確認: 私のローダ eval点 ↔ exp075 parquet(target=真ΔTVT) が一致するか。
  B. 幾何アンカー形状DTW: band中心=persistenceでなく「幾何予測(d_geom)」に置き、GR形状で±B warp。
     → 幾何単独(10.47)を超えるか(level=幾何, warp=GR の合成)。
  C. blend多様性: 幾何 と GR形状(persistence-anchored exp082 / 幾何-anchored) を blend。
     幾何単独を超える α があるか = アンサンブル要因になるか。

loader/DDTW は exp082 を再利用。幾何OOF = exp075 oof_combined_top30(honest tw-fold, 10.47)。
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp082"))
import run_shape_dtw as S          # load_ctx(B経由), shape_cost, dp系, smooth, znorm
B = S.B
T, H, H_H, H_F = S.T, S.H, S.H_H, S.H_F
STEP, COLFT, INPUT = S.STEP, S.COLFT, S.INPUT
OUT = Path(__file__).resolve().parent
BIG = 1e12

GEOM_NPZ = Path(__file__).resolve().parents[1] / "exp075" / "oof_combined_top30.npz"
PARQUET = Path(__file__).resolve().parents[1] / "exp075" / "exp075_train_top40.parquet"

# ---- 幾何OOF(d_geom=ΔTVT)を well -> eval順配列 でロード ----
print("loading geom OOF + parquet ...", flush=True)
_df = pd.read_parquet(PARQUET, columns=["well", "target", "last_known_tvt"])
_dgeom = np.load(GEOM_NPZ)["d_sub1"]
assert len(_dgeom) == len(_df), (len(_dgeom), len(_df))
_df = _df.assign(d_geom=_dgeom, _i=np.arange(len(_df)))
GEO = {}
for w, sub in _df.groupby("well", sort=True):
    GEO[w] = dict(target=sub["target"].to_numpy(), last=sub["last_known_tvt"].to_numpy(),
                  d_geom=sub["d_geom"].to_numpy())
print(f"  geom wells={len(GEO)}  pts={len(_df)}", flush=True)


def geom_anchor_cols(ctx, d_geom_eval):
    """eval行ごとの d_geom(ΔTVT) を panel future列の中心(絶対TVT)に集約。"""
    cols = ctx["eval_col"]; last = ctx["last_known"]
    nf = int(ctx["h_mask"][H_H:].sum())
    center = np.full(nf, last)
    ins = (cols >= 0) & (cols < nf)
    # 列ごとに eval行の d_geom を平均
    acc = np.zeros(nf); cnt = np.zeros(nf)
    np.add.at(acc, cols[ins], d_geom_eval[ins]); np.add.at(cnt, cols[ins], 1.0)
    has = cnt > 0
    center[has] = last + acc[has] / cnt[has]
    # 空列は前方補完
    last_v = last
    for c in range(nf):
        if has[c]:
            last_v = center[c]
        else:
            center[c] = last_v
    return center


def dp_anchored(dt_z, dh_z, tvt, tvalid, centers, Bwarp, slope_ft):
    """各列ごとに band中心=centers[c] の小バンド内で形状DP warp。"""
    nf = len(dh_z)
    smax = max(1, int(round(slope_ft / STEP)))
    # 列ごとコスト(バンド外BIG)
    base_cost = (dt_z[:, None] - dh_z[None, :]) ** 2
    inband = tvalid[:, None] & (np.abs(tvt[:, None] - centers[None, :]) <= Bwarp)
    cost = np.where(inband, base_cost, BIG)
    best = None; bc = BIG
    for mode in ("down", "up"):
        lo, hi = (0, smax) if mode == "down" else (-smax, 0)
        D = cost[:, 0] + 1e-3 * np.abs(tvt - centers[0])
        back = np.empty((nf, T), np.int32); back[0] = np.arange(T)
        for c in range(1, nf):
            prevD = D; bv = np.full(T, BIG); arg = np.arange(T)
            for d in range(lo, hi + 1):
                sh = np.full(T, BIG)
                if d >= 0:
                    sh[d:] = prevD[:T - d] if d > 0 else prevD
                else:
                    sh[:T + d] = prevD[-d:]
                src = np.arange(T) - d; u = sh < bv
                bv[u] = sh[u]; arg[u] = src[u]
            D = cost[:, c] + bv; back[c] = arg
        end = int(np.argmin(D)); tot = float(D[end])
        if tot < bc:
            path = np.empty(nf, np.int32); path[-1] = end
            for cc in range(nf - 1, 0, -1):
                path[cc - 1] = back[cc, path[cc]]
            best, bc = tvt[path], tot
    return best


def work(case):
    if case not in GEO:
        return None
    ctx = B.load_ctx(case, INPUT / "train")
    if ctx is None:
        return None
    g = GEO[case]
    last = ctx["last_known"]
    cols = ctx["eval_col"]
    etrue = ctx["eval_true"]
    # 整合: 私のeval点数 == parquet eval点数 か
    if len(etrue) != len(g["target"]):
        return dict(case=case, mismatch=(len(etrue), len(g["target"])))
    align_err = float(np.nanmax(np.abs((etrue - last) - g["target"])))

    # 形状(微分)準備
    pr = S.shape_cost  # not used directly; use prep via run_shape_dtw
    # exp082の prep相当を再現
    tvalid = ctx["t_mask"].astype(bool)
    nf = int(ctx["h_mask"][H_H:].sum())
    tg = S.smooth(ctx["t_gr"], 40.0, STEP)
    hg = S.smooth(ctx["h_gr"], 40.0, COLFT)[H_H:H_H + nf]
    dt = np.gradient(tg) / STEP; dh = np.gradient(hg) / COLFT
    dt_z = S.znorm(dt, tvalid); dh_z = (dh - dh.mean()) / (dh.std() + 1e-9)
    tvt = ctx["t_tvt"].astype(float)

    def topred(pf):
        p = np.full(len(cols), last, np.float64)
        ins = (cols >= 0) & (cols < nf)
        if pf is not None:
            p[ins] = pf[cols[ins]]
        return p

    # (1) persistence-anchored DDTW (exp082 best: s40 B10 sl0.5)
    pf_p, _ = S.dtw_best(ctx, 40.0, 10.0, 0.5, "ddtw")
    d_grP = topred(pf_p) - last            # ΔTVT

    # (2) 幾何-anchored DDTW: band中心=幾何予測
    centers = geom_anchor_cols(ctx, g["d_geom"])
    pf_g = dp_anchored(dt_z, dh_z, tvt, tvalid, centers, 8.0, 0.5)
    d_grG = topred(pf_g) - last            # ΔTVT

    return dict(case=case, align_err=align_err,
                target=g["target"], d_geom=g["d_geom"],
                d_grP=d_grP, d_grG=d_grG, n=len(etrue))


def prmse(delta_pred_list, target_list):
    p = np.concatenate(delta_pred_list); t = np.concatenate(target_list)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def main():
    cases = sorted(GEO.keys())
    t0 = time.time()
    with Pool(9) as pool:
        res = [r for r in pool.map(work, cases) if r and "mismatch" not in r]
    print(f"computed {len(res)} wells in {time.time()-t0:.1f}s")
    ae = max(r["align_err"] for r in res)
    print(f"[ALIGN] max |(eval_true-last) - parquet target| = {ae:.4f} ft (≈0なら点整合OK)")

    tgt = [r["target"] for r in res]
    geom = [r["d_geom"] for r in res]
    grP = [r["d_grP"] for r in res]
    grG = [r["d_grG"] for r in res]
    z = [np.zeros_like(r["target"]) for r in res]

    pers = prmse(z, tgt)
    g_rmse = prmse(geom, tgt)
    grP_rmse = prmse(grP, tgt)
    grG_rmse = prmse(grG, tgt)
    print(f"\n[SANITY] persistence(ΔTVT=0) = {pers:.4f} (公式15.9099)")
    print(f"[geom]   近傍井level(exp075 combined_top30 OOF) = {g_rmse:.4f}")
    print(f"[GR形状] persistence-anchored DDTW           = {grP_rmse:.4f}")
    print(f"[GR形状] 幾何-anchored DDTW (level=幾何,warp=GR) = {grG_rmse:.4f}")

    # blend sweep: α*geom + (1-α)*GR
    print(f"\n=== blend: α·geom + (1-α)·GR形状  (幾何単独 {g_rmse:.4f} を超えるα?) ===")
    for name, gr in (("persist-anchored", grP), ("geom-anchored", grG)):
        best = (1.0, g_rmse)
        line = []
        for a in np.linspace(0.5, 1.0, 11):
            bl = [a * gg + (1 - a) * rr for gg, rr in zip(geom, gr)]
            r = prmse(bl, tgt)
            line.append(f"{a:.2f}:{r:.3f}")
            if r < best[1]:
                best = (a, r)
        print(f"  [{name}] " + " ".join(line))
        tag = "✅改善" if best[1] < g_rmse - 1e-4 else "❌改善なし"
        print(f"     -> best α={best[0]:.2f} RMSE={best[1]:.4f} (geom {g_rmse:.4f}) {tag}")

    summ = dict(persistence=pers, geom=g_rmse, gr_persist=grP_rmse, gr_geom=grG_rmse, align_err=ae)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"\n-> {OUT/'summary.json'}")


if __name__ == "__main__":
    main()
