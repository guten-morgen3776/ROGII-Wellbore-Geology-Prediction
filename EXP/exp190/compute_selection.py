"""
exp190 Phase B — 平行度(par3d)ベースの近傍選択を UK 再計算して pooled RMSE を測る。

Phase A で par3d の ρ(0.301)が距離(0.287)をわずかに上回った。これが複数本 pooling(UK)で
base(距離top4=10.6414)を超える/oracle(6.75)に近づくかを全773 honest で確定する。

leak-free: 選択は距離と par3d(post-PS幾何のみ)だけ。UK ハーネスは exp189/exp188 と同一。
検算: dist_top4 = 10.6414 厳密再現。

ルール群:
  dist_top{3,4,5}       : 距離のみ(検算)
  par_top{3,4,5}        : par3d 降順(平行なほど優先)top-k
  distpar_prod          : 距離昇順rank + par3d降順rank の和で top4
  dist8_par4            : 距離top8 から par3d 上位4本
  dist4_augpar          : 距離top4 + 距離圏外(rank4-11)で par3d 最大の1本を追加(exp117 augment 型)
  parresid_top4         : par3d を距離で回帰した残差(距離から独立な平行成分)上位4本
  wpar_hetero_a{..}     : par3d を hetero-nugget 重みに(共分散形UK, τ=α·(1−par3d))
学習型は learned_sel.py で別途。
"""
from __future__ import annotations
import argparse, sys, glob, os, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP189 = HERE.parents[0] / "exp189"
sys.path.insert(0, str(EXP189))
sys.path.insert(0, str(HERE))
import uklib as U  # noqa: E402
from parallelism import well_dirs  # noqa: E402

N_CAND = 12
HET_A = [0.5, 1.0, 2.0]

_G = {}


def _init(ref, cloud, blocks, vgm, dirs):
    _G.update(ref=ref, cloud=cloud, blocks=blocks, vgm=vgm, dirs=dirs)


def process(fpath):
    try:
        return _proc(fpath)
    except Exception as e:
        print(f"[ERR] {os.path.basename(fpath)}: {type(e).__name__}: {e}", flush=True)
        return None


def _proc(fpath):
    ref = _G["ref"]; cloud = _G["cloud"]; blocks = _G["blocks"]; vgm = _G["vgm"]
    dirs = _G["dirs"]
    w = os.path.basename(fpath).split("__")[0]
    df = pd.read_csv(fpath).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    TVTin = df.TVT_input.values; true_ev = df.TVT.values[ev]
    aidx = int(np.where(kn)[0][-1]); anchor = float(TVTin[aidx])
    dw = np.exp(-np.hypot(Xe - Xe[aidx], Ye - Ye[aidx]) / U.BLEND_L)
    n_ev = int(ev.sum())
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    cand = list(names[order[:N_CAND]])
    dist = np.array([d[order[i]] for i in range(N_CAND)])

    tw = dirs.get(w)
    if tw is None or tw["ev"] is None:
        return None
    uev = tw["ev"]["u3"]
    par = []
    for nm in cand:
        cw = dirs.get(nm)
        par.append(abs(float(np.dot(uev, cw["hz"]["u3"])))
                   if (cw and cw["hz"]) else np.nan)
    par = np.array(par)

    def ev_sel(nms):
        sel = U.wells_to_sel(nms, blocks)
        if len(sel) < U.MIN_NB_PTS:
            return None
        fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm)
        if fp is None:
            return None
        _, Bs = fp
        final, _, _ = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw)
        return U.rmse(final[ev], true_ev)

    row = dict(well=w, n_ev=n_ev)
    # 距離のみ(検算)
    for k in (3, 4, 5):
        r = ev_sel([cand[i] for i in range(k)])
        row[f"dist_top{k}"] = r if r is not None else np.nan
    base = row["dist_top4"]

    par_order = np.argsort(-np.nan_to_num(par, nan=-1))   # par 降順(平行優先)
    for k in (3, 4, 5):
        r = ev_sel([cand[i] for i in par_order[:k]])
        row[f"par_top{k}"] = r if r is not None else base
    # 距離rank + par rank の和
    prank = np.empty(N_CAND, int); prank[par_order] = np.arange(N_CAND)
    drank = np.arange(N_CAND)
    comb = drank + prank
    co = np.argsort(comb)
    row["distpar_prod"] = ev_sel([cand[i] for i in co[:4]]) or base
    # 距離top8 から par 上位4
    top8 = np.arange(min(8, N_CAND))
    par8 = top8[np.argsort(-np.nan_to_num(par[top8], nan=-1))][:4]
    row["dist8_par4"] = ev_sel([cand[i] for i in par8]) or base
    # 距離top4 + 圏外 par 最大1本(augment)
    outs = np.arange(4, N_CAND)
    if len(outs):
        addi = outs[int(np.argmax(np.nan_to_num(par[outs], nan=-1)))]
        row["dist4_augpar"] = ev_sel([cand[i] for i in range(4)] + [cand[addi]]) or base
    else:
        row["dist4_augpar"] = base
    # par を距離で回帰した残差(距離から独立な平行成分)上位4
    m = np.isfinite(par)
    if m.sum() >= 4:
        A = np.c_[dist[m], np.ones(m.sum())]
        coef, *_ = np.linalg.lstsq(A, par[m], rcond=None)
        resid = np.full(N_CAND, -np.inf)
        resid[m] = par[m] - (A @ coef)
        ro = np.argsort(-resid)
        row["parresid_top4"] = ev_sel([cand[i] for i in ro[:4]]) or base
    else:
        row["parresid_top4"] = base

    # hetero-nugget: par3d を制御点重みに(平行でない井にペナルティ)。全12候補使用。
    nms_s = sorted(cand, key=lambda n: blocks[n][0])
    idxs = np.concatenate([np.arange(*blocks[nm]) for nm in nms_s])
    parmap = {cand[i]: par[i] for i in range(N_CAND)}
    tau_full = np.concatenate([
        np.full(blocks[nm][1] - blocks[nm][0],
                (1.0 - parmap[nm]) if np.isfinite(parmap[nm]) else 1.0)
        for nm in nms_s])
    n = len(idxs)
    if n > U.N_CAP:
        st = int(np.ceil(n / U.N_CAP)); sel_h = idxs[::st]; tau_h = tau_full[::st]
    else:
        sel_h = idxs; tau_h = tau_full
    for a in HET_A:
        fp = U.cov_forms_predict_base(sel_h, Xe, Ye, Ze, cloud, vgm, a * tau_h)
        if fp is None:
            row[f"wpar_a{a}"] = base; continue
        _, Bs = fp
        final, _, _ = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw)
        row[f"wpar_a{a}"] = U.rmse(final[ev], true_ev)
    return row


def pooled(df, c):
    m = df[c].notna()
    return float(np.sqrt((df.loc[m, c] ** 2 * df.loc[m, "n_ev"]).sum()
                         / df.loc[m, "n_ev"].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    files = sorted(glob.glob(str(U.INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[BUILD] reference + 方向ベクトル ...", flush=True)
    ref, cloud, blocks = U.build_reference(files)
    vgm = U.load_variograms()
    groups = U.load_groups()
    ref["grp"] = ref.index.map(lambda x: groups.get(x, -999))
    dirs = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        d = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT_input"]).dropna(
            subset=["X", "Y", "Z"])
        dirs[w] = well_dirs(d)
    ev_files = files if args.limit is None else files[: args.limit]
    print(f"[RUN] wells={len(ev_files)} procs={args.procs}", flush=True)

    from multiprocessing import Pool
    rows = []; t0 = time.time()
    with Pool(args.procs, initializer=_init,
              initargs=(ref, cloud, blocks, vgm, dirs)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, ev_files, chunksize=2)):
            if r:
                rows.append(r)
            if (i + 1) % 100 == 0 or (i + 1) == len(ev_files):
                dfr = pd.DataFrame(rows)
                dfr.to_csv(HERE / "exp190_selection.csv", index=False)
                print(f"  [{i+1}/{len(ev_files)}] {(time.time()-t0)/60:.1f}m "
                      f"base={pooled(dfr,'dist_top4'):.4f} "
                      f"par_top4={pooled(dfr,'par_top4'):.4f}", flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(HERE / "exp190_selection.csv", index=False)

    print("\n=== ladder(pooled 全773) ===", flush=True)
    print(f"  参照: base(dist4)=10.6414 / oracle井選択(exp188)=6.75 / o12単一=8.08", flush=True)
    cols = [c for c in dfr.columns if c not in ("well", "n_ev")]
    for c, v in sorted(((c, pooled(dfr, c)) for c in cols), key=lambda t: t[1]):
        d = v - pooled(dfr, "dist_top4")
        print(f"  {c:16s}: {v:.4f} (Δbase {d:+.4f})", flush=True)

    # bootstrap: 有望手法の Δ vs base
    print("\n=== bootstrap(2000) Δ vs base ===", flush=True)
    rng = np.random.default_rng(0)
    for c in ["par_top4", "distpar_prod", "dist8_par4", "dist4_augpar",
              "parresid_top4", "wpar_a1.0"]:
        if c not in dfr:
            continue
        ds = []
        for _ in range(2000):
            ii = rng.integers(0, len(dfr), len(dfr))
            s = dfr.iloc[ii]
            ds.append(pooled(s, c) - pooled(s, "dist_top4"))
        ds = np.array(ds)
        sig = "★改善" if np.percentile(ds, 97.5) < 0 else (
            "悪化" if np.percentile(ds, 2.5) > 0 else "有意差なし")
        print(f"  {c:16s}: {pooled(dfr,c)-pooled(dfr,'dist_top4'):+.4f} "
              f"[{np.percentile(ds,2.5):+.4f},{np.percentile(ds,97.5):+.4f}] {sig}",
              flush=True)
    print(f"\n[done] {(time.time()-t0)/60:.1f}m -> exp190_selection.csv", flush=True)


if __name__ == "__main__":
    main()
