"""
exp190 Q2 — 平行度の使い方: 参照井「全体」を入れるか、ターゲット評価ゾーンと平行な「一部区間」だけを
切り出して制御点にするか。

各参照井の各点の局所接線(XY)とターゲット評価ゾーン方向 uev_xy のコサイン |t·uev|>thr の点だけを
制御点に採用(不足時は全体 fallback)。thr を掃引。
比較: base(dist top4 全体) / dist4 を平行区間に切る / par top4(平行度で選択) を平行区間に切る /
      平行区間 + 評価ゾーンXY近傍(rad)。

leak-free: uev_xy=ターゲット評価ゾーン XY 方向(既知幾何), 接線=参照井幾何。UK ハーネスは exp188/189 と同一。
検算: dist_top4_full = 10.6414 厳密再現。
"""
from __future__ import annotations
import argparse, sys, glob, os, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP189 = HERE.parents[0] / "exp189"
sys.path.insert(0, str(EXP189)); sys.path.insert(0, str(HERE))
import uklib as U  # noqa: E402
from parallelism import well_dirs  # noqa: E402

N_CAND = 12
THR = [0.7, 0.8, 0.9, 0.95, 0.99]
MIN_SEG = 5
_G = {}


def _init(ref, cloud, blocks, vgm, dirs):
    _G.update(ref=ref, cloud=cloud, blocks=blocks, vgm=vgm, dirs=dirs)


def partial_idx(cand_wells, uev_xy, thr, blocks, cloud):
    """各参照井を平行区間(|接線·uev|>thr)に切って index を返す。不足時その井は全体。"""
    segs = []
    for nm in sorted(cand_wells, key=lambda n: blocks[n][0]):
        s, e = blocks[nm]; n = e - s
        if n < MIN_SEG:
            segs.append(np.arange(s, e)); continue
        X = cloud["X"][s:e]; Y = cloud["Y"][s:e]
        tx = np.gradient(X); ty = np.gradient(Y)
        tn = np.hypot(tx, ty) + 1e-12
        cos = np.abs((tx * uev_xy[0] + ty * uev_xy[1]) / tn)
        keep = cos > thr
        segs.append(s + np.where(keep)[0] if keep.sum() >= MIN_SEG
                    else np.arange(s, e))
    idxs = np.concatenate(segs)
    return U.cap_idx(idxs)


def process(fpath):
    try:
        return _proc(fpath)
    except Exception as e:
        print(f"[ERR] {os.path.basename(fpath)}: {e}", flush=True)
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
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    cand = list(names[order[:N_CAND]])
    tw = dirs.get(w)
    if tw is None or tw["ev"] is None:
        return None
    uev = tw["ev"]["uxy"]
    par = np.array([abs(float(np.dot(tw["ev"]["u3"], dirs[nm]["hz"]["u3"])))
                    if (dirs.get(nm) and dirs[nm]["hz"]) else np.nan for nm in cand])

    def ev_of(sel):
        if len(sel) < U.MIN_NB_PTS:
            return None
        fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm)
        if fp is None:
            return None
        _, Bs = fp
        final, _, _ = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw)
        return U.rmse(final[ev], true_ev)

    dist4 = [cand[i] for i in range(4)]
    par4 = [cand[i] for i in np.argsort(-np.nan_to_num(par, nan=-1))[:4]]
    row = dict(well=w, n_ev=int(ev.sum()))
    row["dist4_full"] = ev_of(U.wells_to_sel(dist4, blocks)) or np.nan
    base = row["dist4_full"]
    for thr in THR:
        r = ev_of(partial_idx(dist4, uev, thr, blocks, cloud))
        row[f"dist4_par{thr}"] = r if r is not None else base
        r2 = ev_of(partial_idx(par4, uev, thr, blocks, cloud))
        row[f"par4_par{thr}"] = r2 if r2 is not None else base
    # 平行区間の平均採用率(診断: どれだけ切られるか)
    kept = []
    for nm in dist4:
        s, e = blocks[nm]; n = e - s
        if n < MIN_SEG:
            kept.append(1.0); continue
        X = cloud["X"][s:e]; Y = cloud["Y"][s:e]
        gx = np.gradient(X); gy = np.gradient(Y); tn = np.hypot(gx, gy) + 1e-12
        cos = np.abs((gx * uev[0] + gy * uev[1]) / tn)
        kept.append(float((cos > 0.9).mean()))
    row["kept_frac_thr0.9"] = float(np.mean(kept))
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
    ref, cloud, blocks = U.build_reference(files)
    vgm = U.load_variograms()
    groups = U.load_groups(); ref["grp"] = ref.index.map(lambda x: groups.get(x, -999))
    dirs = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        dd = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT_input"]).dropna(
            subset=["X", "Y", "Z"])
        dirs[w] = well_dirs(dd)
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
                pd.DataFrame(rows).to_csv(HERE / "exp190_partial.csv", index=False)
                print(f"  [{i+1}/{len(ev_files)}] {(time.time()-t0)/60:.1f}m", flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(HERE / "exp190_partial.csv", index=False)
    base = pooled(dfr, "dist4_full")
    print(f"\n=== ladder(pooled 全773) base dist4_full={base:.4f} ===", flush=True)
    print(f"  平行区間の平均採用率(thr0.9)={dfr['kept_frac_thr0.9'].mean():.1%} "
          f"(1.0=切られない=みんな平行)", flush=True)
    cols = [c for c in dfr.columns if c.startswith(("dist4_par", "par4_par"))]
    for c, v in sorted(((c, pooled(dfr, c)) for c in cols), key=lambda t: t[1]):
        print(f"  {c:16s}: {v:.4f} (Δbase {v-base:+.4f})", flush=True)
    # bootstrap 有望手法
    rng = np.random.default_rng(0)
    print("\n=== bootstrap(2000) Δ vs base ===", flush=True)
    for c in ["dist4_par0.9", "dist4_par0.95", "dist4_par0.99", "par4_par0.9"]:
        ds = []
        for _ in range(2000):
            ii = rng.integers(0, len(dfr), len(dfr)); s = dfr.iloc[ii]
            ds.append(pooled(s, c) - pooled(s, "dist4_full"))
        ds = np.array(ds)
        sig = "★改善" if np.percentile(ds, 97.5) < 0 else (
            "悪化" if np.percentile(ds, 2.5) > 0 else "有意差なし")
        print(f"  {c:16s}: {pooled(dfr,c)-base:+.4f} "
              f"[{np.percentile(ds,2.5):+.4f},{np.percentile(ds,97.5):+.4f}] {sig}", flush=True)
    print(f"[done] {(time.time()-t0)/60:.1f}m -> exp190_partial.csv", flush=True)


if __name__ == "__main__":
    main()
