"""
exp192 — 【土台訂正】exp117(=距離top4 + typewell-group augment, honest CV 10.6217)を正しい base にして
マルチゲート(GATE1=backtest-gated rad4000 等)を測り直す。

背景: exp188-191 で私は base を素の距離top4(10.6414)と取り違えていた。ユーザ本線 base は一貫して exp117。
本スクリプトは exp117 の augment 近傍選択を厳密移植し base=10.6217 を検算した上で、その土台に対する
各レバー(rad2000/4000/8000, GATE1=backtest-gated rad4000)の改善を honest 773 + typewell-group 5fold CV +
bootstrap で測る。UK ハーネスは exp189 uklib(検証済)。leak-free: 距離/group/幾何/pre-PS backtest のみ。
"""
from __future__ import annotations
import argparse, sys, glob, os, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP189 = HERE.parents[0] / "exp189"
sys.path.insert(0, str(EXP189))
import uklib as U  # noqa: E402

N_CAND = 12
RAD = [2000.0, 4000.0, 8000.0]
BT_FRACS = [0.25, 0.5]
BT_MIN_CUT = 150.0
MIN_HELD = 30
MIN_PRE = 200
HOR = 85.0
N_AUG = 1
_G = {}


def _init(ref, cloud, blocks, vgm):
    _G.update(ref=ref, cloud=cloud, blocks=blocks, vgm=vgm)


def exp117_base_wells(names, order, d, same):
    """exp117 group_uk.select_neighbors(mode=augment, k=4, n_aug=1) を厳密移植。
    距離top4 + 同group最近傍1本(圏外なら追加)。"""
    chosen = list(order[:4])
    si = np.where(same)[0]
    si = si[np.argsort(d[si])]
    for ix in si[:N_AUG]:
        if int(ix) not in chosen:
            chosen.append(int(ix))
    return [names[i] for i in chosen]


def process(fpath):
    try:
        return _proc(fpath)
    except Exception as e:
        print(f"[ERR] {os.path.basename(fpath)}: {type(e).__name__}: {e}", flush=True)
        return None


def _proc(fpath):
    ref = _G["ref"]; cloud = _G["cloud"]; blocks = _G["blocks"]; vgm = _G["vgm"]
    w = os.path.basename(fpath).split("__")[0]
    df = pd.read_csv(fpath).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; MD = df.MD.values
    TVTin = df.TVT_input.values; true_ev = df.TVT.values[ev]
    aidx = int(np.where(kn)[0][-1]); anchor = float(TVTin[aidx])
    md_ps = MD[aidx]; n_ev = int(ev.sum())
    dw = np.exp(-np.hypot(Xe - Xe[aidx], Ye - Ye[aidx]) / U.BLEND_L)
    idx_all = np.arange(len(df))
    incl = U.incl_deg(df).values; hor = incl >= HOR
    lat_kn = kn & hor
    if lat_kn.sum() < 50:
        lat_kn = kn.copy()
    lr = np.where(lat_kn)[0]
    lat_span = float(md_ps - MD[lr[0]]) if len(lr) else 0.0
    bt_cuts = [max(BT_MIN_CUT, f * lat_span) for f in BT_FRACS]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    tg = ref.at[w, "grp"]
    same = oth.grp.values == tg
    e117 = exp117_base_wells(names, order, d, same)     # ★exp117 base

    evp = np.c_[Xe[ev], Ye[ev]][::50]

    def dmin(nm):
        s, e = blocks[nm]
        return np.hypot(cloud["X"][s:e][:, None] - evp[None, :, 0],
                        cloud["Y"][s:e][:, None] - evp[None, :, 1]).min(1)

    def uk(sel):
        if sel is None or len(sel) < U.MIN_NB_PTS:
            return None
        fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm)
        if fp is None:
            return None
        _, Bs = fp
        return U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw)[0], Bs

    def rmse_ev(fin):
        return U.rmse(fin[ev], true_ev) if fin is not None else np.nan

    def sel_rad(nms, r):
        nms_s = sorted(nms, key=lambda n: blocks[n][0])
        idxs = np.concatenate([np.arange(*blocks[nm]) for nm in nms_s])
        dm = np.concatenate([dmin(nm) for nm in nms_s])
        idxs = idxs[dm <= r]
        return U.cap_idx(idxs) if len(idxs) >= U.MIN_NB_PTS else None

    def backtest(Bs, cut):
        if Bs is None:
            return np.nan
        cr = np.where(lat_kn & (MD <= md_ps - cut))[0]
        if len(cr) == 0:
            return np.nan
        ps2 = int(cr[-1]); held = kn & (idx_all > ps2); pre = kn & (idx_all < ps2)
        if held.sum() < MIN_HELD or pre.sum() < MIN_PRE:
            return np.nan
        anc2 = float(TVTin[ps2])
        P2 = anc2 + Bs - Bs[:, ps2][:, None]
        ks2 = np.array([U.rmse(P2[j][pre], TVTin[pre]) for j in range(len(P2))])
        dw2 = np.exp(-np.hypot(Xe - Xe[ps2], Ye - Ye[ps2]) / U.BLEND_L)
        return U.rmse(U.assemble(P2, ks2, dw2, anc2)[held], TVTin[held])

    def bt_mean(Bs):
        return np.nanmean([backtest(Bs, c) for c in bt_cuts])

    row = dict(well=w, n_ev=n_ev)
    # exp117 base
    r117 = uk(U.wells_to_sel(e117, blocks))
    row["e117_base"] = rmse_ev(r117[0]) if r117 else np.nan
    bt_117 = bt_mean(r117[1]) if r117 else np.nan
    # exp117 base + rad フィルタ(制御点を eval帯 rad ft に絞る)
    for r in RAD:
        sel = sel_rad(e117, r)
        res = uk(sel)
        row[f"e117_rad{int(r)}"] = rmse_ev(res[0]) if res else row["e117_base"]
        if r == 4000:
            bt_rad4 = bt_mean(res[1]) if res else np.nan
    # GATE1: backtest(rad4000) <= backtest(exp117 base) なら rad4000, else exp117 base
    row["gate1_switch"] = int(np.isfinite(bt_rad4) and np.isfinite(bt_117)
                              and bt_rad4 <= bt_117)
    row["e117_gate1"] = row["e117_rad4000"] if row["gate1_switch"] else row["e117_base"]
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
    ev_files = files if args.limit is None else files[: args.limit]
    print(f"[RUN] wells={len(ev_files)} procs={args.procs}", flush=True)
    from multiprocessing import Pool
    rows = []; t0 = time.time()
    with Pool(args.procs, initializer=_init, initargs=(ref, cloud, blocks, vgm)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, ev_files, chunksize=2)):
            if r:
                rows.append(r)
            if (i + 1) % 100 == 0 or (i + 1) == len(ev_files):
                pd.DataFrame(rows).to_csv(HERE / "exp192_e117.csv", index=False)
                cur = pd.DataFrame(rows)
                print(f"  [{i+1}/{len(ev_files)}] {(time.time()-t0)/60:.1f}m "
                      f"e117_base={pooled(cur,'e117_base'):.4f}", flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(HERE / "exp192_e117.csv", index=False)
    base = pooled(dfr, "e117_base")
    print(f"\n=== ★検算: exp117 base(augment)={base:.4f} (exp117 README=10.6217) ===", flush=True)
    print(f"\n=== exp117 を土台にした改善(全773) ===", flush=True)
    for c in ["e117_rad2000", "e117_rad4000", "e117_rad8000", "e117_gate1"]:
        p = pooled(dfr, c)
        print(f"  {c:14s}: {p:.4f} ({p-base:+.4f} vs exp117)", flush=True)
    print(f"  gate1 切替井: {int(dfr.gate1_switch.sum())}/{len(dfr)}", flush=True)

    # group-CV(GATE1は閾値フリー→honest=CV) + bootstrap
    groups2 = groups
    dfr["grp"] = dfr.well.map(lambda w: groups2.get(w, -999))
    rng = np.random.default_rng(0)
    ug = np.array(sorted(dfr.grp.unique())); fold = {g: i % 5 for i, g in enumerate(rng.permutation(ug))}
    dfr["fold"] = dfr.grp.map(fold)
    cv_r, cv_n = [], []
    for f in range(5):
        te = dfr[dfr.fold == f]
        cv_r += list(te.e117_gate1.values); cv_n += list(te.n_ev.values)
    cv_g1 = float(np.sqrt((np.array(cv_r) ** 2 * np.array(cv_n)).sum() / np.array(cv_n).sum()))
    print(f"\n  GATE1 honest={pooled(dfr,'e117_gate1'):.4f} / group-CV={cv_g1:.4f} "
          f"(閾値フリー→一致)", flush=True)
    nevv = dfr.n_ev.values; bv = dfr.e117_base.values
    print("\n=== bootstrap(5000) Δ vs exp117 base ===", flush=True)
    for c in ["e117_rad4000", "e117_gate1"]:
        rr = dfr[c].values; ds = []
        for _ in range(5000):
            ii = rng.integers(0, len(nevv), len(nevv))
            a = np.sqrt((rr[ii] ** 2 * nevv[ii]).sum() / nevv[ii].sum())
            b = np.sqrt((bv[ii] ** 2 * nevv[ii]).sum() / nevv[ii].sum())
            ds.append(a - b)
        ds = np.array(ds)
        sig = "★改善(有意)" if np.percentile(ds, 97.5) < 0 else (
            "悪化(有意)" if np.percentile(ds, 2.5) > 0 else "有意差なし")
        print(f"  {c:14s}: {pooled(dfr,c)-base:+.4f} "
              f"[{np.percentile(ds,2.5):+.4f},{np.percentile(ds,97.5):+.4f}] "
              f"P(Δ<0)={np.mean(ds<0):.3f} {sig}", flush=True)
    print(f"[done] {(time.time()-t0)/60:.1f}m -> exp192_e117.csv", flush=True)


if __name__ == "__main__":
    main()
