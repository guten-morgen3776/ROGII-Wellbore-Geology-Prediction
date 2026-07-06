"""
exp191 — マルチゲート参照選択: メニュー候補の UK 評価 + leak-free ゲート特徴。

依頼(ユーザ): base(距離+typewell group)が最適とは思えない。距離/typewell group/平行度/局所構造フィット等を
ゲートとして複数使い、閾値を調整して参照選択を最適化するマルチゲート機構を構築し最適解を探せ。

本スクリプトは各 well で複数の「参照選択メニュー」(base からの操作)を UK 評価して真の per-well RMSE を出し、
同時に各メニューを選ぶ/選ばないを決めるための leak-free ゲート特徴(pre-PS knerr / backtest margin /
group / 平行度 / 距離分布)を記録する。multigate.py が oracle 上限と leak-free 機構を組む。

候補プール = 最近傍16 ∪ 同group最近傍4(exp188 と同じ)。base = 距離top4(検算 10.6414)。
UK ハーネスは exp188/189/190 の uklib(検証済, dist_top4=10.6414 厳密再現)。leak-free: メニュー操作と
ゲート特徴は距離/group/幾何/pre-PS TVT のみ。arm_rmse(真値評価)はラベルとしてのみ保存。
"""
from __future__ import annotations
import argparse, sys, glob, os, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP189 = HERE.parents[0] / "exp189"
EXP190 = HERE.parents[0] / "exp190"
sys.path.insert(0, str(EXP189)); sys.path.insert(0, str(EXP190))
import uklib as U  # noqa: E402
from parallelism import well_dirs  # noqa: E402

POOL_NEAR = 16
POOL_SAME = 4
HOR = 85.0
RAD = [2000.0, 4000.0, 8000.0]
BT_FRACS = [0.25, 0.5]
BT_MIN_CUT = 150.0
MIN_HELD = 30
MIN_PRE = 200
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
    lat_rows = np.where(lat_kn)[0]
    lat_span = float(md_ps - MD[lat_rows[0]]) if len(lat_rows) else 0.0
    bt_cuts = [max(BT_MIN_CUT, f * lat_span) for f in BT_FRACS]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    tg = ref.at[w, "grp"]
    same = oth.grp.values == tg
    pool = list(names[order[:POOL_NEAR]])
    si = np.where(same)[0]; si = si[np.argsort(d[si])]
    for ix in si[:POOL_SAME]:
        if names[ix] not in pool:
            pool.append(names[ix])
    rank = {names[order[i]]: i for i in range(len(order))}
    S4 = list(names[order[:4]])
    tw = dirs.get(w)
    uev3 = tw["ev"]["u3"] if (tw and tw["ev"]) else None
    uevxy = tw["ev"]["uxy"] if (tw and tw["ev"]) else None

    evp = np.c_[Xe[ev], Ye[ev]][::50]

    def dmin(nm):
        s, e = blocks[nm]
        px = cloud["X"][s:e]; py = cloud["Y"][s:e]
        return np.hypot(px[:, None] - evp[None, :, 0],
                        py[:, None] - evp[None, :, 1]).min(1)

    def sel_wells(nms):
        return U.wells_to_sel(nms, blocks)

    def sel_rad(nms, r):
        nms_s = sorted(nms, key=lambda n: blocks[n][0])
        idxs = np.concatenate([np.arange(*blocks[nm]) for nm in nms_s])
        dm = np.concatenate([dmin(nm) for nm in nms_s])
        idxs = idxs[dm <= r]
        return U.cap_idx(idxs) if len(idxs) >= U.MIN_NB_PTS else None

    def uk(sel, ret_ks=False):
        if sel is None or len(sel) < U.MIN_NB_PTS:
            return (None, None) if ret_ks else None
        fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm)
        if fp is None:
            return (None, None) if ret_ks else None
        _, Bs = fp
        final, ks, P = U.anchored_final(Bs, aidx, anchor, kn, TVTin, dw)
        return (final, (ks, P)) if ret_ks else final

    def rmse_ev(final):
        return U.rmse(final[ev], true_ev) if final is not None else np.nan

    def knerr_lat(final):
        return U.rmse(final[lat_kn], TVTin[lat_kn]) if final is not None else np.nan

    def backtest(sel, cut):
        if sel is None:
            return np.nan
        fp = U.forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm)
        if fp is None:
            return np.nan
        _, Bs = fp
        cand_rows = np.where(lat_kn & (MD <= md_ps - cut))[0]
        if len(cand_rows) == 0:
            return np.nan
        ps2 = int(cand_rows[-1])
        held = kn & (idx_all > ps2); pre = kn & (idx_all < ps2)
        if held.sum() < MIN_HELD or pre.sum() < MIN_PRE:
            return np.nan
        anc2 = float(TVTin[ps2])
        P2 = anc2 + Bs - Bs[:, ps2][:, None]
        ks2 = np.array([U.rmse(P2[j][pre], TVTin[pre]) for j in range(len(P2))])
        dw2 = np.exp(-np.hypot(Xe - Xe[ps2], Ye - Ye[ps2]) / U.BLEND_L)
        fin2 = U.assemble(P2, ks2, dw2, anc2)
        return U.rmse(fin2[held], TVTin[held])

    def bt_mean(sel):
        return np.nanmean([backtest(sel, c) for c in bt_cuts])

    # ---- メニュー候補(base からの操作) ----
    menu = {}
    menu["base"] = S4
    menu["K3"] = list(names[order[:3]])
    menu["K5"] = list(names[order[:5]])
    menu["K6"] = list(names[order[:6]])
    # group augment(同group最近傍で圏外の1本を追加)
    gcand = [nm for nm in pool if oth.at[nm, "grp"] == tg and nm not in S4]
    menu["group_aug"] = S4 + gcand[:1] if gcand else S4
    # 平行 augment(圏外 rank4-15 で平行度最大1本)
    outs = [nm for nm in pool if nm not in S4]
    if outs and uev3 is not None:
        par_out = {nm: (abs(float(np.dot(uev3, dirs[nm]["hz"]["u3"])))
                        if (dirs.get(nm) and dirs[nm]["hz"]) else -1) for nm in outs}
        bestpar = max(par_out, key=par_out.get)
        menu["par_aug"] = S4 + [bestpar]
    else:
        menu["par_aug"] = S4
    # knerr augment / swap(局所構造フィット)
    kn_out = {}
    for nm in outs:
        f = uk([nm])
        kn_out[nm] = knerr_lat(f)
    kn_base = {nm: knerr_lat(uk([nm])) for nm in S4}
    if kn_out:
        best_out = min(kn_out, key=lambda n: (kn_out[n] if np.isfinite(kn_out[n]) else 1e9))
        menu["knerr_aug"] = S4 + [best_out]
        worst_in = max(kn_base, key=lambda n: (kn_base[n] if np.isfinite(kn_base[n]) else -1))
        menu["knerr_swap"] = [nm for nm in S4 if nm != worst_in] + [best_out]
    else:
        menu["knerr_aug"] = S4; menu["knerr_swap"] = S4

    # ---- UK 評価(真の RMSE) ----
    rows = []
    base_final = uk(sel_wells(S4))
    base_bt = bt_mean(sel_wells(S4))
    for name, nms in menu.items():
        sel = sel_wells(nms)
        fin = uk(sel)
        rows.append(dict(menu=name, wells="|".join(nms), n_ref=len(nms)))
        rows[-1]["rmse"] = rmse_ev(fin)
        rows[-1]["knerr"] = knerr_lat(fin)
        rows[-1]["bt"] = bt_mean(sel) if name in ("base", "group_aug", "par_aug",
                                                   "knerr_aug", "knerr_swap") else np.nan
    # rad メニュー(base の制御点フィルタ)
    for r in RAD:
        sel = sel_rad(S4, r)
        fin = uk(sel)
        rows.append(dict(menu=f"rad{int(r)}", wells="|".join(S4), n_ref=4,
                         rmse=rmse_ev(fin), knerr=knerr_lat(fin),
                         bt=bt_mean(sel) if r == 4000 else np.nan))

    out = pd.DataFrame(rows)
    out["well"] = w; out["n_ev"] = n_ev
    # leak-free ゲート特徴(well レベル)
    out["base_bt"] = base_bt
    out["is_grp_boundary"] = int(rank.get(gcand[0], 99) >= 4) if gcand else 0
    out["n_grp_pool"] = len(gcand)
    out["d1"] = float(d[order[0]]); out["d4"] = float(d[order[3]])
    out["dspread"] = float(d[order[3]] - d[order[0]])
    out["extrap_len"] = float(MD[ev].max() - md_ps)
    out["kn_base_worst"] = max([v for v in kn_base.values() if np.isfinite(v)] or [np.nan])
    out["kn_out_best"] = min([v for v in kn_out.values() if np.isfinite(v)] or [np.nan])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    files = sorted(glob.glob(str(U.INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[BUILD] reference + 方向ベクトル ...", flush=True)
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
    parts = []; t0 = time.time()
    with Pool(args.procs, initializer=_init,
              initargs=(ref, cloud, blocks, vgm, dirs)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, ev_files, chunksize=2)):
            if r is not None:
                parts.append(r)
            if (i + 1) % 100 == 0 or (i + 1) == len(ev_files):
                pd.concat(parts).to_csv(HERE / "exp191_menu.csv", index=False)
                cur = pd.concat(parts)
                bp = cur[cur.menu == "base"]
                pooled = np.sqrt((bp.rmse ** 2 * bp.n_ev).sum() / bp.n_ev.sum())
                print(f"  [{i+1}/{len(ev_files)}] {(time.time()-t0)/60:.1f}m "
                      f"base_pooled={pooled:.4f}", flush=True)
    full = pd.concat(parts)
    full.to_csv(HERE / "exp191_menu.csv", index=False)

    # 検算 + メニュー別 pooled + oracle
    def pooled(sub):
        m = sub.rmse.notna()
        return float(np.sqrt((sub.rmse[m] ** 2 * sub.n_ev[m]).sum() / sub.n_ev[m].sum()))
    print("\n=== メニュー別 pooled(全773) ===", flush=True)
    piv = full.pivot_table(index="well", columns="menu", values="rmse")
    nev = full.groupby("well").n_ev.first()
    base = float(np.sqrt((piv["base"] ** 2 * nev).sum() / nev.sum()))
    print(f"  base(検算 10.6414): {base:.4f}", flush=True)
    for mname in [c for c in piv.columns if c != "base"]:
        v = piv[mname].fillna(piv["base"])
        p = float(np.sqrt((v ** 2 * nev).sum() / nev.sum()))
        print(f"  {mname:12s}: {p:.4f} ({p-base:+.4f})", flush=True)
    orc = piv.min(axis=1)
    orc_p = float(np.sqrt((orc ** 2 * nev).sum() / nev.sum()))
    print(f"\n  ★メニュー oracle(完璧判定上限): {orc_p:.4f} ({orc_p-base:+.4f})", flush=True)
    print(f"[done] {(time.time()-t0)/60:.1f}m -> exp191_menu.csv", flush=True)


if __name__ == "__main__":
    main()
