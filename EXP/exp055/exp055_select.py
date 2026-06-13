"""
exp055(続) — 外挿度合い(ベクトル和)で **近傍井の選択** を改善する案の実装・検証

ユーザー提案:
  現状の近傍選択は「坑道中央値が最も近い井を距離で4本」(exp029 offset-UK K=4)。
  これを単純距離でなく **「距離つき外挿度合い」指標を最小化する向きで** 近傍井を選べば、
  距離と方向(片側偏在=外挿)を両立できるはず。

定式化(leak-free; eval点の X,Y のみ使用. TVT真値不使用):
  対象井の eval 点群を q とし、候補井集合 S(井重心 c_j)について
    D̄(S) = mean_j |c_j − tx,ty|                     … 平均距離(現状の距離規準と同じ基準点)
    R(S)  = mean over eval点 q of |Σ_j (c_j−q)/|c_j−q|| / |S|   … ベクトル和(片側偏在=外挿度, exp055)
    J(S)  = D̄(S) · (1 + λ·R(S))                      … 「距離つき外挿度合い」(最小化対象)
  探索: 最近傍 M 本のプールから K=4 本の部分集合を **全列挙** して J 最小を選ぶ。
    λ=0 → D̄ 最小 = 最近傍4本 = 現状 baseline と**厳密一致**(プール内で平均距離最小の4-部分集合=最近4本)。
    λ↑  → 距離を少し犠牲にしても R(片側性)を下げる(eval点を囲む)向きへ。M=到達許容範囲。
  別案 sector: eval 重心まわりを K 扇形に分け各扇の最近井(方向被覆をパラメタ無しで担保)。

★施策はここ(=どの K 本を選ぶか)だけ。選んだ後のクリギング/anchor/knerr加重/drift cap/damp/blend は
  exp029 predict_well と**ビット同一**(_predict_given_neighbors)。⇒ 効果は純粋に選択の差。

使い方:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp055/exp055_select.py --mode smoke --limit 40    # 配線/λ0==baseline 確認
  $PY EXP/exp055/exp055_select.py --mode sweep --procs 9     # 全773 sweep → exp055_select_results.pkl
"""
from __future__ import annotations
import argparse, glob, os, sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
sys.path.insert(0, str(HERE.parents[0] / "exp029"))
import exp021_offset_uk as E       # build_reference, fit_global_variograms, krige_uk, _cap_idx, consts
import exp029_compute as C         # (variogram path 経由で final=10.6414 を再現できる構成)
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L, NCAP = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L, E.N_CAP
K = 4


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ----- combos(M,K) のキャッシュ(M毎に一度) -----
_COMBO = {}
def combos_for(M, k=K):
    key = (M, k)
    if key not in _COMBO:
        _COMBO[key] = np.array(list(combinations(range(M), k)), dtype=np.int64)
    return _COMBO[key]


def _eval_unit_vectors(cx, cy, Xe, Ye, cap=32):
    """eval点(間引き)→各候補井重心 の単位ベクトル ux,uy: shape (P_eval, n_cand)。"""
    if len(Xe) > cap:
        s = np.linspace(0, len(Xe) - 1, cap).round().astype(int)
        Xe, Ye = Xe[s], Ye[s]
    ux = cx[None, :] - Xe[:, None]; uy = cy[None, :] - Ye[:, None]
    nr = np.hypot(ux, uy); nr = np.where(nr < 1e-9, 1e-9, nr)
    return ux / nr, uy / nr


def _R_of_set(cx_sel, cy_sel, Xe, Ye, cap=32):
    """選択集合の R(eval点平均の単位ベクトル合成長) を診断用に算出。"""
    ux, uy = _eval_unit_vectors(cx_sel, cy_sel, Xe, Ye, cap)
    return float(np.hypot(ux.mean(1), uy.mean(1)).mean())


def pool_stats(df, w, ref, M, k=K):
    """最近傍Mプールの (well_ids, dist, 重心, eval単位ベクトル, combos, R_all, Dbar_all)。
    R_all/Dbar_all は全 K-部分集合(列挙)についてのベクトル(λ非依存=一度計算で全λ共有)。"""
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    Mm = min(M, len(order))
    pool = order[:Mm]
    pw = oth.index.values[pool]; cx = oth.mx.values[pool]; cy = oth.my.values[pool]; pd_ = d[pool]
    evi = np.where(~df.TVT_input.notna().values)[0]
    Xe = df.X.values[evi]; Ye = df.Y.values[evi]
    ux, uy = _eval_unit_vectors(cx, cy, Xe, Ye)            # (P, Mm)
    comb = combos_for(Mm, k)                                # (Ncomb, k)
    Dbar_all = pd_[comb].mean(axis=1)                       # (Ncomb,)
    sx = ux[:, comb].mean(axis=2); sy = uy[:, comb].mean(axis=2)   # (P, Ncomb)
    R_all = np.hypot(sx, sy).mean(axis=0)                  # (Ncomb,)
    return {"pw": pw, "cx": cx, "cy": cy, "pd": pd_, "Xe": Xe, "Ye": Ye,
            "comb": comb, "Dbar_all": Dbar_all, "R_all": R_all}


def select_distance(df, w, ref, k=K):
    """現状 baseline: 最近傍 k 本(中央値距離)。診断 R/Dbar も返す。"""
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    o = np.argsort(d)[:k]
    pw = oth.index.values[o]
    evi = np.where(~df.TVT_input.notna().values)[0]
    Xe = df.X.values[evi]; Ye = df.Y.values[evi]
    R = _R_of_set(oth.mx.values[o], oth.my.values[o], Xe, Ye)
    return set(pw), R, float(d[o].mean())


def select_dir(st, lam):
    """J(S)=D̄(S)(1+λR(S)) 最小の K-部分集合を列挙から選択。st=pool_stats。"""
    J = st["Dbar_all"] * (1.0 + lam * st["R_all"])
    b = int(np.argmin(J))
    ci = st["comb"][b]
    return set(st["pw"][ci]), float(st["R_all"][b]), float(st["Dbar_all"][b])


def select_sector(df, w, ref, k=K):
    """eval重心まわりを k 扇形に分け各扇の最近井(空扇は距離で補充)。パラメタ無し方向被覆。"""
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    evi = np.where(~df.TVT_input.notna().values)[0]
    qx = df.X.values[evi].mean(); qy = df.Y.values[evi].mean()
    ang = np.arctan2(oth.my.values - qy, oth.mx.values - qx)
    sect = np.floor((ang + np.pi) / (2 * np.pi / k)).astype(int) % k
    chosen = []
    for s in range(k):
        idx = np.where(sect == s)[0]
        if len(idx):
            chosen.append(idx[np.argmin(d[idx])])
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) < k:                                    # 空扇は距離順で補充
        for j in np.argsort(d):
            if j not in chosen:
                chosen.append(j)
            if len(chosen) == k:
                break
    chosen = chosen[:k]
    pw = oth.index.values[chosen]
    R = _R_of_set(oth.mx.values[chosen], oth.my.values[chosen], df.X.values[evi], df.Y.values[evi])
    return set(pw), R, float(d[chosen].mean())


def _predict_given_neighbors(nbw, cloud, vgm, Xe, Ye, Ze, TVTin, kn, aidx, anchor, ax, ay, blend_l=L):
    """exp029 predict_well の選択後を**ビット同一**で再現(nbw=選択済み井集合)。"""
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN:
        return np.full(len(Xe), anchor)
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        form_all = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(Xe), anchor)
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -CAP, CAP); pred = anchor + drift
    damp = float(np.clip(1.0 - (knerr.min() - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    return wgt * pred + (1.0 - wgt) * anchor


# ============================== sweep harness ==============================
CONFIGS = []     # set in main; list of dict(id, strategy, M, lam)
_G = {}
def _init(ref, cloud, vgm, configs):
    # ★configs も worker に渡す(macOS spawn では子プロセスのモジュール global は空のため)
    _G.update(ref=ref, cloud=cloud, vgm=vgm, configs=configs)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, vgm, configs = _G["ref"], _G["cloud"], _G["vgm"], _G["configs"]
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    TVTin = df.TVT_input.values; TVT = df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    Ms = sorted({c["M"] for c in configs if c["strategy"] == "dir"})
    stats = {M: pool_stats(df, w, ref, M) for M in Ms}
    out = {}
    for cfg in configs:
        s = cfg["strategy"]
        if s == "distance":
            nbw, R, Db = select_distance(df, w, ref)
        elif s == "dir":
            nbw, R, Db = select_dir(stats[cfg["M"]], cfg["lam"])
        elif s == "sector":
            nbw, R, Db = select_sector(df, w, ref)
        else:
            continue
        pred = _predict_given_neighbors(nbw, cloud, vgm, Xe, Ye, Ze, TVTin, kn, aidx, anchor, ax, ay)
        out[cfg["id"]] = (rmse(pred[ev], TVT[ev]), int(ev.sum()), anchor, R, Db)
    return w, out


def run_sweep(procs, limit=None):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    print(f"[sweep] reference from {len(files)} wells; configs={len(CONFIGS)}")
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    if procs and procs > 1:
        from multiprocessing import Pool
        with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm, CONFIGS)) as pool:
            res = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm, CONFIGS)
        res = [r for r in (_work(f) for f in files) if r]

    tg = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    tg = tg[tg.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    out = {}
    for cfg in CONFIGS:
        rows = {w: o[cfg["id"]] for w, o in res if cfg["id"] in o}
        d = pd.DataFrame.from_dict(rows, orient="index",
                                   columns=["rmse", "n", "anchor", "R", "Dbar"])
        d.index.name = "wid"; d["tw_group"] = d.index.map(tg)
        out[cfg["id"]] = d
    pd.to_pickle({"configs": CONFIGS, "results": out}, HERE / "exp055_select_results.pkl")

    # 集計
    n0 = out[CONFIGS[0]["id"]]["n"].values
    flat_chk = None
    print(f"\n[sweep] wells={len(out[CONFIGS[0]['id']])}")
    print(f"  {'config':28} {'pooled_RMSE':>11} {'Δvs base':>9} {'meanR':>7} {'meanDbar':>9}")
    base_pool = None
    for i, cfg in enumerate(CONFIGS):
        d = out[cfg["id"]]; n = d["n"].values
        pool = float(np.sqrt(np.sum(d["rmse"].values ** 2 * n) / n.sum()))
        if i == 0:
            base_pool = pool
        mr = float((d["R"].values * n).sum() / n.sum())
        mdb = float((d["Dbar"].values * n).sum() / n.sum())
        print(f"  {cfg['id']:28} {pool:>11.4f} {pool-base_pool:>+9.4f} {mr:>7.3f} {mdb:>9.0f}")
    print(f"\n[sweep] (baseline=distance K=4 期待 10.6414; flat健全性は analyze で)")
    print("[done] exp055_select_results.pkl")
    return out


def smoke(limit):
    """配線確認 + λ=0(dir) が distance baseline と一致するか。"""
    global CONFIGS
    CONFIGS = [
        {"id": "distance", "strategy": "distance", "M": 0, "lam": 0.0},
        {"id": "dir_M12_l0", "strategy": "dir", "M": 12, "lam": 0.0},
        {"id": "dir_M12_l1", "strategy": "dir", "M": 12, "lam": 1.0},
        {"id": "sector", "strategy": "sector", "M": 0, "lam": 0.0},
    ]
    out = run_sweep(procs=0, limit=limit)
    a = out["distance"]["rmse"]; b = out["dir_M12_l0"]["rmse"]
    j = a.index.intersection(b.index)
    diff = float(np.abs(a.loc[j].values - b.loc[j].values).max())
    print(f"\n[smoke] max|distance − dir_M12_λ0| per-well rmse = {diff:.3e} "
          f"({'OK 一致' if diff < 1e-9 else '✗ 不一致=配線バグ'})")


def main():
    global CONFIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "sweep"], default="sweep")
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.mode == "smoke":
        smoke(a.limit or 40)
        return
    lam_grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    CONFIGS = [{"id": "distance", "strategy": "distance", "M": 0, "lam": 0.0}]
    for lam in lam_grid:
        CONFIGS.append({"id": f"dir_M12_l{lam:g}", "strategy": "dir", "M": 12, "lam": lam})
    for lam in [1.0, 2.0, 4.0]:
        CONFIGS.append({"id": f"dir_M20_l{lam:g}", "strategy": "dir", "M": 20, "lam": lam})
    CONFIGS.append({"id": "sector", "strategy": "sector", "M": 0, "lam": 0.0})
    run_sweep(procs=a.procs, limit=a.limit)


if __name__ == "__main__":
    main()
