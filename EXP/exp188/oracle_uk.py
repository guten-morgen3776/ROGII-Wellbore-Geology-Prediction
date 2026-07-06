"""
exp188 — UK 近傍選択の per-well oracle 探索(井選択 × 使用部分 × 地層選択)

依頼(ユーザ): exp117 の UK(単純距離+typewell group で点群→kriging)の近傍選択を動的化したい。
その前段として well 単位で「どういう選び方を UK に入れれば誤差最小か」を oracle で探索する。
変数化: (1)どの坑道を選ぶか (2)坑道のどの部分を使うか (3)どの地層(6 FORMS)を推定に使うか。
統一的に選べるか(学習可能性)は問わない = ceiling 測定。

ハーネス: exp117/group_uk.py(=exp029 転記; reference/variogram/krige/anchor/damp)を厳密踏襲。
検算アンカー: flat=15.9099 / dist_k4=10.6414 / K-sweep(exp029表) / oracle-K≈9.584(exp029)。

高速化: kriging 重み lam は制御点値に非依存で A が厳密対称なことを使い、
lam^T v = (A^{-1} [v;0])^T [g0;f0] の双対で 1 RHS 解に置換(数学的に厳密等価)。
--exact-check N で元の krige_uk(行列RHS版)との bit レベル照合が可能。

oracle 軸:
  A: K-prefix oracle  K∈{1,2,3,4,5,6,8,10,12,16,20,30}(距離順prefix)
  B: 自由部分集合 greedy forward(候補=最近傍16∪同group最近傍4, ≤8本)
  C: 使用部分(md半分/四分位, eval帯近傍 半径/割合) + per-neighbor 座標greedy
  D: 地層部分集合(63通り, knerr重み/damp はハーネス準拠で部分集合内再計算) … 全configで常時計算
  F: 地層ごとに別の制御点セット(評価済config から per-form 最良合成)
  Joint: 全評価config × 63 form部分集合の per-well 最小(真のjointの下界)
"""
from __future__ import annotations
import argparse, glob, json, os, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "input"
EXP029 = ROOT / "EXP" / "exp029"

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6

K_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30]
K_GRID_029 = [3, 4, 5, 6, 8, 10, 12, 16, 20, 30]      # exp029 oracle-K 再現用
EXP029_KREF = {3: 10.864, 4: 10.6414, 5: 10.702, 6: 10.791, 8: 10.769,
               10: 10.818, 12: 10.874, 16: 11.043, 20: 11.118, 30: 11.305}
POOL_NEAR = 16
POOL_SAME = 4
GREEDY_MAX = 8
EV_SUB = 50
PART_UNIFORM = ["md_h1", "md_h2", "md_q1", "md_q2", "md_q3", "md_q4", "near_half"]
RAD_GRID = [2000.0, 4000.0, 8000.0]
FRAC_GRID = [0.25, 0.5]
PNB_OPTIONS = ["md_h1", "md_h2", "near_half"]


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---- variogram(exp029/group_uk から転記) ----
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def load_variograms():
    jp = EXP029 / "partA_variogram.json"
    assert jp.exists(), f"variogram json が無い: {jp} (exp029 を先に実行)"
    d = json.loads(jp.read_text())
    return {c: d["forms"][c]["resid_fit"] for c in FORMS}


# ---- 元の krige_uk(group_uk.py 転記; --exact-check 用) ----
def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n); A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


def build_reference(files):
    """group_uk.build_reference と同値 + 井→cloud のブロック範囲(数値は不変)。"""
    recs = []; cX, cY = [], []; cF = {c: [] for c in FORMS}
    blocks = {}; pos = 0
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]; n = len(ds)
        blocks[w] = (pos, pos + n); pos += n
        cX.append(ds.X.values.astype(float)); cY.append(ds.Y.values.astype(float))
        for c in FORMS:
            cF[c].append(ds[c].values.astype(float))
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud, blocks


def cap_idx(idx_arr):
    n = len(idx_arr)
    return idx_arr if n <= N_CAP else idx_arr[::int(np.ceil(n / N_CAP))]


def load_groups():
    g = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    return g.to_dict()


# ---- 双対解法による全 form 予測(krige_uk と数学的に厳密等価) ----
def forms_predict(sel, Xe, Ye, Ze, kn, ev, aidx, anchor, TVTin, cloud, vgm):
    """戻り: (forms, P_ev(m×n_ev), knerr(m,)) or None"""
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    Hdd = np.hypot(nX[:, None] - nX[None, :], nY[:, None] - nY[None, :])
    Hdt = np.hypot(nX[:, None] - Xe[None, :], nY[:, None] - Ye[None, :])
    fs, Ps, ks = [], [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        nm_ = int(mm.sum())
        if nm_ < MIN_NB_PTS:
            continue
        if nm_ == len(sel):
            Hs, Ht, Xs, Ys = Hdd, Hdt, nX, nY
        else:
            Hs = Hdd[np.ix_(mm, mm)]; Ht = Hdt[mm]; Xs = nX[mm]; Ys = nY[mm]
        v = fv[mm]
        prm = vgm[c]; f = MODELS[prm["model"]]
        G = f(Hs, prm["c0"], prm["c"], prm["a"]); np.fill_diagonal(G, 0.0)
        cx, cy = Xs.mean(), Ys.mean()
        F = np.c_[np.ones(nm_), Xs - cx, Ys - cy]; p_ = F.shape[1]
        A = np.zeros((nm_ + p_, nm_ + p_))
        A[:nm_, :nm_] = G + RIDGE * np.eye(nm_); A[:nm_, nm_:] = F; A[nm_:, :nm_] = F.T
        b = np.concatenate([v, np.zeros(p_)])
        try:
            lu, piv = lu_factor(A, check_finite=False)
            z = lu_solve((lu, piv), b, check_finite=False)
        except Exception:
            z, *_ = np.linalg.lstsq(A, b, rcond=None)
        g0 = f(Ht, prm["c0"], prm["c"], prm["a"])
        f0 = np.vstack([np.ones(len(Xe)), Xe - cx, Ye - cy])
        form_all = z[:nm_] @ g0 + z[nm_:] @ f0
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        fs.append(c); Ps.append(p[ev]); ks.append(rmse(p[kn], TVTin[kn]))
    if not fs:
        return None
    return fs, np.array(Ps), np.array(ks)


def assemble_full(P_ev, ks, dist_wgt, anchor):
    """ハーネスの最終組立(knerr重み→drift cap→damp blend)を ev 行に制限(点ごと演算なので同値)。"""
    wts = 1.0 / (ks + 1.0); wts = wts / wts.sum()
    pred = (P_ev * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    damp = float(np.clip(1.0 - (ks.min() - 3.0) / 20.0, 0.2, 1.0))
    wgt = damp * dist_wgt
    return wgt * pred + (1.0 - wgt) * anchor


def form_subset_oracle(P_ev, ks, dist_wgt, anchor, true_ev):
    """全非空 form 部分集合の最終RMSE(knerr重み・dampを部分集合内で再計算=ハーネス準拠)。"""
    m = len(ks)
    bits = np.arange(1, 1 << m)
    Msk = ((bits[:, None] >> np.arange(m)) & 1).astype(bool)
    Wm = Msk * (1.0 / (ks + 1.0))[None, :]
    Wm = Wm / Wm.sum(1, keepdims=True)
    predM = Wm @ P_ev
    predM = anchor + np.clip(predM - anchor, -DRIFT_CAP, DRIFT_CAP)
    knmin = np.where(Msk, ks[None, :], np.inf).min(1)
    dampM = np.clip(1.0 - (knmin - 3.0) / 20.0, 0.2, 1.0)
    wgtM = dampM[:, None] * dist_wgt[None, :]
    finalM = wgtM * predM + (1.0 - wgtM) * anchor
    rmseM = np.sqrt(np.mean((finalM - true_ev) ** 2, axis=1))
    return bits, rmseM


# ---------------------------------------------------------------- worker
_G = {}


def _init(ref, cloud, blocks, vgm, stages):
    _G["ref"], _G["cloud"], _G["blocks"], _G["vgm"] = ref, cloud, blocks, vgm
    _G["stages"] = stages


def process_well(fpath):
    try:
        return _process_well(fpath)
    except Exception as e:  # 1井の例外でラン全体を殺さない(レビュー指摘)
        print(f"[ERR] {os.path.basename(fpath)}: {type(e).__name__}: {e}", flush=True)
        return None


def _process_well(fpath):
    ref = _G["ref"]; cloud = _G["cloud"]; blocks = _G["blocks"]; vgm = _G["vgm"]
    stages = _G["stages"]
    t0 = time.time()
    w = os.path.basename(fpath).split("__")[0]
    df = pd.read_csv(fpath).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
    TVTin = df.TVT_input.values; TVTtrue = df.TVT.values
    aidx = int(np.where(kn)[0][-1]); anchor = float(TVTin[aidx])
    ax, ay = Xe[aidx], Ye[aidx]
    n_ev = int(ev.sum()); true_ev = TVTtrue[ev]
    dist_wgt = np.exp(-np.hypot(Xe[ev] - ax, Ye[ev] - ay) / BLEND_L)
    flat_r = rmse(np.full(n_ev, anchor), true_ev)

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    order = np.argsort(d)
    rank = {names[order[i]]: i for i in range(len(order))}
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg

    evp = np.c_[Xe[ev], Ye[ev]][::EV_SUB]

    dmin_cache = {}

    def dmin_of(nm):
        if nm not in dmin_cache:
            s, e = blocks[nm]
            px = cloud["X"][s:e]; py = cloud["Y"][s:e]
            dmin_cache[nm] = np.hypot(px[:, None] - evp[None, :, 0],
                                      py[:, None] - evp[None, :, 1]).min(1)
        return dmin_cache[nm]

    def well_part(nm, mode):
        s, e = blocks[nm]; L = e - s
        if mode == "full":
            return np.arange(s, e)
        if mode == "md_h1":
            return np.arange(s, s + L // 2)
        if mode == "md_h2":
            return np.arange(s + L // 2, e)
        if mode == "md_q1":
            return np.arange(s, s + L // 4)
        if mode == "md_q2":
            return np.arange(s + L // 4, s + L // 2)
        if mode == "md_q3":
            return np.arange(s + L // 2, s + 3 * L // 4)
        if mode == "md_q4":
            return np.arange(s + 3 * L // 4, e)
        if mode == "near_half":
            dm = dmin_of(nm); ns = max(1, L // 2)
            pos = np.argpartition(dm, ns - 1)[:ns] if ns < L else np.arange(L)
            return s + np.sort(pos)
        raise ValueError(mode)

    def by_start(nms):
        return sorted(nms, key=lambda n: blocks[n][0])

    def wells_to_sel(nms):
        if not len(nms):
            return np.empty(0, int)
        idxs = np.concatenate([np.arange(*blocks[nm]) for nm in by_start(nms)])
        return cap_idx(idxs)

    def sel_uniform(nms, mode):
        segs = [well_part(nm, mode) for nm in by_start(nms)]
        idxs = np.concatenate(segs) if segs else np.empty(0, int)
        if len(idxs) < MIN_NB_PTS:
            return None
        return cap_idx(idxs)

    def sel_pooled_filter(nms, mode, prm):
        nms_s = by_start(nms)
        idxs = np.concatenate([np.arange(*blocks[nm]) for nm in nms_s])
        dmall = np.concatenate([dmin_of(nm) for nm in nms_s])
        if mode == "rad":
            idxs = idxs[dmall <= prm]
        else:  # nearfrac
            ns = max(MIN_NB_PTS, int(np.ceil(prm * len(idxs))))
            if ns < len(idxs):
                pos = np.argpartition(dmall, ns - 1)[:ns]
                idxs = np.sort(idxs[pos])
        if len(idxs) < MIN_NB_PTS:
            return None
        return cap_idx(idxs)

    def sel_map(amap):
        segs = [well_part(nm, amap[nm]) for nm in by_start(list(amap))]
        idxs = np.concatenate(segs) if segs else np.empty(0, int)
        if len(idxs) < MIN_NB_PTS:
            return None
        return cap_idx(idxs)

    cache = {}
    recs = []
    formbest = {}

    def eval_sel(sel, tag, kind, n_wells):
        key = sel.tobytes()
        if key in cache:
            out = cache[key]
        else:
            fp = None
            if len(sel) >= MIN_NB_PTS:
                fp = forms_predict(sel, Xe, Ye, Ze, kn, ev, aidx, anchor, TVTin, cloud, vgm)
            if fp is None:
                out = dict(rmse_full=flat_r, fbest=flat_r, fbest_mask="", fs=[],
                           ks=None, P=None, singles={})
            else:
                fs, P, ks = fp
                final = assemble_full(P, ks, dist_wgt, anchor)
                rf = rmse(final, true_ev)
                bits, rM = form_subset_oracle(P, ks, dist_wgt, anchor, true_ev)
                bi = int(np.argmin(rM))
                mask_names = "+".join(fs[j] for j in range(len(fs)) if (int(bits[bi]) >> j) & 1)
                singles = {}
                for j, c in enumerate(fs):
                    sj = int(np.where(bits == (1 << j))[0][0])
                    singles[c] = float(rM[sj])
                out = dict(rmse_full=float(rf), fbest=float(min(rM[bi], rf)),
                           fbest_mask=mask_names, fs=fs, ks=ks, P=P, singles=singles)
            cache[key] = out
        if out["fs"] and "F" in stages:
            for j, c in enumerate(out["fs"]):
                s = out["singles"][c]
                if c not in formbest or s < formbest[c]["rmse"]:
                    formbest[c] = dict(rmse=s, tag=tag, p=out["P"][j], k=out["ks"][j])
        recs.append(dict(well=w, tag=tag, kind=kind, n_wells=n_wells, n_pts=int(len(sel)),
                         rmse_full=out["rmse_full"], fbest=out["fbest"],
                         fbest_mask=out["fbest_mask"], n_ev=n_ev))
        return out

    # ---- Stage A: K-prefix ----
    rowK = {}
    outK = {}
    for Kv in K_GRID:
        nms = names[order[:Kv]]
        o = eval_sel(wells_to_sel(nms), f"prefix_K{Kv}", "prefix", Kv)
        rowK[Kv] = o["rmse_full"]; outK[Kv] = o
    base_r = rowK[4]; base_out = outK[4]
    S4 = list(names[order[:4]])
    oK_bestK = min(K_GRID, key=lambda k: rowK[k])
    oK = min(rowK.values())
    oK029 = min(rowK[k] for k in K_GRID_029)

    # ---- Stage B: greedy free subset ----
    pool = list(names[order[:POOL_NEAR]])
    si = np.where(same)[0]; si = si[np.argsort(d[si])]
    for ix in si[:POOL_SAME]:
        nm = names[ix]
        if nm not in pool:
            pool.append(nm)
    n_same_pool = int(sum(1 for nm in pool if oth.at[nm, "grp"] == tg))
    cur = []; cur_r = flat_r; single_best = np.nan
    if "B" in stages:
        for step in range(GREEDY_MAX):
            best = None
            for cand in pool:
                if cand in cur:
                    continue
                o = eval_sel(wells_to_sel(cur + [cand]), f"greedy_s{step+1}", "greedy",
                             len(cur) + 1)
                if best is None or o["rmse_full"] < best[1]:
                    best = (cand, o["rmse_full"])
            if best is None:
                break
            if step == 0:
                single_best = best[1]
                cur.append(best[0]); cur_r = best[1]   # 1本目は無条件採用
                continue
            if best[1] >= cur_r:
                break
            cur.append(best[0]); cur_r = best[1]
    oG = min(cur_r, base_r)
    gr_set = cur if cur else S4
    gout = eval_sel(wells_to_sel(gr_set), "greedy_final", "greedy_final", len(gr_set))

    # ---- Stage C: parts ----
    oPd4 = base_r; oPd4_var = "full"
    oPgr = min(cur_r, base_r) if cur else base_r; oPgr_var = "full"
    oPN = base_r; oPN_desc = ""
    if "C" in stages:
        for setname, nms in (("d4", S4), ("gr", gr_set)):
            results = []
            for mode in PART_UNIFORM:
                sel = sel_uniform(nms, mode)
                if sel is None:
                    continue
                o = eval_sel(sel, f"part_{setname}_{mode}", f"part_{setname}", len(nms))
                results.append((mode, o["rmse_full"]))
            for prm in RAD_GRID:
                sel = sel_pooled_filter(nms, "rad", prm)
                if sel is None:
                    continue
                o = eval_sel(sel, f"part_{setname}_rad{int(prm)}", f"part_{setname}", len(nms))
                results.append((f"rad{int(prm)}", o["rmse_full"]))
            for prm in FRAC_GRID:
                sel = sel_pooled_filter(nms, "nearfrac", prm)
                if sel is None:
                    continue
                o = eval_sel(sel, f"part_{setname}_nf{prm}", f"part_{setname}", len(nms))
                results.append((f"nf{prm}", o["rmse_full"]))
            if results:
                bm, br = min(results, key=lambda t: t[1])
                if setname == "d4" and br < oPd4:
                    oPd4, oPd4_var = br, bm
                if setname == "gr" and br < oPgr:
                    oPgr, oPgr_var = br, bm
        # per-neighbor 座標 greedy(dist4 セット)
        assign = {nm: "full" for nm in S4}
        pn_r = base_r
        for nm in S4:
            cand_best = None
            for o_ in PNB_OPTIONS:
                sel = sel_map({**assign, nm: o_})
                if sel is None:
                    continue
                o = eval_sel(sel, f"pnb_{nm[:8]}_{o_}", "pnb", 4)
                if cand_best is None or o["rmse_full"] < cand_best[1]:
                    cand_best = (o_, o["rmse_full"])
            if cand_best and cand_best[1] < pn_r:
                assign[nm] = cand_best[0]; pn_r = cand_best[1]
        oPN = pn_r
        oPN_desc = "|".join(f"{nm[:8]}:{assign[nm]}" for nm in S4 if assign[nm] != "full")

    # ---- Stage D 集約(base / greedy セットの form oracle)----
    oF4 = min(base_out["fbest"], base_r); oF4_mask = base_out["fbest_mask"]
    if base_out["singles"]:
        oF4_singleform = min(base_out["singles"], key=base_out["singles"].get)
        oF4_single = base_out["singles"][oF4_singleform]
    else:
        oF4_singleform, oF4_single = "", np.nan
    oFG = min(gout["fbest"], gout["rmse_full"]); oFG_mask = gout["fbest_mask"]

    # ---- Stage F: 地層別に別の制御点セット ----
    mix_r, mix_desc = np.nan, ""
    if "F" in stages and formbest:
        fs2 = [c for c in FORMS if c in formbest]
        P2 = np.array([formbest[c]["p"] for c in fs2])
        k2 = np.array([formbest[c]["k"] for c in fs2])
        bits, rM = form_subset_oracle(P2, k2, dist_wgt, anchor, true_ev)
        bi = int(np.argmin(rM)); mix_r = float(rM[bi])
        mix_desc = "+".join(f"{fs2[j]}<{formbest[fs2[j]]['tag']}>"
                            for j in range(len(fs2)) if (int(bits[bi]) >> j) & 1)

    # ---- Joint ----
    jr = min(r["fbest"] for r in recs)
    jtag = min(recs, key=lambda r: r["fbest"])["tag"]
    joint = min(jr, base_r)
    jointF = min(joint, mix_r) if np.isfinite(mix_r) else joint

    row = dict(
        well=w, n_ev=n_ev, n_kn=int(kn.sum()), flat=flat_r, base=base_r,
        oK=min(oK, base_r), oK_bestK=oK_bestK, oK029=min(oK029, base_r),
        oG=oG, oG_size=len(cur), oG_wells="|".join(cur),
        oG_ranks="|".join(str(rank.get(nm, -1)) for nm in cur), oG_single=single_best,
        oPd4=min(oPd4, base_r), oPd4_var=oPd4_var,
        oPgr=oPgr, oPgr_var=oPgr_var, oPN=min(oPN, base_r), oPN_desc=oPN_desc,
        oF4=oF4, oF4_mask=oF4_mask, oF4_single=oF4_single, oF4_singleform=oF4_singleform,
        oFG=oFG, oFG_mask=oFG_mask,
        joint=joint, joint_tag=jtag, mix=mix_r, mix_desc=mix_desc, jointF=jointF,
        d1=float(d[order[0]]), d4=float(d[order[3]]), n_same_pool=n_same_pool,
        n_cfg=len(recs), sec=round(time.time() - t0, 1),
    )
    # 戻す recs から重い配列は持たない(dict のみ)
    return row, recs


# ---------------------------------------------------------------- exact check
def exact_check(files, ref, cloud, blocks, vgm, n_check):
    """dist_k4 config を 双対解法 vs 元 krige_uk(行列RHS) の両経路で計算し最終予測の差を出す。"""
    print(f"[EXACT] {n_check} 井で双対解法 vs krige_uk 照合", flush=True)
    worst = 0.0
    for fpath in files[:n_check]:
        w = os.path.basename(fpath).split("__")[0]
        df = pd.read_csv(fpath).dropna(subset=["TVT", "Z", "X", "Y"])
        kn = df.TVT_input.notna().values; ev = ~kn
        if ev.sum() == 0 or kn.sum() == 0:
            continue
        Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values
        TVTin = df.TVT_input.values
        aidx = int(np.where(kn)[0][-1]); anchor = float(TVTin[aidx])
        ax, ay = Xe[aidx], Ye[aidx]
        tx, ty = df.X.median(), df.Y.median()
        oth = ref.drop(index=w, errors="ignore")
        d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nms = oth.index.values[np.argsort(d)[:4]]
        idxs = np.concatenate([np.arange(*blocks[nm])
                               for nm in sorted(nms, key=lambda n: blocks[n][0])])
        sel = cap_idx(idxs)
        # 経路1: 双対
        fs, P, ks = forms_predict(sel, Xe, Ye, Ze, kn, ev, aidx, anchor, TVTin, cloud, vgm)
        dist_wgt = np.exp(-np.hypot(Xe[ev] - ax, Ye[ev] - ay) / BLEND_L)
        fin1 = assemble_full(P, ks, dist_wgt, anchor)
        # 経路2: 元 krige_uk(group_uk.predict_well_grp と同一手順)
        nX = cloud["X"][sel]; nY = cloud["Y"][sel]
        preds, knerr = [], []
        for c in FORMS:
            fv = cloud[c][sel]; mm = np.isfinite(fv)
            if mm.sum() < MIN_NB_PTS:
                continue
            form_all = krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, vgm[c])
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
        preds = np.array(preds); knerr = np.array(knerr)
        wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
        pred = (preds * wts[:, None]).sum(0)
        drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
        damp = float(np.clip(1.0 - (knerr.min() - 3.0) / 20.0, 0.2, 1.0))
        dist = np.hypot(Xe - ax, Ye - ay)
        wgt = damp * np.exp(-dist / BLEND_L)
        fin2 = (wgt * pred + (1.0 - wgt) * anchor)[ev]
        dmax = float(np.max(np.abs(fin1 - fin2)))
        worst = max(worst, dmax)
        print(f"  {w}: max|Δfinal|={dmax:.3e} ft  knerrΔ={np.max(np.abs(ks - knerr)):.3e}",
              flush=True)
    print(f"[EXACT] worst max|Δ| = {worst:.3e} ft", flush=True)


def pooled(df, col):
    m = df[col].notna()
    return float(np.sqrt((df.loc[m, col] ** 2 * df.loc[m, "n_ev"]).sum()
                         / df.loc[m, "n_ev"].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stages", default="ABCF", help="A=prefix B=greedy C=parts F=perform-mix")
    ap.add_argument("--exact-check", type=int, default=0)
    ap.add_argument("--out-prefix", default=str(HERE / "exp188"))
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    print(f"[BUILD] reference from {len(files)} wells ...", flush=True)
    ref, cloud, blocks = build_reference(files)
    vgm = load_variograms()
    groups = load_groups()
    ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    print(f"[BUILD] cloud={len(cloud['X'])} pts, groups={ref.grp.nunique()}", flush=True)

    if args.exact_check:
        exact_check(files, ref, cloud, blocks, vgm, args.exact_check)
        return

    ev_files = files if args.limit is None else files[: args.limit]
    print(f"[RUN] stages={args.stages} wells={len(ev_files)} procs={args.procs}", flush=True)

    from multiprocessing import Pool
    rows, all_recs = [], []
    t0 = time.time()
    with Pool(args.procs, initializer=_init,
              initargs=(ref, cloud, blocks, vgm, args.stages)) as pool:
        for i, out in enumerate(pool.imap_unordered(process_well, ev_files, chunksize=1)):
            if out is None:
                continue
            row, recs = out
            rows.append(row); all_recs.extend(recs)
            if (i + 1) % 25 == 0 or (i + 1) == len(ev_files):
                dfr = pd.DataFrame(rows)
                dfr.to_csv(args.out_prefix + "_well.csv", index=False)
                el = time.time() - t0
                print(f"  [{i+1}/{len(ev_files)}] elapsed={el/60:.1f}m "
                      f"mean_sec/well={dfr.sec.mean():.1f} "
                      f"base_pooled(暫定)={pooled(dfr,'base'):.4f} "
                      f"joint(暫定)={pooled(dfr,'jointF'):.4f}", flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(args.out_prefix + "_well.csv", index=False)
    dre = pd.DataFrame(all_recs)
    try:
        dre.to_parquet(args.out_prefix + "_records.parquet", index=False)
    except Exception:
        dre.to_csv(args.out_prefix + "_records.csv.gz", index=False)

    # ---- summary ----
    print("\n=== 検算: 固定 K-sweep(pooled) vs exp029 ===", flush=True)
    pref = dre[dre.kind == "prefix"]
    for Kv in K_GRID:
        sub = pref[pref.tag == f"prefix_K{Kv}"].drop_duplicates("well")
        pl = float(np.sqrt((sub.rmse_full ** 2 * sub.n_ev).sum() / sub.n_ev.sum()))
        exp_v = EXP029_KREF.get(Kv)
        mark = f" (exp029={exp_v})" if exp_v else ""
        print(f"  K={Kv:3d}: {pl:.4f}{mark}", flush=True)
    print(f"  flat : {pooled(dfr,'flat'):.4f} (exp001=15.9099)", flush=True)

    print("\n=== oracle ladder(全評価井 pooled)===", flush=True)
    ladder = [
        ("flat(persistence)", "flat"), ("base dist_k4", "base"),
        ("A: oracle-K(exp029 grid)", "oK029"), ("A: oracle-K(+K1,2)", "oK"),
        ("B: oracle greedy subset", "oG"), ("B: best single well", "oG_single"),
        ("C: parts on dist4", "oPd4"), ("C: parts on greedy set", "oPgr"),
        ("C: per-neighbor parts(d4)", "oPN"),
        ("D: form subset on dist4", "oF4"), ("D: form subset on greedy", "oFG"),
        ("D: best single form(d4)", "oF4_single"),
        ("F: per-form mixed sets", "mix"),
        ("Joint(all configs×forms)", "joint"), ("Joint+F", "jointF"),
    ]
    for label, col in ladder:
        if col in dfr:
            print(f"  {label:32s}: {pooled(dfr, col):.4f}", flush=True)
    print(f"\n[done] wells={len(dfr)} total={(time.time()-t0)/60:.1f}m "
          f"-> {args.out_prefix}_well.csv / _records.parquet", flush=True)


if __name__ == "__main__":
    main()
