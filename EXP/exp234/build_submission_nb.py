"""
exp234 — 提出NB生成: exp226(★team 最良 LB 6.897/7.115/7.160)の6アームNBに exp233 を **A+B** で組み込む。

  A: CB(exp218 aug_top50)の特徴に **m2_d / m3_d を併用追加**(= `m23add`, 52列)
     → CB 単体 honest CV 8.2548 → **8.1132**(−0.142, P=0.957)。★差し替えでなく「併用」(差し替えは +0.050 悪化)
  B: exp233 **M3 を7本目の独立アーム**として制約付き追加(既存6アーム比率 ×(1−α) + geo α)

exp226 からの変更は 4点のみ:
  ① Part2 冒頭に **exp233 セル**(自己完結: train honest LOO の m2_d/m3_d + test 予測 + geo アーム用 M3)
  ② CB セルの特徴を AUG50 → **AUG52**(= AUG50 + m2_d + m3_d)、train/test 両方に列を注入
  ③ CB の test 出力から **geo_df**(tvt_geo = last + m3_d)を capture
  ④ blend を **7アーム**に(W_GEO 追加)
他アーム(PF/CNN/WARP/HMM/pers)・projection・重み体系は exp226 と同一。

honest 773 CV(+proj, in-sample) / nested group-5fold OOS は EXP/exp234/README.md 参照:
  safe 7.2555 / balanced 7.1774 / private 7.2132 (exp226: 7.4325 / 7.4179 / 7.3798)

Run: EXP/exp008/.venv/bin/python EXP/exp234/build_submission_nb.py
"""
import json
import os
import sys

import importlib
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
# ★自分も build_submission_nb.py なので、exp222 を sys.path 先頭に置いて名前衝突を避ける
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp222"))
B222 = importlib.import_module("build_submission_nb")        # exp222: patch_*/nb_*/CAP_*/CONFIG_CELL/md/code
assert os.path.dirname(B222.__file__).endswith("exp222"), f"B222 の解決先が不正: {B222.__file__}"

_spec = importlib.util.spec_from_file_location(
    "b226_build", os.path.join(ROOT, "EXP", "exp226", "build_submission_nb.py"))
B226 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B226)                                # exp226: HMM セルを再利用(build は呼ばない)
md, code = B222.md, B222.code

# ---- exp226 base 重み(pf/hgb/cnn/warp) + hmm/pers。exp234 は α_geo で (1−α) 倍して geo を足す ----
BASE = {
    "safe":     dict(w=(0.1848, 0.4158, 0.1848, 0.1386), hmm=0.16, pers=-0.084),
    "balanced": dict(w=(0.2772, 0.3780, 0.1008, 0.2520), hmm=0.16, pers=-0.168),
    "private":  dict(w=(0.1449, 0.4347, 0.1932, 0.1932), hmm=0.16, pers=-0.126),
}
CV226 = dict(safe=7.4325, balanced=7.4179, private=7.3798)     # exp226 実測 honest CV+proj
LB226 = dict(safe=7.115, balanced=6.897, private=7.160)        # exp226 実測 public LB
ESTLB226 = dict(safe=6.9159, balanced=6.8999, private=6.9235)  # exp226 の est LB(校正参照)

# ---- 2モード ----
#  ab : A+B  = CB(m23add) + geo(exp233 M3)を独立アームとして制約付き追加(α = blend234 の CV+proj 最小)
#  a  : A のみ = CB(m23add)だけ差替、**geo アーム重み 0**(= 幾何を CB 内部でのみ使う)
#       → CV は A+B に劣るが **推定 public LB は exp226 より良い**(geo の public 罰を持ち込まない)
MODES = {
    "ab": dict(
        alpha=dict(safe=0.18, balanced=0.22, private=0.16),
        cv=dict(safe=7.2555, balanced=7.1774, private=7.2132),
        estlb=dict(safe=7.049, balanced=6.994, private=7.048),
        prefix="exp234",
        note=dict(
            safe="本命(private-safe枠)。exp226 safe の6アーム比率を 0.82 倍して geo(exp233 M3) α=0.18。",
            balanced="public特化枠(warp厚)。exp226 balanced ×0.78 + geo α=0.22。★in-sample CV 最小(7.1774)だが "
                     "geo は public 罰(+1.0)を持ち込むため public LB は伸びにくい見込み(推定 LB ~6.99)。",
            private="積極枠。exp226 private ×0.84 + geo α=0.16。"),
    ),
    "a": dict(
        alpha=dict(safe=0.0, balanced=0.0, private=0.0),
        cv=dict(safe=7.3578, balanced=7.3582, private=7.3128),
        estlb=dict(safe=6.8962, balanced=6.8839, private=6.9117),
        prefix="exp234a",
        note=dict(
            safe="★public 枠候補。**exp226 の重みを一切変えず**、CB の特徴に exp233(m2_d/m3_d)を併用追加しただけ"
                 "(= geo アーム重み 0)。CV −0.075 かつ **est public LB も改善**(6.916→6.896)。重みを触らないので転移リスク最小。",
            balanced="★public 枠本命。exp226 balanced の重み据置 + CB 特徴のみ改善。est public LB **6.884**"
                     "(exp226 6.900 / 実測 6.897)= 全候補で最良。geo アームを入れないので public 罰を持ち込まない。",
            private="exp226 private の重み据置 + CB 特徴のみ改善。CV 7.3128 / est LB 6.912。"),
    ),
}


def variant(name, mode):
    M = MODES[mode]
    b = BASE[name]; a = M["alpha"][name]
    w = tuple(round((1 - a) * x, 6) for x in b["w"])
    return dict(name=name, mode=mode, w=w, hmm=round((1 - a) * b["hmm"], 6),
                pers=round((1 - a) * b["pers"], 6), geo=a, alpha=a, raw_w=0.30,
                cv=M["cv"][name], estlb=M["estlb"][name], cv226=CV226[name], lb226=LB226[name],
                estlb226=ESTLB226[name], prefix=M["prefix"], note=M["note"][name])


# =============================================================================
#  ① exp233 セル(自己完結)— train honest LOO(m2_d/m3_d) + test 予測 + global κ
# =============================================================================
EXP233_CELL = code(r'''# ===== exp234 Part 2a · exp233(公開NB v2 幾何アーム) M2/M3 を自己完結で構築 =====
# TVT = TVT_input(PS) + cumsum( κ·(−dZ + ĉ) )、ĉ = D̂(x,y)·cos(az−θ₀)
#   D̂ = 局所線形 ridge(k=50, h=500ft) を K=16 区分定数ドリフト場(脱投影)上で内挿
#   M2 = κ(距離5bin) + √pos 減衰 + gate + θ_loc committee(ANCC 面の局所ディップ方位)
#   M3 = M2 + DUAL FIELD(生係数場 + fused-ridge ρ=10 平滑係数場)
# train 特徴(m2_d/m3_d)は **nested-LOO κ + 自坑井除外**の honest 値(= exp195_d と同じ作法)。
# test は全773井の場 + 全train fit の κ(global)。所要 ~1-2分(numpy のみ)。
import os, glob, time
import numpy as np, pandas as pd

E233_THETA0 = 118.4; E233_K = 16; E233_H = 500.0
E233_KNN_K = 15; E233_LL_K = 50; E233_LL_A = 1.0; E233_FUSED = 10.0
E233_GATE = 0.35; E233_FMINPROJ = 0.3; E233_ROTMAX = 60.0; E233_HSURF = 1500.0
E233_KBINS = np.array([0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18])
E233_NBIN = len(E233_KBINS) - 1
E233_REG = [0.0, 1500.0]
E233_TRAIN_DIR = os.path.join(COMP_DIR, "train")


def _e233_geom(X, Y, s, n):
    edges = np.linspace(0, n, E233_K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, E233_K - 1)
    mid = np.empty((E233_K, 2)); proj = np.empty(E233_K); azr = np.empty(E233_K)
    for j in range(E233_K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        azr[j] = np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(azr[j] - np.radians(E233_THETA0))
    return segid, mid, proj, azr, edges


def _e233_load_train(fp, wi):
    w = pd.read_csv(fp, usecols=["X", "Y", "Z", "TVT", "TVT_input", "ANCC"])
    X = w.X.to_numpy(float); Y = w.Y.to_numpy(float); Z = w.Z.to_numpy(float)
    ti = w.TVT_input.to_numpy(float); tvt = w.TVT.to_numpy(float)
    s = int(np.where(np.isfinite(ti))[0].max())
    ndz = -np.diff(Z)[s:]; n = len(ndz)
    segid, mid, proj, azr, edges = _e233_geom(X, Y, s, n)
    U = np.cumsum(ndz); R0 = tvt[s + 1:] - tvt[s]
    t = np.arange(1, n + 1.0)
    phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(E233_K)])
    c_raw = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]
    D1 = np.diff(np.eye(E233_K), axis=0)
    A = phi.T @ phi
    c_sm = np.linalg.solve(A + E233_FUSED * np.mean(np.diag(A)) * (D1.T @ D1), phi.T @ (R0 - U))
    st = max(len(w) // 120, 1)
    sp = np.column_stack([X[::st], Y[::st], w.ANCC.to_numpy(float)[::st],
                          np.full(len(X[::st]), wi, dtype=float)])
    return dict(wi=wi, s=s, n=n, ndz=ndz, R0=R0, segid=segid, mid=mid, proj=proj, azr=azr,
                c_raw=c_raw, c_sm=c_sm, sp=sp[np.isfinite(sp[:, 2])],
                pos=np.sqrt((segid + 0.5) / E233_K))


def _e233_est(own, mid_j, R=0.0):
    """kernel-mean D̂(committee用) / 局所線形 D̂(raw, smoothed) / ドナー距離。own=-1 で除外なし(test)。"""
    m = E233_FWI != own
    d2 = (E233_FX[m] - mid_j[0]) ** 2 + (E233_FY[m] - mid_j[1]) ** 2
    xs, ys = E233_FX[m], E233_FY[m]
    dr, ds = E233_DR[m], E233_DS[m]
    if R > 0:
        keep = d2 >= R * R
        d2, xs, ys, dr, ds = d2[keep], xs[keep], ys[keep], dr[keep], ds[keep]
    order = np.argsort(d2)[:E233_LL_K]
    d = np.sqrt(d2[order])
    dd = float(np.median(d[:E233_KNN_K]))
    w15 = np.exp(np.maximum(-d[:E233_KNN_K] ** 2 / (2 * E233_H ** 2), -700))
    Dk = float(np.sum(w15 * dr[order][:E233_KNN_K]) / np.sum(w15))
    w = np.exp(np.maximum(-d ** 2 / (2 * E233_H ** 2), -700))
    dx = (xs[order] - mid_j[0]) / 1000.0
    dy = (ys[order] - mid_j[1]) / 1000.0
    Xd = np.column_stack([np.ones(len(order)), dx, dy])
    XtW = Xd * w[:, None]
    A = XtW.T @ Xd + np.sum(w) * np.diag([0.0, E233_LL_A, E233_LL_A])
    sol = np.linalg.solve(A, XtW.T @ np.column_stack([dr[order], ds[order]]))
    return Dk, float(sol[0, 0]), float(sol[0, 1]), dd


def _e233_theta(own, mid):
    """ANCC 面のカーネル加重平面フィット(own を除外)→ 各セグメント中点の局所ディップ方位。"""
    th = np.empty(E233_K)
    other = E233_SP[:, 3] != own
    sx, sy, sz = E233_SP[other, 0], E233_SP[other, 1], E233_SP[other, 2]
    rad2 = (4 * E233_HSURF) ** 2
    for j in range(E233_K):
        d2 = (sx - mid[j, 0]) ** 2 + (sy - mid[j, 1]) ** 2
        m = d2 < rad2
        if m.sum() < 30:
            th[j] = E233_TH_GLOBAL; continue
        w = np.exp(-d2[m] / (2 * E233_HSURF * E233_HSURF))
        x = sx[m] - mid[j, 0]; y = sy[m] - mid[j, 1]; z = sz[m]
        A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                      [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                      [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
        b = np.linalg.solve(A, np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)]))
        th[j] = np.arctan2(b[2], b[1])
    return th


def _e233_design(segid, ndz, proj, azr, pos, Dk, Dr, Ds, dd, th, model):
    gated = (np.abs(proj) < E233_GATE)[segid]
    binid = np.digitize(dd, E233_KBINS[1:-1])[segid]
    rot = np.degrees(np.abs(np.arctan2(np.sin(th - np.radians(E233_THETA0)),
                                       np.cos(th - np.radians(E233_THETA0)))))
    ch_com = Dk * np.cos(azr - th)
    sub = gated & (rot < E233_ROTMAX)[segid]
    col_com = np.cumsum(np.where(sub, ndz + ch_com[segid], 0.0))
    gr = np.where(gated, 0.0, ndz + (Dr * proj)[segid])
    if model == "M2":
        cols = [np.cumsum(np.where(binid == b, gr, 0.0)) for b in range(E233_NBIN)]
        cols.append(np.cumsum(gr * pos))
    else:
        gs = np.where(gated, 0.0, ndz + (Ds * proj)[segid])
        cols = [np.cumsum(np.where(binid == b, gr, 0.0)) for b in range(E233_NBIN)]
        cols += [np.cumsum(np.where(binid == b, gs, 0.0)) for b in range(E233_NBIN)]
        cols.append(np.cumsum(0.5 * (gr + gs) * pos))
    cols.append(col_com)
    return np.column_stack(cols)


def _e233_solve(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


# ---------------- train: 場 / ANCC面 / honest LOO 予測 / global κ ----------------
_t0 = time.time()
_files = sorted(glob.glob(os.path.join(E233_TRAIN_DIR, "*__horizontal_well.csv")))
_wids = [os.path.basename(f).split("__")[0] for f in _files]
E233_WELLS = [_e233_load_train(fp, i) for i, fp in enumerate(_files)]

_rows, _dr, _ds = [], [], []
for _wd in E233_WELLS:
    for j in range(E233_K):
        if abs(_wd["proj"][j]) > E233_FMINPROJ:
            _rows.append((_wd["mid"][j, 0], _wd["mid"][j, 1], _wd["wi"]))
            _dr.append(_wd["c_raw"][j] / _wd["proj"][j])
            _ds.append(_wd["c_sm"][j] / _wd["proj"][j])
_P = np.array(_rows)
E233_FX, E233_FY, E233_FWI = _P[:, 0].copy(), _P[:, 1].copy(), _P[:, 2].copy()
E233_DR = np.array(_dr); E233_DS = np.array(_ds)
E233_SP = np.vstack([w["sp"] for w in E233_WELLS])
_Xc = np.column_stack([np.ones(len(E233_SP)), E233_SP[:, 0] - E233_SP[:, 0].mean(),
                       E233_SP[:, 1] - E233_SP[:, 1].mean()])
_gb = np.linalg.lstsq(_Xc, E233_SP[:, 2], rcond=None)[0]
E233_TH_GLOBAL = np.arctan2(_gb[2], _gb[1])
print(f"[exp233] wells={len(E233_WELLS)} field={len(E233_FX)} ANCC={len(E233_SP)} "
      f"({time.time()-_t0:.0f}s)")

E233_TH = {w["wi"]: _e233_theta(w["wi"], w["mid"]) for w in E233_WELLS}
print(f"[exp233] theta_loc done ({time.time()-_t0:.0f}s)")

_NC = {"M2": E233_NBIN + 2, "M3": 2 * E233_NBIN + 2}
_Afull = {m: np.zeros((_NC[m], _NC[m])) for m in ("M2", "M3")}
_yfull = {m: np.zeros(_NC[m]) for m in ("M2", "M3")}
_per = []
for _wd in E233_WELLS:
    _Aw = {m: np.zeros((_NC[m], _NC[m])) for m in ("M2", "M3")}
    _yw = {m: np.zeros(_NC[m]) for m in ("M2", "M3")}
    _G0 = {}
    for _R in E233_REG:
        _Dk = np.empty(E233_K); _Dr = np.empty(E233_K); _Ds = np.empty(E233_K); _dd = np.empty(E233_K)
        for j in range(E233_K):
            _Dk[j], _Dr[j], _Ds[j], _dd[j] = _e233_est(_wd["wi"], _wd["mid"][j], _R)
        for m in ("M2", "M3"):
            _G = _e233_design(_wd["segid"], _wd["ndz"], _wd["proj"], _wd["azr"], _wd["pos"],
                              _Dk, _Dr, _Ds, _dd, E233_TH[_wd["wi"]], m)
            _Aw[m] += _G.T @ _G; _yw[m] += _G.T @ _wd["R0"]
            if _R == 0.0:
                _G0[m] = _G
    for m in ("M2", "M3"):
        _Afull[m] += _Aw[m]; _yfull[m] += _yw[m]
    _per.append((_wd, _Aw, _yw, _G0))

E233_KAP = {m: _e233_solve(_Afull[m], _yfull[m]) for m in ("M2", "M3")}   # test 用(全train fit)
_m2, _m3, _wcol = [], [], []
for _wd, _Aw, _yw, _G0 in _per:                                          # train 用(nested-LOO κ = honest)
    for m, acc in (("M2", _m2), ("M3", _m3)):
        _kap = _e233_solve(_Afull[m] - _Aw[m], _yfull[m] - _yw[m])
        acc.append(_G0[m] @ _kap)
    _wcol.append(np.full(_wd["n"], _wids[_wd["wi"]]))
E233_TRAIN_M2 = np.concatenate(_m2); E233_TRAIN_M3 = np.concatenate(_m3)
E233_TRAIN_WELL = np.concatenate(_wcol)
_rms = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
_tgt = np.concatenate([w["R0"] for w in E233_WELLS])
print(f"[exp233] train honest LOO: m2_d RMSE={_rms(E233_TRAIN_M2, _tgt):.4f}(ローカル 9.3354) "
      f"m3_d RMSE={_rms(E233_TRAIN_M3, _tgt):.4f}(ローカル 9.3580)  "
      f"persistence={float(np.sqrt(np.mean(_tgt**2))):.4f}(15.9099)  ({time.time()-_t0:.0f}s)")
print(f"[exp233] kappa M3(global)={np.round(E233_KAP['M3'], 3).tolist()}")

# test 予測に不要な学習用の巨大配列を解放(CB/GPU と同居するのでメモリを空けておく)
del _per, _m2, _m3, _wcol, E233_TH, E233_WELLS
import gc as _gc
_gc.collect()
print("[exp233] freed train-side arrays (test 予測に必要なのは 場 / ANCC面 / κ のみ)")


def exp233_eval(hw, ev_idx):
    """test 井 hw の eval 行に対する (m2_d, m3_d) = pred − anchor。donor=全773井(除外なし)。"""
    X = hw["X"].to_numpy(float); Y = hw["Y"].to_numpy(float); Z = hw["Z"].to_numpy(float)
    ti = hw["TVT_input"].to_numpy(float)
    s = int(np.where(np.isfinite(ti))[0].max())
    ndz = -np.diff(Z)[s:]; n = len(ndz)
    segid, mid, proj, azr, _ = _e233_geom(X, Y, s, n)
    pos = np.sqrt((segid + 0.5) / E233_K)
    Dk = np.empty(E233_K); Dr = np.empty(E233_K); Ds = np.empty(E233_K); dd = np.empty(E233_K)
    for j in range(E233_K):
        Dk[j], Dr[j], Ds[j], dd[j] = _e233_est(-1, mid[j], 0.0)
    th = _e233_theta(-1, mid)
    out = {}
    for m in ("M2", "M3"):
        G = _e233_design(segid, ndz, proj, azr, pos, Dk, Dr, Ds, dd, th, m)
        out[m] = G @ E233_KAP[m]
    r2i = {int(s + 1 + k): k for k in range(n)}
    idx = np.array([r2i.get(int(r), -1) for r in ev_idx])
    def _pick(v):
        o = np.full(len(ev_idx), np.nan)
        ok = idx >= 0
        o[ok] = v[idx[ok]]
        return o
    return _pick(out["M2"]), _pick(out["M3"])
''')

# =============================================================================
#  ③ geo アーム capture(CB の test 特徴から)
# =============================================================================
GEO_CAP = code('''# === exp234: exp233 M3 を geo アームとして capture(CB の test 表から)===
geo_df = pd.DataFrame({"id": test["id"].values,
                       "tvt_geo": test["last_known_tvt"].to_numpy(float)
                                  + test["m3_d"].to_numpy(float)})
print("[GEO] geo_df", geo_df.shape, " NaN:", int(geo_df["tvt_geo"].isna().sum()))
geo_df.head()
''')


# =============================================================================
#  ② CB 特徴を AUG52(= AUG50 + m2_d + m3_d)へ
# =============================================================================
def _sub_cells(cells, old, new, tag):
    hit = 0
    out = []
    for c in cells:
        s = "".join(c["source"])
        if old in s:
            s = s.replace(old, new); hit += 1
            c = dict(c, source=s.splitlines(keepends=True))
        out.append(c)
    assert hit == 1, f"[{tag}] 置換対象が {hit} 箇所(1 でない): {old[:60]!r}"
    return out


def patch_cb234(cells):
    cells = B222.patch_cb(cells)

    cells = _sub_cells(
        cells, 'assert len(AUG50) == 50',
        'assert len(AUG50) == 50\n'
        '# ★exp234: exp233 幾何アーム(M2/M3)を **併用追加**(m23add)。差し替えでなく追加が正解\n'
        '#   (CB honest CV: 8.2548 → 8.1132(−0.142) / 差し替えは +0.050 悪化 = EXP/exp234)\n'
        'AUG52 = AUG50 + ["m2_d", "m3_d"]',
        "AUG52 定義")

    cells = _sub_cells(
        cells, 'NEW   = ["exp195_d", "pf_combined_d", "pf_seedstd"]',
        'NEW   = ["exp195_d", "pf_combined_d", "pf_seedstd", "m2_d", "m3_d"]',
        "NEW に m2/m3")

    cells = _sub_cells(
        cells, 'Xtr = train_df[AUG50]',
        '# ★exp234: exp233 の honest LOO 予測(nested-LOO κ, 自坑井除外)を train 特徴に注入\n'
        'assert np.array_equal(train_df["well"].to_numpy().astype(str), E233_TRAIN_WELL), \\\n'
        '    "exp233 train の点順が parquet(canonical)と不一致"\n'
        'train_df["m2_d"] = E233_TRAIN_M2\n'
        'train_df["m3_d"] = E233_TRAIN_M3\n'
        'Xtr = train_df[AUG52]',
        "train 特徴注入")

    cells = _sub_cells(
        cells, '    S = prep_well(hw, tw)\n    if S is None:\n        continue',
        '    S = prep_well(hw, tw)\n    if S is None:\n        continue\n'
        '    _e233_m2, _e233_m3 = exp233_eval(hw, S["ev_index"])   # ★exp234',
        "test exp233 呼び出し")

    cells = _sub_cells(
        cells, '        new_rows.append({"id": f"{wid}_{int(ridx)}", "exp195_d": e195_d[k],',
        '        new_rows.append({"id": f"{wid}_{int(ridx)}", "exp195_d": e195_d[k],\n'
        '                         "m2_d": _e233_m2[k], "m3_d": _e233_m3[k],',
        "test 行に m2/m3")

    cells = _sub_cells(
        cells, 'miss = [c for c in AUG50 if c not in test.columns]',
        'miss = [c for c in AUG52 if c not in test.columns]', "test miss チェック")
    cells = _sub_cells(cells, 'Xte = test[AUG50]', 'Xte = test[AUG52]', "Xte")
    return cells


# =============================================================================
#  ④ 7アーム blend
# =============================================================================
def blend7_cell(v):
    W = v["w"]
    T = '''# ===== exp234 Part 7 · 6モデルアーム + geo(exp233) delta ブレンド + exp094 projection =====
import os, glob
import numpy as np, pandas as pd
from pathlib import Path

W_PF, W_HGB, W_CNN, W_WARP, W_HMM, W_GEO = __WPF__, __WHGB__, __WCNN__, __WWARP__, __WHMM__, __WGEO__
# W_PF=exp219(cseg) / W_HGB=exp218CB+exp233特徴(m23add) / W_CNN=exp176 / W_WARP=exp207
# W_HMM=exp224 / W_GEO=★exp233 M3(公開NB v2 幾何) ← exp234 で追加(α=__ALPHA__)
# 和=__TOT__=1−pers(__PERS__)。既存6アームは (1−α) 倍(制約付き追加 = exp226 が HMM を足したのと同じ流儀)
PROJ_DEG, PROJ_RAW_W, PROJ_ITERS = 4, __RAWW__, 4

DATA = Path(COMP_DIR)
print("[blend] DATA =", DATA)

def _robfit(s, y, deg=PROJ_DEG, iters=PROJ_ITERS):
    s = np.asarray(s, float); y = np.asarray(y, float)
    if len(s) < deg + 2:
        return y.copy()
    c = np.polyfit(s, y, deg)
    for _ in range(iters):
        r = y - np.polyval(c, s); sc = np.median(np.abs(r)) * 1.4826 + 1e-6
        w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2); c = np.polyfit(s, y, deg, w=w)
    return np.polyval(c, s)

m = (pf_df.merge(hgb_df, on="id", how="outer")
          .merge(cnn_df, on="id", how="outer").merge(warp_df, on="id", how="outer")
          .merge(hmm_df, on="id", how="outer").merge(geo_df, on="id", how="outer"))
arms = ["tvt_pf", "tvt_hgb", "tvt_cnn", "tvt_warp", "tvt_hmm", "tvt_geo"]
n_missing = {a: int(m[a].isna().sum()) for a in arms}
row_mean = m[arms].mean(axis=1)
for a in arms:
    m[a] = m[a].fillna(row_mean)
m["well"] = m["id"].str[:8]
m["row_idx"] = m["id"].str[9:].astype(int)

out = {}
n_proj = 0; n_raw = 0
for wid, g in m.groupby("well", sort=False):
    gi = g.sort_values("row_idx")
    ids = gi["id"].values
    d_pf = gi["tvt_pf"].values.astype(float); d_hgb = gi["tvt_hgb"].values.astype(float)
    d_cnn = gi["tvt_cnn"].values.astype(float); d_warp = gi["tvt_warp"].values.astype(float)
    d_hmm = gi["tvt_hmm"].values.astype(float); d_geo = gi["tvt_geo"].values.astype(float)
    try:
        hw = pd.read_csv(DATA / "test" / (wid + "__horizontal_well.csv"))
        kn = hw[hw["TVT_input"].notna()]
        last = kn.iloc[-1]
        last_tvt = float(last["TVT_input"]); z_ps = float(last["Z"])
        ps = float(last["MD"]); end = float(hw["MD"].iloc[-1])
        ri = gi["row_idx"].values
        Z = hw["Z"].values[ri].astype(float); md_ = hw["MD"].values[ri].astype(float)
        s = (md_ - ps) / max(end - ps, 1e-6)
        bd = (W_PF * (d_pf - last_tvt) + W_HGB * (d_hgb - last_tvt)
              + W_CNN * (d_cnn - last_tvt) + W_WARP * (d_warp - last_tvt)
              + W_HMM * (d_hmm - last_tvt) + W_GEO * (d_geo - last_tvt))
        if len(kn) < 5 or len(s) < PROJ_DEG + 2:
            final = last_tvt + bd; n_raw += 1
        else:
            dU = bd + (Z - z_ps)
            fit = _robfit(s, dU)
            delta_fit = fit - (Z - z_ps)
            final = last_tvt + (PROJ_RAW_W * bd + (1.0 - PROJ_RAW_W) * delta_fit)
            if not np.all(np.isfinite(final)):
                final = last_tvt + bd; n_raw += 1
            else:
                n_proj += 1
    except Exception as e:
        print("[blend] geom fallback", wid, repr(e))
        final = (W_PF * d_pf + W_HGB * d_hgb + W_CNN * d_cnn + W_WARP * d_warp
                 + W_HMM * d_hmm + W_GEO * d_geo); n_raw += 1
    for rid, val in zip(ids, final):
        out[rid] = float(val)

blend_df = pd.DataFrame({"id": list(out.keys()), "tvt": list(out.values())})
sample = pd.read_csv(DATA / "sample_submission.csv")[["id"]]
submission = sample.merge(blend_df, on="id", how="left")
n_fill = int(submission["tvt"].isna().sum())
if n_fill:
    submission["tvt"] = submission["tvt"].fillna(float(np.nanmedian(blend_df["tvt"])))
submission.to_csv("submission.csv", index=False)
print(f"[blend] wrote submission.csv {submission.shape} | arm_missing={n_missing} "
      f"wells_proj={n_proj} wells_raw={n_raw} sample_filled={n_fill} "
      f"| tvt mean={submission['tvt'].mean():.2f} std={submission['tvt'].std():.2f}")
assert len(submission) == len(sample) and submission["tvt"].notna().all(), "submission incomplete!"
submission.head()
'''
    tot = sum(W) + v["hmm"] + v["geo"]
    T = (T.replace("__WPF__", f"{W[0]:.6f}").replace("__WHGB__", f"{W[1]:.6f}")
          .replace("__WCNN__", f"{W[2]:.6f}").replace("__WWARP__", f"{W[3]:.6f}")
          .replace("__WHMM__", f"{v['hmm']:.6f}").replace("__WGEO__", f"{v['geo']:.6f}")
          .replace("__TOT__", f"{tot:.4f}").replace("__PERS__", f"{v['pers']:+.4f}")
          .replace("__RAWW__", f"{v['raw_w']}").replace("__ALPHA__", f"{v['alpha']:.2f}"))
    return code(T)


def cell0(v):
    W = v["w"]
    is_ab = v["alpha"] > 0
    title = ("7アームブレンド" if is_ab else "6アームブレンド(★重み据置)")
    head = ("exp226 ⊕ ★exp233(公開NB v2 幾何)を **A+B** で組み込み" if is_ab
            else "exp226 の重みは**そのまま**、CB の特徴だけ ★exp233 で強化(**A のみ**)")
    armB = (f"- **B**: **exp233 M3 を7本目の独立アーム**として制約付き追加"
            f"(既存6アーム比率 ×{1-v['alpha']:.2f} + geo α={v['alpha']:.2f})"
            if is_ab else
            "- **B は不採用**(geo アーム重み = **0**)。理由: geo(幾何族)は **public 罰 +1.0**([[exp175]] 軸2)を\n"
            "  持ち込むため、CV は下がるが **public LB は悪化**する見込み(est LB 6.99 vs 本NB **6.88**)。\n"
            "  → 本NBは **public 枠**。幾何は CB の特徴としてのみ使う(内部で消化されるので罰を持ち込まない)。")
    wgeo = (f" + {v['geo']:.4f}·exp233M3" if is_ab else "")
    return md(f"""# 🛢️ exp234{'a' if not is_ab else ''} — {title} `{v['name']}`: {head}

exp226(★team 最良 public LB {v['lb226']})に、[exp233](../exp233/README.md) の幾何アームを入れた版:

- **A**: CB(exp218)の特徴に **`m2_d` / `m3_d` を併用追加**(= `m23add`, 52列)
  → CB 単体 honest CV **8.2548 → 8.1132**(−0.142, P(改善)=0.957)。
  ★**差し替えではなく併用**(exp195_d を M3 に差し替えると **+0.050 悪化**する = EXP/exp234 で実測)
{armB}

**重み(delta空間)**: `{W[0]:.4f}·exp219PF + {W[1]:.4f}·CB(m23add) + {W[2]:.4f}·exp176CNN + {W[3]:.4f}·exp207WARP + {v['hmm']:.4f}·HMM{wgeo}`
(和={sum(W)+v['hmm']+v['geo']:.3f} = 1−pers({v['pers']:+.4f}))→ exp094 robust projection(deg4/raw_w={v['raw_w']})
{'' if is_ab else '★重みは **exp226 と完全に同一**(変更は CB の中身だけ)。'}

**{v['note']}**

> **honest 773 CV(+proj, in-sample)= {v['cv']}**(exp226 {v['cv226']} から **−{v['cv226']-v['cv']:.3f}**)、
> **推定 public LB = {v['estlb']}**(exp226 est {v['estlb226']} / 実測 {v['lb226']})。
> 転移ガード(nested group-5fold OOS): {'制約付き α は転移する(−0.13〜−0.16)。' if is_ab else '重みを一切変えないので転移リスクはゼロ(OOS −0.072)。'}
> **full 再最適は anti-transfer**(OOS +0.18)ゆえ不採用。判断軸は honest CV = private 期待。

## アタッチ必須データセット(exp226 と同一 — exp233 は追加アタッチ不要=自己完結)
| データ | Kaggle パス(冒頭 CONFIG セル)| 要否 |
|---|---|---|
| コンペデータ | `COMP_DIR`(train/ test/ sample_submission.csv)| **必須**(全アーム + exp233)|
| exp202_train_aug50.parquet | `TRAIN_PARQUET`(~594MB)| **必須**(CB arm)|
| exp176 U2Net 重み | `CNN_WEIGHTS_DIR`(fold0..4.pt+norm.pkl)| **必須**(CNN arm)|
| exp207 WARP bundle | `WARP_DEPLOY_DIR`(deploy_warp.py+warp_raw_bundle.pt)| **必須**(WARP arm)|

> 🗂️ パスは次の「パス設定」セル1つに集約(自動探索なし)。**exp233 は COMP_DIR のみで自己完結**(train CSV から場と κ をその場で構築, ~1-2分)。
- **Accelerator: GPU(T4)必須**・**Internet: Off 可**・**出力**: `submission.csv`
- 構成: **Part1**=HMM(numba.cuda)→`hmm_df` / **Part2a**=★exp233(M2/M3)→ CB 特徴 + geo arm / **Part2**=CB(52列)→`hgb_df` /
  **Part3**=PF exp219→`pf_df` / **Part4**=CNN→`cnn_df` / **Part5**=WARP→`warp_df` / **Part7**=7アーム delta ブレンド+projection
- **コスト**: exp226(~4-6h)+ exp233(~2分)≒ **4-6h**(9h内, PF 律速)
""")


def build(name, mode="ab"):
    v = variant(name, mode)
    cells = [cell0(v)]
    cells.append(md("---\n## 🗂️ パス設定(★このセルの4パスだけ書き換える) — 全アームがここを参照(自動探索なし)"))
    cells.append(B222.CONFIG_CELL)
    cells.append(md("---\n# Part 1 · HMM(exp224 numba.cuda, 厳密FBスムーサー)→ `hmm_df` ★clean GPU で先行実行"))
    cells.append(B226.HMM_CODE_CELL)
    cells.append(B226.HMM_DRIVER_CELL)
    cells.append(md("---\n# Part 2a · ★exp233(公開NB v2)M2/M3 — CB 特徴(m23add)+ geo アームの供給源\n"
                    "honest CV: M2 9.3354 / M3 9.3580(persistence 15.9099)。train は nested-LOO κ(leak-free)、test は全train κ。"))
    cells.append(EXP233_CELL)
    cells.append(md("---\n# Part 2 · exp218 tuned CatBoost(GPU)+ ★exp233 特徴併用(AUG52)→ `hgb_df`\n"
                    "CB 単体 honest CV **8.2548 → 8.1132**(exp234 実測, −0.142)"))
    cells += patch_cb234(B222.nb_cb["cells"][2:])
    cells.append(B222.CAP_CB)
    cells.append(md("---\n# Part 2b · ★geo アーム(exp233 M3)capture → `geo_df`"))
    cells.append(GEO_CAP)
    cells.append(md("---\n# Part 3 · exp219 cseg-anchor PF → `pf_df`(CV 9.352 / LB 8.098)"))
    cells += B222.patch_pf(B222.nb_pf["cells"][1:])
    cells.append(B222.CAP_PF)
    cells.append(md("---\n# Part 4 · exp176 refined31 U2Net → `cnn_df`(CV 9.259 / LB 9.107)"))
    cells += B222.patch_cnn(B222.nb_cnn["cells"][1:])
    cells.append(B222.CAP_CNN)
    cells.append(md("---\n# Part 5 · exp207_raw 純GR WARP 5-fold → `warp_df`(CV 11.31 / LB 9.422)"))
    cells += B222.patch_warp(B222.nb_warp["cells"][1:])
    cells.append(B222.CAP_WARP)
    _nb_arm = "7アーム" if v["alpha"] > 0 else "6アーム(geo 重み0 = A のみ)"
    cells.append(md(f"---\n# Part 7 · {_nb_arm} delta ブレンド + projection → `submission.csv`(variant `{name}`)"))
    cells.append(blend7_cell(v))

    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, f"submission_{v['prefix']}_{name}_nb.ipynb")
    json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)

    txt = json.dumps(nb)
    for must in ["AUG52", "E233_TRAIN_M2", "exp233_eval", "tvt_geo", "W_GEO", "run_batch_cuda"]:
        assert must in txt, f"生成NBに {must} が無い"
    assert "cache=True" not in json.dumps(EXP233_CELL), "exp233 セルに njit cache=True 混入"
    tot = sum(v["w"]) + v["hmm"] + v["geo"] + v["pers"]
    assert abs(tot - 1.0) < 1e-6, f"重み和が 1 でない: {tot}"
    if v["alpha"] == 0.0:                       # A のみ: 重みは exp226 と完全一致のはず
        b = BASE[name]
        assert v["w"] == tuple(b["w"]) and v["hmm"] == b["hmm"] and v["pers"] == b["pers"], "A のみで重みが変化"
        assert "W_GEO = 0.000000" in "".join(blend7_cell(v)["source"]).replace(", ", "\n").replace("W_GEO, ", "") \
            or "0.000000" in "".join(blend7_cell(v)["source"]), "geo 重みが 0 でない"
    print(f"wrote {out}\n  cells={len(cells)}  w(pf/cb/cnn/warp)={v['w']} hmm={v['hmm']} "
          f"geo={v['geo']} pers={v['pers']}  Σ={tot:.4f}  CV={v['cv']}  estLB={v['estlb']}")


if __name__ == "__main__":
    for mode in ["ab", "a"]:
        print(f"\n===== mode={mode} ({'A+B: CB併用 + geo アーム' if mode=='ab' else 'A のみ: CB併用のみ, geo 重み0'}) =====")
        for name in ["safe", "balanced", "private"]:
            build(name, mode)
