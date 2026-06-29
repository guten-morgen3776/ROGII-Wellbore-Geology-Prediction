"""
exp156 — offset-UK(exp117ベース)に「自坑井 PS以前の一部」をクリギング制御点として足す

依頼(ユーザ): exp117 の offset-UK は予測対象井を近傍から除外(oth.drop(index=w))し、面の形状/勾配を
100% オフセット井から取る。評価ゾーンは自坑井ラテラルの延長で、自坑井 pre-PS は評価ゾーンに最も近い実測。
その pre-PS の「一部」を面クリギングの制御点として追加したら改善するか。base=exp117(augment_k4_a1)。

物理: TVT = -Z + form_f(X,Y) + b_f。自坑井 pre-PS 点の面値 form_f_c = TVT_input + Z - b_f_c。
b_f_c(井×地層の鉛直定数, pre-PS内 std≈0.01ft)の入手法(test には FORMS 列無し):
  off      : 自坑井追加なし = exp117 baseline(parity 検証用)
  oracle   : b_f_c = median_{pre-PS}(TVT_input+Z-FORMS_c)。FORMS 使用 = test 非デプロイ。CV天井のみ。
  geomatch : 自坑井 typewell GR を train donor に float64 バイト厳密マッチ(self除外)→ donor b_f+Δ を移送。
             exp047 で LOO 760/773・|誤差| median 0.000ft。本実験 self除外でも 97%/median 0.0000ft 確認。デプロイ可。
  anchor   : 2-pass。offset-only 面 form_off を先に解き、PS点1点で自坑井をそれに合わせる(b_f不要)。デプロイ可。
  median   : 2-pass。pre-PS区間で offset 面への median offset 校正(exp047 Route A=peerでは+2.26害)。デプロイ可だがリスク。

設計の肝(リーク/罠対策):
  - augment: offset 近傍点群(exp117 group-aware)は不変の錨。自坑井 pre-PS 点は別枠・別キャップで「追加」。
  - 「一部」= PS直前 own_extent ft(評価ゾーンに最も近い側)を own_step で間引き own_cap で打切り。
  - ★knerr 自己内挿リーク対策: 追加した自坑井制御点は kriging が自明に内挿し knerr を偽改善する。
    knerr(地層重み/damp の根拠)は **追加点を除いた既知点のみ**で評価する(kn_eval = kn & ~own_ctrl)。
  - 自己整合ゲート(任意): 自坑井追加で knerr が悪化(=b_f/level 不整合)したら自坑井追加を捨て exp117 に縮退。
  - geomatch 失敗井は自坑井追加なし(=exp117 と bit 一致)。

parity: own=off で flat=15.9099 / dist_k4=10.6414 / augment_k4_a1=10.6217 を再現すること。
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
K = 4
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---- クリギング核(exp029/exp117 から転記・不変) ----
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


def _fit_one(lags, gamma, npairs, model):
    m = npairs > 0
    lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0, "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.inf}
    f = MODELS[model]; gmax = gamma.max()
    a_grid = np.linspace(lags.min() * 0.5, lags.max() * 2.0, 40)
    c0_grid = np.linspace(0.0, gmax, 16)
    best = None
    for a in a_grid:
        for c0 in c0_grid:
            basis = f(lags, 0.0, 1.0, a)
            num = np.sum(w * (gamma - c0) * basis); den = np.sum(w * basis * basis) + 1e-12
            c = max(0.0, min(num / den, gmax * 1.5))
            err = np.sqrt(np.sum(w * (f(lags, c0, c, a) - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": model, "c0": float(c0), "c": float(c), "a": float(a), "rmse": float(err)}
    return best


def fit_global_variograms(ref, clouds, verbose=True):
    for jp in (HERE / "partA_variogram.json", EXP029 / "partA_variogram.json"):
        if jp.exists():
            try:
                d = json.loads(jp.read_text())
                vg = {c: d["forms"][c]["resid_fit"] for c in FORMS}
                if verbose:
                    print(f"[VGM] {jp.name} から読込", flush=True)
                return vg
            except Exception:
                pass
    raise FileNotFoundError("partA_variogram.json 不在")


def build_reference(files):
    """ref(井メタ mx,my,FORMS median + b_f + grp) と offset cloud(全井 STEP 間引き点群)。"""
    recs = []; cX, cY, cW = [], [], []; cF = {c: [] for c in FORMS}; clouds = {}
    bvec = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y", "Z", "TVT", "TVT_input"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        # oracle b_f は pre-PS 行のみ(deploy honest 寄り: 既知ゾーンの関係だけ使う)
        kn = df.TVT_input.notna().values
        b = {}
        for c in FORMS:
            r = (df.TVT_input.values + df.Z.values - df[c].values)
            r = r[kn & np.isfinite(r)]
            b[c] = float(np.median(r)) if len(r) else np.nan
        bvec[w] = b
        ds = df.iloc[::STEP]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float)}
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud, clouds, bvec


def precompute_typewell_gr(files):
    """全井の typewell (TVT,GR)。geomatch donor 用。"""
    twgr = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        tw = pd.read_csv(f.replace("horizontal_well", "typewell"), usecols=["TVT", "GR"])
        twgr[w] = (tw.TVT.values.astype(float), tw.GR.values.astype(float))
    return twgr


def match_typewell(tvt_p, gr_p, donors, twgr, n_probes=5, probe_len=200):
    """peer/自坑井 typewell GR を donor 群から float64 バイト厳密部分列検索。返り (donor, Δ)。"""
    n = len(gr_p); pl = min(probe_len, n)
    pos_list = np.unique(np.linspace(0, n - pl, n_probes).astype(int))
    probes = []
    for i0 in pos_list:
        pr = gr_p[i0:i0 + pl]
        if np.std(pr) > 1e-6:
            probes.append((int(i0), pr.tobytes()))
    if not probes:
        return None, None
    for d in donors:
        tvt_d, gr_d = twgr[d]; bd = gr_d.tobytes()
        for i0, pb in probes:
            pos = bd.find(pb)
            while pos >= 0 and pos % 8 != 0:
                pos = bd.find(pb, pos + 1)
            if pos < 0:
                continue
            k = pos // 8
            lo = min(i0, k); ln = min(len(gr_p) - i0, len(gr_d) - k)
            if not np.array_equal(gr_p[i0 - lo:i0 + ln], gr_d[k - lo:k + ln]):
                continue
            return d, float(tvt_p[i0] - tvt_d[k])
    return None, None


def _cap_idx(idx_arr, cap=N_CAP):
    n = len(idx_arr)
    return idx_arr if n <= cap else idx_arr[::int(np.ceil(n / cap))]


def load_groups():
    g = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    return g.to_dict()


# ---------------------------------------------------------------- 近傍選択(exp117 group-aware)
def select_neighbors(oth_names, d, same, sp):
    k = sp["k"]; mode = sp["mode"]
    if mode == "distance":
        return set(oth_names[np.argsort(d)[:k]])
    if mode == "augment":
        order = np.argsort(d); chosen = list(order[:k])
        si = np.where(same)[0]; si = si[np.argsort(d[si])]
        for ix in si[: sp["n_aug"]]:
            if int(ix) not in chosen:
                chosen.append(int(ix))
        return set(oth_names[chosen])
    raise ValueError(mode)


# ---------------------------------------------------------------- own pre-PS 制御点の構築
def build_own_points(df, kn, aidx, own, geo):
    """自坑井 pre-PS の一部を (ownX,ownY, {c:form_f_c}, own_row_idx) で返す。
    own_mode に応じ b_f 戦略を変える。anchor/median は form_off(後段)が必要なので
    ここでは raw(=TVT_input+Z) と b_f を返し、呼び出し側で form_f を確定する。
    返り: dict or None(=追加なし=exp117縮退)。"""
    mode = own["mode"]
    if mode == "off":
        return None
    md = df.MD.values
    knidx = np.where(kn)[0]
    ps_md = md[aidx]
    sel = knidx[md[knidx] >= ps_md - own["extent"]]      # PS直前 extent ft
    sel = sel[::max(1, own["step"])]
    sel = _cap_idx(sel, cap=own["cap"])
    if len(sel) < 2:
        return None
    ownX = df.X.values[sel]; ownY = df.Y.values[sel]; ownZ = df.Z.values[sel]
    ownTV = df.TVT_input.values[sel]
    raw = ownTV + ownZ                                    # = form_f_c + b_f_c
    if not np.isfinite(raw).all():                        # leak-guard: own 値は全て finite な既知行のみ
        return None
    out = {"sel": sel, "X": ownX, "Y": ownY, "raw": raw,
           "aidx_raw": float(df.TVT_input.values[aidx] + df.Z.values[aidx])}
    if mode == "oracle":
        bf = {c: geo["bvec_self"][c] for c in FORMS}      # 自坑井 FORMS 由来(天井のみ)
        if any(not np.isfinite(bf[c]) for c in FORMS):
            return None
        out["form"] = {c: raw - bf[c] for c in FORMS}
    elif mode == "geomatch":
        dnr, delta = geo["match"]
        if dnr is None:
            return None
        bf = {c: (geo["bvec"][dnr][c] + delta) for c in FORMS}
        if any(not np.isfinite(bf[c]) for c in FORMS):
            return None
        out["form"] = {c: raw - bf[c] for c in FORMS}
    elif mode in ("anchor", "median"):
        out["form"] = None                                # 後段(form_off 必要)で確定
    else:
        raise ValueError(mode)
    return out


def predict_well_grp(df, w, ref, cloud, vgm, sp, own, geo_assets=None, blend_l=BLEND_L):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    tg = ref.at[w, "grp"] if w in ref.index else -999
    same = oth.grp.values == tg
    nbw = select_neighbors(oth.index.values, d, same, sp)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn, {"own_used": 0}

    # ---- own pre-PS 制御点(b_f 戦略別) ----
    geo = None; own_pts = None
    if own["mode"] != "off":
        geo = {}
        if own["mode"] == "oracle":
            geo["bvec_self"] = geo_assets["bvec"][w]   # 自坑井 pre-PS b_f(FORMS由来=天井のみ)
        elif own["mode"] == "geomatch":
            twgr = geo_assets["twgr"]
            donors = [ww for ww in oth.index.values[np.argsort(d)] if ww in twgr]
            geo["match"] = match_typewell(*twgr[w], donors, twgr)
            geo["bvec"] = geo_assets["bvec"]
        own_pts = build_own_points(df, kn, aidx, own, geo)

    own_ctrl_mask = np.zeros(len(df), bool)
    if own_pts is not None:
        own_ctrl_mask[own_pts["sel"]] = True
    kn_eval = kn & (~own_ctrl_mask)                       # knerr 自己内挿リーク対策
    if kn_eval.sum() < MIN_NB_PTS:                        # own が既知をほぼ食い尽くす → 縮退
        own_pts = None; own_ctrl_mask[:] = False; kn_eval = kn

    preds, knerr, preds_off, knerr_off = [], [], [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < MIN_NB_PTS:
            continue
        # offset-only 面(parity/anchor/median/自己整合ゲートに使用)
        form_off = krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, vgm[c])
        p_off = anchor + (-Ze + form_off) - (-Ze[aidx] + form_off[aidx])
        preds_off.append(p_off); knerr_off.append(rmse(p_off[kn_eval], TVTin[kn_eval]))

        if own_pts is None:
            preds.append(p_off); knerr.append(knerr_off[-1]); continue

        # own form_f を確定(anchor/median は form_off 必要)
        if own["mode"] == "anchor":
            form_c = own_pts["raw"] - own_pts["aidx_raw"] + form_off[aidx]
        elif own["mode"] == "median":
            form_off_own = form_off[own_pts["sel"]]
            bf = float(np.median(own_pts["raw"] - form_off_own))
            form_c = own_pts["raw"] - bf
        else:
            form_c = own_pts["form"][c]
        Xc = np.concatenate([nX[mm], own_pts["X"]])
        Yc = np.concatenate([nY[mm], own_pts["Y"]])
        vc = np.concatenate([fv[mm], form_c])
        form_all = krige_uk(Xc, Yc, vc, Xe, Ye, vgm[c])
        p = anchor + (-Ze + form_all) - (-Ze[aidx] + form_all[aidx])
        preds.append(p); knerr.append(rmse(p[kn_eval], TVTin[kn_eval]))

    if not preds:
        return np.full(len(df), anchor), anchor, kn, {"own_used": 0}
    preds = np.array(preds); knerr = np.array(knerr)
    preds_off = np.array(preds_off); knerr_off = np.array(knerr_off)
    own_used = int(own_pts is not None) * (len(own_pts["sel"]) if own_pts else 0)

    # 自己整合ゲート: own 追加で best knerr が悪化したら offset-only に縮退
    if own_pts is not None and own.get("gate", False) and len(preds_off):
        if np.min(knerr) > np.min(knerr_off) + own.get("gate_tol", 0.0):
            preds = preds_off; knerr = knerr_off; own_used = 0

    # ★damp/wts は offset-only(pass1)の knerr から計算する(exp047 damp 反転ガード)。
    #   own 制御点は kn 行に自己内挿し augmented knerr を偽改善 → damp↑ で外挿過信(+2ft 符号反転)を防ぐ。
    #   own=off では knerr_off==knerr なので exp117 と bit 一致(parity 保存)。
    dsrc = own.get("damp_source", "pass1")
    ksrc = knerr_off if (dsrc == "pass1") else knerr
    wts = 1.0 / (ksrc + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = float(ksrc.min())
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn, {"own_used": own_used}


# ---------------------------------------------------------------- CV(spawn 並列)
_G = {}


def _init(ref, cloud, vgm, geo_assets):
    _G["ref"], _G["cloud"], _G["vgm"], _G["geo"] = ref, cloud, vgm, geo_assets


def _work(args):
    f, sp, own = args
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_well_grp(df, w, _G["ref"], _G["cloud"], _G["vgm"], sp, own, _G["geo"])
    if out is None:
        return None
    pred, anchor, kn, diag = out; ev = ~kn
    return (rmse(pred[ev], df.TVT.values[ev]), pred[ev], df.TVT.values[ev], anchor,
            int(ev.sum()), w, diag["own_used"])


def run_config(files, pool, sp, own):
    results = [r for r in pool.imap_unordered(_work, [(f, sp, own) for f in files], chunksize=4) if r]
    pp, pt, fp, perwell, flatwell, wells, ownused = [], [], [], [], [], [], []
    for pwe, spd, true, anchor, nev, w, ou in results:
        pp.append(spd); pt.append(true); fp.append(np.full(nev, anchor))
        perwell.append(pwe); flatwell.append(rmse(np.full(nev, anchor), true))
        wells.append(w); ownused.append(ou)
    pp = np.concatenate(pp); pt = np.concatenate(pt); fp = np.concatenate(fp)
    perwell = np.array(perwell); flatwell = np.array(flatwell)
    return dict(pooled=rmse(pp, pt), flat=rmse(fp, pt),
                per_well_median=float(np.median(perwell)),
                wins=int(np.sum(perwell < flatwell)), n=len(results),
                n_own_fired=int(np.sum(np.array(ownused) > 0)),
                perwell=dict(zip(wells, perwell))), wells, perwell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    ap.add_argument("--perwell-out", default=str(HERE / "perwell.csv"))
    ap.add_argument("--only", default=None, help="comma-separated name substrings to run subset")
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[: args.limit]
    print(f"[BUILD] reference/variogram/geomatch from {len(files)} wells ...", flush=True)
    ref, cloud, clouds, bvec = build_reference(files)
    vgm = fit_global_variograms(ref, clouds, verbose=True)
    twgr = precompute_typewell_gr(files)
    groups = load_groups()
    ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    geo_assets = {"bvec": bvec, "twgr": twgr}
    print(f"[BUILD] groups: {ref.grp.nunique()}  ungrouped={(ref.grp == -999).sum()}", flush=True)

    BASE = dict(mode="augment", k=4, n_aug=1)             # exp117 augment_k4_a1
    DISTK4 = dict(mode="distance", k=4)
    OFF = dict(mode="off", extent=0, step=1, cap=0)

    def own(mode, extent=300, step=25, cap=40, gate=False, gate_tol=0.0, damp_source="pass1"):
        return dict(mode=mode, extent=extent, step=step, cap=cap, gate=gate,
                    gate_tol=gate_tol, damp_source=damp_source)

    # ---- 設定マトリクス(parity → ★oracle天井=kill-gate → デプロイ → 負対照 → ablation) ----
    configs = [
        ("parity_distK4",      DISTK4, OFF),             # 期待 10.6414 / flat=15.9099(flat列で検算)
        ("base_augK4a1",       BASE,   OFF),             # 期待 10.6217(exp117 best)=判定基準
        # ★KILL-GATE: oracle 天井が base を ≥0.05ft 上回らなければ NO-GO(deploy可は天井を超えない)
        ("oracle_e150",   BASE, own("oracle", 150)),
        ("oracle_e300",   BASE, own("oracle", 300)),
        ("oracle_e600",   BASE, own("oracle", 600)),
        ("oracle_eAll",   BASE, own("oracle", 99999)),  # 全pre-PS=故障モード確認(build急勾配の偽勾配)
        # デプロイ可 anchor-cal(b_f不要, 主力候補)
        ("anchor_e150",   BASE, own("anchor", 150)),
        ("anchor_e300",   BASE, own("anchor", 300)),
        ("anchor_e600",   BASE, own("anchor", 600)),
        # デプロイ可 geomatch(絶対レベル, 補助)
        ("geomatch_e300", BASE, own("geomatch", 300)),
        # 負対照: median-cal(exp047 Route A 偽勾配が own でも出るか)
        ("median_e300",   BASE, own("median", 300)),
        # ablation: damp_source=combined(=exp047 damp反転の効きを定量化, 利得が出ても割引)
        ("anchor_e300_combined", BASE, own("anchor", 300, damp_source="combined")),
        # ablation: 自己整合ゲート(off化された井は exp117 と bit 一致のはず)
        ("anchor_e300_gate", BASE, own("anchor", 300, gate=True)),
    ]
    if args.only:
        subs = [s.strip() for s in args.only.split(",")]
        configs = [c for c in configs if any(s in c[0] for s in subs)]
        print(f"[ONLY] {len(configs)} configs: {[c[0] for c in configs]}", flush=True)

    from multiprocessing import Pool
    rows = []; perwell_all = {}
    with Pool(args.procs, initializer=_init, initargs=(ref, cloud, vgm, geo_assets)) as pool:
        for i, (name, sp, ow) in enumerate(configs):
            t0 = time.time()
            r, wells, pw = run_config(files, pool, sp, ow)
            dt = time.time() - t0
            perwell_all[name] = r.pop("perwell")
            rows.append({"name": name, **{k: ow.get(k) for k in ("mode", "extent", "step", "cap", "gate")},
                         **r, "sec": round(dt, 1)})
            print(f"  [{i+1}/{len(configs)}] {name:22s} pooled={r['pooled']:.4f}  flat={r['flat']:.4f}  "
                  f"own_fired={r['n_own_fired']}/{r['n']}  ({dt:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    out = pd.DataFrame(rows)
    bsel = out[out.name == "base_augK4a1"]
    base = bsel.pooled.iloc[0] if len(bsel) else np.nan
    out["delta_vs_base"] = out.pooled - base
    out.sort_values("pooled").to_csv(args.out, index=False)
    pd.DataFrame(perwell_all).to_csv(args.perwell_out)
    print(f"\n=== sorted by pooled (base augK4a1={base:.4f}) ===", flush=True)
    print(out.sort_values("pooled")[["name", "mode", "extent", "pooled", "delta_vs_base",
                                     "n_own_fired", "wins"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


if __name__ == "__main__":
    main()
