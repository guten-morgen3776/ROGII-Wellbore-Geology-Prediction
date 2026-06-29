"""
exp161 / make_submission_nb.py
offset-UK の上限確認用の提出 .ipynb を生成する。

合体 = exp029 offset-UK K=4 を錨に:
  [group] exp117 augment : 距離K=4 train 近傍 + 同 typewell-group 最近傍 train を1本『追加』。
                           test typewell を train group プロファイルへ best-lag 照合(RMSE<2.0, overlap≥200ft)。
                           照合できない test 井は grp=-1 → 同group追加なし(= exp029 と同挙動)。
  [peer]  exp047 geomatch: 他 test 井の PS まで既知ゾーン点を別枠で『追加』。typewell GR を train donor へ
                           float64 バイト厳密部分列マッチ → donor の b_f(=median(TVT+Z−form_f))+Δ を移送し
                           form_f = TVT_input + Z − b_f の絶対値点を復元。距離ゲート(K番目train近傍×0.5)。
                           donor 不一致 / ゲート外の test 井は peer 追加なし(= exp029 と同挙動)。

両レバーが共に発火しない test 井は exp029(LB 12.005)と bit 一致(リーク無・保守設計, ユーザ要件)。
変分(凍結)/ train grouping は埋め込み(self-contained, ネット不要, 出力 submission.csv)。

実例の系譜: exp117/submission_augment_uk.ipynb(group のみ)+ exp047/exp047_submit.py(peer のみ)。
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# ---- 埋め込み: 凍結 variogram(exp029 partA_variogram.json の resid_fit, LB12.005 を再現)----
VGM = {
    "ANCC":  {"model": "exp", "c0": 62.88923162619719, "c": 175.09811690138363, "a": 2858.9544017227877},
    "ASTNU": {"model": "exp", "c0": 65.97893945518828, "c": 183.66544719807197, "a": 2858.8492216922195},
    "ASTNL": {"model": "exp", "c0": 63.25932797207119, "c": 177.0995086671807,  "a": 2858.8492216922195},
    "EGFDU": {"model": "exp", "c0": 62.444610563004844,"c": 179.9560772057211,  "a": 3036.522381255088},
    "EGFDL": {"model": "exp", "c0": 61.6625612375456,  "c": 172.09009589783403, "a": 2858.851041190597},
    "BUDA":  {"model": "exp", "c0": 62.65028106603979, "c": 174.28042605933652, "a": 2858.8492216922195},
}

# ---- 埋め込み: train grouping(EDA/typewell_groups.csv の canonical 54 group)----
g = pd.read_csv(os.path.join(ROOT, "EDA", "typewell_groups.csv"))
g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"].astype(int)
TRAIN_GROUPS = g.to_dict()


def dict_literal(d, per_line=8):
    items = [f'"{k}":{v}' for k, v in d.items()]
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return "{\n  " + ",\n  ".join(lines) + ",\n}"


# ============================ ノートブックのセル ============================
CELL_MD = """\
# ROGII Wellbore Geology — 提出 (exp161: offset-UK 上限確認 = exp117 group ⊕ exp047 peer)

**手法**: exp029 offset-Universal-Kriging(距離K=4近傍で地層面 `form_f(X,Y)` をクリギング, anchor/damp 据え置き)に
2つの加法レバーを合体:
- **group**(exp117): 距離K=4 train 近傍 + **同 typewell-group の最近傍 train を1本『追加』**(honest773 CV 10.6414→10.6217)。
- **peer**(exp047): 他 test 井の PS まで既知ゾーン点を **geomatch + 距離ゲートで別枠『追加』**(offset単体 LB 11.844)。

**保守設計(ユーザ要件)**: group 照合できない / peer donor 不一致 or ゲート外 の test 井は、その分の追加をせず
**exp029 と同挙動**(両方発火しなければ exp029 と bit 一致)。リーク無(評価ゾーン TVT は一切不使用)。

## アタッチが必要な外部データセット
| データ | Kaggle 上のパス | 必須/任意 |
|---|---|---|
| コンペデータ(train/ test/ sample_submission.csv) | `/kaggle/input/rogii-wellbore-geology-prediction/`(無ければ `/kaggle/input/**` を自動探索) | **必須** |

- **追加データセットのアタッチは不要**(変分=凍結インライン / train grouping=埋め込み / geomatch donor=train typewell から計算)。
- **Accelerator**: CPU(GPU 不要)。**出力**: `/kaggle/working/submission.csv`。ネット不要。
"""

CELL_IMPORTS = f'''\
import os, glob, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy.linalg import lu_factor, lu_solve
warnings.filterwarnings("ignore")

def _find_comp():
    # 明示パス優先 → /kaggle/input/** glob → ローカル input/
    cands = ["/kaggle/input/rogii-wellbore-geology-prediction"]
    cands += sorted(glob.glob("/kaggle/input/*"))
    cands += ["input", "."]
    for d in cands:
        if (os.path.isdir(os.path.join(d, "train")) and os.path.isdir(os.path.join(d, "test"))
                and os.path.exists(os.path.join(d, "sample_submission.csv"))):
            return Path(d)
    raise FileNotFoundError("competition data (train/ test/ sample_submission.csv) not found")

COMP = _find_comp()
OUTDIR = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path(".")
print("competition dir:", COMP, "| out:", OUTDIR)

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
K = 4; BLEND_L = 40000.0; STEP = 25; DRIFT_CAP = 100.0; MIN_NB_PTS = 10
N_CAP = 200; RIDGE = 1e-6
RES = 0.5
N_AUG = 1                 # group: 距離K=4 + 同group最近傍1本追加(exp117 最良 augment_k4_a1)
MATCH_THRESH = 2.0        # group: test typewell↔train group 照合RMSE上限(超=未照合=exp029 fallback)
MATCH_MIN_OVERLAP = 400   # 0.5ft × 400 = 200ft
GATE_MULT = 0.5           # peer: 距離ゲート(K番目train近傍距離×この倍率より近い peer のみ採用)
K_PEER = 4                # peer: ゲート前の最大採用井数(距離順)
USE_GROUP = True          # group レバー on/off
USE_PEER = True           # peer レバー on/off

VGM = {json.dumps(VGM, indent=4)}

TRAIN_GROUPS = {dict_literal(TRAIN_GROUPS)}
print("train groups:", len(set(TRAIN_GROUPS.values())), "| group/peer:", USE_GROUP, USE_PEER)
'''

CELL_HARNESS = '''\
# ---- exp029 harness(転記)----
def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))

def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    return np.where(h <= 0, 0.0, c0 + c * (1.0 - np.exp(-h / max(a, 1e-9))))

def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    gg = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    gg = np.where(h >= a, c0 + c, gg)
    return np.where(h <= 0, 0.0, gg)

MODELS = {"exp": vgm_exp, "sph": vgm_sph}

def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt); f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p)); A[:n, :n] = G + ridge * np.eye(n); A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False); sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return (sol[:n, :] * vs[:, None]).sum(0)

def _cap_idx(idx_arr):
    n = len(idx_arr)
    return idx_arr if n <= N_CAP else idx_arr[::int(np.ceil(n / N_CAP))]

def build_reference(files):
    recs = []; cX, cY, cW = [], [], []; cF = {c: [] for c in FORMS}
    for fpath in files:
        w = os.path.basename(fpath).split("__")[0]
        df = pd.read_csv(fpath, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    ref["grp"] = ref.index.map(lambda w: TRAIN_GROUPS.get(w, -1))
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud
'''

CELL_GEOMATCH = '''\
# ---- exp047 geomatch: typewell GR 厳密部分列で donor の b_f を復元 → test peer 点群を作る ----
def precompute_geomatch_assets(train_files):
    bvec, twgr = {}, {}
    for fpath in train_files:
        w = os.path.basename(fpath).split("__")[0]
        df = pd.read_csv(fpath, usecols=["TVT", "Z"] + FORMS)
        b = {}
        for c in FORMS:
            r = df.TVT.values + df.Z.values - df[c].values
            r = r[np.isfinite(r)]
            b[c] = float(np.median(r)) if len(r) else np.nan
        bvec[w] = b
        twp = fpath.replace("horizontal_well", "typewell")
        tw = pd.read_csv(twp, usecols=["TVT", "GR"])
        twgr[w] = (tw.TVT.values.astype(float), tw.GR.values.astype(float))
    return bvec, twgr

def match_typewell(tvt_p, gr_p, donors, twgr, n_probes=5, probe_len=200):
    n = len(gr_p); pl = min(probe_len, n)
    pos_list = np.unique(np.linspace(0, n - pl, n_probes).astype(int))
    probes = []
    for i0 in pos_list:
        pr = gr_p[i0:i0 + pl]
        if np.std(pr) > 1e-6:
            probes.append((int(i0), pr.tobytes()))
    if not probes:
        return None, None
    for dn in donors:
        tvt_d, gr_d = twgr[dn]; bd = gr_d.tobytes()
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
            return dn, float(tvt_p[i0] - tvt_d[k])
    return None, None

def build_test_peer_reference(test_files, ref, assets):
    bvec, twgr = assets
    recs = []; pX, pY, pW = [], [], []; pF = {c: [] for c in FORMS}; stats = []
    for fpath in test_files:
        w = os.path.basename(fpath).split("__")[0]
        df = pd.read_csv(fpath, usecols=["X", "Y", "Z", "TVT_input"])
        mx, my = df.X.median(), df.Y.median()
        twp = fpath.replace("horizontal_well", "typewell")
        st = {"w": w, "matched": False, "donor": "", "delta": np.nan, "n_pts": 0}
        dkn = df[df.TVT_input.notna()]; ds = dkn.iloc[::STEP]
        if len(ds) < 2 or not os.path.exists(twp):
            stats.append(st); continue
        tw = pd.read_csv(twp, usecols=["TVT", "GR"])
        dd = np.hypot(ref.mx.values - mx, ref.my.values - my)
        donors = ref.index.values[np.argsort(dd)]
        dnr, delta = match_typewell(tw.TVT.values.astype(float), tw.GR.values.astype(float), donors, twgr)
        if dnr is None:
            stats.append(st); continue
        v = (ds.TVT_input.values + ds.Z.values).astype(float)
        vals = {}
        for c in FORMS:
            bc = bvec[dnr].get(c, np.nan)
            vals[c] = (v - (bc + delta)) if np.isfinite(bc) else np.full(len(ds), np.nan)
        rec = {"w": w, "mx": mx, "my": my, "grp": -1}
        for c in FORMS:
            rec[c] = float(np.nanmedian(vals[c])) if np.isfinite(vals[c]).any() else np.nan
        recs.append(rec)
        n = len(ds)
        pX.append(ds.X.values); pY.append(ds.Y.values); pW.append(np.array([w] * n))
        for c in FORMS:
            pF[c].append(vals[c])
        st.update(matched=True, donor=dnr, delta=delta, n_pts=n); stats.append(st)
    stats = pd.DataFrame(stats).set_index("w")
    print(f"[GEOMATCH] donor一致 {int(stats.matched.sum())}/{len(stats)} test wells")
    if not recs:
        return None, None, stats
    peer_ref = pd.DataFrame(recs).set_index("w")
    peer_cloud = {"X": np.concatenate(pX), "Y": np.concatenate(pY), "W": np.concatenate(pW)}
    for c in FORMS:
        peer_cloud[c] = np.concatenate(pF[c])
    return peer_ref, peer_cloud, stats
'''

CELL_MATCH = '''\
# ---- exp117 group 照合: test typewell を train group へ best-lag 照合(未照合は grp=-1)----
def _profile(tvt, gr):
    b = np.round(tvt / RES) * RES
    s = pd.Series(gr).groupby(b).mean()
    return s.index.values.astype(float), s.values.astype(float)

def build_group_profiles(train_files):
    by_grp = {}
    for fpath in train_files:
        w = os.path.basename(fpath).split("__")[0]
        grp = TRAIN_GROUPS.get(w, -1)
        if grp < 0:
            continue
        twp = fpath.replace("horizontal_well", "typewell")
        if not os.path.exists(twp):
            continue
        tw = pd.read_csv(twp, usecols=["TVT", "GR"]).dropna()
        by_grp.setdefault(grp, []).append(tw)
    gprof = {}
    for grp, recs in by_grp.items():
        a = pd.concat(recs)
        gprof[grp] = _profile(a.TVT.values, a.GR.values)
    return gprof

def assign_test_group(tw_path, gprof, lag_max=400.0):
    if not os.path.exists(tw_path):
        return -1, np.nan
    tw = pd.read_csv(tw_path, usecols=["TVT", "GR"]).dropna()
    if len(tw) < MATCH_MIN_OVERLAP:
        return -1, np.nan
    tvt, gr = _profile(tw.TVT.values, tw.GR.values)
    best = (1e18, -1)
    for grp, (gt, gg) in gprof.items():
        loc = (1e18, None)
        for lag in np.arange(-lag_max, lag_max + RES, RES):
            y = np.interp(tvt + lag, gt, gg, left=np.nan, right=np.nan)
            m = ~np.isnan(y)
            if m.sum() < MATCH_MIN_OVERLAP:
                continue
            r = np.sqrt(np.mean((gr[m] - y[m]) ** 2))
            if r < loc[0]:
                loc = (r, lag)
        if loc[0] < best[0]:
            best = (loc[0], grp)
    rmse_best, grp_best = best
    return (grp_best, rmse_best) if rmse_best < MATCH_THRESH else (-1, rmse_best)
'''

CELL_PREDICT = '''\
# ---- 合体 predict_well: 距離K=4 錨 + group augment(exp117) + peer gate(exp047)----
#   peer_set 空 & tg<0  → exp029 と数値一致
#   peer_set 空 & tg>=0 → exp117 augment と数値一致
def predict_well(df, w, ref, cloud, tg=-1, peer_set=frozenset(),
                 gate_mult=GATE_MULT, k=K, n_aug=N_AUG, blend_l=BLEND_L):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)

    if peer_set:
        isp = np.fromiter((ww in peer_set for ww in names), bool, len(names))
    else:
        isp = np.zeros(len(names), bool)
    idx_t = np.where(~isp)[0]; idx_p = np.where(isp)[0]

    # train 近傍: 距離K=4(錨) + 同group最近傍 n_aug 本『追加』(exp117)
    ord_t = idx_t[np.argsort(d[idx_t])[:k]]
    nbw_t_list = list(ord_t); n_grp = 0
    if tg is not None and tg >= 0 and len(idx_t):
        same_t = idx_t[oth.grp.values[idx_t] == tg]
        same_t = same_t[np.argsort(d[same_t])]
        for ix in same_t[:n_aug]:
            if int(ix) not in nbw_t_list:
                nbw_t_list.append(int(ix)); n_grp += 1
    nbw_t = set(names[nbw_t_list])

    # peer 近傍: 別枠 + 距離ゲート(exp047)
    nbw_p = set(); n_peer = 0
    if len(idx_p):
        d_gate = (d[ord_t].max() * gate_mult) if len(ord_t) else 0.0
        ord_p = idx_p[np.argsort(d[idx_p])[:K_PEER]]
        ord_p = ord_p[d[ord_p] <= d_gate]
        nbw_p = set(names[ord_p]); n_peer = len(nbw_p)

    mask_t = np.fromiter((ww in nbw_t for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask_t)[0])
    if nbw_p:
        mask_p = np.fromiter((ww in nbw_p for ww in cloud["W"]), bool, len(cloud["W"]))
        sel = np.concatenate([sel, _cap_idx(np.where(mask_p)[0])])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn, (n_grp, n_peer)
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, VGM[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn, (n_grp, n_peer)
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn, (n_grp, n_peer)
'''

CELL_MAIN = '''\
# ---- 実行: train reference → group profiles → test peer ref → 予測 → submission.csv ----
train_files = sorted(glob.glob(str(COMP / "train" / "*__horizontal_well.csv")))
test_files = sorted(glob.glob(str(COMP / "test" / "*__horizontal_well.csv")))
print(f"train={len(train_files)} test={len(test_files)}")

ref, cloud = build_reference(train_files)
gprof = build_group_profiles(train_files) if USE_GROUP else {}
print(f"reference built. group profiles: {len(gprof)} groups")

# --- test peer 参照(geomatch)---
ref_aug, cloud_aug, peer_set = ref, cloud, frozenset()
if USE_PEER:
    assets = precompute_geomatch_assets(train_files)
    peer_ref, peer_cloud, gstats = build_test_peer_reference(test_files, ref, assets)
    if peer_ref is not None:
        ref_aug = pd.concat([ref, peer_ref])
        cloud_aug = {kk: np.concatenate([cloud[kk], peer_cloud[kk]]) for kk in cloud}
        peer_set = frozenset(peer_ref.index.values)
    print(f"peer点群 {0 if peer_ref is None else len(peer_cloud['X'])} pts from {len(peer_set)} wells")

ids, vals = [], []
n_grp_fire = n_peer_fire = n_pure_exp029 = 0
max_abs_d = 0.0
for fpath in test_files:
    w = os.path.basename(fpath).split("__")[0]
    df = pd.read_csv(fpath)                       # 行 index = submission id 用、drop/並べ替え禁止
    eval_idx = np.flatnonzero(df.TVT_input.isna().values)
    if eval_idx.size == 0:
        continue
    tg = assign_test_group(fpath.replace("horizontal_well", "typewell"), gprof)[0] if USE_GROUP else -1
    dfp = df.dropna(subset=["Z", "X", "Y"]).copy()
    out = predict_well(dfp, w, ref_aug, cloud_aug, tg=tg, peer_set=peer_set)
    # 対照: group/peer 共に無し(= exp029)。発火しなければ bit 一致するはずの検算。
    out0 = predict_well(dfp, w, ref, cloud, tg=-1, peer_set=frozenset())
    if out is None:
        anchor = np.nanmedian(df.TVT_input.values)
        pred_full = np.full(len(df), anchor if np.isfinite(anchor) else 0.0)
    else:
        pred, anchor, kn, (n_grp, n_peer) = out
        pred_full = pd.Series(pred, index=dfp.index).reindex(df.index).values
        pred_full = np.where(np.isfinite(pred_full), pred_full, anchor)
        if n_grp > 0:
            n_grp_fire += 1
        if n_peer > 0:
            n_peer_fire += 1
        if n_grp == 0 and n_peer == 0:
            n_pure_exp029 += 1
        if out0 is not None:
            p0 = pd.Series(out0[0], index=dfp.index).reindex(df.index).values
            p0 = np.where(np.isfinite(p0), p0, out0[1])
            if n_grp == 0 and n_peer == 0:
                max_abs_d = max(max_abs_d, float(np.nanmax(np.abs(pred_full - p0))))
    p = pred_full[eval_idx]
    ids.extend(f"{w}_{i}" for i in eval_idx)
    vals.extend(p.tolist())

print(f"[FIRE] group発火={n_grp_fire}  peer発火={n_peer_fire}  両方なし(=exp029)={n_pure_exp029}/{len(test_files)}")
print(f"[PARITY] 両レバー非発火井の |Δ vs exp029| max = {max_abs_d:.6f}  (0.0 ならユーザ要件厳守)")

sub = pd.DataFrame({"id": ids, "tvt": vals})
sample = pd.read_csv(COMP / "sample_submission.csv")
sub = sample[["id"]].merge(sub, on="id", how="left")
miss = int(sub["tvt"].isna().sum())
if miss:
    print(f"[WARN] {miss} ids missing -> fill 0.0")
    sub["tvt"] = sub["tvt"].fillna(0.0)
sub.to_csv(OUTDIR / "submission.csv", index=False)
print("wrote", OUTDIR / "submission.csv", "rows=", len(sub))
print(sub.head().to_string(index=False))
'''

cells = [
    ("markdown", CELL_MD),
    ("code", CELL_IMPORTS),
    ("code", CELL_HARNESS),
    ("code", CELL_GEOMATCH),
    ("code", CELL_MATCH),
    ("code", CELL_PREDICT),
    ("code", CELL_MAIN),
]
nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in cells
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
out = os.path.join(HERE, "submission_exp161_combined.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "cells:", len(cells))
