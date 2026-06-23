"""
exp117 / make_submission_nb.py
最良 config augment_k4_a1 の提出用 .ipynb を生成する。

設計(ユーザ要件):
  - test の typewell は未知。54 group に含まれるか/照合できるか不明。
  - **同group か分からない場合は exp029 と完全に同じ挙動**(距離K=4)になるよう設計。
    → augment は「距離K=4近傍 + 同group最近傍を1本追加」。同group井が無ければ追加ゼロ=exp029。
  - test 各井は、その typewell を train の group 統合プロファイルへ照合(best-lag RMSE on overlap≥200ft)。
    RMSE<閾値なら group 確定→augment、さもなくば未照合(grp=-1)→exp029 fallback。
  - 変分(variogram)/train grouping は埋め込み(self-contained, 10.6414 を再現)。
"""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# ---- 埋め込み: variogram(exp029 partA_variogram.json の resid_fit)----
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
# ROGII Wellbore Geology — 提出 (exp117 augment-UK, exp029 fallback)

**手法**: exp029 offset-Universal-Kriging(距離K=4近傍で地層面 form_f(X,Y) をクリギング, anchor/damp 据え置き)に、
exp117 で最良だった **augment**(=距離K=4近傍 + 同 typewell-group の最近傍を1本『追加』, honest773 CV 10.6414→10.6217)を適用。

**test の group 照合(未知への保守設計)**:
- test の typewell を train の各 group 統合プロファイルへ best-lag で照合。RMSE<2.0 GR(overlap≥200ft)なら group 確定。
- **照合できない(新規 typewell 等)test 井は未照合扱い → 同group井を追加しない = exp029 と完全に同じ挙動**。

変分・train grouping は埋め込み済(self-contained, ネット不要)。出力 `submission.csv`。
"""

CELL_IMPORTS = f'''\
import os, glob, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy.linalg import lu_factor, lu_solve
warnings.filterwarnings("ignore")

def _find_comp():
    for base in ["/kaggle/input", "input", "."]:
        if not os.path.isdir(base):
            continue
        for d in [base] + sorted(glob.glob(base + "/*")):
            if (os.path.isdir(os.path.join(d, "train")) and os.path.isdir(os.path.join(d, "test"))
                    and os.path.exists(os.path.join(d, "sample_submission.csv"))):
                return Path(d)
    raise FileNotFoundError("competition data (train/ test/ sample_submission.csv) not found")

COMP = _find_comp()
print("competition dir:", COMP)

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
K = 4; BLEND_L = 40000.0; STEP = 25; DRIFT_CAP = 100.0; MIN_NB_PTS = 10
N_CAP = 200; RIDGE = 1e-6
RES = 0.5
N_AUG = 1                 # augment: 距離K=4 + 同group最近傍1本追加(exp117最良 augment_k4_a1)
MATCH_THRESH = 2.0        # test typewell↔train group 照合RMSE上限(超=未照合=exp029 fallback)
MATCH_MIN_OVERLAP = 400   # 0.5ft × 400 = 200ft

VGM = {json.dumps(VGM, indent=4)}

TRAIN_GROUPS = {dict_literal(TRAIN_GROUPS)}
print("train wells:", len(TRAIN_GROUPS), "groups:", len(set(TRAIN_GROUPS.values())))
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

CELL_MATCH = '''\
# ---- test typewell を train group へ照合(未照合は exp029 fallback)----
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
    """test typewell → best matching train group. RMSE<MATCH_THRESH かつ overlap十分なら group, 否なら -1。"""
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
# ---- augment 近傍選択 + 予測(同group井無し → exp029 と完全一致)----
def select_neighbors_augment(oth_names, d, same, k=K, n_aug=N_AUG):
    order = np.argsort(d)
    chosen = list(order[:k])                 # 距離K近傍(= exp029)
    si = np.where(same)[0]
    si = si[np.argsort(d[si])]
    for ix in si[:n_aug]:                     # 同group最近傍を n_aug 本追加
        if int(ix) not in chosen:
            chosen.append(int(ix))
    return set(oth_names[chosen])

def predict_well(df, w, ref, cloud, tg, blend_l=BLEND_L):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    same = (oth.grp.values == tg) if tg >= 0 else np.zeros(len(oth), bool)   # 未照合→同group無し=exp029
    nbw = select_neighbors_augment(oth.index.values, d, same)
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn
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
        return np.full(len(df), anchor), anchor, kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn
'''

CELL_MAIN = '''\
# ---- 実行: reference(train) → test group 照合 → 予測 → submission.csv ----
train_files = sorted(glob.glob(str(COMP / "train" / "*__horizontal_well.csv")))
test_files = sorted(glob.glob(str(COMP / "test" / "*__horizontal_well.csv")))
print(f"train={len(train_files)} test={len(test_files)}")

ref, cloud = build_reference(train_files)
gprof = build_group_profiles(train_files)
print(f"reference built. group profiles: {len(gprof)} groups")

ids, vals = [], []
n_matched = 0; n_fallback = 0
for fpath in test_files:
    w = os.path.basename(fpath).split("__")[0]
    df = pd.read_csv(fpath)                       # 行 index = submission id 用、drop/並べ替え禁止
    eval_idx = np.flatnonzero(df.TVT_input.isna().values)
    if eval_idx.size == 0:
        continue
    tg, mrmse = assign_test_group(fpath.replace("horizontal_well", "typewell"), gprof)
    if tg >= 0:
        n_matched += 1
    else:
        n_fallback += 1
    dfp = df.dropna(subset=["Z", "X", "Y"]).copy()
    out = predict_well(dfp, w, ref, cloud, tg)
    if out is None:
        anchor = np.nanmedian(df.TVT_input.values)
        pred_full = np.full(len(df), anchor if np.isfinite(anchor) else 0.0)
    else:
        pred, anchor, kn = out
        pred_full = pd.Series(pred, index=dfp.index).reindex(df.index).values
        pred_full = np.where(np.isfinite(pred_full), pred_full, anchor)
    p = pred_full[eval_idx]
    ids.extend(f"{w}_{i}" for i in eval_idx)
    vals.extend(p.tolist())

print(f"test group照合: matched={n_matched}  fallback(exp029)={n_fallback}")

sub = pd.DataFrame({"id": ids, "tvt": vals})
sample = pd.read_csv(COMP / "sample_submission.csv")
sub = sample[["id"]].merge(sub, on="id", how="left")
miss = int(sub["tvt"].isna().sum())
if miss:
    print(f"[WARN] {miss} ids missing -> fill 0.0")
    sub["tvt"] = sub["tvt"].fillna(0.0)
sub.to_csv("submission.csv", index=False)
print("wrote submission.csv rows=", len(sub))
print(sub.head().to_string(index=False))
'''

cells = [
    ("markdown", CELL_MD),
    ("code", CELL_IMPORTS),
    ("code", CELL_HARNESS),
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
out = os.path.join(HERE, "submission_augment_uk.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "cells:", len(cells))
