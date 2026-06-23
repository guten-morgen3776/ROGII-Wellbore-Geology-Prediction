"""
exp117 — offset-UK の近傍井選択に typewell-group(地質類似性)情報を加える

依頼(ユーザ): exp029 の offset-UK は近傍井を**距離だけ**で選んでいる。typewell が同じ group=
空間構造が示さない地質類似性(exp112-115: 共通底TVTデータム/地質コンパートメント)。これを近傍選択に
使えないか。距離に加え「同group か」を使う / 選択数 K や重みを変えて複数実験。

実装方針: exp029_offset_uk_k4.py の harness(reference/variogram/krige_uk/anchor/damp)を**そのまま転記**
(standalone=spawn worker で安全に再import可能), `predict_well` の**近傍選択ブロックだけ**を group-aware化。
flat=15.9099 / 距離のみK=4=10.6414 を検算した上で各 config の honest 773 pooled RMSE を測る(CLAUDE.md鉄則)。

近傍選択モード(sp):
  distance  : 距離のみ(baseline)
  penalty   : d_eff=d*(gamma if 別group else 1) で K 選択(gamma=1→baseline, →∞→同group優先, soft重み)
  same_first: 同group最近傍を最大k本→不足を別group最近傍で補充(hard優先)
  augment   : 距離top-k + 同group最近傍 n_aug本を必ず追加(和集合)
  same_only : 同groupのみk本(同group<min_sameなら距離fallback)
group は EDA/typewell_groups.csv(typewell GR マッチ由来=input、TVTリーク無)。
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
EXP029 = ROOT / "EXP" / "exp029"          # partA_variogram.json をここから読む(再現性)

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
K = 4
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6
VGM_N_SAMPLE = 250
VGM_CLOUD_CAP = 250
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---- クリギング核(exp029 から転記) ----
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
    jp = EXP029 / "partA_variogram.json"
    if jp.exists():
        try:
            d = json.loads(jp.read_text())
            vg = {c: d["forms"][c]["resid_fit"] for c in FORMS}
            if verbose:
                print(f"[VGM] partA_variogram.json から読込", flush=True)
            return vg
        except Exception:
            pass
    rng = np.random.default_rng(0)
    sample = rng.choice(ref.index.values, size=min(VGM_N_SAMPLE, len(ref)), replace=False)
    nb = len(VGM_BINS) - 1
    acc = {c: [np.zeros(nb), np.zeros(nb, int), np.zeros(nb)] for c in FORMS}
    for w in sample:
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]
        oth = ref.drop(index=w)
        dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nbw = oth.index.values[np.argsort(dd)[:K]]
        X = np.concatenate([clouds[n]["X"] for n in nbw]); Y = np.concatenate([clouds[n]["Y"] for n in nbw])
        if len(X) > VGM_CLOUD_CAP:
            sel = rng.choice(len(X), VGM_CLOUD_CAP, replace=False); X, Y = X[sel], Y[sel]
        else:
            sel = None
        for c in FORMS:
            v = np.concatenate([clouds[n][c] for n in nbw])
            if sel is not None:
                v = v[sel]
            m = np.isfinite(v)
            if m.sum() < MIN_NB_PTS:
                continue
            Xc, Yc, vc = X[m], Y[m], v[m]
            A = np.c_[Xc, Yc, np.ones(len(Xc))]; coef, *_ = np.linalg.lstsq(A, vc, rcond=None)
            r = vc - A @ coef
            iu, ju = np.triu_indices(len(Xc), k=1)
            if len(iu) > 400_000:
                pick = rng.choice(len(iu), 400_000, replace=False); iu, ju = iu[pick], ju[pick]
            h = np.hypot(Xc[iu] - Xc[ju], Yc[iu] - Yc[ju])
            sv = 0.5 * (r[iu] - r[ju]) ** 2
            idx = np.digitize(h, VGM_BINS) - 1
            for b in range(nb):
                mb = idx == b; cnt = int(mb.sum())
                if cnt:
                    acc[c][0][b] += sv[mb].sum(); acc[c][1][b] += cnt; acc[c][2][b] += h[mb].sum()
    vg = {}
    for c in FORMS:
        s, cnt, lsum = acc[c]
        g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
        vg[c] = min((_fit_one(lag, g, cnt, mdl) for mdl in ("exp", "sph")), key=lambda d: d["rmse"])
    return vg


def build_reference(files):
    recs = []; cX, cY, cW = [], [], []; cF = {c: [] for c in FORMS}; clouds = {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        clouds[w] = {"X": ds.X.values.astype(float), "Y": ds.Y.values.astype(float),
                     **{c: ds[c].values.astype(float) for c in FORMS}}
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud, clouds


def _cap_idx(idx_arr):
    n = len(idx_arr)
    return idx_arr if n <= N_CAP else idx_arr[::int(np.ceil(n / N_CAP))]


def load_groups():
    g = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    return g.to_dict()


# ---------------------------------------------------------------- 近傍選択(group-aware)
def select_neighbors(oth_names, d, same, sp):
    k = sp["k"]; mode = sp["mode"]
    if mode == "distance":
        return set(oth_names[np.argsort(d)[:k]])
    if mode == "penalty":
        d_eff = np.where(same, d, d * sp["gamma"])
        return set(oth_names[np.argsort(d_eff)[:k]])
    if mode == "same_first":
        si = np.where(same)[0]; oi = np.where(~same)[0]
        si = si[np.argsort(d[si])]; oi = oi[np.argsort(d[oi])]
        chosen = list(si[:k])
        if len(chosen) < k:
            chosen += list(oi[: k - len(chosen)])
        return set(oth_names[chosen])
    if mode == "augment":
        order = np.argsort(d); chosen = list(order[:k])
        si = np.where(same)[0]; si = si[np.argsort(d[si])]
        for ix in si[: sp["n_aug"]]:
            if int(ix) not in chosen:
                chosen.append(int(ix))
        return set(oth_names[chosen])
    if mode == "same_only":
        si = np.where(same)[0]; si = si[np.argsort(d[si])]
        if len(si) >= sp.get("min_same", 1):
            return set(oth_names[si[:k]])
        return set(oth_names[np.argsort(d)[:k]])
    raise ValueError(mode)


def predict_well_grp(df, w, ref, cloud, vgm, sp, blend_l=BLEND_L):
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
        return np.full(len(df), anchor), anchor, kn
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        if mm.sum() < MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[mm], nY[mm], fv[mm], Xe, Ye, vgm[c])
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


# ---------------------------------------------------------------- CV(spawn 並列; exp029と同型)
_G = {}


def _init(ref, cloud, vgm):
    _G["ref"], _G["cloud"], _G["vgm"] = ref, cloud, vgm


def _work(args):
    f, sp = args
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_well_grp(df, w, _G["ref"], _G["cloud"], _G["vgm"], sp)
    if out is None:
        return None
    pred, anchor, kn = out; ev = ~kn
    return rmse(pred[ev], df.TVT.values[ev]), pred[ev], df.TVT.values[ev], anchor, int(ev.sum())


def run_config(files, pool, sp):
    results = [r for r in pool.imap_unordered(_work, [(f, sp) for f in files], chunksize=4) if r]
    pp, pt, fp, perwell, flatwell = [], [], [], [], []
    for pwe, spd, true, anchor, nev in results:
        pp.append(spd); pt.append(true); fp.append(np.full(nev, anchor))
        perwell.append(pwe); flatwell.append(rmse(np.full(nev, anchor), true))
    pp = np.concatenate(pp); pt = np.concatenate(pt); fp = np.concatenate(fp)
    perwell = np.array(perwell); flatwell = np.array(flatwell)
    return dict(pooled=rmse(pp, pt), flat=rmse(fp, pt),
                per_well_median=float(np.median(perwell)),
                wins=int(np.sum(perwell < flatwell)), n=len(results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(HERE / "matrix_results.csv"))
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[: args.limit]
    print(f"[BUILD] reference/variogram from {len(files)} wells ...", flush=True)
    ref, cloud, clouds = build_reference(files)
    vgm = fit_global_variograms(ref, clouds, verbose=True)
    groups = load_groups()
    ref["grp"] = ref.index.map(lambda w: groups.get(w, -999))
    print(f"[BUILD] groups attached: {ref.grp.nunique()} groups, {(ref.grp == -999).sum()} ungrouped",
          flush=True)

    configs = []
    for k in [3, 4, 5, 6, 8]:
        configs.append(dict(name=f"dist_k{k}", mode="distance", k=k))
    for gamma in [1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0]:
        configs.append(dict(name=f"penalty_g{gamma}_k4", mode="penalty", k=4, gamma=gamma))
    for k in [6, 8]:
        for gamma in [2.0, 5.0]:
            configs.append(dict(name=f"penalty_g{gamma}_k{k}", mode="penalty", k=k, gamma=gamma))
    for k in [4, 5, 6, 8]:
        configs.append(dict(name=f"samefirst_k{k}", mode="same_first", k=k))
    for n_aug in [1, 2, 3]:
        configs.append(dict(name=f"augment_k4_a{n_aug}", mode="augment", k=4, n_aug=n_aug))
    for k in [4, 6, 8]:
        configs.append(dict(name=f"sameonly_k{k}", mode="same_only", k=k, min_same=2))

    from multiprocessing import Pool
    rows = []
    with Pool(args.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        for i, cfg in enumerate(configs):
            t0 = time.time()
            r = run_config(files, pool, cfg)
            dt = time.time() - t0
            rows.append({**cfg, **r, "sec": round(dt, 1)})
            print(f"  [{i+1}/{len(configs)}] {cfg['name']:22s} pooled={r['pooled']:.4f}  "
                  f"flat={r['flat']:.4f}  wins={r['wins']}/{r['n']}  ({dt:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    out = pd.DataFrame(rows)
    base = out[out.name == "dist_k4"].pooled.iloc[0]
    out["delta_vs_distK4"] = out.pooled - base
    out.sort_values("pooled").to_csv(args.out, index=False)
    print(f"\n=== sorted by pooled (baseline dist_k4={base:.4f}) ===", flush=True)
    print(out.sort_values("pooled")[["name", "mode", "k", "pooled", "delta_vs_distK4", "wins"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


if __name__ == "__main__":
    main()
