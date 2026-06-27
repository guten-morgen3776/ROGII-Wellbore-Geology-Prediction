"""
============================================================================
 exp136 — Kaggle 用 k_feat スイープ (Neural Kriging, flat MLP, 入力点数を増やす)
============================================================================
exp110 最良(local IDW trend + γon λ0.3 + shared MLP)の **近傍点数 k_feat だけ大きく振り**、
flat MLP が入力増を活かして UK-on-5fold(11.16) に近づくかを全773 honest CV で測る。
損失・トレンド・モデルは据え置き、入力(近傍点数)のみ変更。

----------------------------------------------------------------------------
【Kaggle で動かす手順】
  1. このファイル1つを Kaggle Notebook(または Script kernel)に貼る/アップロード。
     ※ 外部コード dataset の attach は不要(全コード自己完結)。
  2. アタッチが必要なデータ(1つだけ):
       - 競技データ "ROGII - Wellbore Geology Prediction"
         パス想定: /kaggle/input/rogii-wellbore-geology-prediction/train/*__horizontal_well.csv
         (slug が違っても /kaggle/input/** を自動探索するフォールバックあり)
  3. Accelerator = GPU(P100/T4 等)。Internet = OFF で可。
  4. Run All。出力: /kaggle/working/ksweep_results.json + 標準出力に結果表。
  5. 出力ファイル名 submission.csv は本実験では不要(CV 計測のみ)。提出はローカル exp で別途。

【調整】下の CONFIG を編集:
  K_LIST   : 振る近傍点数(例 [8,64,256,1024,2048,4096])。k=8 は exp110=13.64 の再現用 sanity。
  EPOCHS   : 学習エポック(既定12)。
  比較基準: UK-on-5fold=11.16 / LOO-UK=10.6414 / flat=15.9099 (定数として併記)。
============================================================================
"""
from __future__ import annotations
import glob
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================ CONFIG ============================
K_LIST = [8, 64, 256, 1024, 2048, 4096]   # 振る k_feat。重い場合は末尾を削る
EPOCHS = 12
LR = 1e-3
LAM = 0.3                                  # γ 重み(据え置き)
TREND = "local"                            # local IDW trend(exp110 最良)
N_SPLITS = 5
SEED = 0
OUT_JSON = "/kaggle/working/ksweep_results.json" if os.path.exists("/kaggle") else "ksweep_results.json"
UK_5FOLD = 11.16; LOO_UK = 10.6414; FLAT_REF = 15.9099   # 比較基準(定数)

# ============================ 定数 ============================
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
STEP = 25
BLEND_L = 40000.0
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
K_WELLS = 4
M_TREND = 48
MAX_PTS_PER_WELL = 210
TILE_WELLS = 6
FLAT_POOLED_CHECKSUM = 15.9099
VGM_BINS = np.array([0, 50, 100, 150, 200, 300, 400, 500, 600, 800,
                     1000, 1250, 1500, 2000, 2500, 3000, 4000], float)
VGM_N_SAMPLE = 250; VGM_CLOUD_CAP = 250; PAIR_CAP = 400_000


# ============================ 環境/データ ============================
def find_input():
    for c in ["/kaggle/input/rogii-wellbore-geology-prediction"]:
        if glob.glob(c + "/train/*__horizontal_well.csv"):
            return c
    for d in sorted(glob.glob("/kaggle/input/*")):
        if glob.glob(d + "/train/*__horizontal_well.csv"):
            return d
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    for up in [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here))]:
        if glob.glob(up + "/input/train/*__horizontal_well.csv"):
            return up + "/input"
    raise FileNotFoundError("train data not found under /kaggle/input/** or ../input")


INPUT = find_input()


def get_device():
    try:
        import torch
    except Exception:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_files(limit=None):
    fs = sorted(glob.glob(os.path.join(INPUT, "train", "*__horizontal_well.csv")))
    return fs[:limit] if limit else fs


def well_id(p):
    return os.path.basename(p).split("__")[0]


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def build_reference(files):
    recs, cX, cY, cW = [], [], [], []
    cF = {c: [] for c in FORMS}; clouds = {}
    for f in files:
        w = well_id(f)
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
        cloud[c] = np.concatenate(cF[c]).astype(float)
    return ref, cloud, clouds


# ============================ バリオグラム(γ) ============================
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    return np.where(h <= 0, 0.0, c0 + c * (1.0 - np.exp(-h / max(a, 1e-9))))


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9); hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def _fit_one(lags, gamma, npairs, model):
    m = npairs > 0; lags, gamma, w = lags[m], gamma[m], npairs[m].astype(float)
    if len(lags) < 3:
        return {"model": model, "c0": 0.0, "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(lags.max() if len(lags) else 1000.0), "rmse": np.inf}
    f = MODELS[model]; gmax = gamma.max()
    a_grid = np.linspace(lags.min() * 0.5, lags.max() * 2.0, 40)
    c0_grid = np.linspace(0.0, gmax, 16); best = None
    for a in a_grid:
        for c0 in c0_grid:
            basis = f(lags, 0.0, 1.0, a)
            c = max(0.0, min(np.sum(w * (gamma - c0) * basis) / (np.sum(w * basis * basis) + 1e-12), gmax * 1.5))
            err = np.sqrt(np.sum(w * (f(lags, c0, c, a) - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": model, "c0": float(c0), "c": float(c), "a": float(a), "rmse": float(err)}
    return best


def refit_gamma_on_resid(ctx):
    rng = np.random.default_rng(0); ref = ctx.ref
    sample = rng.choice(ref.index.values, size=min(VGM_N_SAMPLE, len(ref)), replace=False)
    nb = len(VGM_BINS) - 1
    acc = {c: [np.zeros(nb), np.zeros(nb, int), np.zeros(nb)] for c in FORMS}
    for w in sample:
        tx, ty = ref.at[w, "mx"], ref.at[w, "my"]; oth = ref.drop(index=w)
        d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
        nbw = oth.index.values[np.argsort(d)[:K_WELLS]]
        idxs = np.concatenate([ctx.well_pt_idx[n] for n in nbw if n in ctx.well_pt_idx])
        if len(idxs) > VGM_CLOUD_CAP:
            idxs = rng.choice(idxs, VGM_CLOUD_CAP, replace=False)
        Xc, Yc = ctx.X[idxs], ctx.Y[idxs]
        for c in FORMS:
            rc = ctx.r[c][idxs]; m = np.isfinite(rc)
            if m.sum() < MIN_NB_PTS:
                continue
            Xm, Ym, rm = Xc[m], Yc[m], rc[m]
            iu, ju = np.triu_indices(len(Xm), k=1)
            if len(iu) > PAIR_CAP:
                pick = rng.choice(len(iu), PAIR_CAP, replace=False); iu, ju = iu[pick], ju[pick]
            h = np.hypot(Xm[iu] - Xm[ju], Ym[iu] - Ym[ju]); sv = 0.5 * (rm[iu] - rm[ju]) ** 2
            bidx = np.digitize(h, VGM_BINS) - 1
            for b in range(nb):
                mb = bidx == b; cnt = int(mb.sum())
                if cnt:
                    acc[c][0][b] += sv[mb].sum(); acc[c][1][b] += cnt; acc[c][2][b] += h[mb].sum()
    gamma, SR_f = {}, {}
    for c in FORMS:
        s, cnt, lsum = acc[c]
        g = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
        gamma[c] = min((_fit_one(lag, g, cnt, mdl) for mdl in ("exp", "sph")), key=lambda d: d["rmse"])
        SR_f[c] = float(np.sqrt(max(gamma[c]["c0"] + gamma[c]["c"], 1e-6)))
    return gamma, SR_f


def pair_cutoff(g):
    return (2.0 if g["model"] == "exp" else 1.0) * float(g["a"])


def gamma_target_torch(h, g, SR):
    import torch
    c0, c, a = float(g["c0"]), float(g["c"]), max(float(g["a"]), 1e-9)
    if g["model"] == "exp":
        gam = c0 + c * (1.0 - torch.exp(-h / a))
    else:
        hr = torch.clamp(h / a, 0.0, 1.0); gam = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    gam = torch.where(h <= 0, torch.zeros_like(gam), gam)
    return gam / (SR * SR)


# ============================ NKContext ============================
def _idw_trend(dx, dy, fv, floor=1.0):
    dist = np.sqrt(dx * dx + dy * dy); w = 1.0 / (dist + floor)
    finite = np.isfinite(fv); w = np.where(finite, w, 0.0); fvz = np.where(finite, fv, 0.0)
    den = w.sum(1); num = (w * fvz).sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _first_k_valid(idx, valid, k):
    M = idx.shape[0]; rank = np.cumsum(valid, axis=1); keep = valid & (rank <= k)
    if keep.sum(1).min() < k:
        return None, False
    _, cols = np.nonzero(keep); cols = cols.reshape(M, k)
    return np.take_along_axis(idx, cols, axis=1), True


class NKContext:
    def __init__(self, files, k_feat, seed=0, verbose=False):
        from scipy.spatial import cKDTree
        self.k_feat = int(k_feat); self.rng = np.random.default_rng(seed); self.verbose = verbose
        self.ref, self.cloud, self.clouds = build_reference(files)
        self.X = self.cloud["X"]; self.Y = self.cloud["Y"]; self.W = self.cloud["W"]; self.N = len(self.X)
        self.tree = cKDTree(np.c_[self.X, self.Y])
        self.well_pt_idx = {}
        for i, w in enumerate(self.W):
            self.well_pt_idx.setdefault(w, []).append(i)
        self.well_pt_idx = {w: np.array(ix) for w, ix in self.well_pt_idx.items()}
        # local IDW trend → residual field
        self.r = {c: np.zeros(self.N) for c in FORMS}
        self._precompute_local_resid()
        self.SX, self.SY = self._estimate_offset_std()
        self.gamma, self.SR_f = refit_gamma_on_resid(self)
        self._build_tiles()

    def _query_k(self, qx, qy, k):
        k = min(int(k), self.N); dist, idx = self.tree.query(np.c_[qx, qy], k=k)
        if k == 1:
            dist = dist[:, None]; idx = idx[:, None]
        return dist, idx

    def _knn(self, qx, qy, k, self_well=None):
        qx = np.asarray(qx, float); qy = np.asarray(qy, float)
        if self_well is None:
            _, idx = self._query_k(qx, qy, k); return idx
        sw = np.asarray(self_well); kq = k + MAX_PTS_PER_WELL
        for _ in range(6):
            _, cand = self._query_k(qx, qy, kq)
            sel, ok = _first_k_valid(cand, self.W[cand] != sw[:, None], k)
            if ok:
                return sel
            if kq >= self.N:
                break
            kq = min(kq * 2, self.N)
        _, idx = self._query_k(qx, qy, k); return idx

    def _precompute_local_resid(self, chunk=20000):
        for s in range(0, self.N, chunk):
            sl = slice(s, min(s + chunk, self.N))
            qx, qy, sw = self.X[sl], self.Y[sl], self.W[sl]
            idx = self._knn(qx, qy, M_TREND, self_well=sw)
            dx = self.X[idx] - qx[:, None]; dy = self.Y[idx] - qy[:, None]
            for c in FORMS:
                t = _idw_trend(dx, dy, self.cloud[c][idx]); rr = self.cloud[c][sl] - t
                self.r[c][sl] = np.where(np.isfinite(rr), rr, 0.0)

    def trend_all(self, X, Y, self_well=None):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        idx = self._knn(X, Y, M_TREND, self_well=self_well)
        dx = self.X[idx] - X[:, None]; dy = self.Y[idx] - Y[:, None]
        return {c: _idw_trend(dx, dy, self.cloud[c][idx]) for c in FORMS}

    def _estimate_offset_std(self, ns=3000):
        ns = min(ns, self.N); s = self.rng.choice(self.N, ns, replace=False)
        idx = self._knn(self.X[s], self.Y[s], self.k_feat, self_well=self.W[s])
        SX = float(np.std(self.X[idx] - self.X[s][:, None])) or 1.0
        SY = float(np.std(self.Y[idx] - self.Y[s][:, None])) or 1.0
        return SX, SY

    def neighbors(self, qx, qy, self_well=None):
        qx = np.asarray(qx, float); qy = np.asarray(qy, float)
        idx = self._knn(qx, qy, self.k_feat, self_well=self_well)
        return idx, (self.X[idx] - qx[:, None]) / self.SX, (self.Y[idx] - qy[:, None]) / self.SY

    def assemble(self, idx, dxn, dyn, c):
        rn = self.r[c][idx] / self.SR_f[c]
        return np.stack([dxn, dyn, rn], axis=2).reshape(idx.shape[0], self.k_feat * 3).astype(np.float32)

    def _build_tiles(self):
        wells = list(self.ref.index); mx = self.ref["mx"].values; my = self.ref["my"].values
        n_clusters = max(1, len(wells) // TILE_WELLS)
        if n_clusters == 1:
            labels = np.zeros(len(wells), int)
        else:
            try:
                from sklearn.cluster import KMeans
                labels = KMeans(n_clusters=n_clusters, n_init=4, random_state=0).fit_predict(np.c_[mx, my])
            except Exception:
                labels = np.argsort(np.argsort(my)) // TILE_WELLS
        w2t = {w: int(t) for w, t in zip(wells, labels)}
        tile_of = np.array([w2t[w] for w in self.W])
        self.tiles = [np.where(tile_of == t)[0] for t in range(int(tile_of.max()) + 1)]
        self.tiles = [p for p in self.tiles if len(p) >= 2]

    def _build_train_cache(self):
        self._tcache = []
        for pts in self.tiles:
            idx, dxn, dyn = self.neighbors(self.X[pts], self.Y[pts], self_well=self.W[pts])
            self._tcache.append((pts, idx.astype(np.int32), dxn.astype(np.float32), dyn.astype(np.float32)))

    def training_batches(self, shuffle=True):
        if not hasattr(self, "_tcache"):
            self._build_train_cache()
        order = list(range(len(self._tcache)))
        if shuffle:
            self.rng.shuffle(order)
        for ti in order:
            pts, idx, dxn, dyn = self._tcache[ti]
            feats = {c: self.assemble(idx, dxn, dyn, c) for c in FORMS}
            r_true = np.stack([self.r[c][pts] / self.SR_f[c] for c in FORMS], axis=1).astype(np.float32)
            XY = np.c_[self.X[pts], self.Y[pts]].astype(np.float32)
            yield {"feats": feats, "r_true": r_true, "XY": XY}


# ============================ 物理機構 tail ============================
def anchored_pred(form_all, Ze, kn, TVTin):
    aidx = np.where(kn)[0][-1]; base = -Ze + form_all; p = TVTin[aidx] + base - base[aidx]
    return p, rmse(p[kn], TVTin[kn])


def combine_and_blend(Xe, Ye, kn, TVTin, preds, knerr):
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    if not preds:
        return np.full(len(Xe), anchor), anchor
    preds = np.asarray(preds); knerr = np.asarray(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum(); pred = (preds * wts[:, None]).sum(0)
    pred = anchor + np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    damp = float(np.clip(1.0 - (knerr.min() - 3.0) / 20.0, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / BLEND_L)
    return wgt * pred + (1.0 - wgt) * anchor, anchor


# ============================ モデル(flat MLP) + 損失 ============================
def make_model(k_feat, device):
    import torch.nn as nn
    layers = []; d = k_feat * 3
    for _ in range(2):
        layers += [nn.Linear(d, 50), nn.ReLU()]; d = 50
    layers += [nn.Linear(d, 1)]
    return nn.Sequential(*layers).to(device)


def form_losses(r_pred, r_true, XY, g, SR):
    import torch
    L1 = torch.mean((r_pred - r_true) ** 2); B = r_pred.shape[0]
    if B < 2:
        return L1, torch.zeros((), device=r_pred.device)
    pair = torch.triu_indices(B, B, offset=1)
    iu = pair[0].to(r_pred.device); ju = pair[1].to(r_pred.device)
    h = torch.sqrt((XY[iu, 0] - XY[ju, 0]) ** 2 + (XY[iu, 1] - XY[ju, 1]) ** 2 + 1e-12)
    mask = h <= pair_cutoff(g); iu, ju, h = iu[mask], ju[mask], h[mask]
    if iu.numel() == 0:
        return L1, torch.zeros((), device=r_pred.device)
    if iu.numel() > PAIR_CAP:
        sel = torch.randperm(iu.numel())[:PAIR_CAP].to(r_pred.device); iu, ju, h = iu[sel], ju[sel], h[sel]
    sv = 0.5 * (r_pred[iu] - r_pred[ju]) ** 2
    return L1, torch.mean((sv - gamma_target_torch(h, g, SR)) ** 2)


def train_model(ctx, k_feat, epochs, lr, device, lam, seed=0, verbose=False):
    import torch
    torch.manual_seed(seed); model = make_model(k_feat, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr); balance = None
    for ep in range(epochs):
        model.train(); agg = np.zeros(3); nb = 0
        for batch in ctx.training_batches(shuffle=True):
            XY = torch.from_numpy(batch["XY"]).to(device); r_true = torch.from_numpy(batch["r_true"]).to(device)
            opt.zero_grad(); sumL1 = 0.0; sumL2 = 0.0
            for j, c in enumerate(FORMS):
                feats = torch.from_numpy(batch["feats"][c]).to(device)
                r_pred = model(feats).squeeze(-1)
                L1, L2 = form_losses(r_pred, r_true[:, j], XY, ctx.gamma[c], ctx.SR_f[c])
                sumL1 = sumL1 + L1; sumL2 = sumL2 + L2
            if balance is None:
                balance = float(sumL1.detach()) / (float(sumL2.detach()) + 1e-9) if lam > 0 else 0.0
            total = sumL1 + lam * balance * sumL2
            total.backward(); opt.step()
            agg += [float(total.detach()), float(sumL1.detach()), float(sumL2.detach())]; nb += 1
        if verbose:
            print(f"    ep{ep:02d} loss={agg[0]/nb:.3f} L1={agg[1]/nb:.3f} L2={agg[2]/nb:.4f}", flush=True)
    return model


def predict_well(df, ctx, model, device, chunk=2048):
    import torch
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    trend = ctx.trend_all(Xe, Ye, self_well=None)
    rpred = {c: np.empty(len(df)) for c in FORMS}; model.eval()
    with torch.no_grad():
        for s in range(0, len(df), chunk):
            sl = slice(s, min(s + chunk, len(df)))
            idx, dxn, dyn = ctx.neighbors(Xe[sl], Ye[sl], self_well=None)
            for c in FORMS:
                feats = torch.from_numpy(ctx.assemble(idx, dxn, dyn, c)).to(device)
                rpred[c][sl] = model(feats).squeeze(-1).cpu().numpy()
    preds, knerr = [], []
    for c in FORMS:
        form_all = trend[c] + rpred[c] * ctx.SR_f[c]
        if not np.isfinite(form_all).all():
            continue
        p, ke = anchored_pred(form_all, Ze, kn, TVTin)
        if not np.isfinite(ke):
            continue
        preds.append(p); knerr.append(ke)
    pred, anchor = combine_and_blend(Xe, Ye, kn, TVTin, preds, knerr)
    return np.where(np.isfinite(pred), pred, anchor), anchor, kn


# ============================ CV ハーネス ============================
def _folds(nfiles, n_splits):
    from sklearn.model_selection import KFold
    folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=0).split(range(nfiles)))
    allval = set()
    for _, va in folds:
        allval |= set(int(i) for i in va)
    assert allval == set(range(nfiles)) and sum(len(v) for _, v in folds) == nfiles
    return folds


def _pool_report(OOF, label, assert_checksum):
    pp, pt, fp, perwell, flatwell = [], [], [], [], []
    for w, (pred, anchor, kn, tvt) in OOF.items():
        ev = ~kn
        if ev.sum() == 0:
            continue
        sp = pred[ev]; tr = tvt[ev]; fl = np.full(ev.sum(), anchor)
        pp.append(sp); pt.append(tr); fp.append(fl)
        perwell.append(rmse(sp, tr)); flatwell.append(rmse(fl, tr))
    pp = np.concatenate(pp); pt = np.concatenate(pt); fp = np.concatenate(fp)
    perwell = np.array(perwell); flatwell = np.array(flatwell)
    pooled = rmse(pp, pt); pooled_flat = rmse(fp, pt)
    print(f"[{label}] wells={len(OOF)} eval={pt.size} pooled={pooled:.4f} flat={pooled_flat:.4f} "
          f"med={np.median(perwell):.3f} wins={int((perwell<flatwell).sum())}/{len(perwell)}")
    if assert_checksum:
        assert abs(pooled_flat - FLAT_POOLED_CHECKSUM) < 1e-2, f"flat {pooled_flat} != {FLAT_POOLED_CHECKSUM}"
        print(f"[{label}] flat checksum OK")
    return pooled, pooled_flat


def run_cv(k_feat, epochs, lr, lam, n_splits, device, limit=None, verbose=False):
    files = train_files(limit); nfiles = len(files)
    print(f"[CV] device={device} wells={nfiles} k_feat={k_feat} epochs={epochs} lam={lam}", flush=True)
    folds = _folds(nfiles, n_splits); OOF = {}; t0 = time.time()
    for fi, (tr, va) in enumerate(folds):
        ctx = NKContext([files[i] for i in tr], k_feat=k_feat, verbose=(verbose and fi == 0))
        model = train_model(ctx, k_feat, epochs, lr, device, lam, seed=SEED, verbose=(verbose and fi == 0))
        for i in va:
            f = files[i]; w = well_id(f)
            df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
            out = predict_well(df, ctx, model, device)
            if out is None:
                continue
            pred, anchor, kn = out; OOF[w] = (pred, anchor, kn, df.TVT.values)
        print(f"[CV] k={k_feat} fold {fi+1}/{n_splits} done elapsed={time.time()-t0:.0f}s", flush=True)
    return _pool_report(OOF, f"k{k_feat}", assert_checksum=(limit is None))


# ============================ main: sweep ============================
def main():
    device = get_device()
    print(f"INPUT={INPUT}  device={device}  K_LIST={K_LIST}  EPOCHS={EPOCHS}")
    print(f"reference: UK-on-5fold={UK_5FOLD} LOO-UK={LOO_UK} flat={FLAT_REF}")
    results = []
    t_all = time.time()
    for k in K_LIST:
        print(f"\n########## k_feat={k} ##########", flush=True)
        t0 = time.time()
        pooled, flat = run_cv(k, EPOCHS, LR, LAM, N_SPLITS, device, verbose=(k == K_LIST[0]))
        results.append(dict(k_feat=k, pooled=round(float(pooled), 4),
                            flat=round(float(flat), 4), sec=round(time.time() - t0, 1)))
        json.dump(results, open(OUT_JSON, "w"), indent=2)
        print(f">>> k_feat={k}: pooled={pooled:.4f} {results[-1]['sec']:.0f}s", flush=True)
    print("\n===== K-SWEEP SUMMARY =====")
    print(f"{'k_feat':>7s} {'pooled':>9s}")
    for r in results:
        print(f"{r['k_feat']:7d} {r['pooled']:9.4f}")
    print(f"\nUK-on-5fold={UK_5FOLD}  LOO-UK={LOO_UK}  flat={FLAT_REF}  total={(time.time()-t_all)/60:.0f}min")
    print(f"saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
