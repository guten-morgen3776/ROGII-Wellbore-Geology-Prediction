"""
exp110 Neural Kriging — データ/特徴量パイプライン (nk_data)

NKContext: 1 fold 固有 (train-fold 井のみで構築)。
  - build_reference (exp029) で ref/cloud/clouds
  - トレンド trend_mode:
      "global" : 固定グローバル1次平面 (案α)。残差 r_f は総分散が大 (RMS≈120ft)。
      "local"  : 各 cloud 点で M_trend 近傍(self井除外)から1次平面を fit した LOESS トレンド
                 (= exp004/UK の局所トレンド系)。残差 r_f は小さい cross-well mismatch (≈partA)。
                 トレンドは **precompute して固定** (バッチ内で再fit しない) → γ* 安定。
  - 残差 r_f は **両モードとも self.r[c] (cloud全点) のフィールド**として持つ (γ refit/特徴/教師で共用)
  - cKDTree, 近傍オフセット std (SX,SY), γ_target + SR_f (nk_variogram, self.r から再fit)
  - neighbors(): 最近傍“点” K_feat を距離昇順。学習時は self井除外 (非対称, §4.1)
  - assemble(): form 別に [Δx̃,Δỹ,r̃] を連結し (M, K_feat*3)
  - 空間タイル (隣接井群) を training_batches() で γ* 成立バッチに供給 (§6.4)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from nk_common import FORMS, build_reference


def _first_k_valid(idx, valid, k):
    """idx:(M,kq), valid:(M,kq) bool。各行で valid の先頭 k 列を距離昇順で取る。
    戻り: sel_idx (M,k) cloud index, ok。"""
    M = idx.shape[0]
    rank = np.cumsum(valid, axis=1)
    keep = valid & (rank <= k)
    if keep.sum(1).min() < k:
        return None, False
    rows, cols = np.nonzero(keep)
    cols = cols.reshape(M, k)
    return np.take_along_axis(idx, cols, axis=1), True


def _idw_trend(dx, dy, fv, power=1.0, floor=1.0):
    """距離重み付き局所値 (IDW)。1次平面は近傍点が井方位に沿いほぼ1D(共線)で
    cross-track 勾配が不定→発散するため(exp004 K≤2 退化と同根)、退化しない IDW を局所トレンドに採用。
    dx,dy,fv: (m,K)。戻り: (m,) クエリ点での局所トレンド値。"""
    dist = np.sqrt(dx * dx + dy * dy)
    w = 1.0 / (dist + floor) ** power
    finite = np.isfinite(fv)
    w = np.where(finite, w, 0.0)
    fvz = np.where(finite, fv, 0.0)
    den = w.sum(1)
    num = (w * fvz).sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


class NKContext:
    def __init__(self, fold_train_files, k_feat, trend_mode="global", m_trend=48,
                 max_pts_per_well=210, tile_wells=6, gamma=None, seed=0, verbose=False):
        self.k_feat = int(k_feat)
        self.trend_mode = trend_mode
        self.m_trend = int(m_trend)
        self.max_pts = int(max_pts_per_well)
        self.tile_wells = int(tile_wells)
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose

        self.ref, self.cloud, self.clouds = build_reference(fold_train_files)
        self.X = self.cloud["X"]; self.Y = self.cloud["Y"]; self.W = self.cloud["W"]
        self.N = len(self.X)
        self.tree = cKDTree(np.c_[self.X, self.Y])

        # well -> cloud point indices (γ refit / 空間タイルで使用)
        self.well_pt_idx = {}
        for i, w in enumerate(self.W):
            self.well_pt_idx.setdefault(w, []).append(i)
        self.well_pt_idx = {w: np.array(ix) for w, ix in self.well_pt_idx.items()}

        # --- トレンドと残差フィールド r[c] (両モード共通の表現) ---
        self.cx, self.cy = float(self.X.mean()), float(self.Y.mean())
        self.r = {}
        if trend_mode == "global":
            A = np.c_[np.ones(self.N), self.X - self.cx, self.Y - self.cy]
            self.trend_coef = {}
            for c in FORMS:
                v = self.cloud[c]; m = np.isfinite(v)
                coef, *_ = np.linalg.lstsq(A[m], v[m], rcond=None)
                self.trend_coef[c] = coef
                rr = v - A @ coef
                self.r[c] = np.where(np.isfinite(rr), rr, 0.0)
        elif trend_mode == "local":
            self._precompute_local_resid()
        else:
            raise ValueError(trend_mode)

        self.SX, self.SY = self._estimate_offset_std()

        # --- γ_target + SR_f (self.r フィールドから再fit; mode 非依存) ---
        if gamma is None:
            from nk_variogram import refit_gamma_on_resid
            self.gamma, self.SR_f = refit_gamma_on_resid(self, verbose=verbose)
        else:
            self.gamma, self.SR_f = gamma["gamma"], gamma["SR_f"]

        self._build_tiles()

    # ------------------------------------------------------------------
    def _query_k(self, qx, qy, k):
        k = min(int(k), self.N)
        dist, idx = self.tree.query(np.c_[qx, qy], k=k)
        if k == 1:
            dist = dist[:, None]; idx = idx[:, None]
        return dist, idx

    def _knn(self, qx, qy, k, self_well=None):
        """最近傍 k 点 cloud index (M,k)。self_well 指定時は同一井点除外し robust に k 本確保。"""
        qx = np.asarray(qx, float); qy = np.asarray(qy, float)
        if self_well is None:
            _, idx = self._query_k(qx, qy, k)
            return idx
        sw = np.asarray(self_well)
        kq = k + self.max_pts
        for _ in range(6):
            _, cand = self._query_k(qx, qy, kq)
            valid = self.W[cand] != sw[:, None]
            sel, ok = _first_k_valid(cand, valid, k)
            if ok:
                return sel
            if kq >= self.N:
                break
            kq = min(kq * 2, self.N)
        _, idx = self._query_k(qx, qy, k)        # 最終手段
        return idx

    # ------------------------------------------------------------------
    def _precompute_local_resid(self, chunk=20000):
        """各 cloud 点で M_trend 近傍(self井除外)の1次平面トレンドを fit → 残差フィールド r[c]。"""
        for c in FORMS:
            self.r[c] = np.zeros(self.N)
        for s in range(0, self.N, chunk):
            sl = slice(s, min(s + chunk, self.N))
            qx, qy, sw = self.X[sl], self.Y[sl], self.W[sl]
            idx = self._knn(qx, qy, self.m_trend, self_well=sw)
            dx = self.X[idx] - qx[:, None]
            dy = self.Y[idx] - qy[:, None]
            for c in FORMS:
                fv = self.cloud[c][idx]
                t = _idw_trend(dx, dy, fv)
                form_q = self.cloud[c][sl]
                rr = form_q - t
                self.r[c][sl] = np.where(np.isfinite(rr), rr, 0.0)
        if self.verbose:
            rms = {c: float(np.sqrt(np.mean(self.r[c] ** 2))) for c in FORMS[:2]}
            print(f"[NKContext] local IDW trend (m_trend={self.m_trend}) "
                  f"resid RMS ~{np.mean(list(rms.values())):.1f}ft")

    def trend_all(self, X, Y, self_well=None):
        """各 form のトレンド値 dict c->(M,) を返す (form_all 復元用)。"""
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        if self.trend_mode == "global":
            return {c: self.trend_coef[c][0] + self.trend_coef[c][1] * (X - self.cx)
                    + self.trend_coef[c][2] * (Y - self.cy) for c in FORMS}
        # local: IDW (M_trend 近傍の距離重み付き局所値)
        idx = self._knn(X, Y, self.m_trend, self_well=self_well)
        dx = self.X[idx] - X[:, None]; dy = self.Y[idx] - Y[:, None]
        return {c: _idw_trend(dx, dy, self.cloud[c][idx]) for c in FORMS}

    def _estimate_offset_std(self, ns=3000):
        ns = min(ns, self.N)
        s = self.rng.choice(self.N, ns, replace=False)
        idx = self._knn(self.X[s], self.Y[s], self.k_feat, self_well=self.W[s])
        dx = self.X[idx] - self.X[s][:, None]
        dy = self.Y[idx] - self.Y[s][:, None]
        SX = float(np.std(dx)) or 1.0
        SY = float(np.std(dy)) or 1.0
        if self.verbose:
            print(f"[NKContext] offset std  SX={SX:.1f}ft  SY={SY:.1f}ft  (k_feat={self.k_feat})")
        return SX, SY

    # ------------------------------------------------------------------
    def neighbors(self, qx, qy, self_well=None):
        """最近傍 K_feat 点を距離昇順。戻り: idx (M,k_feat), dxn, dyn (SX,SY 正規化済)。"""
        qx = np.asarray(qx, float); qy = np.asarray(qy, float)
        idx = self._knn(qx, qy, self.k_feat, self_well=self_well)
        dxn = (self.X[idx] - qx[:, None]) / self.SX
        dyn = (self.Y[idx] - qy[:, None]) / self.SY
        return idx, dxn, dyn

    def assemble(self, idx, dxn, dyn, c):
        """form c の入力 (M, k_feat*3) を [Δx̃,Δỹ,r̃] を近傍ごとに連結。"""
        rn = self.r[c][idx] / self.SR_f[c]
        feats = np.stack([dxn, dyn, rn], axis=2).reshape(idx.shape[0], self.k_feat * 3)
        return feats.astype(np.float32)

    # ------------------------------------------------------------------
    def _build_tiles(self):
        wells = list(self.ref.index)
        mx = self.ref["mx"].values; my = self.ref["my"].values
        n_clusters = max(1, len(wells) // self.tile_wells)
        if n_clusters == 1:
            labels = np.zeros(len(wells), int)
        else:
            try:
                from sklearn.cluster import KMeans
                labels = KMeans(n_clusters=n_clusters, n_init=4,
                                random_state=0).fit_predict(np.c_[mx, my])
            except Exception:
                labels = np.argsort(np.argsort(my)) // self.tile_wells
        well_to_tile = {w: int(t) for w, t in zip(wells, labels)}
        tile_of_point = np.array([well_to_tile[w] for w in self.W])
        self.tiles = [np.where(tile_of_point == t)[0]
                      for t in range(int(tile_of_point.max()) + 1)]
        self.tiles = [p for p in self.tiles if len(p) >= 2]
        if self.verbose:
            sizes = [len(p) for p in self.tiles]
            print(f"[NKContext] tiles={len(self.tiles)}  pts/tile median={int(np.median(sizes))}")

    def _build_train_cache(self):
        """各タイルの近傍(idx, dxn, dyn)を **1回だけ** 計算してキャッシュ。
        近傍構造はエポック間で不変なので、cKDTree クエリの 12回繰返し(CPUボトルネック)を排除。"""
        self._tcache = []
        for pts in self.tiles:
            idx, dxn, dyn = self.neighbors(self.X[pts], self.Y[pts], self_well=self.W[pts])
            self._tcache.append((pts, idx.astype(np.int32),
                                 dxn.astype(np.float32), dyn.astype(np.float32)))
        if self.verbose:
            print(f"[NKContext] train cache built: {len(self._tcache)} tiles (KDTree once)")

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
