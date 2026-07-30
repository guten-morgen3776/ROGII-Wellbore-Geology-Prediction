"""
exp274 — GRNoise 転移拡張を WARP(exp204/exp207 の純GR WARP)へ移植。

CNN-SDF アーム(wody_wody)の GRNoiseAug を WARP のデータパイプラインへ忠実移植する。
考え方(CNN-SDF `GRNoiseAugDataset._compute_noise` / `_apply_noise_aug` に対応):

  各訓練井 A の「未来(=eval)区間」の GR を
      h_gr合成(A) = gr_sim(自井A) + gr_noise(他井C)
  に差し替えた合成井を N_SYNTH 本追加する(履歴側は本物のまま = future_only)。
    gr_sim(A)   = typewell GR を A の TVT 経路で内挿した「理想 GR」
    gr_noise(C) = savgol(gr_obs(C)) − gr_sim(C) を TVT 軸でソートし、A の TVT グリッドへ内挿
  → 幾何と typewell は自井のまま、GR 残差だけ他井から借りる「残差転移」。

WARP の特徴は 15ch:
    [0:7]  GR 由来 = hgr / gr_d1 / gr_d2 / gr_env(roll21max) / gr_sm5 / gr_sm15 / gr_lstd(roll15std)
    [7:15] 幾何    = z_rel / dzdmd / dxdmd / dydmd / md_since / frac / dxy / azimuth
GRNoise は GR 系 7ch のみ再計算し、幾何 8ch はキャッシュ値をそのまま使う。
GR 系 7ch は「全井 GR 系列の rolling / diff → eval 区間スライス」で作られる(exp204 build_gr_features.build_one)
ため、拡張は「全井 GR 系列の未来区間を差し替え → 同一手順で 7ch を再計算」で行う(履歴境界の
rolling 窓は本物履歴+合成未来が混ざる = CNN-SDF future_only と同じ)。

★正当性ゲート: recompute_gr7(本物 gr_full) は exp204 の features[:, :7] と bit 一致する
  (build_aug_cache.py で全 773 井検証)。拡張は「差し替えた gr_full を同じ関数に通すだけ」。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ── GR 系 7ch の再計算(exp204 build_gr_features.build_one と bit 同一手順) ──────────
def _roll(s: pd.Series, w: int, fn: str) -> np.ndarray:
    return getattr(s.rolling(w, center=True, min_periods=1), fn)().to_numpy(np.float32)


def recompute_gr7(gr_full: np.ndarray, ev_start: int, nh: int) -> np.ndarray:
    """全井 GR 系列 gr_full(float64)から eval 区間の GR 系 7ch を再計算。

    build_gr_features.build_one の GR ブロックと **完全同一手順**:
      hgr = ev_slice(gr_full)
      gr_d1 = ev_slice(diff.fillna0) ; gr_d2 = ev_slice(diff.diff.fillna0)
      gr_env = ev_slice(roll21 max)  ; gr_sm5/sm15 = roll5/15 mean ; gr_lstd = roll15 std
    ev_slice(a) = np.asarray(a, float32)[ev_start:ev_start+nh]
    """
    fut = slice(ev_start, ev_start + nh)
    gr_s = pd.Series(gr_full)
    hgr = np.asarray(gr_full, np.float32)[fut]
    gr_d1 = gr_s.diff().fillna(0.0).to_numpy(np.float32)[fut]
    gr_d2 = gr_s.diff().diff().fillna(0.0).to_numpy(np.float32)[fut]
    gr_env = _roll(gr_s, 21, "max")[fut]
    gr_sm5 = _roll(gr_s, 5, "mean")[fut]
    gr_sm15 = _roll(gr_s, 15, "mean")[fut]
    gr_lstd = _roll(gr_s, 15, "std")[fut]
    return np.column_stack([hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd]).astype(np.float32)


def build_aug_features(wa: dict, wc: dict) -> np.ndarray:
    """井 A の未来 GR を「gr_sim(A) + noise(C)」に差し替えた 15ch 特徴(raw, 正規化前)を返す。

    - future_only: 差し替えは eval 区間 [ev_start:ev_start+nh] のみ、履歴は本物 gr_full。
    - TVT 整合転移: C の noise を A の未来 TVT グリッドへ内挿(端は clamp)。
    - 幾何 8ch は wa["features"][:, 7:] をそのまま使う(拡張で不変)。
    """
    ev_start = int(wa["ev_start"]); nh = int(wa["n_eval"])
    fut = slice(ev_start, ev_start + nh)

    gr_full = wa["gr_full"].astype(np.float64).copy()
    tvt_fut = wa["tvt_full"][fut]
    noise_tvt = wc["noise_tvt"]; noise_val = wc["noise_val"]
    noise_at = np.interp(tvt_fut, noise_tvt, noise_val,
                         left=float(noise_val[0]), right=float(noise_val[-1]))
    gr_full[fut] = wa["gr_sim_full"][fut] + noise_at

    gr7 = recompute_gr7(gr_full, ev_start, nh)
    feat = np.concatenate([gr7, wa["features"][:, 7:]], axis=1).astype(np.float32)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


# ── 拡張データセット ───────────────────────────────────────────────────────────────
class WARPAugDataset(Dataset):
    """WARP 用 GRNoise 拡張データセット。

    __len__ = (1 + n_synth) * N。idx < N は本物井、それ以降は合成井
    (rem = idx-N; synth_i = rem//N; a = rem%N)。合成 GR の再計算以外は
    exp204 WARPDataset.__getitem__ と同一(正規化・ランダムクロップ・アンカー delta)。

    donor:
      "random" … a 以外から一様(既定, CNN-SDF 既定)
      "knn"    … eval 重心 XY の最近傍 K 井から一様
    """

    def __init__(self, wells, norm, L_max=2560, train=True,
                 n_synth=4, donor="random", knn_k=5, seed=0):
        self.wells = wells
        self.norm = norm
        self.L_max = L_max
        self.train = train
        self.n_synth = int(n_synth)
        self.donor = donor
        self.knn_k = int(knn_k)
        self.rng = np.random.default_rng(seed)  # donor 抽選用(crop の global np.random とは独立)
        self.N = len(wells)
        self._knn = self._build_knn() if donor == "knn" else None

    def _build_knn(self):
        xy = np.array([[w["xy_centroid"][0], w["xy_centroid"][1]] for w in self.wells], np.float64)
        knn = []
        for i in range(self.N):
            d = np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1])
            d[i] = np.inf
            knn.append(np.argsort(d)[: self.knn_k])
        return knn

    def _pick_donor(self, a: int) -> int:
        if self.donor == "knn" and self._knn is not None:
            pool = self._knn[a]
            return int(pool[self.rng.integers(len(pool))])
        c = int(self.rng.integers(self.N))
        if c == a:
            c = (c + 1) % self.N
        return c

    def __len__(self):
        return (1 + self.n_synth) * self.N

    def __getitem__(self, idx):
        if idx < self.N:
            w = self.wells[idx]
            feat = w["features"]
        else:
            rem = idx - self.N
            a = rem % self.N
            w = self.wells[a]
            c = self._pick_donor(a)
            feat = build_aug_features(w, self.wells[c])

        featn = (feat - self.norm["fmean"]) / self.norm["fstd"]
        tw = (w["tw_tokens"] - self.norm["tmean"]) / self.norm["tstd"]
        true = w["target_tvt"]; last = w["last_tvt"]; nh = len(true)
        if self.train and nh > self.L_max:
            s = np.random.randint(0, nh - self.L_max + 1); e = s + self.L_max
        else:
            s, e = 0, nh
        anchor = last if s == 0 else float(true[s - 1])
        tgt_delta = (true[s:e] - anchor).astype(np.float32)
        return (torch.from_numpy(featn[s:e].astype(np.float32)),
                torch.from_numpy(tw.astype(np.float32)),
                torch.from_numpy(tgt_delta))
