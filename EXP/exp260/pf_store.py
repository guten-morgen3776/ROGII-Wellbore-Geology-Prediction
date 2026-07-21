"""exp260 PF 特徴ソース: exp160/pf_numba の per-seed 行列を捨てずに取り出す。

exp160 の run_ens は最後に seed を重み合成して1本にして返すが、GRU が欲しいのは
  - 複数の likelihood temperature での合成 (writeup の "alternative likelihood temperatures")
  - seed 間の posterior spread (writeup の "posterior spread")
なので、内部の preds(Sd,n) / liks(Sd,) をそのまま返すラッパを置く。

🔴🔴 **この CPU 経路は本番特徴に使わないこと**(2026-07-19 に判定)。
  当初「CPU↔GPU の差は RNG realization のみ」と書いていたが**これは誤りだった**。
  exp219 README の bit 一致(max|Δ|=0.0)は **CPU 版どうし**(提出NB fallback vs numba NB)で
  あって GPU↔CPU ではない。実際にカーネルを行単位で突き合わせると系統差がある:
    - 粒子数 **500(CPU) vs 512(GPU)** … TPB=blockサイズゆえ GPU 側は 500 を表現できない
    - 尤度 cap **600(CPU) vs 120(GPU f32)** … 重み関数そのものが違う(24.5σ vs 10.95σ)
    - 精度 f64 全域 vs 混合 f32(rate/w/reduction/preds が f32)
    - リサンプリング数値 f64 cumsum+線形走査 vs f32 Hillis-Steele scan+二分探索
    - ★seed 脱相関機構 **MT/SeedSequence per (well,seed) vs xoroshiro128p per particle**
      → `seed_spread` は seed 間分散そのものを測る特徴なので、実現差でなく**スケールが
        ずれうる**。リポジトリで一度も測られていない。
  したがって本番の PF 特徴は **学習・推論とも GPU エンジンで生成する**(exp260/gpu/)。
  この CPU 経路は (a) 上記のズレを実測するためのベースライン (b) exp160 との回帰ゲート
  としてのみ残す。★GPU 版 CV と CPU 版 CV を直接比較してはいけない(exp254)。
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "exp160"))
if _EXP160 not in sys.path:
    sys.path.insert(0, _EXP160)

import pf_numba  # noqa: E402
from pf_numba import _ens, _build_grid  # noqa: E402,F401


def run_ens_store(S, n_seeds=128, n_particles=500, grid=True, seed=12345):
    """exp160 run_ens と同一計算で、合成前の (preds, liks) を返す。

    Returns
    -------
    preds : (n_seeds, n_eval) 各 seed の PF posterior mean TVT
    liks  : (n_seeds,)        各 seed の系列 log-likelihood
    """
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N, n = n_seeds, n_particles, len(md_v)
    if grid:
        gg, vmin, step = _build_grid(tw_tvt, tw_gr)
    else:
        gg, vmin, step = np.zeros(2), 0.0, 1.0
    preds = np.empty((Sd, n))
    # 連番 seed は numba MT で相関する(exp160 既知バグ) → SeedSequence で分散させる
    seeds = np.random.SeedSequence(seed).generate_state(Sd).astype(np.int64)
    liks = _ens(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, grid,
                S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                S["lo"], S["hi"], N, Sd, seeds, preds)
    return preds, liks


def combine(preds, liks, scale):
    """seed 合成 (exp160 run_ens 末尾と同一)。scale = likelihood temperature。"""
    w = np.exp((liks - liks.max()) / scale)
    w = w / w.sum()
    return (w[:, None] * preds).sum(0)


def seed_spread(preds, liks, scale=5.0):
    """合成重みで測った seed 間標準偏差 = PF posterior spread。"""
    w = np.exp((liks - liks.max()) / scale)
    w = w / w.sum()
    m = (w[:, None] * preds).sum(0)
    var = (w[:, None] * (preds - m) ** 2).sum(0)
    return np.sqrt(np.maximum(var, 0.0))


def verify_against_exp160(S, n_seeds=32, scale=5.0):
    """run_ens_store→combine が exp160 run_ens と一致することの回帰ゲート。
    ★ただし RNG stream が同一である必要があるので seed/引数を揃えて呼ぶこと。"""
    a = pf_numba.run_ens(S, n_seeds=n_seeds, scale=scale, grid=True)
    p, l = run_ens_store(S, n_seeds=n_seeds, grid=True)
    b = combine(p, l, scale)
    return float(np.max(np.abs(a - b)))
