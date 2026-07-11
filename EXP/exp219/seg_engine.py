"""
exp219 — C_segment_pf(exp212 軸C)を per-seed 出力で呼ぶラッパ。

exp212 `seg_pf.py` の njit カーネル(`_ens`/`_pf_once`)を **verbatim import** して使う
(bit 一致担保)。exp212 `seg_pf.run` は内部で mean-combine してしまい per-seed preds を
捨てるため、ここでは `run_store_seg` で (preds[Sd,n], liks[Sd]) を返し、任意 scale で
combine できるようにする(selector 内 scale-routing 用に必要)。

combine は exp212 seg_pf.run と同一式:
    w = exp((liks - liks.max())/scale); w/=w.sum(); pred = (w[:,None]*preds).sum(0)
→ scale=5 の combine が exp212 の C_segment_pf standalone(10.68195)を EXACT 再現するのを
build_gram9 smoke で検算する。

grid も seg_pf.run と同一(step=0.1, np.arange(vmin, vmax+step, step) 上に線形 interp)。
"""
import os
import sys
import math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EXP212 = os.path.join(ROOT, 'EXP', 'exp212')
EXP160 = os.path.join(ROOT, 'EXP', 'exp160')
for p in (EXP160, EXP212):
    if p not in sys.path:
        sys.path.insert(0, p)

import seg_pf as _seg   # exp212: _ens / _pf_once(njit, cache=True) をそのまま使う

# exp212 の default hyperparams(C_segment_pf の LB 提出設定)
MU_L = math.log(40.0)
SIG_L = 0.6
SIG_R = 0.01
SEED_ROOT = 12345


def _build_grid(tw_tvt, tw_gr, step=0.1):
    """seg_pf.run と同一の grid 構築。"""
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    gg = np.interp(np.arange(vmin, vmax + step, step), tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


def run_store_seg(S, seeds, n_particles=500, mu_L=MU_L, sig_L=SIG_L, sig_r=SIG_R):
    """C_segment_pf を per-seed で実行し (preds[Sd,n], liks[Sd]) を返す。
    seeds: int64 array(SeedSequence(12345).generate_state(Sd))を渡す想定。"""
    md_v, z_v, gr_v = S['md_v'], S['z_v'], S['gr_v']
    gg, vmin, step = _build_grid(S['tw_tvt'], S['tw_gr'])
    Sd, N, n = len(seeds), int(n_particles), len(md_v)
    preds = np.empty((Sd, n), np.float64)
    seeds = np.asarray(seeds, np.int64)
    liks = _seg._ens(md_v, z_v, gr_v, gg, vmin, step, S['gs'], S['last_tvt'], S['last_Z'],
                     S['last_MD'], S['ir'], S['lo'], S['hi'], N, Sd, seeds,
                     mu_L, sig_L, sig_r, preds)
    return preds, liks


def combine(preds, liks, scale):
    """exp212 seg_pf.run と同一の lik 加重 mean(across-seed)。"""
    w = np.exp((liks - liks.max()) / scale)
    w = w / w.sum()
    return (w[:, None] * preds).sum(0)


def default_seeds(n_seeds=128, seed_root=SEED_ROOT):
    return np.random.SeedSequence(seed_root).generate_state(n_seeds).astype(np.int64)
