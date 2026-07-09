"""
exp211 — stiff PF(exp201 の process-noise-scaled 相手)を per-seed 出力で呼ぶ薄いラッパ。

exp201/pf_numba_pn.py(= exp160 numba_grid の VN/PN/RP/RR を pn_mult で一律スケールした版,
base パスは exp160/exp166 と bit 一致)の `_ens` を直接呼び、combine 前の per-seed preds+liks を返す。
これにより selector と同じく per-well scale で combine でき、selector_decorr(base→decorr blend)を作れる。

seed は呼び出し側から共通配列(SeedSequence(12345))を渡す = base arm と paired
(exp201 と同じ「process noise スケールだけ変える」忠実版)。
"""
import os
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "exp201"))
sys.path.insert(0, os.path.join(_HERE, "..", "exp160"))
import pf_numba_pn as pfpn  # noqa: exp201 の pn ノブ版エンジン(base 定数は pf_common 由来)


def run_store_stiff(S, seeds, n_particles=500, pn_mult=1.0):
    """stiff PF の全 seed 個別予測 (Sd,n) と log-lik (Sd,) を返す(combine しない)。

    pn_mult=1.0 で base(exp166 pf_engine)と bit 一致。VN/PN/RP/RR を pn_mult 倍 = stiff。
    grid=True 固定(exp160/exp166 と同一の等間隔グリッド + _interp1)。
    """
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N, n = len(seeds), n_particles, len(md_v)
    gg, vmin, step = pfpn._build_grid(tw_tvt, tw_gr)
    seeds = np.asarray(seeds, dtype=np.int64)
    preds = np.empty((Sd, n))
    liks = pfpn._ens(
        md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, True,
        S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
        S["lo"], S["hi"], N, Sd, seeds, preds,
        pfpn.MOM, pfpn.VN * pn_mult, pfpn.PN * pn_mult,
        pfpn.RP * pn_mult, pfpn.RR * pn_mult, pfpn.RESAMP,
    )
    return preds, liks
