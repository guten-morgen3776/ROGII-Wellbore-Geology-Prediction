"""exp219 GPU — CUDASIM 通し実行 smoke(TPB 小・n 切詰・少 seed)。
runtime-built kernel は CUDASIM で scramble する既知アーティファクト(exp180/184)ゆえ **値は当てにしない**。
確認するのは「4 エンジン(base/stiff/combined/cseg)の batched kernel が **crash せず完走し有限値を返す**」こと。
実 T4 での正しさは Kaggle CV(base≈10.81 健全性 + cseg≈10.7-10.9)で確定する。
"""
import os
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
os.environ["EXP180_TPB"] = "32"        # CUDASIM 用に粒子=32(2の冪)
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "exp160"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "exp184"))
sys.path.insert(0, HERE)
from pf_common import prep_well, list_train_wells
import pf_variants_prep as vp
import pf_gpu_engine as E


def prep_small(wid, ncap=22):
    S = prep_well(wid)
    if S is None or S.get("true") is None:
        return None
    # eval 点を ncap に切詰(CUDASIM を軽く)
    for k in ("md_v", "z_v", "gr_v", "true"):
        S[k] = np.ascontiguousarray(S[k][:ncap])
    S["n"] = len(S["md_v"])
    return S


def main():
    wells = list_train_wells()[:1]
    preps = {}
    import pandas as pd
    from pf_common import train_dir
    for wid in wells:
        S = prep_small(wid, ncap=8)     # 極小(compile+run 確認のみ)
        if S is None:
            continue
        hw = pd.read_csv(os.path.join(train_dir(), f"{wid}__horizontal_well.csv"))
        ev = hw[hw["TVT_input"].isna()]
        bs = vp.build_setup(hw, len(ev), ev["X"].values, ev["Y"].values)
        if bs.get("has_build"):
            S.update(bs)
            S["w_steps"] = np.ascontiguousarray(S["w_steps"][:S["n"]])
        preps[wid] = S
    wids = list(preps)
    print(f"CUDASIM smoke on {len(wids)} well (n=8, TPB=32, seeds=1) — compile+run のみ")

    engines = {
        "base": E.build_momentum_engine("base", pn_mult=1.0),
        "stiff": E.build_momentum_engine("base", pn_mult=0.7),   # stiff = base×0.7 noise
        "combined": E.build_momentum_engine("combined", pn_mult=1.0),
        "cseg": E.build_seg_engine(),
    }
    for name, eng in engines.items():
        out = eng["run_batched"](preps, wids, n_seeds=1, scales=(5.0,), max_buf_gb=2.0)
        v = out[wids[0]][5.0]
        ok = bool(np.all(np.isfinite(v)))
        print(f"  [{name:9s}] finite={ok}  n={len(v)}  range=({float(np.min(v)):.1f},{float(np.max(v)):.1f})")
        assert ok, f"{name} produced non-finite!"
    print("✅ CUDASIM 完走(全エンジン compile+run OK・有限値)。実正しさは Kaggle CV で確定。")


if __name__ == "__main__":
    main()
