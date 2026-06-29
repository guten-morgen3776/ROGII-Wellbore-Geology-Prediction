"""exp160 pf_ref が exp011 とビット一致することを確認(基盤の健全性検証)。
1 well で run_pf_lik_ensemble(exp011) と run_ens(exp160) を比較。"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "exp011"))

from pf_common import prep_well, load_well, train_dir, list_train_wells  # noqa
import pf_ref  # noqa
import predict_min as exp011  # noqa


def main():
    wells = list_train_wells()[:5]
    base = train_dir()
    maxdiff = 0.0
    for wid in wells:
        S = prep_well(wid)
        if S is None:
            continue
        hw, tw = load_well(wid, base)
        # exp011: hidden 経路と同じ run_pf_lik_ensemble (full-length array)
        ref_full = exp011.run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=8, scale=5.0)
        ev_idx = hw[hw["TVT_input"].isna()].index
        ref_ev = ref_full[ev_idx]
        mine = pf_ref.run_ens(S, n_seeds=8, n_particles=500, scale=5.0)
        d = float(np.max(np.abs(ref_ev - mine)))
        maxdiff = max(maxdiff, d)
        print(f"{wid}: n={S['n']:5d} max|exp011 - exp160_ref| = {d:.3e}")
    print(f"\nOVERALL max abs diff = {maxdiff:.3e}  ->  {'BIT-EXACT OK' if maxdiff < 1e-9 else 'MISMATCH!'}")


if __name__ == "__main__":
    main()
