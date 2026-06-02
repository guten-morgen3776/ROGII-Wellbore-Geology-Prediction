"""
exp017 — 本番エンジンの seed_std_max が diagnostics_s128_full.csv と一致するか検証。
(GATE_MU/GATE_SD は diagnostics の seed_std_max で較正したので、production が同値を出すことが前提。
 exp014 の float32 教訓: typewell を float64 で渡さないと PF が分岐しうる → ここで Δ を実測確認。)

数 wid について production run_pf_lik_ensemble_gated(@128 seeds)を実行し、
diagnostics の seed_std_max と比較。ついでに適用される c も表示。
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN = os.path.join(ROOT, 'input', 'train')
DIAG = os.path.join(ROOT, 'EXP', 'exp012', 'diagnostics_s128_full.csv')
sys.path.insert(0, HERE)
from predict_gated_seedmax import run_pf_lik_ensemble_gated, load_well, gate_c

# 既定: ローカル test/ の3井(train コピー)。引数で wid を追加可。
WIDS = ['000d7d20', '00bbac68', '00e12e8b']


def main():
    wids = sys.argv[1:] if len(sys.argv) > 1 else WIDS
    diag = pd.read_csv(DIAG).set_index('wid')
    print(f'{"wid":10s} {"prod_seedmax":>12s} {"diag_seedmax":>12s} {"abs_delta":>10s} '
          f'{"prod_c":>7s} {"diag_seedmean":>13s}')
    deltas = []
    for wid in wids:
        hw, tw = load_well(wid, TRAIN)
        _, info = run_pf_lik_ensemble_gated(hw, tw, n_particles=500, n_seeds=128, scale=5.0)
        ps = info['seed_std_max']
        if wid in diag.index:
            ds = float(diag.loc[wid, 'seed_std_max'])
            dm = float(diag.loc[wid, 'seed_std_mean'])
            delta = abs(ps - ds); deltas.append(delta)
        else:
            ds = dm = float('nan'); delta = float('nan')
        print(f'{wid:10s} {ps:12.5f} {ds:12.5f} {delta:10.2e} {info["c"]:7.3f} {dm:13.5f}')
    if deltas:
        print(f'\nmax |Δ seed_std_max| = {max(deltas):.2e}  '
              f'({"OK: production matches diagnostics (float64 PF deterministic)" if max(deltas) < 1e-3 else "WARNING: divergence — check float dtype"})')


if __name__ == '__main__':
    main()
