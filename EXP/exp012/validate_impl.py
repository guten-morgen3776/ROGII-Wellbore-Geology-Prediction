"""
exp012 — 本番コード(predict_min_gated)の忠実性検証。
predict_min_gated.run_pf_lik_ensemble_gated を train 3井に leak-free で適用し、
(1) seed_std_mean が gen_diagnostics の値と一致するか(=信号計算が同一)
(2) gated = c*raw_pf + (1-c)*persistence の blend 数値が正しいか
(3) raw_pf(ungated) の eval-zone 予測が exp011/exp009 の PF と数値一致するか
を確認する。 usage: validate_impl.py [N_SEEDS=32]
"""
import os, sys
import numpy as np, pandas as pd
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN = os.path.join(ROOT, 'input', 'train')
NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 32

spec = importlib.util.spec_from_file_location('pmg', os.path.join(HERE, 'predict_min_gated.py'))
pmg = importlib.util.module_from_spec(spec); spec.loader.exec_module(pmg)
# set gate params to test the blend path (arbitrary but valid)
pmg.GATE_MU, pmg.GATE_SD, pmg.GATE_C_HI, pmg.GATE_C_LO, pmg.GATE_K = 2.2453, 2.2443, 1.0, 0.0, 0.20

diag = pd.read_csv(os.path.join(HERE, f'diagnostics_s{NSEED}.csv')).set_index('wid')
wids = list(diag.index[:3])
print(f'N_SEEDS={NSEED}  validating wells: {wids}')
for wid in wids:
    hw = pd.read_csv(os.path.join(TRAIN, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN, f'{wid}__typewell.csv'))
    gated, info = pmg.run_pf_lik_ensemble_gated(hw, tw, n_particles=500, n_seeds=NSEED, scale=5.0)
    ev = hw['TVT_input'].isna().values
    last_val = float(hw[hw['TVT_input'].notna()].iloc[-1]['TVT_input'])
    # (1) seed_std match
    ssm_diag = float(diag.loc[wid, 'seed_std_mean'])
    # (2) blend recompute
    c = info['c']; raw = info['raw_pf']
    blend_chk = c*raw[ev] + (1-c)*last_val
    blend_err = float(np.max(np.abs(blend_chk - gated[ev])))
    # (3) PF leak-free vs true (score only)
    true = hw['TVT'].values[ev]
    rmse_raw = float(np.sqrt(np.mean((raw[ev]-true)**2)))
    rmse_gat = float(np.sqrt(np.mean((gated[ev]-true)**2)))
    rmse_diag = float(diag.loc[wid, 'rmse_pf'])
    print(f'\n{wid}:')
    print(f'  seed_std_mean: impl={info["seed_std_mean"]:.4f}  diag={ssm_diag:.4f}  Δ={abs(info["seed_std_mean"]-ssm_diag):.2e}')
    print(f'  c(gate)={c:.4f}  blend recompute max|Δ|={blend_err:.2e}')
    print(f'  rmse raw_pf impl={rmse_raw:.4f}  diag={rmse_diag:.4f}  Δ={abs(rmse_raw-rmse_diag):.3f}  | gated={rmse_gat:.4f}')
print('\n(Δ seed_std/rmse は RNG 同一なら ~0。±小はNB同一PFの再実行誤差範囲)')
