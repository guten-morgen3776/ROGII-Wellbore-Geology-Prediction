"""exp139 Phase0 — サニティ。実装の正しさを安く検証する。

(A) alpha=0 ビット一致: exp139 の一般化PF(emission=None,alpha=0)が exp135 の run_pf_once と
    seed/well を揃えて **完全一致**(=型井GR尤度のみ, exp011/11.0791 の錨)。
(B) 軸/oracle 単体テスト:
    - build_oracle_grid の residual(true_v) ≈ 0(ブロック平均誤差のみ)
    - argmin_decode(oracle grid) ≈ true(表現フロア; RMSE を報告)
    - OracleExact emission で PF が真TVTをほぼ復元(PFが良いemissionを追従する=plumbing)
全て少数 well・少 seed で foreground 実行。PASS/FAIL を表示。
"""
import os, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'exp135'))

import pf_sdf_core as core
import run_pf_dist as ref  # exp135

BASE = core.BASE
WELLS = sorted(os.path.basename(f).split('__')[0]
               for f in glob.glob(os.path.join(BASE, '*__horizontal_well.csv')))


def test_bit_exact(n_wells=6, seeds=(0, 1, 2, 7)):
    print('=== (A) alpha=0 bit-exact vs exp135 run_pf_once ===')
    max_abs = 0.0
    checked = 0
    for wid in WELLS[:n_wells]:
        feat = core.load_features(wid)
        if feat is None:
            continue
        args = feat['args']
        for sd in seeds:
            r_mine, ll_mine = core.run_pf_once(*args, emission=None, alpha=0.0, seed=sd)
            r_ref, ll_ref = ref.run_pf_once(*args, seed=sd)
            da = float(np.max(np.abs(r_mine - r_ref)))
            dl = abs(ll_mine - ll_ref)
            max_abs = max(max_abs, da, dl)
            checked += 1
    ok = max_abs == 0.0
    print(f'  checked {checked} (well,seed) pairs | max |Δres|,|Δll| = {max_abs:.3e}')
    print(f'  -> {"PASS (bit-exact)" if ok else "FAIL"}')
    return ok


def test_oracle_grid(n_wells=12):
    print('=== (B1) oracle grid: residual(true)≈0 & argmin_decode≈true ===')
    res0, dec_rmse, dec_n = [], [], []
    for wid in WELLS[:n_wells]:
        feat = core.load_features(wid)
        if feat is None:
            continue
        true = feat['true']; md_v = feat['md_v']; tw_tvt = feat['tw_tvt']
        sdf, t_grid, col = core.build_oracle_grid(md_v, true, tw_tvt)
        emi = core.GridSDFEmission(sdf, t_grid, col)
        idx = np.arange(len(true))
        # residual(true_v[i], i) はブロック平均誤差のみのはず
        rr = np.array([emi.residual(np.array([true[i]]), i)[0] for i in idx])
        res0.append(np.sqrt(np.mean(rr ** 2)))
        dec = emi.argmin_decode()
        dec_rmse.append(np.sqrt(np.mean((dec - true) ** 2)))
        dec_n.append(len(true))
    res0 = np.array(res0); dec_rmse = np.array(dec_rmse)
    print(f'  residual(true) RMS per-well: mean {res0.mean():.3f}ft max {res0.max():.3f}ft')
    print(f'  argmin_decode RMSE per-well: mean {dec_rmse.mean():.3f}ft max {dec_rmse.max():.3f}ft '
          f'(=表現フロア, ~ブロック12ft/型井0.5ft量子化)')
    ok = res0.max() < 5.0 and dec_rmse.mean() < 5.0
    print(f'  -> {"PASS" if ok else "WARN(量子化大)"}')
    return ok


def test_oracle_pf(n_wells=8, sigma=3.0, n_seeds=8):
    print(f'=== (B2) OracleExact emission で PF が真TVT復元 (sigma={sigma}, {n_seeds}seed) ===')
    rmses, pers = [], []
    for wid in WELLS[:n_wells]:
        feat = core.load_features(wid)
        if feat is None:
            continue
        args = feat['args']; true = feat['true']
        emi = core.OracleExactEmission(true)
        pred = core.run_ens(args, emission=emi, alpha=1.0, sigma_sdf=sigma,
                            n_seeds=n_seeds)
        rmses.append(np.sqrt(np.mean((pred - true) ** 2)))
        pers.append(np.sqrt(np.mean((true - feat['last_tvt']) ** 2)))
    rmses = np.array(rmses); pers = np.array(pers)
    print(f'  oracle-PF RMSE per-well: mean {rmses.mean():.3f}ft max {rmses.max():.3f}ft')
    print(f'  (参考)persist per-well : mean {pers.mean():.3f}ft')
    ok = rmses.mean() < sigma + 2.0  # 良いemissionなら ~sigma 程度に収束
    print(f'  -> {"PASS (PFは良いemissionを追従)" if ok else "WARN"}')
    return ok


if __name__ == '__main__':
    a = test_bit_exact()
    b = test_oracle_grid()
    c = test_oracle_pf()
    print('\n=== SUMMARY ===')
    print(f'(A) bit-exact alpha=0 : {"PASS" if a else "FAIL"}')
    print(f'(B1) oracle grid       : {"PASS" if b else "WARN"}')
    print(f'(B2) oracle-PF follow  : {"PASS" if c else "WARN"}')
    sys.exit(0 if a else 1)
