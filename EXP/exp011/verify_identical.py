"""
exp011 検証 — predict_min(beam除去版) が 元NB(_ref_full_local, beam込み)と
**同一の予測**を出すか実測。

検証は2モード:
  (1) normal  : 元NB既定。ローカル test3井は全て可視 → 物理モデル経路で submission 生成。
  (2) hidden  : force_hidden=True。本物の隠しテスト(全井 hidden)を再現 → PF経路で生成。
両モードで min と full の submission を id でマージし、tvt の最大絶対差 / 完全一致を確認。

加えて「適切なスコアリング」: ローカル test3井は train のコピーで真の TVT があるので、
各モードの予測を真値(train の TVT)に対し pooled RMSE で採点する。
  - normal モードのRMSEは物理モデル(可視井のリーク経路)なので ~0 になる(本番では発火しない経路)。
  - hidden モードのRMSEが本番相当(PFエンジン)の参考値。

usage: python verify_identical.py [N_SEEDS=128]
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import predict_min as pm
import _ref_full_local as ref


def truth_for_submission(sub, input_dir):
    """submission の各 id に対する真の TVT(train ファイルから)。"""
    train_dir = os.path.join(input_dir, 'train')
    sub = sub.copy()
    sub['well']    = sub['id'].str[:8]
    sub['row_idx'] = sub['id'].str[9:].astype(int)
    truths = []
    for wid, g in sub.groupby('well'):
        hw = pd.read_csv(os.path.join(train_dir, f'{wid}__horizontal_well.csv'))
        tv = hw['TVT'].values
        truths.append(pd.Series(tv[g['row_idx'].values], index=g.index))
    return pd.concat(truths).sort_index().values


def compare(sub_a, sub_b, label):
    m = sub_a.merge(sub_b, on='id', suffixes=('_min', '_full'))
    assert len(m) == len(sub_a) == len(sub_b), \
        f'[{label}] row count mismatch: min={len(sub_a)} full={len(sub_b)} merged={len(m)}'
    d = (m['tvt_min'] - m['tvt_full']).abs()
    max_abs = float(d.max())
    n_diff  = int((d > 0).sum())
    exact   = bool(np.array_equal(m['tvt_min'].values, m['tvt_full'].values))
    print(f'[{label}] rows={len(m)}  max|Δ|={max_abs:.3e}  #rows_differ={n_diff}  exact_equal={exact}')
    return exact, max_abs


def pooled_rmse(pred_df, input_dir):
    truth = truth_for_submission(pred_df, input_dir)
    err = pred_df['tvt'].values - truth
    return float(np.sqrt(np.mean(err**2)))


def main():
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    input_dir = pm.find_input_dir()
    print(f'INPUT_DIR={input_dir}  N_SEEDS={n_seeds}\n')

    all_ok = True
    for mode, fh in [('normal (visible→physical)', False),
                     ('hidden (force PF engine)', True)]:
        print(f'==================== MODE: {mode} ====================')
        sub_min  = pm.run_predictions(input_dir, n_seeds=n_seeds, force_hidden=fh, verbose=False)
        sub_full = ref.run_predictions_full(input_dir, n_seeds=n_seeds, force_hidden=fh, verbose=False)

        # sort by id for stable comparison
        sub_min  = sub_min.sort_values('id').reset_index(drop=True)
        sub_full = sub_full.sort_values('id').reset_index(drop=True)

        exact, max_abs = compare(sub_min, sub_full, 'identity min-vs-full')
        all_ok &= exact

        rmse_min  = pooled_rmse(sub_min, input_dir)
        rmse_full = pooled_rmse(sub_full, input_dir)
        print(f'  pooled RMSE vs true TVT : min={rmse_min:.6f}  full={rmse_full:.6f}'
              f'   ({"physical leak path ~0" if not fh else "PF engine (real-test相当)"})')
        print()

    print('==================================================')
    print('VERDICT:', 'IDENTICAL ✅ (beam除去は予測に影響なし)' if all_ok
          else 'DIFFERENCE FOUND ❌')
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
