"""Score feat_a3 typewell-info-content features with the shared honest harness."""
import sys, os
sys.path.insert(0, '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp015')
import numpy as np, pandas as pd
import harness as H

HERE = os.path.dirname(os.path.abspath(__file__))
df = H.load_master()
fa = pd.read_csv(os.path.join(HERE, 'feat_a3_table.csv'))
df = df.merge(fa, on='wid', how='left')

# grounding
print('GROUNDING pooled PF', round(H.pooled(df.sse_pf, df.n), 4),
      'PERS', round(H.pooled(df.sse_pers, df.n), 4),
      'ORACLE', round(H.pooled(np.minimum(df.sse_pf, df.sse_pers), df.n), 4))
print('rows', len(df), 'feat cols valid:', fa.shape)
print()

feat_cols = [c for c in fa.columns if c != 'wid']
results = []
for c in feat_cols:
    if df[c].notna().sum() < 50:
        continue
    r = H.evaluate_feature(df, c, direction='auto')
    results.append(r)

res = pd.DataFrame(results).sort_values('honest_mean', ascending=False).reset_index(drop=True)
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
print(res[['col', 'direction', 'in_sample_gain', 'honest_mean', 'honest_min',
           'spearman_pf_loss', 'spearman_rmse_pf', 'n_routed']].to_string())

print('\n--- per_split for top 6 ---')
for _, row in res.head(6).iterrows():
    print(f"{row['col']:22s} {row['direction']:5s} hm={row['honest_mean']:+.4f} hmin={row['honest_min']:+.4f} {row['per_split']}")

# combos with seed_std_max for top 3 by honest_mean (that have honest_min >= 0 ideally, else top anyway)
print('\n--- combos with seed_std_max (high) ---')
top = res.head(3)
for _, row in top.iterrows():
    cb = H.evaluate_combo(df, 'seed_std_max', 'high', row['col'], row['direction'])
    print(f"{row['col']:22s} dir={row['direction']:5s} combo_hm={cb['combo_honest_mean']:+.4f} "
          f"combo_hmin={cb['combo_honest_min']:+.4f} base_alone={cb['base_alone_honest_mean']:+.4f} "
          f"increment={cb['increment']:+.4f}")

# also incumbent reference
print('\n--- incumbent seed_std_max ---')
print(H.evaluate_feature(df, 'seed_std_max', 'high'))

res.to_csv(os.path.join(HERE, 'feat_a3_scores.csv'), index=False)
print('\nsaved scores -> feat_a3_scores.csv')
