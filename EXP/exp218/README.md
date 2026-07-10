# exp218 — exp202 の単一HGB を LGB / XGB / CB に差し替え（モデル移行の精度検証）

## 施策（ユーザ依頼）

> exp202 の HGB 予測は単体モデル最高スコア（LB 8.139）でアンサンブル主力。HGB は使いやすいが
> 精度で LGB/XGB/CB に劣ることがある。**同じ特徴量・同じ学習方法**で 3 モデルのスコアを算出（チューニング
> 不要、default か HGB から引き継げる部分は引き継ぐ）。**HGB から RMSE で 0.1 以上の改善があれば採用**。

**変更点は学習器のみ**。特徴量・点集合（exp034 の 773 井 3.78M 点）・typewell 5-fold OOF・早期停止の
well-holdout（同一 `default_rng(0)` → **bit 同一の分割**）・後処理 `apply_pp(α1/τ85/w_pf.09)`・
blend（exp041）・評価（pooled RMSE ＋ between/within 分解）は exp202/exp071 と**完全同一**。

## ハイパラ引き継ぎ（チューニング無し、HGB から 1:1 マッピング）

| HGB | LightGBM 4.6 | XGBoost 3.2 | CatBoost 1.2 |
|---|---|---|---|
| `learning_rate=0.05` | 0.05 | 0.05 | 0.05 |
| `max_leaf_nodes=63` | `num_leaves=63` | `grow_policy=lossguide, max_leaves=63, max_depth=0` | `depth=6`（2⁶=64葉） |
| `min_samples_leaf=40` | `min_child_samples=40` | `min_child_weight=40` | `min_data_in_leaf=40` |
| `l2_regularization=10` | `reg_lambda=10` | `reg_lambda=10` | `l2_leaf_reg=10` |
| `max_bins=255` | `max_bin=255` | `max_bin=256` | `border_count=255` |
| warm-start ES(10%well, patience 3×50) | native ES `rounds=150` | 同 | 同（`od_wait=150`） |

- 早期停止は各ライブラリ native（`eval_set` = HGB と同一の 10% well-holdout、木数上限 3000、best_iter で test fold 予測）。
- NaN は 4 モデルとも native 処理（imputation 無し ＝「同一特徴量」を厳守）。スレッド 8。
- ハーネス健全性: 本 exp の評価パスで**キャッシュ済 HGB OOF を再評価 → exp202 と Δ=0.0000 で一致**
  （base_top30 10.4142 / aug_top30 8.3362 / top50+exp195+pf 8.3354 / aug_top50 8.3540）。以降の LGB/XGB/CB
  数値は同一パスを通っており HGB と直接比較可能。

## ★結果（honest tw-fold OOF pooled RMSE、773 井フル）

| config（HGB config） | HGB | LGB | XGB | **CB** | best |
|---|---|---|---|---|---|
| base_top30 | **10.4142** | 10.4368 (+0.023) | 10.4730 (+0.059) | 10.5052 (+0.091) | HGB |
| aug_top30 | 8.3362 | 8.3833 (+0.047) | 8.3480 (+0.012) | **8.2210 (−0.115)** | **CB** |
| top50+exp195+pf（最良） | 8.3354 | 8.3400 (+0.005) | 8.4423 (+0.107) | 8.3314 (−0.004) | CB≈HGB |
| aug_top50（deployed→LB8.139） | 8.3540 | 8.3427 (−0.011) | 8.3227 (−0.031) | **8.2548 (−0.099)** | **CB** |

- **LGB/XGB は HGB と実質タイ**（±0.05 圏、config で符号がぶれる）。「HGB は精度で劣る」の一般論は
  本タスク・同一特徴では**LGB/XGB については再現せず**。XGB は top50+exp195+pf で +0.107 と明確に悪化。
- **CB のみが aug 系で有意に改善**: aug_top30 **−0.115**（採用しきい値クリア）、aug_top50 **−0.099**（ほぼ到達）。
  ただし base_top30（幾何のみ）では +0.091 と**悪化** ＝ CB の利得は config 依存。

![zoom](fig_exp218_zoom.png)

## ★CB の利得の正体 = within(井内 shape)成分

| config | within HGB→CB | between HGB→CB |
|---|---|---|
| aug_top30 | 5.463 → **5.329 (−0.134)** | 6.297 → 6.260 (−0.037) |
| top50+exp195+pf | 5.488 → **5.357 (−0.130)** | 6.274 → 6.381 (**+0.106**) |
| aug_top50 | 5.464 → **5.346 (−0.118)** | 6.319 → 6.290 (−0.029) |

- CB は **within(井内 shape)を全 config で一貫して −0.12〜−0.13 改善**（対称木＋ordered boosting が井内
  形状の過学習を抑える）。between(井間 DC レベル)はほぼ横ばい。
- **top50+exp195+pf だけ CB が伸びない理由**が明快: within −0.130 が between **+0.106** に相殺されて net タイ。
  aug 系（importance 刈り込み・脱相関済）では between が悪化しないので within 利得がそのまま pooled に通る。

![decomp](fig_exp218_decomp.png)

## ★採否判定用ブートストラップ（CB vs HGB、well / typewell-group ブロック）

| config | Δ(CB−HGB) | P(CB<HGB) well/grp | CI95(well) |
|---|---|---|---|
| aug_top30 | −0.115 | 0.92 / 0.90 | [−0.269, +0.043] |
| aug_top50 | −0.099 | 0.89 / 0.82 | [−0.263, +0.060] |
| top50+exp195+pf | −0.004 | 0.53 / 0.50 | tied（ノイズ） |

- 点推定は採用バーの **−0.10 を満たす/肉薄**、**P(改善)≈0.82〜0.92** と方向は堅い。ただし fat-tail のため
  **CI95 は僅かに 0 をまたぐ**（worst 井が SSE を支配する本タスク特有）。「>0.95 有意」ではなく「有望・要 LB 実測」。

## 結論・推奨

- 🟢 **CatBoost が唯一の採用候補**。aug_top30 で honest CV **−0.115**、deployed の aug_top50 で **−0.099** と
  ユーザ基準（−0.1）を満たす/肉薄。利得の機序は within(井内 shape) −0.12〜0.13 で一貫（構造的で tail 頼みでない）。
  LGB/XGB は HGB とタイで採用理由なし。
- ⚠ **これは honest CV。LB 転移は要提出で確認**。exp202 の aug_top50 は CV8.354→LB8.139（favorable −0.215）だった。
  本件は「特徴・後処理を変えず**学習器だけ**を替える」差分で、spatial 特徴の追加より LB 転移は素直と期待できるが、
  CI95 が 0 をまたぐ以上、**deployed config（aug_top50）を CB 化して 1 本提出**し LB で確定するのが次手。
  過去の CV→LB 乖離（thin-tail）例が多いため、CV 改善だけで確定はしない。
- ⚠ CB の利得は **config 依存**（幾何のみの base_top30 では悪化）。採用するなら **aug 系の deployed config で**。
  CB は fold1 で best_iter≈2931（上限近く）＝木数を多く欲しがる挙動で、HGB の早停止と学習ダイナミクスは異なる
  （引き継いだハイパラでの native 挙動。チューニングは未実施 ＝ 依頼通り）。

**推奨**: 「CB（aug_top50、HGB 引き継ぎハイパラ）を提出して LB 確認 → LB で 8.139 を下回れば HGB を CB に置換」。
CV では採用条件を（aug_top30 で厳密に、aug_top50 で実質）満たす。

## 再現
```bash
EXP/exp008/.venv/bin/python EXP/exp218/smoke_api.py        # LGB/XGB/CB API スモーク（synthetic）
EXP/exp008/.venv/bin/python EXP/exp218/bitcheck_hgb.py     # 評価パスが exp202 と bit 一致することの確認
EXP/exp008/.venv/bin/python EXP/exp218/exp218_run.py       # 本体（LGB/XGB/CB × 4 config、per-(lib,config) キャッシュ再開可）
EXP/exp008/.venv/bin/python EXP/exp218/bootstrap_sig.py    # CB vs HGB ブートストラップ有意性
```
- 環境: exp008 arm64 venv（py3.11）。lightgbm 4.6.0 / catboost 1.2.10 は既導入、**xgboost 3.2.0 は本 exp で pip 追加**。
- 出力: `exp218_results.csv` / `fig_exp218_rmse.png` / `fig_exp218_zoom.png` / `fig_exp218_decomp.png` / `oof_{lib}__{config}.npz`。

## 関連
[[exp202-exp195-feature-beats-uk-in-hgb]]（本 HGB 土台・LB8.139）[[exp170-uk-pf-features-in-hgb]]（85特徴プール）
[[exp071]]（HGB 移植ハーネス）[[exp143-likpf-is-the-strong-feature]] [[exp178-lb-optimal-3arm-blend]]（blend 統合先）
