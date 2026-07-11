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

## ★CatBoost GPU 軽チューニング用 NB（[tune_catboost_gpu.ipynb](tune_catboost_gpu.ipynb)）

CB を採用候補と判断したので、**主要 param のみ** GPU で軽くチューニング（ユーザ依頼）。

- **入力は [exp218_tuning_matrix.npz](build_tuning_matrix.py)（483MB）1 つだけ** を Kaggle にアップロード＆アタッチ。
  中身 = aug_top50 の 50 特徴 X（float32, 3.78M点, aug_top30 は先頭30列の prefix）/ target / well / folds（typewell 5-fold）/
  各 fold の **ES holdout well（exp218 と bit 同一）** / d41（exp041 OOF, blend用）/ 特徴名。**2GB parquet も exp041 combiner も不要**。
  → 検証済: masks 再構成が harness と bit 一致、matrix から LGB aug_top50 が exp218 の **pp=8.3427 を厳密再現**（[validate_matrix.py](validate_matrix.py)）。
- NB は **honest tw-fold OOF を exp218 と同一プロトコル**で回し、学習器 param だけ動かす。
  **Accelerator=GPU**（CatBoost `task_type='GPU'`）。パスは冒頭「🗂️ パス設定」セル1つに集約（`MATRIX_PATH` だけ dataset slug に合わせる）。
- ★**同一エンジン基準**: まず「exp218 引き継ぎ params の **GPU baseline**」を測り、以降の全 config はそれとの Δ で採否（[[exp141]]
  同一エンジン比較 / [[exp145]] 単一fold罠回避＝**全 config full 5-fold**）。GPU↔CPU にはエンジン差があるので CB-CPU 8.2548 との
  絶対比較は参考、最終判断は best を submission NB(GPU) に載せて **LB で 8.139 と比較**。
- スイープ = 主要 param 座標（`depth`{4,6,8,10} / `learning_rate`{.03,.05,.10} / `l2_leaf_reg`{1,3,10,30} /
  `min_data_in_leaf`{1,20,40} ＋副次 `border_count`128 / `bootstrap` Bernoulli）→ 各軸ベストの combo。config は `aug_top50`（deployed）
  デフォルト、パスセルで `aug_top30`（CB-CPU 最良 8.2210）に切替可。出力 = `exp218_tune_results_{config}.csv` ＋ 図（/kaggle/working）。
- 生成元 [build_tune_nb.py](build_tune_nb.py)。ローカル dry-run（CPU・tiny iter）で全セルのコードパス（load→masks→baseline→sweep→
  combo→表→CSV→図）を検証済（GPU fit 以外）。

**運用**: このNBは**候補選定用の honest CV**。best param が GPU baseline を有意に下げたら、その params で aug_top50 の
**CB 版 submission NB を別途作成 → 提出して LB 8.139 と比較**（HGB→CB 置換の最終判断は LB）。

### ★チューニング結果（2026-07-10 Kaggle GPU 実行, aug_top50, honest 5-fold）

| config | pp | Δ GPU baseline | Δ HGB(8.3540) | within | med_iter |
|---|---|---|---|---|---|
| **combo**(depth4/lr0.03/l2=1/border254) | **8.2251** | −0.0675 | **−0.1289** ✓ | 5.328 | 459 |
| l2_leaf_reg=1 | 8.2375 | −0.0551 | −0.1165 | 5.329 | 166 |
| l2_leaf_reg=3 | 8.2380 | −0.0546 | −0.1160 | 5.340 | 307 |
| depth4 | 8.2431 | −0.0495 | −0.1109 | 5.315 | 274 |
| lr0.03 | 8.2533 | −0.0393 | −0.1007 | 5.328 | 290 |
| **GPU baseline**(引き継ぎparam) | 8.2926 | 0 | −0.0614 | 5.335 | 248 |
| bern0.8 / lr0.10 / border128 / depth8 / depth10 | 8.31 / 8.32 / 8.36 / 8.38 / 8.60 | +（悪化） | | | |

- **★GPUエンジンはCPUより素で悪い**: 同一引き継ぎparam の CB baseline = GPU **8.2926** vs local CPU **8.2548**（+0.038）＝GPU≠CPU の実測差（[[exp141]]/[[exp186]]）。
- **best combo 8.2251 = HGB比 −0.1289（採用バークリア）**。ただし **既知 CB-CPU 8.2548 からの純増は −0.0297 のみ**、combo は最良単軸 `l2_1`(8.2375) を −0.012 上回るだけ（ノイズ域）＝**tuning は小幅上積み**（採用の芽は exp218 時点で既に立っていた）。堅く採るなら `l2_leaf_reg=1` 単発でほぼ同等。
- **副次paramの決着**: `min_data_in_leaf` は **GPU(SymmetricTree)で完全に無効**（minleaf1=minleaf20=baseline が bit 一致）→ combo の min=1 は inert。`border128`/`Bernoulli`/`depth8`(8.38)/`depth10`(8.60) は悪化 → **深くしない・border254維持・default bootstrap**。方向は全軸「正則化弱め/木小さく」で一貫。
- **within 一貫改善**（combo 5.328 vs HGB 5.464）＝exp218 の「CB利得は within」が tuning 後も成立、tail頼みでない。

![tune](fig_exp218_tune_aug_top50.png)

**結論（tuning）**: 🟢 チューニング済 CB(combo) は honest CV で HGB −0.129（採用可）。**engine差ゆえ deploy も GPU に揃える**。
決定打=**combo(depth4/lr0.03/l2_leaf_reg=1/border254) で aug_top50 CB版 submission NB(GPU) を提出 → LB 8.139 と比較**。

## ★提出用 NB（[submission_exp218_cb_nb.ipynb](submission_exp218_cb_nb.ipynb)）

exp202 提出NB（単一HGB, LB **8.139**）の **学習器を exp218 tuned CatBoost(combo, GPU) に差し替え**た版。
特徴・後処理(apply_pp)・PF(exp160)・exp195(K16-kNN)・test特徴・predict は exp202 **verbatim**（同じ aug_top50 特徴を CB が消費）。

- **combo params**: `depth=4 / learning_rate=0.03 / l2_leaf_reg=1 / border_count=254 / task_type='GPU'`。学習=**10% well-holdout 早停止で best_iter → 全 train 再fit**（exp202 の HGB deploy と同一流儀）。
- **★Accelerator = GPU 必須**（CPU だと tuned 挙動が非再現。env セルで GPU 有無を print チェック）。PF/build_well/e70 は CPU(numba) で exp202 と同コスト（PF律速, ≤9h 想定, 逼迫時 `N_SEEDS`→64）。CatBoost 学習は GPU で数分。
- **パスは冒頭「🗂️ パス設定」セル1つに集約**（glob 廃止, CLAUDE.md 2026-07-10 ルール）: `COMP_DIR` と `TRAIN_PARQUET`（= exp202 と同一の `exp202_train_aug50.parquet`）。存在チェック print 付き。
- 生成元 [build_submission_nb.py](build_submission_nb.py)（exp202 の検証済セルを byte 流用し 4 セルのみ差替＋パス設定セル挿入。cell 置換数を assert で担保）。
- ローカル検証: NB 構造 OK（17セル, GPU, HGB 完全除去・CB combo 注入・glob 除去）、cb_train セルの実 parquet 実行（CPU・少iter）で load→DataFrameマスク→`eval_set`早停→`best_iteration`→再fit→predict→apply_pp が全通過（persistence 15.910 一致）。GPU 実行は Kaggle で（tune NB で GPU CB は実績済）。

**アタッチ**: ①コンペデータ ②`exp202_train_aug50.parquet`（~480MB, exp202 と同一）。**Accelerator=GPU**、出力 `submission.csv`。

### ★★LB 実測（2026-07-11 提出）: public LB = **8.011**（HGB→CB 置換で −0.128, 単一モデル LB 最良）

- **CV 8.2251 → LB 8.011 = gap −0.214（favorable）**。exp202 HGB（CV8.3540→LB8.139, gap −0.215）と**同一の favorable gap**。
- **★honest CV 改善 −0.129 が LB に ほぼ 1:1 転移**（CV 8.3540→8.2251 の −0.1289 ≈ LB 8.139→8.011 の **−0.128**）。学習器差替（特徴不変）は spatial 特徴追加と違い **CV↔LB が素直**に転移する好例。
- **単一モデル 8.011 は exp152 blend 8.160 も上回る**（これまでの単一モデル最良 exp202 8.139 を更新）。GPU↔CPU エンジン差（+0.038）や exp218 bootstrap の CI0またぎの懸念に反し LB は明確改善＝**HGB→CB 置換確定**。tuning の純増（対 CB-CPU −0.03）は小さく、**CB 移行そのもの（−0.13）が本体**。
- 🟢🟢🟢 **次手＝[[exp213]]/[[exp209]] blend の HGB arm（exp202）を exp218 CB に差替**＝team 最良 7.348 更新の芽（要実測: 他アームと残差が近ければ限界利得は縮む）。

## 関連
[[exp202-exp195-feature-beats-uk-in-hgb]]（本 HGB 土台・LB8.139）[[exp170-uk-pf-features-in-hgb]]（85特徴プール）
[[exp071]]（HGB 移植ハーネス）[[exp143-likpf-is-the-strong-feature]] [[exp178-lb-optimal-3arm-blend]]（blend 統合先）
[[exp141-u2net-beats-hgb-real-not-cv-artifact]]（同一エンジン比較）[[exp145-lr-not-a-lever]]（単一fold罠）
