# exp007 — 公開NB への点群多地層平面の組み込み(Kaggle 提出版)

> exp005/exp006 で確定した「点群ベース多地層平面(exp004, 単体12.29)≫ 公開NB の `FormationPlaneKNN`
> (各井1median点平面, 単体18+)」を、**公開NB 本体に組み込んで full pipeline の CV/LB を測る**段階。
> 前提: [[rogii-exp005-honest-cv]], [[rogii-exp006-cloud-plane-stack]], [`../exp006/README.md`](../exp006/README.md)。

## 公開NB のベースライン CV(Kaggle 実行ログより確定)

ログ `pub_nb/9-251-...-dwt-based.log`(事前artifactsロード, 773坑井 5-fold OOF, RMSE on ΔTVT=TVT):

| 段階 | CV |
|---|---|
| 単体 LightGBM ×3 | 10.745 / 10.760 / 10.795 |
| 単体 CatBoost ×3 | 10.474 / 10.585 / 10.593(catboost-3 最良) |
| **hill climbing 結合** | **10.429**(catboost-3 + 0.272×lightgbm-3, 改善 +0.045) |
| **後処理 Optuna(trial 354)** | **10.4046**(alpha=**1.0**縮小なし, tau≈60, w_pf≈0.07) |

→ **NB ベスト CV = 10.40**。後処理は hill-climbing(10.429)を **−0.024 しか改善せず** alpha→1.0/w_pf→0 に収束
= 「後処理(縮小/ランプ/PFブレンド)は脇役」の team 知見([[rogii-key-lever-offset-well]])を full pipeline で再確認。

## 組み込み内容(`integrate_cloud_plane.py` が生成)

出力: `EXP/exp007/9-251-rogii-wellbore-geology-prediction-cloudplane.ipynb`(元NBへの最小差分、モデルロジック不変)。

- `FormationCloudPlane`([`formation_cloud_plane.py`](formation_cloud_plane.py))を cell4 に挿入。
  各井の地層トップを `::25` 点群で保持し、近傍 **K=3** 井の点群に距離重み平面(全6地層)+ PSアンカー
  + drift cap(±100) + knerr加重結合 + flat ブレンド。**ローカル検証で standalone pooled 12.2919
  = exp004/05 と完全一致**(predict_fast とビット一致, max diff 0.0)。
- `_CP` を FI/DI と並べて構築し、`build_well` が評価ゾーンに **9特徴**を追加:
  `cloud_comb_d`(結合ΔTVT), `cloud_f0..5_d`(地層別ΔTVT), `cloud_best_kn`, `cloud_knn_dist`。
  cell5 の `features = 全列` なので自動でモデル特徴に入る(LGB×3+CatBoost×3+hill climbing+後処理は不変)。
- **`CFG.artifacts_path` を存在しないパスへ** → 特徴が変わるため旧artifacts(旧特徴)をロードせず、
  **train.csv 再構築 & 6モデル再学習を強制**(GPU 設定は Kaggle 用にそのまま)。

## 期待利得(exp006 proxy より)

GBDT スタッキング proxy では、点群平面を NB 空間ブロックに上積みで **pooled −0.8〜−1.0ft、周辺坑井 −1.3〜−1.5ft**。
full NB(beam/dtw/pf/ncc + 6モデル + hill climbing)は既に多くの信号を持つので**利得は目減りし得る**が、
exp006 で DenseANCC があっても上積みすると確認済み。**周辺坑井(test/LB に効く)で利得が大きい**のが好材料。
→ ベスト CV 10.40 から下がるかを Kaggle で確認する。

## 組み込みの2方式(等価)

- **方式A: 生成済み `...-cloudplane.ipynb` を回す**(`integrate_cloud_plane.py` が build_well を直接改変)。
- **方式B(推奨・透明): 元NBに追記セル1個 + 1行変更**(`cloud_addon_cell.py`)。build_well は触らず、
  点群特徴を `id`(=`{wid}_{行index}`)で train_df/test_df に left-merge し features/X/y/X_test を再導出。
  併せて CFG の `artifacts_path` を存在しないパスに変える(再学習強制)。`%%writefile` で別 .py 化も可だが、
  特徴を組み込む merge ロジックはセルとして実行が必要(クラス定義だけでは特徴は入らない)。
  検証: 追記セルの埋め込みクラスも standalone **12.2919** 再現、id 整合(評価ゾーン連続, n一致)を確認済。

## Kaggle 実行手順

1. `EXP/exp007/9-251-...-cloudplane.ipynb` を Kaggle に上げる(元NBと同じデータセット添付:
   competition data + hill_climbing wheel データセット。**旧artifactsは添付してもしなくても可**=ロードされない)。
2. **GPU 有効**で Run(device_type='gpu'/task_type='GPU' は変更していない)。フル再学習なので ~9h 枠を使う。
3. 出力ログの **hill climbing Final score** と **後処理 best_value** を baseline(10.429 / 10.40)と比較。
4. (厳密化)元NBも artifacts無効で1回 retrain して baseline-fresh を取ると A/B が完全公平
   (retrain vs artifactロードの僅差を排除)。利得が exp006 通り ~0.5ft 級なら 1 回でも判定可能。

## 検証済み(ローカル)

- 生成NB の cell4 構文 OK / 9特徴の shape OK(=評価ゾーン長)。
- 埋め込み `FormationCloudPlane` standalone pooled = **12.2919**(検証済み主役レバーと完全一致)。
- 行整合: cloud 特徴は `~kn`(評価ゾーン連続ブロック)を位置順で返し、NB の他特徴(nh長, ev順)と一致。

## 次

- Kaggle 実行ログを取得 → baseline 10.40 と比較し full pipeline での点群平面 delta と実LBを確定。
- 効けば: PLANE_K=10 の median平面を点群平面で**置換**(exp006 A3=特徴減でも同等)も検討、後処理は据え置き(脇役)。
