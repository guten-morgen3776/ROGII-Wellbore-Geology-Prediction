# full249 アンカー → sg_path/member 事後分布 → 最終 ModelB フロー

日付: 2026-07-16

本ドキュメントは、現行の `full249 anchor + sg_path + member_lgb posterior + final LGB ModelB` ルート、
および最終 ModelB を通さずに `sg_prop_d` を直接提出するアブレーション（切り分け実験）を説明する。

## スコープ

このルートは意図的に **strong_base を使わない（no-strongbase）** ルートである。

```text
full249 特徴量
-> full249 5-fold LGB アンカードリフト
-> sg_path 候補プール
-> クラスタセレクタ
-> セグメント化事後分布パス
-> member_lgb 事後分布パス特徴
-> 最終 295特徴 LGB ModelB
-> TVT = last_tvt + 予測ドリフト
```

旧来の strong_base ジェネレータ、Engine-A、Engine-E は一切走らせない。
オンラインのベース／アンカーは **`full249` の 5-fold LGB 予測のみ**である。

## 主要アセットとコード

| コンポーネント | パス |
|---|---|
| 学習スクリプト | `/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py` |
| full249 ベースアセット | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets` |
| オンライン sg/member アセット | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001` |
| 最終 ModelB アセット | `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001` |
| ローカルサイドカーキャッシュ | `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/sgpath_member_full249_anchor_v1` |
| 最終 Kaggle カーネル | `/root/rogii/code/kaggle_kernel_rogii-full249-anchor-sgmember-submission-v001` |
| sg_prop 直接提出 Kaggle カーネル | `/root/rogii/code/kaggle_kernel_rogii-full249-anchor-sgprop-submission-v001` |

主要なオンライン関数:

| ステージ | 関数 |
|---|---|
| 候補プール | `sg_path_online_lib.py::build_candidate_pool()` |
| 候補クラスタリング | `sg_path_online_lib.py::build_cluster_table()` |
| クラスタスコアリング | `sg_path_online_lib.py::score_clusters_with_selector()` |
| セグメント化事後分布 | `sg_path_online_lib.py::segmented_posterior_path()` |
| sg/member サイドカー | `member_path_online_lib.py::build_sg_and_member_path_features()` |
| member スコアリング | `member_path_online_lib.py::score_member_candidates()` |

## CV サマリ

CV スキームは `well` 単位の 5-fold `GroupKFold`。学習行は **out-of-fold（OOF）アンカー予測**を使い、
検証行は同一 fold の full249 ベース予測を決して使わない。

| ルート | 使用特徴 | 出力 | RMSE | Level RMSE | Swing RMSE |
|---|---:|---|---:|---:|---:|
| full249 アンカーのみ | 249 | `public_lgb_base_d` | 7.8769707 | 5.8340913 | 5.2924518 |
| sg_path 直接アブレーション | anchor + sg 候補事後分布 | `sg_prop_d` を直接 | 7.5846439 | 5.6698356 | 5.0378355 |
| 最終 ModelB | 249 + 17 sg + 29 member = 295 | 5-fold LGB drift | 7.0167675 | 4.9636874 | 4.9595213 |

最終 ModelB の fold 別内訳:

| Fold | RMSE | Level RMSE | Swing RMSE | Best Iteration |
|---:|---:|---:|---:|---:|
| 1 | 6.2160907 | 4.2894101 | 4.4989715 | 1002 |
| 2 | 7.0101380 | 4.9422708 | 4.9715190 | 186 |
| 3 | 6.6482191 | 4.9129915 | 4.4789877 | 975 |
| 4 | 7.2185893 | 4.4791365 | 5.6608615 | 712 |
| 5 | 7.8806272 | 6.0152597 | 5.0912614 | 122 |

`sg_prop_d` 直接版は Kaggle コード提出 ref `54751070` として、次のメッセージで提出済み:

```text
full249 anchor sg_path sg_prop_d direct CV7.584644 private-safe
```

ユーザから LB スコアを待たないよう指示があったため、この直接アブレーションの最終 LB スコアはここに記録していない。

## Step 1: full249 特徴量

`full249` は public train19 特徴パイプラインが構築する行単位（row-wise）のベースライン特徴テーブルで、
以下にキャッシュされる:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache
```

モデルのターゲットは可視プレフィックス（visible prefix）のアンカーからの **ドリフト**であり、
最終 TVT は次のように復元する:

```text
TVT = last_tvt + drift_prediction
```

full249 ベースアセットには以下が保存されている:

```text
249 特徴カラム
5個の LightGBM fold モデル
学習用の OOF ドリフト予測
```

学習時、`public_lgb_base_d` は次から読み込まれる:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full_lgb5fold/oof.npy
```

テスト時、`public_lgb_base_d` は 5個の full249 LGB fold モデルの平均予測となる。

この「学習=OOF／テスト=5-fold平均」ルールが、本ルートの **private-safe（本番安全）制約**の核心である。

## Step 2: full249 アンカーパス

各隠し行（hidden row）について、アンカー TVT パスは:

```text
anchor_tvt = last_tvt + public_lgb_base_d
```

アンカーは真値として扱われない。候補パスを生成する **中心**として、そして後段でスコアリングされる基準としてのみ使う。

現在キャッシュされているアンカーのみの CV は:

```text
RMSE 7.8769707
level 5.8340913
swing 5.2924518
```

## Step 3: sg_path 候補プール

sg_path ジェネレータは、full249 アンカーの周辺に **well あたり約 60 本**の候補パスを構築する。
候補生成はオンライン（本番でデプロイ可能）である。なぜなら、テスト well の可視プレフィックス、
コンペのテストファイルで利用可能な隠し GR/log 入力の全体、typewell（型井）ファイル、
そしてアセットにパッケージされた train 空間の事前分布（prior）のみを使うためである。

主要な候補ファミリー:

| ファミリー | 意味 |
|---|---|
| `anchor` | full249 アンカーパスをそのまま保持 |
| `level_grid` | アンカー周辺の定数／傾斜つきレベルシフト |
| `piecewise_u` | `U = TVT + Z` 空間での低次／スパース制御点パス |
| `prefix_u_rate` | 可視ヒール（heel）の U 空間トレンドを延長 |
| `selfgr` | 同一 well 内の既知／隠しセグメント間の GR モチーフマッチング |
| `formation_contact` | 既知ヒールで較正した train 空間の地層面（formation surface）事前分布 |

候補プールは各候補パスを **ドリフト系列**として保存する。オンラインコードは各候補ごとの証拠（evidence）も保持する:
ファミリー、レベルデルタ、プレフィックス連続性コスト、ファミリー指標、集約されたクラスタ特徴など。

## Step 4: クラスタセレクタ

候補は `mean_level_delta` によって datum/mode クラスタにグループ化される（**約 8 ft のギャップルール**を用いる）。
これにより多数のパスバリアントが、より少数のレベル／モード仮説の集合に変換される。

次にクラスタセレクタが、common memberpath アセット内の 2 つのオンラインモデルを使って各クラスタをスコアリングする:

```text
sg_selector_models/*.joblib
sg_selector_lgb/*.txt
```

セレクタは意図的にターゲット／オラクル（正解由来）カラムを避ける。
現行のオンラインライブラリでは、クラスタ集約を構成する際に、同一証拠やリークしやすい特徴名も多数フィルタで除外している。

クラスタセレクタの出力は:

```text
tab_score
```

これが候補モードをランク付けするために使われる **最初の学習済みスコア**である。

## Step 5: `sg_prop_d` のためのセグメント化事後分布

各 well 内で、上位候補パスはセグメント化事後分布スムーサーに通される:

```text
上位 24 本の候補パス
セグメント長 = 64 行
emission（放出項） = score_weight * robust_z(candidate_score) - geology_beta * geology_sequence_cost
transition（遷移項） = 隣接セグメント間のパス連続性とジャンプペナルティ
posterior（事後分布） = 候補状態上の forward-backward
path = セグメントごとの事後分布平均パス
```

現在の主要パラメータ:

```text
score_weight = 0.15
geology_beta = 0.4
transition_sigma = 2.0
jump_sigma = 18.0
temperature = 1.0
```

事後分布パスは完全には信頼されない。ランプ（ramp）とクリッピングを用いてアンカーへブレンドし戻す:

```text
sg_prop_d = anchor_d + 0.64 * clip(posterior_d - anchor_d, -12, +12) * ramp
```

これにより 17 個の sg_path 特徴が生成される:

```text
sg_base_d
sg_prop_d
sg_move_d
sg_abs_move_d
sg_move_x_frac
sg_abs_move_x_frac
sg_abs_move_x_mdsqrt
sg_prop_minus_ext50
sg_prop_minus_ext200
sg_prop_minus_extall
sg_prop_minus_pf_ancc
sg_prop_minus_beam_mean
sg_prop_minus_sc_ens
sg_prop_minus_cal_proj
sg_prop_minus_noc_proj
sg_candidate_disagree_std
sg_candidate_disagree_range
```

直接 sg_path アブレーションは単純に次を提出する:

```text
drift = sg_prop_d
TVT = last_tvt + sg_prop_d
```

そのローカル CV は:

```text
RMSE 7.5846439
level 5.6698356
swing 5.0378355
```

これは、sg_path が生の full249 アンカーより優れたパス提案（proposal）であることを示すが、
それ自体では最終予測となるほど強くはないことも示している。

## Step 6: member_lgb 事後分布パス特徴

member パス層は、同じ候補プール、クラスタ、セグメント化事後分布メカニズムを再利用するが、
**候補／member レベルの LightGBM セレクタ**を追加する:

```text
member_selector_online_common_lgb.txt
```

member セレクタは、クラスタだけでなく **個々の候補 member** に適用される。各候補についてスコアリングスタックはおおよそ:

```text
cluster tab_score
+ prefix_member_score
+ member_weight * member_lgb_score
```

複数の事後分布パスが、異なる `member_weight` 値で生成される:

```text
0.0, 0.25, 0.5, 1.0, 2.0, 4.0
```

これらは次になる:

```text
memb_path_mtw0_d
memb_path_mtw0p25_d
memb_path_mtw0p5_d
memb_path_mtw1_d
memb_path_mtw2_d
memb_path_mtw4_d
```

最終的な member サイドカーは 29 個の特徴を持つ:

```text
memb_base_d
memb_prop_best_d
memb_prop_mean_d
memb_prop_std_d
memb_prop_range_d
memb_best_minus_memberbase
memb_mean_minus_memberbase
memb_best_minus_sg_prop
memb_mean_minus_sg_prop
memb_best_minus_ext50
memb_best_minus_ext200
memb_best_minus_pf_ancc
memb_best_minus_beam_mean
memb_best_minus_sc_ens
memb_best_minus_cal_proj
memb_best_minus_noc_proj
memb_abs_best_move_x_frac
memb_abs_best_sg_gap_x_frac
memb_prop_std_x_frac
memb_prop_range_x_frac
memb_abs_best_move_x_mdsqrt
memb_path_mtw0_d
memb_path_mtw0p25_d
memb_path_mtw0p5_d
memb_path_mtw1_d
memb_path_mtw2_d
memb_path_mtw4_d
memb_candidate_disagree_std
memb_candidate_disagree_range
```

member 層が重要なのは、単一のハードな候補を強制しないからである。
最良パス、平均パス、不確実性、候補間の不一致（disagreement）、
複数の事後分布温度／member_weight バリアントを最終 LGB に露出させる。

## Step 7: 最終 LGB ModelB

最終 ModelB は、次の特徴で 1 つの 5-fold LightGBM ドリフトモデルを学習する:

```text
249 個の full249 特徴
+ 17 個の sg_path 特徴
+ 29 個の member_path 特徴
= 合計 295 特徴
```

最終モデルは候補事後分布の出力を **サイドカー証拠**として消費する。
セレクタの最良パスで full249 アンカーを盲目的に上書きすることはしない。

最終予測:

```text
drift = mean(final_LGB_fold_predictions)
TVT = last_tvt + drift
```

ローカル CV:

```text
RMSE 7.0167675
level 4.9636874
swing 4.9595213
```

これは直接 `sg_prop_d` より、特に level 誤差で大幅に良い。
なぜなら ModelB は、候補事後分布の証拠が full249 アンカーを動かすべき場面と、
無視あるいはヘッジすべき場面を学習できるからである。

## private-safe（本番安全）に関する注記

メタデータに記録された private-safe ポリシーは:

```text
擬似テスト（Pseudo-test）は隠しターゲット専用カラムを剥がす。
アンカーは train では OOF、test では 5fold平均 full249 予測でなければならない。
```

具体的には:

1. 学習時の候補生成は擬似テストレイアウトを使い、オンラインコードが学習 well をテスト風のファイル構造で見るようにする。
2. full249 アンカーは train 行では OFF であり、sg_path/member サイドカーへの同一 fold リークを避ける。
3. 公式テスト時には、同じアンカーカラムが学習済みの 5 個の full249 fold モデルから計算される。
4. 最終 ModelB は `well` 単位の `GroupKFold` で学習されるため、検証 well は well 全体として hold out される。
5. オンラインカーネルはパッケージ済みの public/private アセットと公式テスト入力ファイルのみを使う。

## 解釈

`sg_path` は単体では **提案ジェネレータ**である。full249 アンカーを改善するが、
その selector/posterior は、すべての well で最終回答として信頼できるほど信頼性が高くはない。

このルートで成功している部分は **役割分担**である:

```text
full249 LGB   = 安定した行単位アンカー
sg_path       = 候補パス提案とモード証拠
member_lgb    = 候補／member 事後分布証拠
final ModelB  = サイドカーをどれだけ信頼するか判断する学習済みコンシューマ
```

これが、直接 `sg_prop_d` の CV が `7.5846439` である一方、
最終 ModelB の CV が `7.0167675` へ改善する理由である。
