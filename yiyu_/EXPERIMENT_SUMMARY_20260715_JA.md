# ROGII 実験サマリー（日本語版）

> 原文 `EXPERIMENT_SUMMARY_20260715.md`（チームメイト yiyu0716 のアプローチ概要）の日本語訳。
> 数値・表・コードブロック・パスは原文どおり。散文部分を日本語化した。

## 0. 本更新のためのソース監査

この改訂は、記憶だけでなく `/root/rogii` 内のローカルな引継ぎ／ドキュメント／アセットの
状態をスキャンして作成した。

対象範囲:

- ルート直下の引継ぎファイル: `CLAUDE_HANDOFF.md` を含む `*HANDOFF*.md` / `*HANDOFF*.txt`
  にマッチする 109 ファイルをスキャン
- ドキュメントパッケージ: `/root/rogii/rogii_documentation_package_20260714.zip` および
  展開先 `/root/rogii/documentation_package_20260714` を読了
- `/root/rogii/datasets_upload` 配下のデータセットアップロード用アセットのメタデータをスキャン
- full249 のソース、特徴メタデータ、マニフェスト、最終サマリー、カーネルログ、
  sg/member オンラインライブラリを直接精査

本更新で最重要のソースファイル:

| 対象 | パス |
|---|---|
| アセット同梱の full249 特徴ビルダ | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/public_xgb_train19_source.py` |
| full249 学習ラッパ | `/root/rogii/cv/public_train19_lgb5fold_repro.py` |
| full249 アセットマニフェスト | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/manifest.json` |
| full249 特徴カラム | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/feature_columns.json` |
| full249 anchor + sg/member 再学習スクリプト | `/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py` |
| オンライン sg/member アセットルート | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001` |
| ライブ候補ジェネレータ | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/live_v2_candidate_generator.py` |
| sg/member オンライン実行時ライブラリ | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/member_path_online_lib.py` |
| sg_path オンラインライブラリ | `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001/sg_path_online_lib.py` |
| 最終 full249-anchor sg/member アセット | `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001` |

## 1. 検証とスコアリングのプロトコル

- タスク: `TVT_input` が欠損した後の、隠れた水平坑井 `TVT` を予測する。
- 提出形式: Kaggle コードコンペ。カーネルは Kaggle 側で再実行される。通常の
  `submission.csv` アップロードコンペではない。
- 主要なローカル指標: 井をプールした行単位 RMSE。
- 標準ローカル分割: 明示的に別記されない限り 5-fold の well-group CV。
  最新の full-train OOF 行列は train 773 井・3,783,989 行を用いる。
- 誤差は常に次のように分解する:

```text
RMSE^2 = level_resid^2 + swing_resid^2
level = 井ごとの隠れ平均誤差（水準ズレ）
swing = 井内の平均除去後の形状誤差
```

重要な注意: 一部の歴史的数値は診断値・リプレイスコア・fold1 のみのプローブ・
public のみのプローブ・実行時スモークテストである。これらは honest な 5-fold OOF とは
等価ではない。

## 2. カテゴリ別・現時点のベストライン

### 2.1 歴史的ベスト LB アンカー: 6.903 系パイプライン

歴史的なベスト（ロック済み提出）は依然として元の 6.903 系ルート。
決定論的スコアとしては再現不可能である。

コアフロー:

```text
GBDT/ridge ベース
-> Engine E 水準コンセンサス PF ソース
-> Engine A 事後分布 PF + Engine C/D パス特徴
-> poly5 hinge 形状モデル
-> level + 平均除去 shape の最終 TVT
```

代表的なローカル CV:

| 対象 | RMSE | level | swing |
|---|---:|---:|---:|
| strict 6.903 OOF アンカー | 8.0364 | 6.2125 | 5.0979 |
| 6.903 GPU リプレイ | 8.0290 | 6.2125 | 5.0862 |
| stable softGR2 オーバーレイ | 7.9689 | 6.1347 | 5.0862 |

LB / 実行時の観察:

| run | LB |
|---|---:|
| 元のロック済み提出 | 6.903 |
| 同一内容の再実行 #1 | 7.093 |
| 同一内容の再実行 #2 | 7.309 |
| 並列版 Engine-A PF 再実行 | 7.318 |
| GPU Engine-A PF T4 再実行 | 7.332 |

結論: 6.903 はノイジーな PF 系パイプラインからの、運の良い低分散な引き（draw）だった。
最終選択のアンカーとしては依然として価値があるが、再実行して 6.903 を再現できると
期待すべきではない。

6.903 の詳細フロー:

```text
公式 test ファイル
-> rogii-ridge-blend-assets の旧 GBDT/ridge ベース
-> Engine E 水準コンセンサス PF
-> Engine A 事後バンク PF
-> Engine C prefix リプレイ経路ソース
-> Engine D 運動セレクタ
-> poly5 hinge 形状補正
-> LEVEL + 平均除去 SHAPE
-> 最終 TVT
```

旧 GBDT/ridge ベース:

- アセットルート: `/root/rogii/datasets_upload/rogii-ridge-blend-assets`
- 主要ファイル: `ridge_meta.json`, `ridge_lib_kaggle.py`, `rogii_ridge_infer.py`,
  `pf_kernel.py`, `struct_calib.py`, `lgb0.txt`, `lgb1.txt`, `cb0.cbm`
- 内容には PF 経路ソース、beam ソース、NCC/スケールコンセンサスソース、
  地層/F 空間特徴、密/空間補間、トレンド/幾何/進捗、局所 GR 特徴、GR オフセットグリッド等
- 単体の行単位 GBDT 品質が 6.903 の理由ではない。その役割は、PF 水準コンセンサスと
  hinge 形状スタックが補正できる、広いがノイジーな `ridge` / `pred` の基底を提供すること。

Engine E 水準コンセンサス PF:

```text
p0chord =
  chord shrink w=0.10(
    F-rect frac=0.18(
      0.40 * ridge + 0.60 * P0_PF
    )
  )

P0_PF = mean(
  struct_hybrid_revert pf_scale_3,
  struct_hybrid_softobs055 pf_scale_3
)

rate075 =
  0.40 * ridge + 0.60 * rate075 PF ソース

rate075_starttight =
  rate075 系 + よりタイトな start 挙動
```

6.903 の最終・低周波 level:

```text
LEVEL =
  mean(
    pwmean(p0chord),
    pwmean(rate075),
    pwmean(rate075_starttight)
  )
```

これは歴史的ルートで最も重要な部分だった。生の PF 経路単体は強くないが、
加工した井ごとの平均コンセンサスが level 誤差を減らした。
Engine E を生 PF の RMSE で評価するのは誤り。

Engine A 事後バンク PF:

- 元の設定: `n_particles=500`, `n_seeds=128`
- `pf_scale5`, `gate_base`, `blend_base`, `gate_bigru` を生成
- その出力は主に hinge 形状レーンへ流れ、最終 level レーンへは流れない
- Engine-A のシードを 64 に減らすとローカルではほぼ無償に見えたが public LB は悪化。
  よってシード削減は実行時レバーであり、スコア保存が信頼できる変更ではない。

Engine C / Engine D:

- Engine C は `path_best_*` 等の prefix リプレイ/経路特徴を生成
- Engine D は運動セレクタ `moff_selector` を生成
- これらは hinge 用の追加的な形状/経路エビデンス

Poly5 hinge 形状補正:

```text
入力 =
  gate_bigru
  gate_base
  blend_base
  ridge_pp_sg
  pf_scale5
  moff_selector
  path_best_blend
  path_best_struct

SHAPE =
  demean(0.5 * p0chord + 0.5 * hinge)

TVT =
  LEVEL + SHAPE
```

なぜ弱い GBDT ベースでも 6.903 が機能したか:

- level はほぼ Engine E で決まり、生 GBDT では決まらなかった
- shape は平均除去と hinge ブレンドで保護され、局所経路誤差が自由に井全体の
  データム（datum, 基準面）シフトへ変わらなかった
- 複数の PF/ridge/hinge ソースが有用な事後分布的平均を作った
- 元の 6.903 の public スコアはノイジーな推論スタックからの好都合な引きだった公算が高い
  （後のバイト単位近似の再実行が明確に悪化したため）

6.903 系の中核アセット:

| アセットルート | 役割 |
|---|---|
| `/root/rogii/datasets_upload/rogii-ridge-blend-assets` | 旧 GBDT/ridge ベース、PF/beam/NCC 特徴ライブラリ、BiGRU サイドアセット、構造較正、Kaggle 推論ヘルパ |
| `/root/rogii/datasets_upload/rogii-level-shape-hinge-assets` | level コンセンサス + hinge ルート用の凍結 poly5 hinge 形状メタモデル |
| `/root/rogii/datasets_upload/rogii-level-shape-hinge-dropblendpath-assets` | `blend_base` と `path_best_blend` を除いた縮小 hinge アセット |
| `/root/rogii/datasets_upload/rogii-level-shape-nomoff-basis-assets` | `moff_selector` 無しの基底形状ソース |
| `/root/rogii/datasets_upload/rogii-candidate-2dcnn-assets` | 後の GPU/softGR2 派生で使う候補空間 2D-CNN |
| `/root/rogii/datasets_upload/rogii-seggate7158-assets-v001` | rawPFmean/softGR2 分岐で使う保守的セグメントゲート |

6.903 系の重要コードディレクトリ:

```text
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-par-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-s64-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-gpu-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-hingeshape050-gpu-softgr2-stable-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-gpu-softgr2-rawpfmean-v001
/root/rogii/code/kaggle_kernel_rogii-lvlcons-gpu-softgr2-rawpfmean-diversevp-v001
/root/rogii/code/kaggle_kernel_rogii-full249-into-6903-wscan-v001
```

6.903 系の重要ローカル成果物:

```text
/root/rogii/cv/artifacts/runtime_saving_ablation_20260617
/root/rogii/cv/artifacts/gpu_engineA_oof_score
/root/rogii/cv/artifacts/level_shape_hinge_infer_assets
/root/rogii/cv/artifacts/engine_e_rawpf_fusion_experiment_20260706
/root/rogii/cv/artifacts/engine_e_rawpf_ltr_experiment_20260706
/root/rogii/cv/artifacts/rawpfmean_current_hinge_softgr2_base_20260707
/root/rogii/cv/artifacts/full249_replace_6903_ridgebase_scan_20260712
/root/rogii/cv/artifacts/full249_engineA_seed64_scan_20260712
```

6.903 系の主な LB 行:

| 提出の説明 | ローカル CV / 注 | public LB |
|---|---:|---:|
| 元のロック済み提出 | 歴史的アンカー | 6.903 |
| `Original 6.903 resubmit` | 歴史的ルートの再提出 | 7.309 |
| `Parallel engine-A PF` | バイト近似の速度テスト | 7.318 |
| `GPU shell with engine-A CPU-exact NumPy seed bank` | 再現チェック | 7.315 |
| `gpu stable softGR2 v001 localCV 7.96894` | 7.96894 | 7.170 |
| `gpu softGR2 stable + fixed rawPF mean level source; rawPF 0.70 ridge 0.30` | rawPFmean ルート | 7.039 |
| `gpu softGR2 rawPFmean 0.70 ridge0.30 + diverse private-safe VP posterior top60` | CV 7.616985 系統 | 7.090 |
| `seggate7158 strict conservative gate deployable reduced features cv7.158222 ref` | 7.158222 | 7.024 |
| `full249 raw replaces 6.903 GBDT ridgebase wscan CV 7.497052 private-safe` | 7.497052 | 6.860 |

実務的解釈: 6.903 は歴史的に重要な最終選択の参照、および設計アイデア（特に level/shape 分解と
Engine-E コンセンサス）のソースとして保持する。厳密な再実行・シード削減・GPU 書き換えは、
LB が確認しない限りスコア保存とみなさない。

### 2.2 最新のデプロイ可能なローカル CV 勝者: Full249 Anchor + sg/member

本サマリー作成前に提出された最新ルート。

コアフロー:

```text
full249 特徴
-> full249 5fold LGB ベースドリフト
-> full249 ベースをアンカーとした sg_path 候補プール
-> online-common member セレクタ
-> セグメント化 member 事後経路
-> 17 個の sg_path 特徴 + 29 個の member path 特徴
-> 最終 5fold LGB
```

private-safe 方針:

- train アンカーは OOF full249 ベースドリフトを使用
- test アンカーは 5-fold 平均 full249 予測を使用
- 疑似 test 生成は隠れターゲット専用カラムを除去
- strongbase ジェネレータは不使用
- オンラインで隠れ真値は不使用

ローカル 5-fold CV:

| モデル | 特徴数 | RMSE | level | swing |
|---|---:|---:|---:|---:|
| full249 anchor + sg/member | 295 | 7.0167675 | 4.9636874 | 4.9595213 |

fold 内訳:

| fold | RMSE | level | swing |
|---:|---:|---:|---:|
| 1 | 6.216091 | 4.289410 | 4.498971 |
| 2 | 7.010138 | 4.942271 | 4.971519 |
| 3 | 6.648219 | 4.912992 | 4.478988 |
| 4 | 7.218589 | 4.479136 | 5.660861 |
| 5 | 7.880627 | 6.015260 | 5.091261 |

現状の 3 井 test マウントでの Kaggle 実行時間:

| ステージ | 時間 |
|---|---:|
| public/full249 特徴ビルド・フィルタ | 389.40s |
| ベース full249 LGB 予測 | 25.66s |
| 候補プール | 15.45s |
| クラスタセレクタ | 2.97s |
| member セレクタ | 0.09s |
| member 経路 | 1.98s |
| sg/member path 特徴 合計 | 20.88s |
| 最終 LGB 予測・書出 | 8.60s |
| カーネル総経過 | 447.33s |

Kaggle 提出:

- カーネル: `yiyu0716/rogii-full249-anchor-sgmember-submission-v001`
- バージョン: `1`
- メッセージ: `full249 anchor sg/member no strongbase CV7.016768 runtime 447s private-safe`
- 最終確認時ステータス: `PENDING`
- LB スコア: 本ドキュメントでは未記録

解釈: 旧 strongbase のタイムアウトを回避しつつ、現状で最良のデプロイ可能なローカル CV ルート。
旧ローカル strongbase/member の CV より明確に弱いが、現実的な推論時間プロファイルを持つ。

### 2.3 ローカル CV は強いが実行時ブロック: Strongbase + sg/member

member 事後経路のアイデアは旧 strongbase セマンティクスをアンカーにしたときが最強だが、
そのルートは Kaggle スコアリングには重すぎる。

関連ローカル CV:

| ルート | RMSE | level | swing | デプロイ可否 |
|---|---:|---:|---:|---|
| full249 + sg_path | 6.770537 | 4.919156 | 4.652104 | 旧 sgpath セマンティクス |
| 旧 member path サイドカー | 6.666485 | 4.818296 | 4.607173 | ローカルサイドカー、直接オンライン化不可 |
| online-common member path | 6.699169 | 4.860646 | 4.610096 | 意味的にはデプロイ可だが strongbase 実行時ブロック |

P100 / 現状の可視 3 井マウントでの実行時診断:

| ステージ | 時間 |
|---|---:|
| full249 特徴ビルド | 291.18s |
| strong_base_visible | 451.19s |
| sg/member path 特徴 | 16.37s |
| 最終 5fold LGB | 9.84s |
| 合計 | 771.97s |

要点: member 経路生成はボトルネックではない。ボトルネックは、単にアンカーを供給するためだけに
旧 full rawPFmean/hinge/level-consensus strongbase を再計算していること。
また Engine-A GPU PF は Kaggle P100 で numpy にフォールバックしたため、
`enable_gpu=true` はこのルートを救わなかった。

### 2.4 Full249 系ベースライン

`full249` が主要なデプロイ可能テーブルベースラインになった。

| モデル | RMSE | level | swing | 注 |
|---|---:|---:|---:|---|
| full249 raw 5fold LGB | 7.876972 | 5.834091 | 5.292451 | 凍結 full249 再現特徴セット |
| full249 LOWO | 7.984612 | 5.957153 | 5.316613 | leave-one-well-out, n_estimators=150 |
| full249 positive ridge stack | 7.866584 | 5.824493 | 5.287573 | 小さいが本物のゲイン |
| publicPF strongbase-lite | 7.842862 | 5.798813 | 5.280553 | 既存 publicPF カラムからの弱い補正 |
| full249 + U-space deg4 projection blend0.50 | 7.808350 | ここでは未記録 | ここでは未記録 | LB 7.044 |
| heatmap-gated HMM + U-space deg4 | 7.762549 | 5.799807 | 5.159399 | 最終確認時 LB pending |
| full249 + UPF-level features | 7.574874 | 5.483799 | 5.225578 | +10 PF-level 特徴 |
| full249 + UPF-level + sg_path | 7.497241 | 5.408573 | 5.191916 | 249+10+17 特徴 |
| full249 replacing 6.903 GBDT/ridgebase scan | 7.497052 | 5.610368 | 4.972882 | スキャンした最良ブレンド |
| Engine-A s64 hinge variant with full249 base | 7.474946 | 5.608610 | 4.941489 | ローカルスキャン、LB リスク未解決 |
| full249 anchor + sg/member | 7.016768 | 4.963687 | 4.959521 | 最新デプロイ可能ローカル CV 勝者 |

直近完了の Kaggle 提出 LB スナップショット:

| 提出メッセージ | ステータス | LB |
|---|---|---:|
| `full249_stack + U-space deg4 projection blend0.50 CV7.808350 private-safe` | COMPLETE | 7.044 |
| `scheme2 full249 conservative gate CV7.570920 private-safe` | COMPLETE | 6.858 |
| `scheme1 full249 posterior anchor top4 all_soft CV7.248696 private-safe` | COMPLETE | 6.990 |
| `private-safe UPF-anchor UPF candidates top4 all_soft CV7.17337` | COMPLETE | 7.255 |
| `private-safe full249-anchor UPF candidates top4 all_soft CV7.21697` | COMPLETE | 7.373 |
| `full249 baseline_d_v1 single residual CV 7.910803` | COMPLETE | 7.011 |

これは繰り返し現れるパターンを裏付ける: 難しい井を狙ったローカル CV 改善は、必ずしも public LB を
動かさない。そして public LB は最良の local OOF ではない経路を報いることがある。

### 2.5 Full249 の実装詳細

`full249` は現状のデプロイ可能なテーブルベースライン。ノートブック内の手書きの単一特徴リストではなく、
パッケージ化された特徴生成パイプライン + 5 個の LightGBM booster である。

アセット:

```text
/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets
```

Kaggle データセット ID:

```text
yiyu0716/rogii-public-train19-lgb5fold-assets
```

主要コードパス:

| 部分 | パス / 関数 |
|---|---|
| ソース特徴ビルダ | `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets/public_xgb_train19_source.py` |
| train ラッパ | `/root/rogii/cv/public_train19_lgb5fold_repro.py` |
| 井ごとの特徴ビルド | `build_well()` 631 行付近 |
| 面/空間特徴 | `SurfaceImputer`, `build_surface_feats()` 852-990 行付近 |
| 軌道メタデータ | `build_feats_meta()` 1011 行付近 |
| dip 場特徴 | `DipField`, `build_feats_dip()` 1131-1278 行付近 |
| 尤度/物理 PF | `genphys_one()` 1679 行付近 |
| モード信頼度特徴 | `_add_modeconf_features()` 1962 行付近 |
| 最終特徴組立 | `add_phys_feats()`, `_build_full()` 2059・2119 行付近 |
| 推論/後処理フック | `_apply_pp()` 2143 行付近 |

学習ターゲット:

```text
target drift = 真の隠れ TVT - 最後に既知の TVT
prediction TVT = last_tvt + mean(5 fold 分の drift 予測)
```

入力セマンティクス:

- ターゲット井ごとに、ビルダは `horizontal_well.csv` と `typewell.csv` を読む。
- `TVT_input` が存在する行は既知の heel（ヒール）/ 可視 prefix。
- `TVT_input` が欠損している行は予測行。
- 隠れ行の `GR`、`MD/X/Y/Z` 等の軌道カラム、利用可能な地層/接触カラムは、コードコンペの
  test ファイルに存在するためオンライン入力として扱う。
- 隠れ真値 `TVT` はオンライン入力にならない。学習では drift ターゲットと OOF 検証指標の
  定義にのみ使う。
- Typewell の `TVT/GR/Geology` は GR マッチング、モード生成、地層順序診断のための
  参照曲線/系列として使う。

5 fold は井でグループ化。ローカル行列は 773 train 井にわたる 3,783,989 行。モデルは行単位の
drift 回帰として学習されるが、多くの特徴は井ごとの定数を各隠れ行に反復したものなので、
モデルは局所的な行状態と井全体の文脈の両方を見る。

アセットマニフェストの LightGBM パラメータ:

```text
learning_rate=0.02
n_estimators=8000
num_leaves=127
min_child_samples=80
subsample=0.8
colsample_bytree=0.6
reg_alpha=1.0
reg_lambda=10.0
max_bin=256
random_state=43
n_jobs=-1
```

マニフェストに記録された特徴生成フラグ:

```text
LIKPF_MSEED=8
PMF=1
MODESK=1
NMODES=3
MODECONF=1
PNS=48
PNP=400

MULTISCALE=0
POSTERIOR=0
DIPFUSE=0
TRAJ=0
LINMDZ=0
GRFEATS2=0
RATEFEAT=0
SELFCORR=0
```

これが重要な理由: "full249" は特定の凍結レシピである。後続実験は
`public_xgb_train19_source.py` 内のオプション物理/軌道モジュールがすべて有効だったと
仮定してはならない。

特徴ビルド手順:

1. `build_well()` が 1 井分の行単位隠れ行列を作る: 最後に既知の TVT アンカー、MD/Z/XY 進捗、
   掘削トレンド傾き、線形外挿、生/平滑 GR、GR-vs-typewell 残差、PF-ANCC/PF-Z、beam 経路、
   NCC/自己相関、固定 TVT オフセット GR スキャン。
2. `SurfaceImputer` と `build_surface_feats()` が、train 井の空間近傍とターゲット井の可視較正を
   用いて密な空間/地層面特徴を追加。
3. `build_feats_meta()` が軌道メタデータ（傾斜プロキシ、方位角の sin/cos、tortuosity、総 MD、
   既知区間の傾き）を追加。
4. `DipField` と `build_feats_dip()` が地域/局所の dip 場推定と、ターゲット軌道との整合を追加。
5. `genphys_one()` が有効化された軽量な尤度 PF/物理特徴（較正/非較正投影、シード分散、
   有効サンプルサイズ、対数尤度、粗さ）を追加。
6. `_add_modeconf_features()` がマルチモード候補を `mk3_*` ブロックに圧縮:
   上位 3 経路/重み、gap、spread、GR マージン、PMF/PF/beam/hybrid/較正 PF/非較正 PF に対する
   最近傍ソースの不一致。
7. `_build_full()` が全ブロックを統合し、249 個の凍結特徴カラムをフィルタし、キャッシュされた
   train/test 行列を書出/使用。

249 特徴の内訳:

| ファミリ | 数 | 例 | エビデンスの役割 |
|---|---:|---|---|
| anchor/trend/context | 16 | `last_tvt`, `md_since`, `dz`, `dxy`, `frac`, `slp_*`, `ext_*`, `known_len`, `eval_len` | 掘削トレンドと行位置のベースライン文脈 |
| GR basic | 5 | `gr`, `gr_m21`, `gr_vs_tw_last`, `gr_na_frac`, `tw_gr_mean` | 生ガンマ線状態と typewell 振幅文脈 |
| PF ANCC/Z | 25 | `pf_ancc_d`, `pf_z_d`, `pf_vs_z`, `tdpf*`, `tdpf_gr_*` | PF 型 TVT 提案とオフセット窓 GR エビデンス |
| beam candidates | 29 | `beam_*_d`, `beam_mean_d`, `beam_med_d`, `tdbc*`, `tdbc_gr_*` | beam 探索 GR/経路提案と GR スコア窓 |
| NCC/self-correlation | 29 | `sc8_d`, `sc15_d`, `sc25_d`, `sc_ens_d`, `tdsc*`, `tdsc_gr_*` | 複数窓の typewell/自己 GR 整合 |
| anchor-offset GR scan | 11 | `tda-80` 〜 `tda80` | 固定 TVT オフセット仮説下の GR 残差 |
| formation columns | 27 | `tvtF_*_d`, `tvtFw_*_d`, `tvtF50_*_d`, `frm_rmse_*`, `form_*` | 地層/接触由来の TVT 候補と spread |
| dense/spatial | 8 | `spatial_knn_dist`, `dense_std`, `tvt_dense_d`, `dense_rmse`, `spatial_vs_dense` | train 井空間補間と品質 |
| PMF | 1 | `pmf_fwd_d` | forward 物理/PMF 経路ソース |
| surface prior | 14 | `srf_self_d`, `srf_nbrcal_d`, `srf_slope_x`, `srf_slope_y`, `srf_bias` | 面/接触事前と近傍較正 |
| trajectory meta | 13 | `m_incl`, `m_az_*`, `m_tort100`, `m_updip_proj`, `m_slope_tvt` | 坑井幾何と軌道文脈 |
| dip field | 9 | `dipint_d`, `dipcal_d`, `dip_along`, `dip_mag`, `dip_align` | 地域 dip/場補間 |
| likelihood PF / physical | 10 | `cal_proj_d`, `noc_proj_d`, `cal_raw_d`, `noc_raw_d`, `seed_std`, `eff`, `loglik`, `rough` | 軽量 PF 尤度と較正/非較正投影 |
| mode candidates | 52 | `mk3_0_d/w`, `mk3_1_d/w`, `mk3_2_d/w`, `mk3_gap*`, `mk3_*_nearest_abs` | 上位 3 モード仮説、重み、マージン、他ソースとの不一致 |

したがって full249 は「広いエビデンス表」として理解すべき:

```text
既知 heel アンカー / 掘削トレンド
+ GR 振幅と typewell マッチング
+ PF/beam/NCC 提案経路
+ 地層/接触と空間面ヒント
+ 軌道/dip 文脈
+ 軽量尤度 PF と上位モード不確実性
-> 5fold LGB が隠れ drift を予測
```

主な強みはデプロイ可能性と特徴多様性。主な弱みはアーキテクチャ: 最終予測は依然として
点単位 GBDT drift 回帰である。GBDT は level/shape ヒントを消費できるが、状態空間経路を
強制せず、前の予測行を記憶せず、物理的に不正な候補遷移をハードマスクしない。

重要な full249 CV:

| fold | RMSE | level | swing |
|---:|---:|---:|---:|
| 1 | 7.086541 | 5.066018 | 4.955252 |
| 2 | 7.906613 | 5.781657 | 5.393235 |
| 3 | 7.616045 | 5.686316 | 5.066552 |
| 4 | 8.328461 | 5.963891 | 5.813370 |
| 5 | 8.375435 | 6.571147 | 5.193066 |
| OOF | 7.876982 | 5.833680 | 5.292918 |

full249 raw drift 提出は整合監査で public LB 約 `7.093`。6.903 系フロー内の旧 6.903 GBDT/ridgebase を
full249 に差し替えると public LB `6.860`。これは、単体 CV がゴールド級でなくても full249 が旧 GBDT ベースより
良いアンカーであることの最強の証拠。

### 2.6 Full249 Anchor + sg/member の実装詳細

有用な候補/member 事後アイデアを保持しつつ、旧 strongbase の実行時ボトルネックを除くために
作られたルート。

学習スクリプト:

```text
/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py
```

最終アセット:

```text
/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001
```

Kaggle データセット ID:

```text
yiyu0716/rogii-full249-anchor-sgmember-assets-v001
```

高レベルフロー:

```text
full249 特徴
-> full249 5fold LGB ベースドリフト
-> ベースドリフトをアンカー TVT 経路として使用
-> アンカー周りに sg_path 候補プールを生成
-> 候補を datum/モードでクラスタリング
-> online sg セレクタでクラスタをスコアリング
-> online-common member LGB で候補メンバをスコアリング
-> 上位候補経路上のセグメント化事後
-> sg_path と member_path のサイドカー特徴を作成
-> 249 + 17 + 29 = 295 特徴で最終 5fold LGB を学習
```

コードマップ:

| ステージ | ファイル / 関数 |
|---|---|
| full249 行列と OOF アンカーの読込 | `public_train19_sgpath_member_full249_anchor.py::load_matrix()` |
| サイドカーのビルド/読込 | `public_train19_sgpath_member_full249_anchor.py::build_or_load_sidecars()` |
| 井ごとの候補プール | `sg_path_online_lib.py::build_candidate_pool()` |
| 候補ファミリ構築 | `live_v2_candidate_generator.py::candidate_records_for_well()` |
| 区分 U 候補 | `live_v2_candidate_generator.py::_piecewise_candidates()` |
| level グリッド候補 | `live_v2_candidate_generator.py::_level_grid_candidates()` |
| prefix U-rate 候補 | `live_v2_candidate_generator.py::_prefix_u_rate_candidates()` |
| 地層接触候補 | `live_v2_candidate_generator.py::_formation_contact_candidates()` |
| self-GR 候補 | `live_v2_candidate_generator.py::_selfgr_candidates()` |
| クラスタ表とセレクタ | `sg_path_online_lib.py::build_cluster_table()`, `score_clusters_with_selector()` |
| セグメント化事後 | `sg_path_online_lib.py::segmented_posterior_path()` |
| member セレクタと経路 | `member_path_online_lib.py::score_member_candidates()`, `_member_paths_from_scored()` |
| 最終 LGB 学習 | `public_train19_lgb5fold_repro.py::train_lgb_5fold()` |

このルートは意図的に旧 `strong_base_d` ジェネレータを呼ばない。学習では `public_lgb_base_d` は
次の OOF full249 drift:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full_lgb5fold/oof.npy
```

test 時、同カラムは 5 個の full249 fold モデルの平均予測。この「train は OOF / test は 5fold 平均」の
区別が private-safe アンカー規則の核心。

スクリプトは `ensure_pseudo_root()` で学習用の疑似 test ルートを構築する。これにより
オンライン候補ジェネレータが各 train 井を Kaggle test と同じファイルレイアウトで読めるようになり、
かつ隠れターゲット専用フィールドを除去する。メタデータに記録された方針:

```text
疑似 test は隠れターゲット専用カラムを除去する。アンカーは train には OOF、
test には 5fold 平均 full249 予測でなければならない。
```

full249 アンカー周りに生成される候補ファミリ:

| ファミリ | 実装 | full249 に足すもの |
|---|---|---|
| `anchor` | U/TVT 文脈での正確な full249 アンカー経路 | 無移動ベースライン候補 |
| `piecewise_u` | `U = TVT + Z`、最大 12 疎ノット、端点オフセット `-24..24`、傾きオフセット `-0.012/0/0.012`、曲率 `-10/0/10` | 行単位ノイズでなく低次物理経路摂動 |
| `level_grid` | アンカーからの定数/ランプオフセット `±6/12/18/24/36 ft` | 明示的な datum/モード代替 |
| `prefix_u_rate` | 既知 heel `U` レートを窓 32/64/128/256/512/all から外挿、レートオフセットと任意のアンカー形状ブレンド | 可視掘削区間からの持続性事前 |
| `formation_contact` | 地層 top/接触カラムまたは train 空間面事前を使用、既知 heel 接触定数/typewell 地質で較正、アンカー形状変種も作成 | 層序面候補経路 |
| `selfgr` | 隠れ GR 窓を近傍 TVT 帯内の既知 GR モチーフにマッチ、直接版とアンカー level 版 | 大域 typewell MAP に依存しない井内モチーフ転写 |

各候補経路について、ジェネレータは既知 heel の GR アフィン変換をフィット:

```text
observed_GR ~= slope * typewell_GR(candidate_TVT) + intercept
```

その後、隠れ GR の Huber 損失と相関を評価。候補固有の prefix/経路エビデンスも追加:

- 窓 16/32/64 での TVT start-gap、rate-gap、kink コスト
- 窓 16/32/64 での `F = TVT + Z` の start-gap、rate-gap、kink コスト
- 最後の既知点からの地層/コアコードジャンプ
- 早期候補の地層変化・step-down 診断
- 地層境界への候補距離
- これらのコストの相対パーセンタイル・robust-z 版
- 候補比較のための map-diff・anchor-diff 版

候補集合はその後、多様な top-60 に絞られる: GR スコア上位、ファミリごとの割当、level-delta ビン。
これで候補プールが単一の GR/PF モードに偏るのを防ぐ。

クラスタセレクタ:

```text
候補
-> 約 8 ft の gap で mean_level_delta によりクラスタリング
-> クラスタ/ファミリ/prefix 特徴を集約
-> sg_selector joblib/LGB アンサンブルでスコアリング
-> クラスタごとの tab_score
```

重要な実装詳細: オンラインクラスタ集約は、同じエビデンスを別名で再利用するのを避けようとする。
`sg_path_online_lib.py` では、集約カラムは `target/truth/oracle` や、`gr`/`pf`/`ncc`/`score`/`rmse` 等の
同一エビデンス名、直接の `formation_contact` ラベルを避けるようフィルタされる。したがって
セレクタは、より richな候補表に過学習した旧ローカル実験より、online-common/private-safe セレクタに近い。

member セレクタ:

```text
クラスタ化候補
+ クラスタ tab_score
+ prefix 連続性コスト
+ ファミリ指標
+ cluster rank / n_clusters
-> member_selector_online_common_lgb.txt
-> member_tab_score
```

member セレクタアセットは 118 特徴を使う。特徴リストには候補 rank/事後/mean-level-delta、
prefix TVT/F 連続性、相対/z 化 prefix コスト、mapdiff/anchordiff コスト、ファミリフラグ、
`tab_score`、`cluster_rank_by_tab`、`n_clusters` が含まれる。

セグメント化事後:

各井で、ルートは上位 24 候補を保持し、64 行セグメント上で forward-backward 事後を実行:

```text
emission = 0.15 * robust_z(candidate_score) - 0.4 * geology_order_cost
transition = 連続性ペナルティ + 0.35 * セグメント平均ジャンプペナルティ
transition_sigma = 2.0
jump_sigma = 18.0
temperature = 1.0
```

事後はハード MAP でなく加重平均経路を返す。これは意図的: 多くの井で、top-1 ハード選択が
ヘッジより悪くなるエイリアスモードが存在するため。

経路はアンカーを自由に置換できない。制限付きのランプ移動へ変換される:

```text
final_proposal = base + 0.64 * clip(posterior_path - base, -12, +12) * ramp
```

ramp は heel 近くで小さく、坑井を下るにつれ大きくなり、既知区間との連続性を保つ。

ルートは 17 個の `sg_*` 特徴を作る:

```text
sg_base_d
sg_prop_d
sg_move_d
sg_abs_move_d
sg_move_x_frac
sg_abs_move_x_frac
sg_abs_move_x_mdsqrt
sg_prop_minus_ext50 / ext200 / extall
sg_prop_minus_pf_ancc / beam_mean / sc_ens / cal_proj / noc_proj
sg_candidate_disagree_std
sg_candidate_disagree_range
```

さらに 29 個の `memb_*` 特徴を作る:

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
memb_best_minus_ext50 / ext200 / pf_ancc / beam_mean / sc_ens / cal_proj / noc_proj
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

`mtw*` 経路は `member_tab_score` の重みを変えたセグメント化事後経路: `0`, `0.25`, `0.5`, `1`, `2`, `4`。
`memb_prop_best_d` は最も member 加重の経路（`mtw4`）を使い、`memb_prop_mean_d/std/range` は
6 個の member 重み設定間の不一致を要約する。

最終 ModelB:

```text
249 full249 特徴
+ 17 sg_path 特徴
+ 29 member_path 特徴
= 295 特徴
-> 最終 5fold LGB drift モデル
-> TVT = last_tvt + 予測 drift
```

最終 LGB は事後経路をエビデンスとして消費する。事後経路それ自体は最終提出にはならない。
これは重要: 候補セレクタが経路を直接上書きしたときに見られた破滅的挙動をこのルートは回避する。

full249-anchor sg/member ローカル CV:

| fold | RMSE | level | swing |
|---:|---:|---:|---:|
| 1 | 6.216091 | 4.289410 | 4.498971 |
| 2 | 7.010138 | 4.942271 | 4.971519 |
| 3 | 6.648219 | 4.912992 | 4.478988 |
| 4 | 7.218589 | 4.479136 | 5.660861 |
| 5 | 7.880627 | 6.015260 | 5.091261 |
| OOF | 7.016768 | 4.963687 | 4.959521 |

学習メタデータ:

```text
elapsed_seconds = 2885.10
lgb_jobs = 96
sg_workers = 64
```

Kaggle 可視 3 井実行時間:

```text
full249_feature_build_and_filter = 389.40s
base_full249_lgb_predict        = 25.66s
candidate_pool                  = 15.45s
cluster_selector                = 2.97s
member_selector                 = 0.09s
sg/member path 特徴               = 20.88s
final_lgb_predict_and_write      = 8.60s
total                            = 447.33s
```

実行時解釈: full249 特徴生成が今やボトルネック。アンカーと full249 特徴さえあれば
候補/member 経路生成は軽量。

### 2.7 重要アセットインデックス

現状から継続するのに最も重要なアセット:

| アセットルート | 特徴数 | ローカル CV / 役割 |
|---|---:|---|
| `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001` | 295 | CV `7.016768`; full249 anchor + sg/member、strongbase 無し |
| `/root/rogii/datasets_upload/rogii-public-train19-lgb5fold-assets` | 249 | CV `7.876982`; 凍結 full249 raw drift LGB 5fold |
| `/root/rogii/datasets_upload/rogii-online-common-memberpath-assets-v001` | 295 | CV `6.699169`; 旧 strongbase セマンティクス + online-common member path アセット |
| `/root/rogii/datasets_upload/rogii-public-train19-sgpath-lgb5fold-assets` | 266 | CV `6.770537`; full249 + online sg_path、ローカル強いが LB 悪い |
| `/root/rogii/datasets_upload/rogii-public-train19-sgpath-cheapbase-v002-assets` | 266 | CV `7.670771`; より安いアンカー -> sg_path -> ModelB |
| `/root/rogii/datasets_upload/rogii-upflevel-sgpath-modelb-assets-v001` | 276 | CV `7.497241`; full249 + UPF-level + sg_path |
| `/root/rogii/datasets_upload/rogii-full249-upflevel-lgb5fold-assets-v001` | 259 | full249 + 10 UPF-level サイドカー |
| `/root/rogii/datasets_upload/rogii-full249-ridgestack-v001-assets` | 249 | CV `7.866584`; positive component ridge stack |
| `/root/rogii/datasets_upload/rogii-full249-baseline-residual-single-v001-assets` | 278 | CV `7.910803`; residual-baseline 実験 |

### 2.8 LB 提出: Scheme2 Full249 保守的ゲート

提出の識別情報:

| 項目 | 値 |
|---|---|
| message | `scheme2 full249 conservative gate CV7.570920 private-safe` |
| Kaggle ref | `54670586` |
| submission time UTC | `2026-07-14 03:24:49.500` |
| local semantic CV | `7.570920` |
| public LB | `6.858` |
| status | `COMPLETE` |
| kernel path | `/root/rogii/code/kaggle_kernel_rogii-full249-conservative-gate-v001` |
| summary file | `/root/rogii/code/kaggle_kernel_rogii-full249-conservative-gate-v001/submission_summary.json` |

これは 7/14 監査における full249 系統で最良の public LB 行で、public LB `6.860` の
`full249 raw replaces 6.903 GBDT ridgebase wscan CV7.497052` をわずかに上回る。

高レベルフロー:

```text
公式 test ファイル
-> full249 の 249 特徴をオンライン構築
-> full249 5fold LGB がベースドリフトを予測
-> オンライン UPF-level サイドカー: 4 つの U 空間 PF ファミリからの 10 特徴
-> full249+UPF 5fold LGB が UPF-level 候補を予測
-> full249_upf_base_d をアンカーとした sg_path 提案
-> UPF+sg_path ModelB が別候補を予測
-> 保守的候補ゲートが 4 候補経路を比較
-> 別候補が強く勝たない限り full249 アンカーを出力
```

4 候補経路:

| 候補 | ソース | 役割 |
|---|---|---|
| `full249` | 生 full249 5fold LGB ベースドリフト | 保守的アンカー兼フォールバック |
| `upf_level` | full249 + 10 UPF-level LGB 出力 | PF-level 情報付きテーブル経路 |
| `sg_prop` | `full249_upf_base_d` をアンカーとした sg_path 提案 | 候補経路/提案分岐 |
| `upf_sg_modelb` | full249 + UPF-level + sg_path ModelB | より強い候補消費分岐 |

UPF-level サイドカー:

```text
upf_path_d
upf_level_d
upf_level_vs_full249_base
upf_level_vs_pf_ancc
upf_mode_std
upf_mode_range
upf_entropy
upf_top_prob
upf_top2_gap_ft
upf_neartie_10_25
```

オンラインで使う UPF ファミリ:

| ファミリ | 粒子 | シード | 事前 | tau | obs power | 注 |
|---|---:|---:|---:|---:|---:|---|
| `struct` | 120 | 16 | 1/6 | 3.0 | 1.00 | 構造 PF |
| `softobs` | 300 | 32 | 1/6 | 3.0 | 0.55 | よりソフトな GR 観測 |
| `rate075` | 120 | 16 | 1/3 | 8.0 | 0.60 | レートノイズ低減ファミリ |
| `starttight` | 120 | 16 | 1/3 | 8.0 | 0.60 | よりタイトな初期セグメント/start 事前 |

UPF サイドカーは level 指向。多数の PF シード経路を、経路、level、full249/PF-ANCC との衝突項、
モード spread/range/entropy、上位モード確率、10-25 ft 離れたモードの near-tie 検出器へ圧縮する。

保守的ゲートのスコアリング:

各井・各候補について、カーネルは 3 つの private-safe コストを計算:

```text
traj_cost:
  セグメントレベルの経路レート持続性と、掘削 dz/md との一貫性

gr_cost:
  既知 heel アフィン較正後の typewell GR に対する隠れ GR ミスマッチ

support_cost:
  他エビデンスファミリの候補までの距離
```

コストは robust-z 正規化され、次のように結合:

```text
score = 0.5 * traj_cost_z + 1.0 * gr_cost_z + 0.2 * support_cost_z
```

低いスコアほど良い。ゲートは `full249` アンカーから始まる。以下の保守条件が全て満たされた
ときだけ full249 から逸脱する:

```text
top_candidate != full249
margin_vs_full249 >= 0.75
top_gap >= 0.05
wins_against_full249 >= 1 （traj/gr/support コストのうち）
```

ゲートが発火した場合:

```text
move = 0.70 * clip(chosen_candidate - full249, -6 ft, +6 ft)
final_drift = full249 + move
```

ゲートが発火しない場合:

```text
final_drift = full249
```

カーネルに記録された private-safe 宣言:

```text
オンラインは、公式 test の水平/typewell 可視カラム、隠れ GR、既知 TVT_input heel 較正、
事前学習済み OOF 学習モデルアセットのみを使い、隠れターゲットは使わない。
```

なぜ scheme2 が重要だったか:

- 候補 MAP でアンカーをハード上書きしなかった。
- full249 をデフォルトとし、候補に自己証明を要求した。
- ゲートで 3 種のエビデンス（軌道物理、既知 heel GR 較正、候補間サポート）を使った。
- public-LB 整合的だった: ローカル CV `7.570920` は最良ローカル CV ではないが、
  public LB `6.858` は full249 系統で最良級の提出だった。

既知の限界:

このゲートは依然として主に保守的オーバーレイ。候補選択問題を完全には解かず、多くの悪い候補移動を
防ぎ、小さく制限された改善だけを許す。だからローカル CV は full249-anchor sg/member ほど低くないが、
public LB はより整合していた。

### 2.9 Full249 候補相関監査

ソースドキュメント:

```text
/root/rogii/documentation_package_20260714/FULL249_CANDIDATE_CORRELATION_20260714.md
```

ソース成果物ルート:

```text
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/semantic_candidate_posterior_v1/full249_candidate_spearman_20260714
/root/rogii/cv/artifacts/stride_full249_correlation_audit
/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/candidate_space_cnn_v1/corr_1d_raw_posterior_vs_full249_20260714
```

主結論: 多くの「異なる」候補は依然として full249 と高相関。難しい井を動かしてローカル CV を
改善しうるが、真に新しいエビデンスとして扱えるほど独立ではない。

full249 vs 意味的候補経路、行レベル:

| 候補 | ファミリ | 行 Spearman vs full249 | 行 Pearson vs full249 | mean abs delta ft |
|---|---|---:|---:|---:|
| `full249` | GBDT | 1.000000 | 1.000000 | 0.000000 |
| `sg_prop` | sg_path | 0.916881 | 0.940783 | 3.463015 |
| `upf_sg_modelb` | GBDT + PF + sg_path | 0.952915 | 0.963111 | 2.479911 |
| `upf_level` | PF-level | 0.975935 | 0.981263 | 1.676927 |

full249 vs 意味的候補経路、井平均 level:

| 候補 | 井平均 Spearman vs full249 | 井平均 Pearson vs full249 | 井平均 abs delta ft |
|---|---:|---:|---:|
| `full249` | 1.000000 | 1.000000 | 0.000000 |
| `sg_prop` | 0.920575 | 0.946163 | 2.919407 |
| `upf_sg_modelb` | 0.958758 | 0.970845 | 1.907748 |
| `upf_level` | 0.981704 | 0.986841 | 1.188665 |

意味的候補間のペアワイズ行 Spearman:

| ペア | Spearman |
|---|---:|
| `full249` vs `sg_prop` | 0.916881 |
| `full249` vs `upf_sg_modelb` | 0.952915 |
| `full249` vs `upf_level` | 0.975935 |
| `sg_prop` vs `upf_sg_modelb` | 0.974074 |
| `sg_prop` vs `upf_level` | 0.936268 |
| `upf_sg_modelb` vs `upf_level` | 0.973595 |

より広い代替手法の相関スナップショット:

| 手法 | pred Spearman vs full249 | RMSE | level | swing | 解釈 |
|---|---:|---:|---:|---:|---|
| `sgpath_member_posterior` | 0.918741 | 6.699169 | 4.860646 | 4.610096 | 最強のローカル代替、それでも中程度に相関 |
| `full249_upf_sg_path` | 0.952915 | 7.497243 | 5.408573 | 5.191916 | 有用だが full249 に近い |
| `full249_into6903_raw` | 0.975409 | 7.497052 | 5.610368 | 4.972882 | 非常に相関、6.903 構造経由で機能 |
| `full249_upf_level10` | 0.975935 | 7.574491 | 5.483704 | 5.225122 | level ゲインだが full249 に非常に近い |
| `sgpath_cheapbase_v002` | 0.964762 | 7.670774 | 5.633151 | 5.206571 | 安いが十分に独立でない |
| `full249_ridgestack` | 0.999426 | 7.866584 | 5.824493 | 5.287573 | full249 とほぼ同一 |
| `level_shape_hybrid_top200` | 0.999522 | 7.870237 | 5.834091 | 5.282424 | 新しい予測空間がほぼ無い |
| `1D-CNN raw posterior` | 0.941750 row Spearman | 7.880435 | 未掲載 | 未掲載 | 弱く異なる、full249 より強くない |

解釈:

- `sg_prop` と `sgpath_member_posterior` が、有用な full249 隣接分岐の中で最も意味的に異なる。
- `upf_level`, `full249_into6903_raw`, ridge-stack 変種は有用なエンジニアリング分岐だが、
  予測空間では full249 に非常に近い。
- 新ルートは CV だけで判断すべきでない。full249 に対する予測相関と誤差相関もチェックすべき。
  さもないと局所的に難しい井だけを直す、別の full249 型補正になりうる。
- これは現状のプロジェクト原則を支持する: 同じ経路の別の GR/PF/GBDT エコーではなく、
  より難しく独立な候補固有エビデンスを探すこと。

## 3. 有効だった手法

### Engine E 水準コンセンサス PF

生 PF ソースは単体では平凡に見えるが、加工した井ごとの level コンセンサスは有用。

生 Engine-E ソース診断:

| ソース | RMSE | level | swing |
|---|---:|---:|---:|
| P0PF `struct_hybrid_revert:pf_scale_3` | 10.5696 | 7.9327 | 6.9848 |
| softobs055 `pf_scale_3` | 10.1981 | 7.5162 | 6.8927 |
| rate075 `pf_scale_8` | 9.5701 | 7.0894 | 6.4287 |
| rate075_starttight `pf_scale_8` | 9.0998 | 6.5759 | 6.2899 |

加工後の事実:

| 対象 | RMSE | level | swing |
|---|---:|---:|---:|
| Engine E `p0_chord` 単一ソース | 8.2638 | 6.3659 | 5.2693 |
| Engine E `LEVEL + p0 demean shape` | 8.1462 | 6.2125 | 5.2693 |
| strict 6.903 OOF アンカー | 8.0364 | 6.2125 | 5.0979 |

要点: Engine E を生 PF RMSE で判断しない。その価値はソース多様性、ridge ブレンド、
F-rect/chord 加工、井ごとの平均コンセンサスから来る。

### UPF/PF-Level のテーブルサイドカー化

キャッシュ済み UPF-level 実験は 4 つの PF ファミリを 10 個の level 側特徴へ圧縮:

```text
upf_path_d
upf_level_d
upf_level_vs_full249_base
upf_level_vs_pf_ancc
upf_mode_std
upf_mode_range
upf_entropy
upf_top_prob
upf_top2_gap_ft
upf_neartie_10_25
```

結果:

```text
full249 5fold:              7.876972 / level 5.834091 / swing 5.292451
full249 + UPF-level gap6:   7.574874 / level 5.483799 / swing 5.225578
delta:                     -0.302097 / level -0.350292 / swing -0.066873
```

これは full249 側で最も明確なゲインの一つ。主に level/衝突エビデンスとして機能し、
形状モデルとしてではない。

### sg_path の特徴ジェネレータ化

`sg_path` は、ハードな最終上書きでなく、提案/エビデンス特徴ブロックとして扱うと有用。

候補ファミリ:

```text
anchor
piecewise_u
prefix_u_rate
level_grid
selfgr
formation_contact
```

最良のデプロイ安全な `full249 + UPF-level + sg_path` 結果:

```text
full249 + UPF-level:            7.574492 / level 5.483703 / swing 5.225122
full249 + UPF-level + sg_path:  7.497241 / level 5.408573 / swing 5.191916
delta:                         -0.077251 / level -0.075130 / swing -0.033206
```

### Member 事後経路特徴

member 事後は候補生成後に有用だが、経路を直接置換するのでなく、LGB が行単位経路特徴として
消費すべき。

最良の旧ローカルサイドカー:

```text
full249 + sg_path:                         6.770537
+ member_lgb 事後経路特徴:                  6.666485
```

online-common 版:

```text
online-common member セレクタ経路:          6.699169
```

重要な観察: 旧 137 特徴 member セレクタは、セレクタ品質をほぼ失わずに 118 個の online-common
特徴へ圧縮できた。これはデプロイ可能性のブロッカーを解いたが、旧 strongbase アンカーは
依然として実行時をブロックした。

### U 空間 deg4 投影と制限付き HMM

U 空間の意味:

```text
F = TVT + Z
TVT = F - Z
```

有用な物理ラッパは、`F(MD)` で滑らかな低次経路をフィットし、モデル経路とブレンドで戻すこと。

最良の HMM/U 空間サイドカー:

| 手法 | RMSE | level | swing |
|---|---:|---:|---:|
| full249 ベース | 7.876971 | 5.834091 | 5.292452 |
| 生 HMM | 16.521524 | 13.498792 | 9.525931 |
| HMM 固定ブレンドのみ | 7.814067 | 5.786214 | 5.251606 |
| 固定 HMM + U 空間 | 7.780127 | 5.809403 | 5.175056 |
| heatmap-gated HMM + U 空間 | 7.762549 | 5.799807 | 5.159399 |

要点: 生 HMM は経路セレクタではない。制限付きの補正方向としてのみ有用で、
U 空間投影が形状のクリーンアップの大半を担う。

### 候補プールの多様性

候補バンクのオラクル結果は、候補空間が主ボトルネックでないことを示す:

| オラクル/診断 | CV |
|---|---:|
| 候補バンクオラクル | 4.026106 |
| セグメント単位オラクル | 1.974152 |

これは重要: 多くの実験が失敗するのは、良い候補が存在しないからでなく、セレクタが正しい候補を
特定できないから。

## 4. 決まらなかった手法

### ハード候補選択、LTR Top-1、MAP

繰り返し同じパターンが見られた:

```text
候補プールに良い経路が含まれる
-> オラクル CV は強い
-> 真値なしのセレクタは信頼して選べない
```

失敗モード:

- GR/typewell 残差エビデンスは既存 PF/GR エビデンスと相関が高すぎる。
- Eagle Ford の律動的な炭酸塩/泥灰岩モチーフがエイリアスモードを作り、GR は似るが異なる
  datum level に座る。
- Top-1/MAP 選択は誤った datum モードを破滅的に選ぶ。
- 事後/ソフトブレンドはハード選択より安全だが、エビデンスが真に独立でない限りゲインは小さい。

セグメントリプレイ Fold1 が特に診断的だった:

| 経路 | RMSE |
|---|---:|
| セグメントオラクル | 1.974152 |
| full249 Fold1 アンカー | 7.086583 |
| セグメント事後/MAP 変種 | 19+ |

Top3 ヒットは約 0.12 のみ、破滅率は約 0.36。これは、候補キャッシュでなく選択エビデンスが
失敗要因であることを証明する。

### 可視 prefix 候補オーバーレイ

可視 prefix オーバーレイ設計は private-safe で構造的に妥当だったが、実際には弱すぎた。

| アンカー | アンカー CV | 最良オーバーレイ CV | ゲイン | mean abs move |
|---|---:|---:|---:|---:|
| full249 | 7.876972 | 7.866869 | -0.010103 | 0.023 ft |
| upf_sg ModelB | 7.497241 | 7.489011 | -0.008230 | 0.025 ft |
| sg_prop | 7.453639 | 7.443384 | -0.010255 | 0.030 ft |

結論: 実装した可視 prefix リプレイは、真のモードセレクタでなく、微小で安全なナッジを生んだだけ。

### Strongbase 実行時スタック

忠実な strongbase スタックは頑健なデプロイには遅すぎる:

```text
full249/public 特徴ビルド
+ rawPFmean_current_hinge_softGR2 strongbase
+ sg_path/member 特徴
+ 最終 LGB
```

strongbase コンポーネントは Engine-A 事後 PF、運動 PF セレクタ、level コンセンサス PF、
スムーサ、hinge/softGR2 等を再計算する。単にアンカーを供給するためだけに、重い推論の多くを重複させていた。

また Kaggle P100 の torch PF 経路は次の理由で numpy にフォールバック:

```text
CUDA error: no kernel image is available for execution on the device
```

よって GPU はこのルートの信頼できる救済にならなかった。

### 単一 PF への崩壊

Engine-E の level PF 多様性を 1 つの真 PF に崩壊させるのは、ほぼ無損失ではなかった。

| 変種 | RMSE | level | swing |
|---|---:|---:|---:|
| キャッシュ strongbase 参照 | 7.962373 | 6.116412 | 5.097931 |
| 再構成 no-soft current | 7.969254 | 6.125366 | 5.097931 |
| 最良 3 ソース診断 | 7.947114 | 6.110476 | 5.081211 |
| 最良の真単一 PF | 8.097975 | 6.291923 | 5.097931 |

損失はほぼ level なので、ソース多様性の保持が重要。

### PF シード削減

Engine-A のシード削減はローカルでは安く見えることが多いが、LB では信頼できなかった。
旧 6.903 ラインも run 間の大きな LB 分散を示した。よってシード削減は実行時レバーであり、
スコア保存が信頼できる改善ではない。

### 残差ターゲットアーキテクチャ

保守的物理ベースライン周りの残差学習を実装したが、full249 を改善しなかった。

| モデル | CV | level | swing | 注 |
|---|---:|---:|---:|---|
| full249 参照 | 7.87697 | 5.83409 | 5.29245 | ベースライン |
| single residual | 7.91080 | 5.86569 | 5.30797 | プール CV 悪化 |
| level+shape split | 10.79926 | 8.25657 | 6.96083 | level ヘッド失敗 |
| baseline_d alone | 15.670 | 未掲載 | 未掲載 | 弱すぎ |

このアーキテクチャは有用なインフラだが、より強い物理ベースラインまたは真の状態空間ラッパが必要。

### Full249 特徴キャンバス上の深層モデル

full249 型特徴キャンバス上の直接的ニューラルモデルは GBDT を上回らなかった:

| モデル | RMSE | level | swing |
|---|---:|---:|---:|
| well CNN | 12.6528 | 10.0849 | 7.6412 |
| ImageNet ResNet18 frozen | 10.0031 | 7.7377 | 6.3396 |
| ImageNet feature-canvas ResNet18 | 9.5189 | 7.2211 | 6.2020 |
| residual-calibrated feature canvas | 9.2086 | 6.9974 | 5.9861 |

候補空間 CNN は弱い事後ソースとしてはよりマシだった:

| モデル | CV |
|---|---:|
| 1D-CNN monitor-best blend | 7.679450 |
| 2D-CNN monitor-best blend | 7.740075 |
| 1D-CNN fixed alpha=0.10 | 7.788549 |
| raw/MAP CNN 事後 | しばしば悪化、9-10+ まで |

結論: ニューラルネットは現状、テーブル/物理エビデンスの代替にならない。保守的に制限すれば
弱い事後特徴にはなりうる。

### 地層接触の生 XY KNN 化

地層/接触エビデンスは概念的に重要だが未解決。

診断:

| モード | ベース RMSE | 最良 formation-contact RMSE | ゲイン | 正の井 |
|---|---:|---:|---:|---:|
| 自面許可 | 6.061007 | 0.409747 | +5.651260 | 99.74% |
| 自己除外/デプロイプロキシ | 6.061007 | 11.352860 | -5.291852 | 34.41% |

解釈:

- 同一井の地層面はほぼオラクル。
- デプロイ型の train 空間 XY KNN 面転写はノイジーすぎる。
- スカラーの既知 heel 接触オフセットは局所 dip/傾きミスマッチを直せない。

正しい枠組みはデプロイ可能な層序面事後:

```text
train 空間面事前
+ ターゲット prefix 残差較正
+ 滑らかな U 空間物理制約
+ 可視 prefix リプレイ尤度
```

素朴な「これはどの地層名か?」セレクタではない。

## 5. 公開コードと public 限定の教訓

public LB 7.2 前後の再構築と後の公開カーネルはしばしば以下を使う:

```text
SP45/Ravaghi 型 PF 投影
+ 事前学習 LGB / lik-PF 分岐
+ public ブレンド
+ ガード付き接触オーバーライド
+ gold または可視 prefix の public 較正オーバーレイ
```

これらのアイデアは public-LB ゲインを説明するが、いくつかはクリーンな private-safe ではない:

- ガード付き接触オーバーライドは、honest な OOF アナロジーを持たない形で可視 public 井に発火しうる。
- Gold/可視 public 較正は public-test 固有。
- 一部の public 事前学習リプレイ数値は in-sample または replay-楽観的。

public 再構築のローカル事実:

| public 対象 | RMSE | level | swing | 信頼メモ |
|---|---:|---:|---:|---|
| SP45 projection deg4 blend0.75 | 9.3166 | 7.3393 | 5.7388 | honest 寄りの分岐 A |
| fleongg pretrained asset replay | 5.1582 | 3.6743 | 3.6203 | 楽観的リプレイ |
| public blend with pretrained replay | 7.2309 | 5.5619 | 4.6206 | リプレイ数値 |
| fleongg honest 3LGB 5fold OOF | 9.2382 | 7.1252 | 5.8802 | より信頼できる |
| public blend with honest OOF | 9.1440 | 7.1676 | 5.6779 | honest 汎化参照 |

結論: private-safe な構造アイデア（U 空間投影、制限付き事後混合、heatmap/HMM サイドカー、
候補エビデンス設計）を借りる。public 固有オーバーライドを private-safe なスコア証明として扱わない。

## 6. 重要な観察と失敗モード

### 6.1 level が依然として主ボトルネック

形状/swing の微調整は CV を 0.01-0.10 動かせるが、5.x へのリーダーボードジャンプには
level/モード選択の解決が必要。full249+UPF と sg/member からの最良改善は主に level を減らす。

### 6.2 候補選択が難問

システムは繰り返し良いオラクル経路を見つける（特にセグメントレベル候補で）。だが真値なしには
信頼して特定できない。

つまり将来の作業は、それらの経路が真に新しい反証エビデンスを伴わない限り、
「より多くの候補経路」であるべきでない。

### 6.3 GR/PF エビデンスは飽和

多くの失敗セレクタは、同じエビデンス層の異なる表現にすぎない: 隠れ GR 残差、PF 尤度、
typewell 相関、beam/NCC スコア、小さな幾何平滑性項。

律動的な Eagle Ford モチーフが datum バンドルをまたいでエイリアスしうるため、GR 型エビデンス
単体では near-tie モード間を信頼して決められない。

### 6.4 public LB とローカル CV はしばしば不一致

最近の例:

- full249/UPF/sg_path はローカル CV を明確に改善しうるが、必ずしも LB を改善しない。
- 一部の保守的ゲートは難しい CV 井を助けるが public LB をあまり動かさない。
- public 限定の接触/Gold/可視 prefix 挙動は、honest な OOF サポートを欠きつつ LB を改善しうる。

推定理由: public の可視/採点井は難しい OOF 井と同分布でない。ローカル CV ゲインはしばしば
難井修復から来る一方、public LB は主により易しい、または異なる失敗モードを含むかもしれない。

### 6.5 実行時は第一級の制約

高コストなステージ:

- full249/public 特徴ビルド、特に phys/lik-PF
- 旧 strongbase PF/hinge/level-consensus の再計算
- member セレクタや最終 LGB 推論では「ない」

最新の full249-anchor sg/member ルートは旧 strongbase を除いたため実行可能。それでも
時間の大半を full249 特徴生成に費やす。

### 6.6 Full249 はデプロイ可能だが、学習系譜には注意が必要

full249 の実行時厳密性は native pseudo-root ハーネス下で deny モードで検証・合格したが、
完全な outerfold 学習系譜はまだ完全に honest とは認証されていない。静的スキャンは重大な
不透明祖先を見つけなかったが、厳密な honesty 証明には多くの特徴が outerfold 再構築/inner-OOF 処理を要する。

これは提出作業向けのデプロイ可能な full249 モデルを無効にしないが、厳密な新研究ラインの
基盤に full249 を使うなら重要。

## 7. 推奨する次の方向

次に有用な作業は、小さな PF シード/ゲート/定数チューニングであるべきでない。以下のエビデンスを
追加すべき:

- より難しい: 検証可能な事実で誤った候補を除外できる
- より独立: 別の GR/PF 残差の変装でない
- 候補固有: 「井が難しい」でなく、候補 A/B/C を区別する
- private-safe: 隠れ真値なしで実 private test 上で計算可能、OOF 学習セマンティクス付き

最有望な方向:

1. デプロイ可能な地層/U 面事後を構築:
   train 空間面事前 + ターゲット prefix 残差傾き補正 + 滑らかな U 空間経路 + 可視 prefix リプレイ尤度。
2. 候補選択をハード MAP でなく事後混合として扱う。10-25 ft の 2 モードが near-tie なら、
   勝者を強制せず事後平均/ヘッジを出力する。
3. emission が十分に候補固有になった後にのみ状態空間/経路ラッパを使う。
   Viterbi/HMM ラッパは悪い emission を直せない。
4. `full249 anchor + sg/member` を現状のデプロイ可能な研究ベースとして保持する。十分速く、
   strongbase なしで member 事後の恩恵の多くを既に捉えているため。
5. 旧 6.903 ロックスコアを最終選択の参照として保持する。厳密な再実行での回収は期待しない。

## 8. 主要ファイルと成果物

コア引継ぎ:

- `/root/rogii/HANDOFF_CURRENT_SIMPLIFY_20260706.md`
- `/root/rogii/HANDOFF_GPU_LEVEL_20260628.md`
- `/root/rogii/HANDOFF_20260710_PUBLIC_TRAIN19_SGPATH_MEMBER_POSTERIOR_FEATURES.md`
- `/root/rogii/HANDOFF_20260712_ONLINE_COMMON_MEMBER_POSTERIOR.md`
- `/root/rogii/HANDOFF_20260712_FULL249_UPF_LEVEL_V1.md`
- `/root/rogii/HANDOFF_20260712_FULL249_UPFLEVEL_SGPATH_V1.md`
- `/root/rogii/HANDOFF_20260712_FORMATION_CONTACT_ANALYSIS.md`
- `/root/rogii/HANDOFF_20260715_FULL249_HMM_USPACE_HEATMAP_SIDECAR.md`
- `/root/rogii/HANDOFF_20260715_V34_FULL249_HONEST_ANCHOR_PACKAGE.md`

最新 full249-anchor sg/member アセット:

- 学習スクリプト: `/root/rogii/cv/public_train19_sgpath_member_full249_anchor.py`
- アセットフォルダ: `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001`
- 最終サマリー: `/root/rogii/datasets_upload/rogii-full249-anchor-sgmember-assets-v001/final_summary.csv`
- Kaggle カーネル: `/root/rogii/code/kaggle_kernel_rogii-full249-anchor-sgmember-submission-v001`
- Kaggle 出力ログ: `/root/rogii/kaggle_outputs/full249_anchor_sgmember_submission_v001/rogii-full249-anchor-sgmember-submission-v001.log`

有用な実験成果物:

- UPF-level: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/upf_level_fold1_v1`
- UPF sg_path: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/upflevel_sgpath_v1`
- member 事後特徴: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/sgpath_member_posterior_features_v1`
- HMM/U 空間: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/full249_hmm_sidecar_v1`
- 候補空間 CNN: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/candidate_space_cnn_v1`
- 地層診断: `/root/rogii/cv/artifacts/public_train19_lgb5fold_20260709/formation_contact_diag_v1`
