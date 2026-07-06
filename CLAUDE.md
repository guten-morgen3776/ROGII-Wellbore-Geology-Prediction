# CLAUDE.md

## コンペ概要

**ROGII - Wellbore Geology Prediction**（Kaggle, 賞金総額 $50,000, 最終提出 2026-08-05）

水平坑井に沿った地質を予測するコンペ。各wellの **Prediction Start (PS) 点より先の
評価ゾーン**について、1ftごとの `TVT`（True Vertical Thickness = 地質的縦位置, ft）を
予測する。評価指標は全予測点をプールした **RMSE**。

- 手がかり: 水平坑井の `MD, X, Y, Z, GR`（PS前後すべて）、PS点までの既知 `TVT_input`、
  各wellに割り当てられた Typewell（垂直参照井）の `TVT, GR, Geology`。
- 評価ゾーン = `TVT_input` が NaN の行。提出 id = `{well}_{0始まり行index}`。
- 重要な性質: TVTは地層に沿うため評価ゾーンでほぼ一定。横引き(persistence)が強い
  ベースライン。詳細は [docs/competition_summary.md](docs/competition_summary.md)。

## 実行環境

- **学習(GBDT等の重い処理)は基本 Kaggle 上で実行する**(2026-06-01 方針)。理由: ローカル(Mac)は
  GPU 無し+CPU 学習が数時間かかり、その間 PC を開けておく必要がある。Kaggle は GPU で速く、回しっぱなしにできる。
  → 改善ロジックは Notebook(.ipynb)に組み込み、ユーザが Kaggle で Run、**実行ログ(.log)を共有 →
  こちらで CV/LB を読み解く**、という運用。exp008 の整合性検証で **ローカル↔Kaggle は delta 一致**を確認済
  なので、迷ったらローカルで方向性だけ素早く見て、確定値・提出は Kaggle。
- **ローカル**: 軽い検証・EDA・特徴単体の正しさ確認用(.py で素早く)。重い full 学習はやらない。
  full を回す必要がある時は `EXP/exp008/`(arm64 py3.11 venv + numba、8コア並列)を使う。
- **Kaggle**: 学習・提出。Code Competition（**ネット無効 / 実行 ≤ 9時間 / 出力名 `submission.csv`**）。
  - **CPU インスタンスは 4 コア**(2026-06-29 exp160 で実測、`numba.get_num_threads()=4`)。
    numba `prange` / multiprocessing の並列数はこの 4 が上限。ローカル Mac(スーパー4+効率6=計10コア)で
    測った並列高速化はそのままは出ない(例: numba_grid PF はローカル10コアで7.46x → Kaggle 4コアでは概ね半分弱)。
  - **numba は Kaggle で問題なく JIT/`prange` 動作**するが、**ノートのセルは source file を持たないため
    `@njit(cache=True)` は `no locator available` で失敗**する。.ipynb 内インライン njit は `cache=True` を外すこと
    (実ファイル .py 側は可)。実例 [EXP/exp160/submission_exp160_numba_grid_pf.ipynb](EXP/exp160/submission_exp160_numba_grid_pf.ipynb)。
- パスは環境差を吸収（ローカルは `input/`、Kaggle は `/kaggle/input/...`）。

## ローカルCV算出の鉄則 ★必読(2026-06-02 確立)

- **ローカルでスコア(honest CV)を算出するときは必ず train 773井フルで行う。** 計算が重いからと
  安易に部分集合(例: ランダム160井)で測ったスコアを**信用しない**。方向性の素早い確認に小標本を使うのは可だが、
  **採否・優劣の判断は必ず773フルの値で**行うこと。
- **根拠(exp012 の実害)**: PF を seed=0 の160井で測ると honest CV **9.45**、フル773では **11.08** と **-1.6ft も楽観化**
  していた。しかも flat persistence は 160(15.60)≒773(15.91)とほぼ一致するため「persistence アンカーが合うから
  標本は代表的」と誤認しやすい。**persistence(坑井固有wanderで一様)が一致しても、PFのような重テール手法は
  部分集合が大きく楽観化する**(失敗テールの取りこぼし)。この見落としで exp009 の「PFがスタックを上回る」結論が反転した。
- **集計の正しさの検算**: full でも flat persistence の pooled が exp001 の **15.9099** と一致するかを確認すれば、
  ハーネスの集計が公式773 CV と同一であることの確証になる(一致しなければ集計バグ)。
- 773フルが重い場合は `EXP/exp008/`(arm64 venv)で多コア並列(10コアなら9プロセス)。PF系で ~70-80分が目安。

## ディレクトリ構成

- `input/` … コンペデータ（`train/`, `test/`, `sample_submission.csv` 等）
- `docs/` … コンペ概要・まとめ資料
  - `docs/cv_lb_scores.md` … **ローカルCV↔public LB 対応表**（提出したら1行追記する）
- `EXP/` … 実験フォルダ（下記ルール）

## EXP フォルダの運用ルール

施策ごとに **`EXP/exp00N/`**（exp001, exp002, …）フォルダを作り、その施策に関する
ファイル（スクリプト・考察md・出力など）はすべてそのフォルダ内に出力する。

```
EXP/
└── exp001/
    ├── *.py        … 実装スクリプト
    ├── README.md   … 施策の考察・結果まとめ
    └── ...         … submission や中間生成物など
```

- 1施策 = 1フォルダ。番号は連番で増やす。
- 各 exp フォルダには考察・結果を記した `README.md` を置く。
- **新しい exp フォルダを作ったら、まずその中に `README.md`(施策・結果・結論)を作成し、
  その後 [docs/all_exps.md](docs/all_exps.md) の表に1行 要約を追記する**(2026-06-08 確立)。
  `all_exps.md` は全 exp の一覧表で、各 exp で何をやったか(theme / 結果(CV・LB) / 結論・採否)を
  即座に把握するためのもの。新 exp を追加するたびに必ず追記して最新に保つこと。
- 実験や検証を行った際は主要な結果をグラフ化して.png形式で出力すること　また日本語の文字化けしないようにjapanize-matplotlibを用いること

## 提出ノートブック(.ipynb)の運用ルール ★必須(2026-06-25 確立)

- **提出用 .ipynb を作成・更新したら、必ず先頭セル(冒頭)に「アタッチが必要な外部データセット」を
  明示パス付きの一覧で記載する**。これが無いと何を attach すればよいか分からず実行できないため。
  - 各ファイルにつき:データセット名 / Kaggle 上の絶対パス(`/kaggle/input/...`) / 必須か任意(推奨)か、を書く。
  - モデル/コードのアタッチ要否、Accelerator(CPU/GPU)、出力ファイル名(`submission.csv`)も併記すると親切。
  - パスは各ファインダの**先頭候補にハードコード**しつつ、`/kaggle/input/**` の glob フォールバックも残す
    (= attach 名が変わっても拾える)。ローカル実行では存在しないパスは素通りし EXP/ ローカルへフォールバックすること。
- 実例: [EXP/exp124/submission_exp124_joint_gate_nb.ipynb](EXP/exp124/submission_exp124_joint_gate_nb.ipynb)
  の cell0(アタッチ必須表)+ `EXP/exp124/patch_paths.py`(明示パスをファインダ先頭へ注入)。

## ローカルに存在する/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input/testについて
これはあくまで提出確認用のsampleです　従ってコレはtestの一部でもなければtestの分布推定などに使うことはできません　public test, private testとも関係ありません　testデータの与えられ方を示しているだけです

## ローカルマシンのスペックについて
このpcはmacbook pro M5で具体的なコアの構成は以下のようです
```
スーパーコア  × 4個  (hw.perflevel0.name: Super)
効率コア     × 6個  (hw.perflevel1.name: Efficiency)
gpuコア     × 10個
```
従ってcpuの並列数は4~8くらいに設定してください　タスクの計算の重さも考慮して柔軟に対応してください。

## 機械学習コードの方針
- 深層学習などの重めの行列演算を行う際はcpuではなくMPSを使用してください
- PyTorchなどを使う場合はMPSバックエンドを優先すること
- `torch.backends.mps.is_available()`で確認してからdeviceを設定すること
- CPUへのフォールバックも必ず書くこと

## kaggle環境でのデータパス
- コンペデータ　/kaggle/input/competitions/rogii-wellbore-geology-prediction
提出用のipynbファイルを作成する際は必ずこのパスに合わせて下さい