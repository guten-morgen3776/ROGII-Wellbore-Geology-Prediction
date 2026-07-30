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
- **★パスは冒頭の「パス設定」コードセル1つに集約する。自動探索(glob フォールバック)は使わない**
  (2026-07-10 ユーザ指示で確立。旧ルール「各ファインダ先頭にハードコード+glob フォールバック」は**廃止**)。
  - **理由**: アタッチ先が変わるたびに記載箇所を複数探して書き換えるのが非常に面倒。**1セルに集約=「ここだけ直せば全て済む」**。
    自動探索は不要(むしろ探す手間が増えるだけ)。
  - 提出NB の**先頭コードセル**で必要な全パス(コンペデータ + 各アームの外部データ/重み)を明示変数(例 `COMP_DIR / MODEL_DIR / ...`)
    として定義し、**以降の全セルはその変数を参照**する。各パスに存在チェック(`os.path.exists`→`OK`/`⚠ MISSING` を print)を付け、
    書き換え漏れを即座に検知できるようにする。デフォルト値はコンペ標準パス(`/kaggle/input/competitions/rogii-wellbore-geology-prediction` 等)。
  - **複数アームNBを合体する場合(exp209/exp213 型)**: 各アームNB内の自動探索行(`_find_comp`/`find_input_dir`/`glob(...)` 等)を
    config 変数参照に**パッチ置換**する。`build_submission_nb.py` に置換関数として実装し、重み変更で再生成しても集約が維持されるようにする。
    未使用になった旧探索関数の残骸(dead code)は残ってもよいが、config セルに「他セルの `/kaggle/input...` は名残・編集不要」と注記する。
  - ★**型を必ず合わせる**: 元の finder が `Path` を返す場合(下流で `dataset_path / "train"` 等の `/` 演算子を使う)は、置換も `Path(COMP_DIR)` に
    する(文字列にすると `TypeError: unsupported operand type(s) for /: 'str' and 'str'`)。`os.path.join` しか使わないアームは文字列でよい。
    → 生成後に「文字列変数を `/` 演算子で使っていないか」を自動スキャンして担保する(exp213 build_submission_nb の検証で実害を検出・修正した)。
- 実例: [EXP/exp213/build_submission_nb.py](EXP/exp213/build_submission_nb.py)(`CONFIG_CELL` + `patch_hgb/pf/cnn/warp`)→
  生成NB 冒頭の「🗂️ パス設定」セル1つに 4パスを集約。旧例 [EXP/exp124/](EXP/exp124/)(cell0 アタッチ表 + patch_paths.py)は attach 表の書き方のみ参考。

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