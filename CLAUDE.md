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

ローカルと Kaggle Notebook の**両方**で動かすことを前提にする。

- **ローカル**: 検証・実験用。スクリプト(.py)で素早くCV・EDAを回す。
- **Kaggle**: 提出用。Code Competition（**ネット無効 / CPU・GPUとも実行 ≤ 9時間 /
  出力名 `submission.csv`**）。ローカルで検証したロジックを Notebook(.ipynb) に移植する。
- パスは環境差を吸収できるよう書く（ローカルは `input/`、Kaggleは
  `/kaggle/input/...` を想定）。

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
