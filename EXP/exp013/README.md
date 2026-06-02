# exp013 — 学習を CatBoost 1 本に絞った軽量版(特徴量は exp007 据え置き)

> 動機: [exp007](../exp007/) の cloudplane ノートブックは **lgbm×3 + cb×3 の 6 モデル**を毎回学習＆CV
> していてコスパが悪い。CPU なら lgbm が速いが、**本番(Kaggle)は GPU なので cb 単体でも CV は十分回せる**。
> そこで**特徴量抽出はそのまま据え置き**、学習・検証を **CatBoost 1 本**に絞った版を作成。

## 成果物
- [9-251-rogii-wellbore-geology-prediction-cb-single.ipynb](9-251-rogii-wellbore-geology-prediction-cb-single.ipynb)
  — exp007 の cloudplane NB から学習部のみ差し替え。
- [build_nb.py](build_nb.py) — exp007 NB を読み、下記の変更だけを機械適用して生成するスクリプト
  (再現・差分追跡用。`cd exp013 && python3 build_nb.py` で再生成)。

## exp007 からの変更点(学習/アンサンブルのみ)
| 箇所 | exp007 | exp013 |
|---|---|---|
| §1 import / §2 特徴量抽出・前処理 | — | **完全に据え置き(バイト一致を検証済)** |
| §3 学習パラメータ(旧 cell7) | `lgb_params`×3 + `cb_params`×3 | **`cb_params`×1 のみ**(lgbm 全削除) |
| §3.1 LightGBM 学習セル | あり(3 fold×3 seed) | **セルごと削除** |
| §3.2→3.1 CatBoost 学習セル | `for i in range(3)` | `for i in range(len(cb_params))`(=1)。**関数本体は不変** |
| §4 アンサンブル(旧 hill-climbing) | `Climber` で 6 モデル重み探索 | **pass-through**(`hc_*_preds = oof/test["catboost-1"]`、weight=1 と等価) |
| §5 後処理 / §6 推論 / §7 結果 | — | **据え置き**(`hc_oof_preds`/`hc_test_preds` をそのまま消費) |
| CFG.artifacts_path | `__no_artifacts_exp007__` | `__no_artifacts_exp013__`(どちらも存在しないパス=**強制 retrain**) |

唯一の学習コード差分(検証済): CatBoost セルは **ループ上限 `range(3)`→`range(len(cb_params))` の 1 行のみ**。
それ以外の特徴量・後処理・推論セルは exp007 と**完全一致**。

## 単一モデルにつき気をつけた点
- hill-climbing は本来「複数モデルの最適重みブレンド」。**モデルが 1 本だと weight=1 で恒等**になるため、
  `Climber` をそのまま 1 列で呼ばず **pass-through** に置換(ライブラリの 1 列時挙動への依存を排除)。
- `cb_params` をリストのまま(要素 1)にして、本数を増やしたくなったら **追記だけで多モデルへ戻せる**構造を維持。
- `od_wait=300`(early stopping)・seed=42・`iterations=8000` 等の cb ハイパラは exp007 の cb と同一。

## 期待される挙動 / 検証メモ
- このノート自体の CV は **cb 単体の OOF RMSE**(後処理後が `hill-climbing (pp)` 行)。
  exp007 の 6 モデル+hill-climbing 後処理(cloud-plane スタック)honest CV ≈ **9.98**([[rogii-exp012-pf-gate-blend]])
  に対し、**単一 cb は当然それより悪化する**見込み(多様性ブレンドぶんを捨てるため)。
  本 exp の狙いは絶対スコアではなく **反復コストの削減**(6→1 モデルで学習時間/GPU 時間を大幅短縮)。
- 学習は **Kaggle 上で Run**(CLAUDE.md 方針)。ローカルで方向性だけ見るなら [exp008](../exp008/) の arm64 venv。
- ローカルでの確認は **json valid / 全 code セル `compile` 通過 / 据え置きセルのバイト一致**まで実施済
  (実学習は GPU+データが要るため Kaggle で)。

## 使い方
1. exp007 と同じ Kaggle データセット(コンペデータ)を入力に設定。
2. ノートを上から Run。§3.1 で `catboost-1` のみ学習 → §4 で pass-through → §5 後処理 → §6 `submission.csv`。
3. 実行ログ(.log)を共有 → CV(特に `catboost-1` と `hill-climbing (pp)`)を読み解く。
