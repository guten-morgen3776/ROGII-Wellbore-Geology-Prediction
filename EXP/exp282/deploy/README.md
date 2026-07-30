# exp282 deploy — CV最良セル **cell28(375列)** の提出物

[exp282](../README.md) の 2^6=64セル冗長剪定スイープで **773井 honest geo CV が最良**だったセル
`cell28_011100`(411列 → **375列**)を提出するための一式。

構成は [exp276 geo_v5na](../../exp276/deploy/)(public LB **5.939**)と**完全に同一**で、
ModelB の入力特徴だけ 411 → 375 に減らしたもの。上流(アーム・anchor・sidecar・cross)は
1行も変えていない。

## ★期待値 — これは「確認提出」であって本命ではない

| | 値 |
|---|---|
| 773井 honest geo CV | **6.7513**(geo_v5na 411列 = 6.7735、Δ **−0.0222**) |
| 学習抽選ノイズ σ_run(31df) | 0.0188 ft |
| 「真の効果ゼロ」で64回引いた min の期待値 | **−0.0235 ft** |
| 観測 −0.0222 の分位 | **52 パーセンタイル** = 期待値ちょうど |
| 符号反転置換検定 | P = 0.50 |
| Lenth SME 超えのコントラスト | **0 / 63 本** |

→ **CV 最良ではあるが、その優位は 64セル探索の選択バイアスで完全に説明される**。
LB が geo_v5na(5.939)を上回る根拠は無く、±0.05 程度の振れが期待値。詳細は [../README.md](../README.md) §結果。

## 成果物

| ファイル | 用途 |
|---|---|
| `submission_exp282_cell28_375.ipynb` | ★提出NB。773 geo CV = 6.7513 |
| `infer_exp282_cell28.py` | エンジン(exp276 `infer_geo_v5na.py` から **411→375 のアサート差替のみ**) |
| `build_nb.py` | エンジン→NB生成器(★エンジン編集後は再実行) |
| `datasets/rogii-exp282-cell28-modelb/` | ★今回のみ新規のデータセット(features.json 375 + model_fold{1-5}.txt) |

## アタッチ手順(Kaggle)— 4つ。★新規アップロードは #4 だけ

1. コンペデータ `rogii-wellbore-geology-prediction` → `/kaggle/input/competitions/rogii-wellbore-geology-prediction`
2. **`rogii-exp276-geo-assets`**(★exp276 提出時のものをそのまま)→ `/kaggle/input/rogii-exp276-geo-assets`
3. **`rogii-cnn-sdf-v31`**(★exp265 提出時のものをそのまま)→ `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1`
4. **`rogii-exp282-cell28-modelb`**(★新規・約27MB)→ `/kaggle/input/rogii-exp282-cell28-modelb`

**#2 の 230MB は再アップロード不要**。ModelB だけを別データセットに切り出したので、
新規に作るのは #4 のみ:

```bash
cd datasets/rogii-exp282-cell28-modelb
kaggle datasets create -p . -r zip
```

### 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM の前に走り解放。ネット無効。出力 `/kaggle/working/submission.csv`。
- スモーク: `ROGII_MAX_TEST_WELLS=N`。復号 `SDF_DECODE=argmin`(既定)。

## exp276 geo_v5na との差分(これだけ)

| 箇所 | geo_v5na | exp282 cell28 |
|---|---|---|
| ModelB 特徴数 | 411 | **375** |
| 落とした列 | — | 36列 = `dup`14 + `spread`17 + `membpath`5(→ [../drops/cell28_011100.txt](../drops/cell28_011100.txt)) |
| エンジンの列数アサート | `!= 411` | `!= 375` |
| ModelB モデル | exp276 geo 5fold | **exp282 cell28 geo 5fold**(再学習・同 seed42/同 foldmap) |
| アーム / anchor / sidecar / cross | — | **すべて同一(無変更)** |

★落とした36列も上流の sidecar/cross では**従来どおり生成される**。ModelB 入力の直前で
`features.json` に載っている列だけを select するため落ちるだけで、計算経路は 411列版と同一。
