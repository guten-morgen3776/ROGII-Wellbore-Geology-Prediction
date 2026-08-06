# exp289 deploy — 提出物

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp289/deploy/build_nb.py       # ★定数やパッチを直したら必ず再実行
$VENV EXP/exp289/deploy/verify_blend.py   # 埋め込んだ定数を OOF に当てて検算(torch 不要)
```

| ファイル | 役割 |
|---|---|
| [submission_exp289_upf10_p3.ipynb](submission_exp289_upf10_p3.ipynb) | ★**提出用 NB**(4セル: アタッチ表 / CONFIG / エンジン / `main()`) |
| [build_nb.py](build_nb.py) | NB 生成器。exp287 のエンジンを**文字列パッチ**する + 12項目の事前チェック |
| [verify_blend.py](verify_blend.py) | 埋め込んだ `BLEND_*` を 773 OOF に適用して blend_transfer.json と突合 |
| [datasets/rogii-exp289-modelb-upf10/](datasets/rogii-exp289-modelb-upf10/) | アップロードするモデル(features.json 421列 + model_fold{1-5}.txt、29MB) |

## 中身

**773 honest CV = 6.443168**(held-fold crossfit = strict meta-OOF)。
exp287(LB 5.822)の **6.493221 から −0.050**。ModelB 単体は 6.7735 → **6.6913**(Δ −0.082)。

```
w = ModelB 0.488398 / WARP 0.086811 / HMM 0.079834 / SDF_arm 0.344958   (和 = 1.000000000000)
Winsor κ = 1.25 (row-wise)
odd cubic = 1.10541815·v − 0.00612486·v|v| + 0.000134827·v³
```

## exp287 の LB5.822 NB からの差分は4点だけ

1. **ModelB を 411列 → 421列**(末尾に nested UPF 10列)。モデルは exp289 `upf10_s42` の fold{1-5}
2. `main()` の特徴監査**直前**に **UPF10 を test 上で作る処理**を挿入
   — yiyu 自身の `upf_torch_deploy.build_upf_sidecar()` をそのまま呼ぶ(自前実装しない)
3. `BLEND_W` / `BLEND_CUBIC` を exp289 の full-fit 値に差し替え
4. CONFIG に `UPF_CODE`(#5)を追加、`V5NA_ASSET` を exp289 モデル(#6)に向ける

→ **WARP / HMM / CNN-SDF の3アームと 411列側の特徴生成は1行も変えていない**。

## ★アップロードが必要なデータセット

| # | 名前 | 状態 | ローカル元 |
|---|---|---|---|
| 2 | `rogii-exp276-geo-assets` | **既存** | [../../exp276/deploy/datasets/](../../exp276/deploy/datasets/) |
| 3 | `rogii-cnn-sdf-v31` | **既存** | `wody_wody/kaggle_infer_v3.1`(315MB) |
| 4 | `rogii-cnn-sdf-v351` | **既存**(exp287 で使用) | `wody_wody/kaggle_infer_v3.51`(314MB) |
| 5 | **`rogii-upf-code-geo5`** | ★新規 or 流用 | [../kaggle/upload/](../kaggle/upload/)(300KB) |
| 6 | **`rogii-exp289-modelb-upf10`** | ★**新規** | [datasets/rogii-exp289-modelb-upf10/](datasets/rogii-exp289-modelb-upf10/)(29MB) |

★ #5 は特徴量生成 NB([../kaggle/build_upf_paths_kaggle.ipynb](../kaggle/build_upf_paths_kaggle.ipynb))で
上げたものと**同一**なので、既にあれば流用でよい。

## ⚠️ Accelerator は GPU T4 x2 / L4 必須

`pf_torch_motion_prior_exact.py` の device 判定が
`torch.cuda.get_device_capability(0) >= (7, 0)` なので、**P100(6.0)だと黙って CPU に落ち**、
UPF 生成が 1分 → 20分になる(実測: CPU 6.28秒/井)。
ログの `[upf] device=cuda` を必ず確認すること。

## 実行時に見るべきログ

```
[cfg] ...                     全17パスが OK(1つでも MISSING なら assert で止まる)
[asset] final_features=421    ★421。411 なら旧 ModelB を指している
[upf] device=cuda SUBW=60 KQ=60 families=4 rows=...
[upf] upf_path_d mean=... sd=... | 9列が井ごとに定数=True
[audit] feature_missing_count=0
[blend] w={'modelb': 0.4884, 'warp': 0.0868, 'hmm': 0.0798, 'sdf_arm': 0.345} kappa=1.25
[sanity] rows=... wells=...
```

## 既知の差(申告)

- **`upf_level_vs_full249_base` の base**: 773CV では exp270 full249_geo **OOF** を使ったが、
  提出では fullfit の `full249_d` を使う。yiyu TECHNICAL_SPEC §7 が明示している既知の差
  (*"kernel fullfit ≠ formal CV number"*)。UPF10 のうち影響するのはこの1列だけ。
- **UPF の donor cloud**: 773CV は own-fold-out、提出は train 773井すべて(= deploy 条件)。
  test 井は cloud に含まれないので自井除外は自動的に成立する
  ([../UPF_LEAK_AUDIT.md](../UPF_LEAK_AUDIT.md))。

## verify_blend.py の検算結果

```
[full-fit] NB 定数を OOF に適用     = 6.362522   (提出パラメータ。CV ではない)
[CV]       held-fold crossfit      = 6.443168   記録と一致
[CV]       基準(exp287 = 411列)    = 6.493221   記録と一致(= exp287 の値を独立再現)
[CV]       Δ = -0.050053
```

★ **基準 `none_s42` の full-fit 定数が exp287 の埋め込み値と bit 一致**したので、
ブレンド経路が exp287 と同一であることは独立に確認済み。

## 提出順の考え方

事前登録 P6 では **public LB への転移率 < 30%** と予測している
([../README.md](../README.md) §8)。CV −0.050 なので LB は **−0.015 程度(5.822 → 5.81 前後)**が期待値。
[[exp285]] のように 0% の可能性もあるが、
[[exp287-modelb-as-arm-not-final-product]] が 42% の正転移を出した「ModelB を触る」軸に近い。
