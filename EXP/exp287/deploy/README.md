# exp287 deploy — 提出物

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp287/deploy/build_nb.py       # ★エンジンを直したら必ず再実行
$VENV EXP/exp287/deploy/verify_blend.py   # ブレンド定数が実験値と一致するか検算(torch 不要)
```

| ファイル | 役割 |
|---|---|
| [submission_exp287_argmin_sg_p3.ipynb](submission_exp287_argmin_sg_p3.ipynb) | ★**提出用 NB**(4セル: アタッチ表 / CONFIG / エンジン / `main()`) |
| [infer_exp287.py](infer_exp287.py) | 推論エンジン(NB に埋め込まれる実体) |
| [build_nb.py](build_nb.py) | NB 生成器 + 12項目の事前チェック |
| [verify_blend.py](verify_blend.py) | 埋め込んだ `BLEND_*` を OOF に適用して results.json と突合 |

## 中身

**773 honest CV = 6.4932**(held-fold crossfit = strict meta-OOF)。ModelB 単体 6.7735 から **−0.280**。

```
w = ModelB 0.448813 / WARP 0.091987 / HMM 0.091559 / SDF_arm 0.367640   (和=1.000000000000)
Winsor κ = 1.25 (row-wise)
odd cubic = 1.1023104·v − 0.0059591·v|v| + 0.00013105·v³
```

## exp276 の LB5.939 NB からの差分は3点だけ

1. **CNN-SDF を2バンドル読み、1回の forward から2種類の drift を作る**
   - `sdf_base_d`(ModelB の特徴)= **v3.1 のみ**5fold 場平均 → argmin … **値は exp276 と同一**
   - `sdf_arm_d`(ブレンド用)= **10モデル**場平均 → argmin → savgol(101,3) future
2. 最終段を direct から **4アーム凸ブレンド + Winsor + 奇3次**へ
3. CONFIG に `SDF_ASSET2`(v3.51 weights)を追加

→ **ModelB の 411特徴は1列も変わらない**ので exp276 geo_v5na の学習済みモデルをそのまま使える。

## ★アップロードが必要なデータセット

| # | 名前 | 状態 | ローカル元 |
|---|---|---|---|
| 2 | `rogii-exp276-geo-assets` | **既存**(exp276 で LB5.939 を出したもの) | [../../exp276/deploy/datasets/](../../exp276/deploy/datasets/) |
| 3 | `rogii-cnn-sdf-v31` | **既存**(exp265/exp276 と共有) | `wody_wody/kaggle_infer_v3.1`(315MB) |
| 4 | `rogii-cnn-sdf-v351` | ⚠️ **要確認** — exp285 で新規に必要になった枠。未アップロードなら作成が必要 | `wody_wody/kaggle_infer_v3.51`(314MB) |

⚠️ #4 は `weights/fold_{0..4}_best.pth` だけ使う(`code/` は #3 を流用)が、
CONFIG は `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` の階層を前提にしている。
**`kaggle_infer_v3.51/` ごとアップロードすること**(exp285 の NB と同じ枠なので、既に上げてあれば流用可)。

## 実行時に見るべきログ

```
[cfg] ...            全12パスが OK であること(1つでも MISSING なら assert で止まる)
[sdf] folds=5+5      2バンドル読めている
[sdf:feat_v31_argmin]  / [sdf:arm_avg_argmin_sg]   2本とも persistence 率が低いこと
[sdf] feat vs arm: corr=... rms_diff=...   ★0 でないこと(同一ならブレンドの意味がない)
[blend] w={...} kappa=1.25 cubic=(...)
[blend]   各アームの clip_rate  … OOF 実測は modelb 0.071 / warp 0.554 / hmm 0.276 / sdf 0.148
[sanity] rows=... wells=...
```

`[sdf] feat と arm が同一` で例外停止した場合は、v3.51 の weights が v3.1 と同じものを指している
(= #4 のアタッチ間違い)可能性が高い。

## ⚠️ public LB について(事前登録)

**CV ほど改善しない可能性が高い**。ModelB geo_v5na は既に LB **5.939** と public-favorable 側で、
CV を取りに行く改変は gap を縮める方向に働く([[exp175]] / [[exp283]] は ΔCV −0.204 が ΔLB +0.204 に反転)。
**判定軸は 773 honest CV(= private 期待)**。本提出は **CV→LB 転移率を測るための1枠**。
保守側の枠が要るなら `e264_argmin` P3(CV 6.6234)を別途生成できる
([../artifacts/results.json](../artifacts/results.json) の `e264_argmin|P3` に full-fit 係数がある)。
