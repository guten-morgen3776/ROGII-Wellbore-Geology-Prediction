# exp207 WARP raw — 学習コード一式

exp207 の **WARP raw**(純GR WARP 6段, 100epoch 収束版, honest CV **11.3089** / public LB **9.422**)
を **ゼロから再学習するための最小コード一式**。学習スクリプト `train_ema.py` は EMA と raw の
両 checkpoint を同時に出すので、raw を得るには**そのまま走らせて `warp_raw_fold*.pt` / `oof_raw.npz`
を使う**(EMA は同時に出るだけ、raw の学習には影響しない ※下の「なぜ EMA スクリプトなのか」参照)。

## 中身(リポジトリの相対パスをそのまま保持)

```
EXP/exp207/train_ema.py            ← ★学習エントリ(raw/EMA 両 checkpoint を出力)
EXP/exp204/build_gr_features.py    ← 特徴ビルダー(純GR15ch + typewell ruler)→ gr_features_cache.pkl
EXP/exp204/train_warp.py           ← Dataset/collate/norm/predict_well/pooled_rmse(train_ema が import)
EXP/exp204/warp_model.py           ← WARP_U2Net(typewell cross-attn + dTVT cumsum 積分) + DS loss
EXP/exp140/src/model.py            ← バックボーン SCA_U2Net_Reg / UNetRegConfig(6段 U2Net)
EXP/exp140/recovered_fold.npy      ← ★5-fold 分割(exp140 と同一 = honest CV 比較の前提)
EXP/exp140/wid_order.json          ← 773 井の wid 順(exp140 cache 531MB の代わり)
```

**フォルダ構成(EXP/expNNN の相対関係)を崩さないこと。** `train_ema.py` は `../exp204` を、
`warp_model.py` は `../exp140/src` を相対 import する。

## 追加で必要なもの(zip に含めていない)

| 何 | 置き場所 | 必須 |
|---|---|---|
| コンペの train データ | `<zip展開先>/input/train/{wid}__horizontal_well.csv`, `{wid}__typewell.csv` | **必須** |
| `EXP/exp201/blend_cache.npz` (PF OOF) | 同左 | 任意(PF 相関/ブレンド報告用。無ければ standalone のみ表示) |

Python パッケージは **torch / numpy / pandas / joblib の4つだけ**(`requirements.txt` 参照。
scipy・sklearn・numba 等は不要)。device は MPS → CUDA → CPU の順で自動選択。
再現時のローカルは python 3.11.15 + torch 2.12.0(arm64 macOS, MPS)。

### この zip 単体での動作確認(実施済み)

展開先に `input/train` を置いただけの状態(**リポジトリ本体・exp140 cache・exp201 cache 無し**)で、

1. `build_gr_features.build_one` → 15ch / typewell 192トークンの特徴生成 OK
2. 20井のミニ cache を作り `train_ema.py --all-folds --epochs 1` を実走 → 5fold 学習・
   `warp_raw_fold{0..4}.pt` / `warp_ema_fold*.pt` / `oof_raw.npz` / `oof_ema.npz` / `res_ema.json` 生成 OK
3. exp201 不在時の警告分岐(standalone のみ報告)も動作 OK
4. 生成された checkpoint のサイズが本番 `warp_raw_fold*.pt` と一致(1,917,185 B)= **アーキテクチャ同一**

を確認済み。**欠品は無い**。

## 実行手順

```bash
cd EXP/exp204
python build_gr_features.py                       # → gr_features_cache.pkl (約147MB, 数分)
                                                  # 末尾の flat persistence が 15.9099 なら整合OK
cd ../exp207
python train_ema.py --all-folds --epochs 100 --decay 0.999
```

出力(`EXP/exp207/` 直下):

- `warp_raw_fold{0..4}.pt` … ★**raw** の fold 別 best checkpoint(**これが本命**)
- `warp_ema_fold{0..4}.pt` … EMA 版(参考。LB 9.658 で raw に負けた)
- `oof_raw.npz` / `oof_ema.npz` … honest OOF(wid/pred/true/n)
- `res_ema.json` … CV・PF 相関・ブレンド sweep

期待値: raw standalone OOF ≒ **11.31**(EMA ≒ 11.46)、flat = 15.9099。
所要時間: MPS(M5)で 5-fold × 100epoch ≒ **6〜7時間**(fold あたり 30〜40分)。

## なぜ「EMA スクリプト」が raw の学習コードなのか

exp207 は EMA の A/B として書かれているが、EMA は**評価用の shadow 重みを別に持つだけ**で、
optimizer が更新する model の重み・データ・seed・スケジュールは exp204 と完全同一。
raw checkpoint は「val_raw が最小の素の重み」をそのまま保存したもの = **exp204 の学習を
100epoch まで延ばしたもの**。したがって raw を再現するにはこのスクリプトを走らせるのが正。

主要ハイパラ(既定値): `lr=1e-3` AdamW(wd 1e-4) + CosineAnnealing(T_max=epochs, eta_min=1e-6),
`batch=8`, `lmax=2560` ランダムクロップ, grad clip 1.0, `patience=10`, seed=`49 + fold*1000`,
最終 conv を std=1e-4 で初期化(初期増分≈0 = persistence 事前)。

★**epoch 数が最大レバー**: 40ep = undertraining で 13.16、100ep 収束で 11.31(Δ−1.84, P=1.000)。
`--epochs 100` を下げないこと。

## 本体からの差分(この zip 用に入れた2箇所のパッチ)

1. `EXP/exp204/build_gr_features.py` … wid 順を 531MB の `exp140/features_cache.pkl` からでなく
   同梱 `exp140/wid_order.json` から読めるようにフォールバックを追加(cache があればそちらを優先)。
2. `EXP/exp207/train_ema.py` … `exp201/blend_cache.npz` が無くても落ちないようにガード
   (PF 相関/ブレンド報告のみスキップ)。

学習ロジック・ハイパラ・分割は一切変更していない。

## 推論(参考)

このzipには含めていないが、提出用は `EXP/exp207/deploy_warp.py` +
`warp_raw_bundle.pt`(5-fold 重み + fold 別 norm を1ファイル化)+ `submission_exp207_warp_raw.ipynb`。
必要なら別途固める。
