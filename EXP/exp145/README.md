# exp145 — 学習率(lr)スイープ: loss の下がり方を比較

## 施策（ユーザ依頼）

exp137/exp144 の SCA-U2Net 学習で **lr を何パターンか変えて、loss の下がり方（収束の速さ・到達点・
発散の有無）を比較**する。本番設定は AdamW **lr=1e-3** + CosineAnnealing（exp137 TrainConfig）。

## 設計（公平な比較）

「lr だけの効果」を見るため、lr 以外は完全固定:
- 対象 = **exp144 full64**（現状最良の standalone U2Net, 64特徴）の `features_cache_aug.pkl`。
- **fold0**（exp144 retrain と同じ GroupKFold(5) の fold0, 618 train / 155 val 井）。
- **同一の重み初期化＋データshuffle順**（全 lr で fold_seed 共通）。
- AdamW(wd=1e-4) + CosineAnnealing(T_max=EPOCHS, eta_min=1e-6)（= cosine の**ピーク lr** をスイープ）。
- **固定 EPOCHS=30・early stop 無し**（全曲線を同じ長さに揃え、下がり方を直接比較可能に）。
- 記録 = 各 epoch の `train_rmse` と `val_rmse`（delta空間, 公開NB と同指標）。

スイープ: **lr ∈ {2e-4, 5e-4, 1e-3(本番), 2e-3, 5e-3, 7e-3, 1e-2, 2e-2}**（本番中心に上下ブラケット→高域へ拡張）。

## 結果 ★本番 lr=1e-3 は準最適、**lr≈5e-3 が最良かつ安定**（fold0 delta −0.26ft）

| lr | best val(delta) | @ep | final(ep30) | val振動 std(ep10-30) | 所見 |
|---|---|---|---|---|---|
| 2e-4 | 8.330 | 17 | 8.578 | 0.093 | 滑らかだが頭打ち高め |
| 5e-4 | 8.227 | 22 | 8.410 | 0.113 | 滑らか・低lr側で最良 |
| **1e-3（本番）** | 8.339 | 8 | 8.587 | 0.106 | **ep8で底→過学習で上昇=準最適** |
| 2e-3 | 8.322 | 10 | 8.557 | 0.198 | 1e-3とほぼ同 |
| **★5e-3** | **8.079** | 15 | **8.135** | 0.205 | **最小valを安定到達(final低・振動中)＝最良** |
| 7e-3 | 8.217 | 4 | 8.596 | 0.132 | ep4で底→劣化(不安定の入口) |
| 1e-2 | 8.454 | 4 | 8.918 | 0.238 | **不安定**(ep4底→final 8.92へ発散気味) |
| 2e-2 | 8.063 | 15 | 8.230 | **0.557** | min最小だが**激しく振動=minはノイズ的**(final 8.23) |

（曲線は [lr_sweep.png](lr_sweep.png)、生データは `lr_curves.json`）

### loss の下がり方（読み解き）
- **train 降下**: 全lrで似た降下(deep-sup loss 85→30台)。やや低lrほど ep30 train が低い(2e-4/5e-4が探索少なく収束)。
- **val 振動は lr とともに単調増大**: 2e-4(0.09)→…→2e-2(0.56)。高lrほど後半 val が暴れる(期待どおり)。
- **本番 lr=1e-3 は準最適**: ep8 で底(8.34)→以後 過学習で上昇(final 8.59)。
- **★lr≈5e-3 が最良**: **最小 val 8.079 を安定到達**(final 8.135, 振動も中庸)=「低く・速く・安定」の三拍子。本番比 **−0.26ft**(fold0 delta)。
- **5e-3 より上は崩れる**: 7e-3/1e-2 は ep4 で早期に底打ち→劣化(1e-2 は final 8.92 で発散気味)。2e-2 は min 8.063 だが **std 0.557 の激振動でminはノイズ**（safe な運用点でない）。
- **形状の結論**: 最適 lr は本番(1e-3)より高く、**5e-3 付近に「低val×安定」の窓**がある。そこを超えると不安定化。

### 留保（重要）
- **fold0・単一seed の val** ゆえ ~0.2-0.3ft のノイズ有り（5e-3 と 2e-2 が低い一方 7e-3/1e-2 が高い非単調＝ノイズの証拠）。
  **採否は full 5-fold honest CV で**（[[ローカルCV算出の鉄則]] / 単一fold値を過信しない）。

## ★full 5-fold 検証（lr=5e-3 で再学習）→ fold0 の利得は転移せず（−0.02ft=ノイズ）

`retrain_lr5e3.py`（full64 と同一: 64特徴・同一fold分割・本番ハーネス window512/epochs50/**patience7 early-stop**、lr のみ 1e-3→5e-3）:

| | honest CV(TVT) | per-fold delta |
|---|---|---|
| full64 (lr=1e-3) | 8.6005 | [8.107, 9.36, 8.24, 7.984, 9.222] |
| **full64_lr5e3 (lr=5e-3)** | **8.5790** | [8.152, 9.185, 8.205, 7.984, 9.29] |
| **Δ** | **−0.0215ft** | ノイズ規模 |

- **fold0 の −0.26ft は full CV で消えた（−0.02ft）**。理由: (1) 本番は **early-stop(patience7)** で各 lr の最良epochを自動取得＝「1e-3 は ep8 で底→過学習で上昇」という sweep の弱点を既に回避（sweep は固定30ep no-early-stop でこの過学習分を loss に含めていた）、(2) sweep の cosine は T_max=30 で本番 T_max=50 より急＝「lr=1e-3」曲線も本番と非同一。
- **結論: lr は本ハーネスで実効レバーでない**（1e-3≈5e-3, −0.02ft）。8.579 は 8.60 と区別不能（run変動±0.5ft 内）。
- **教訓**: 単一fold/固定epoch の loss曲線比較は lr 効果を過大評価しうる（early-stop 込みの full CV で測れ）。[[ローカルCV算出の鉄則]] の DL版実例。lr据え置き(1e-3)で妥当。

## 注意・スコープ
- これは **loss 下がり方（収束挙動）の比較**であり honest CV スコアの確定ではない（fold0 単独・固定30ep）。
  最終的な採否は full 5-fold honest CV（exp144 retrain）で測ること（[[ローカルCV算出の鉄則]]）。
- 公平性のため全 lr で init/shuffle を固定。cosine ピーク lr のスイープ（schedule 形状は本番と同一）。

## 成果物
- `lr_sweep.py` … fold0・固定30ep・no-early-stop で lr スイープ、train/val 曲線記録（resumable）。
- `lr_curves.json` … 各 lr の per-epoch train/val/lr。
- `lr_sweep.png` … train loss / val loss vs epoch（lr 別, ●=best）。
