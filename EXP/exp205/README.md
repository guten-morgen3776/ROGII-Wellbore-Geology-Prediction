# exp205 — WARP 枠組みでバックボーンを U2Net 以外に差し替え(TCN/GRU/Transformer)

## 動機

[[exp204-pure-gr-warp-arm]] の枠組み(純GR 15ch + typewell cross-attn + dTVT 増分→cumsum 積分
アンカー + 同一 recovered_fold honest OOF + MPS)で、**シーケンスエンコーダのバックボーンだけ**を
writeup 記載の他アーキに差し替え、「バックボーンを変えても純GR の天井は同じか / U2Net の
deep-supervision 構造が効くか」を検証(ユーザ依頼「U2Net 以外も色々試して」)。

対応: TCN="point-wise TCN"、GRU="GRU sequential filter"、Transformer="Transformer(self+cross)"。

## ファイル

- `warp_backbones.py` … U2Net/TCN/GRU/Transformer を共通 IF(B,C,L→増分 B,L)で実装 + WARP_Net ラッパ。
- `train_backbones.py` … `--backbone`/`--device` 指定で honest 5-fold OOF + PF 相関/ブレンド。
- `compare_backbones.py` … res_*.json を集計・作図(`backbone_compare.png`)。

## 結果(★ユーザ判断で TCN 完了後に中断。U2Net+TCN の 2 本が確定)

集計 flat=15.9099✓。exp140 と同一 recovered_fold 分割。

| backbone | params | standalone CV | PF 誤差相関 | PF×arm ブレンド | Δ vs PF |
|---|---|---|---|---|---|
| **U2Net** (exp204, deep-sup 6 sides) | 410k | **13.16** | 0.411 | 9.817 (w_pf0.65) | **−0.91** |
| **TCN** (dilated conv ×8, 単一出力) | 220k | **14.15** | 0.392 | 9.972 (w_pf0.70) | **−0.75** |
| GRU (bidir 2層) | 255k | ⏸ 中断 | | | |
| Transformer (self-attn 4層) | 369k | ⏸ 中断 | | | |

参照: flat 15.91 / isolated PF 10.72 / full-feature U2Net(exp140) 10.18。

### 運用上の重要知見: GRU は MPS で学習不能(要 CPU)

- **GRU(双方向 RNN)は MPS で病的に低速**: 7時間で 1 epoch も完了せず(逐次 RNN が MPS の
  per-step フォールバックに落ちる既知問題)。**CPU に切替えると 0.24s/step(~18s/epoch)** と快適。
  → `train_backbones.py --backbone gru --device cpu` で回すこと。conv/attention 系(TCN/U2Net/
  Transformer)は MPS で高速。RNN だけ CPU。

### 得られた 2 本からの示唆

1. **standalone は backbone で差**: U2Net 13.16 > TCN 14.15。U2Net の **deep-supervision(6 段
   マルチスケール側出力)が dTVT 積分の drift を抑え**て有利(TCN は単一出力で val 不安定・
   長尺 cumsum で drift)。writeup「WARP(U2Net系)最良 > TCN 15.0」と同方向。
2. ★**脱相関ブレンド価値は backbone 非依存で頑健**: TCN も standalone は弱い(14.15)のに
   **PF と corr 0.39(U2Net の 0.41 より低い)、PF×TCN で −0.75**。
   → 「純GR NN=弱いが PF と異手法脱相関 → ブレンドで −0.7〜−0.9」が backbone をまたいで成立。
   [[exp203-seed-decorrelation-nonlever]]「PF 族 corr 0.88 床は割れない」に対し、
   **どの NN backbone も corr ~0.4 を達成**=異手法であること自体が脱相関の源泉。

## 結論

- **完了 2 本(U2Net/TCN)の範囲では**: (a) standalone は U2Net > TCN(deep-sup が積分安定性に効く、
  writeup 整合)。(b) ★**PF との脱相関ブレンド価値(−0.75〜−0.91)は backbone に依らず頑健**
  = 純GR NN アームの実利は「特定アーキの優秀さ」でなく「PF と別クラスであること」由来。
- GRU/Transformer は未完(ユーザ判断で中断)。GRU は CPU なら実行可(上記)、Transformer は MPS で
  可(窓分割推論)。再開する場合 `train_backbones.py` をそのまま使える。
- deploy 判断は [[exp204-pure-gr-warp-arm]] の次手どおり: **どれか 1 本(U2Net が最良)を本線ブレンド
  ([[exp178-lb-optimal-3arm-blend]])に足し、既存 U2Net/stack アームと非冗長か実測**。複数 backbone を
  足しても互いに corr が高い(同じ純GR 情報)ので冗長の公算=1 本で十分。
