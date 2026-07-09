# exp206 — 純GR WARP アームの上乗せ探索(EMA/drift減衰/multi-scale GR)

[[exp204-pure-gr-warp-arm]](純GR WARP, 6段, standalone 13.16 / PF×arm −0.91)の上乗せ余地を探索
(ユーザ依頼)。exp204 と完全同一枠組み(純GR 15ch + typewell cross-attn + dTVT cumsum 積分 +
同一 recovered_fold honest OOF + MPS)を土台に、施策を1軸ずつ検証。

探索軸: (1) 段数 5 vs 6 ← 本 step  (2) EMA  (3) drift 減衰  (4) multi-scale GR

## Step 1: 段数 5 vs 6 の計測(ユーザ指示「まず5段を計測」)

- 5段 = exp147 `model5.py` `SCA_U2Net_Reg_5`(最深pool e6 削除・e5 を bottom 化・side 6→5・
  理論RF半減・**342k params = 6段 410k の約17%減**)を exp204 枠組みに載せ替え(`warp_model5.py`)。
- 6段(exp204)と**変えたのは段数のみ**の clean A/B。honest 5-fold OOF(同一 recovered_fold)。

### 結果

| backbone | standalone CV | PF 誤差相関 | PF×arm ブレンド | Δ vs PF |
|---|---|---|---|---|
| **6段** (exp204) | **13.158** | 0.411 | 9.817 (w_pf0.65) | **−0.908** |
| **5段** (exp206) | **13.442** | 0.428 | 9.927 (w_pf0.70) | **−0.798** |

- **5段は standalone +0.28・blend 利得も僅かに劣る(−0.80 vs −0.91)**。
- ★**bootstrap(well単位, B=3000): Δ(5段−6段)=+0.28, 95%CI=[−0.37, +0.87](0をまたぐ),
  P(5段が悪い)=0.82** = **run-noise 内の wash**(有意差なし、わずかに6段寄り)。
- 集計健全性 flat=15.9099✓。

### 解釈: feature-rich U2Net([[exp147]])と機序が逆になる理由

- [[exp147]] では **feature-rich U2Net で 5段が"free"**(6段 8.60 → 5段 8.50, Δ−0.098)。理由は
  強い特徴(PF/likpf/beam)が長距離・localization を既に運ぶので、最深pool(最長RF, [[exp146]] で
  "idle")を削るのは無害だった。
- **純GR WARP では最深pool は idle でない**: 強い特徴が無いのでネット自身が GR から長距離構造
  (滑らかな trend / dTVT の低周波)を組む必要があり、最深pool(最長RF・最粗特徴)が実仕事をする。
  → 削ると trend 捕捉力が落ちて僅かに悪化。「idle RF は特徴が運ぶ長距離情報の裏返し」を再確認。

## 結論(Step 1)

- **5段は純GR WARP では wash〜僅かに悪化。上乗せ探索の土台は 6段(exp204)のまま**とする
  (5段に切替える理由なし、blend 利得も 6段が上)。
- 図: `stage5_vs_6.png`。5段重み `warp5_fold{0-4}.pt` / OOF `oof_5stage.npz` / `res_5stage.json`。
- 次: 6段土台に (2) EMA / (3) drift 減衰 / (4) multi-scale GR を1軸ずつ。val 不安定(長尺 cumsum
  drift)の抑制が主眼。

## ファイル

- `warp_model5.py` … 5段 SCA_U2Net_Reg_5(exp147)を WARP 枠組みに載せた `WARP_U2Net5`。
- `train5.py` … exp204 の dataset/loop/推論を再利用した 5段 honest OOF + PF 相関/ブレンド。
