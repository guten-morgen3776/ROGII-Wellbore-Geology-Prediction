# exp046 — CNN-SDF の overfit サニティテスト(formulation/損失設計の妥当性診断)

## 施策

[exp045](../exp045/README.md) の「生きている枝」判定を、**少数データ overfit テスト**(Karpathy
"overfit a single batch" / hengck23 ラダー step (a))で実行する。少数井で train loss を落とし切れるか・
そのとき**タスク指標(honest 1ft 復元 RMSE)**がどこまで落ちるかで、**現行 SDF formulation + 損失設計**の
妥当性を診断する。

> 土台コード = [exp045/_build](../exp045/_build/)（`model.GeoSteerNet` / `dataset.WellboreSDFDataset` /
> `infer.viterbi_decode_future` + `map_h_to_original`）。学習ループだけ本 exp の [`overfit.py`](overfit.py) で
> CUDA 依存(autocast/GradScaler)を外し **MPS(Apple GPU)** で回す。RMSE は本番と同じく **1ft グリッドに
> 戻して**採点(=honest 枠)。

## なぜ overfit テストで妥当性が測れるか

少数データ overfit は「最適化が**選んだ損失**を最小化できるか」を「汎化」から切り離す。落とせなければ
原因は容量/損失/配管/ラベル = **自分で直せるバグ**側に確定。落とせれば formulation は壊れていない。
ただし **necessary-not-sufficient**: overfit はラベルがある状態なので **aliasing 壁(汎化天井)は測れない**。

## 判定の3分岐

4 井(=1 バッチ)だけを aug なし・early-stop なしで多 epoch 学習し、**同じ 4 井**で:

- **SDF-loss(train)** と **honest 1ft 復元 RMSE(train)** を毎 epoch 記録。
- 参照線2本:
  - **persistence RMSE** … 最後の既知 TVT を横引き(何もしない床)。
  - **true-SDF オラクル RMSE** … 真 SDF を同じ Viterbi 復元に通した値 = **配管 + ブロック平均 + Viterbi の
    解像度床**(= hengck の言う overfit 床「8」に相当)。学習に依らない下限。

| 分岐 | 観測 | 結論 |
|---|---|---|
| **①** | SDF-loss→~0 **かつ** RMSE がオラクル床まで落ちる | formulation 健全。本番 persistence 床は**汎化/壁**の問題で損失設計バグではない |
| **②** | SDF-loss→~0 **なのに** RMSE が persistence 床で止まる | **「影の回帰」確定**。目的関数↔タスク指標が train でも乖離 → **列方向ランキング損失が必須**(exp045 §3-A) |
| **③** | SDF-loss が落ちない | 容量/配管バグ。会話以前の問題 |

## 実行

```bash
cd EXP/exp046
../exp042/.venv/bin/python overfit.py --n_wells 4 --epochs 250 --eval_every 10
#   → out/history.json, out/overfit_curve.png, コンソールに分岐判定
```

## 結果

![overfit_curve](out/overfit_curve.png)

4 井(`000d7d20 / 00bbac68 / 00e12e8b / 015fe0d2`, eval_len 3836–6014)を aug なし・1 バッチで
~1150 ステップ overfit(MPS, GeoSteerNet 16.4M params, 現行 hybrid 損失=MSE+0.5·L1+谷重み)。

| 指標 | 値 |
|---|---|
| persistence RMSE(何もしない床) | **15.07 ft** |
| **true-SDF オラクル RMSE(配管/解像度床)** | **0.66 ft** |
| train SDF-loss | 2.13 → **0.0026** |
| train honest-1ft RMSE | 15.11 → **0.71(最小)/ ~0.8 でプラトー** |

- **RMSE は SDF-loss と一緒に単調降下し、~350 ステップで オラクル床 0.66ft に着地**(以後 0.7–0.9 で振動)。
  最終 ep1150 で loss 0.0037 / RMSE 0.78。**損失↓にタスク指標が完全追従**。
- ★**最重要の副産物 = オラクル床 0.66ft**。真 SDF を同じ Viterbi 復元に通すと honest 1ft 枠で **0.66ft**
  まで戻る。**「水平GR ~12ft ブロック平均で床が ~8〜11ft」という前提(exp042 EXPLAINER §7 / hengck の
  overfit 床「8」)は否定**。復元・解像度側に壁は無い。

→ **判定 = 分岐①(formulation 健全)**。SDF-MSE 目的関数は、train で最小化すれば honest タスク RMSE を
配管床(0.66ft)まで駆動する。**容量/損失/配管/ラベルにバグは無い。**

## 結論・採否

1. **exp043「天井 ≈ persistence」は formulation/損失設計バグではなく、純粋に汎化(壁)の問題**と確定。
   exp045 が立てた容疑 ②(CV 枠違い)③(underfit, 既に否定)に続き、**「目的関数↔タスク指標の乖離」も
   *train では存在しない*(0.66ft まで一致)** ことが分かった。乖離は **val 限定 = 汎化現象**。

2. **exp045 §3-A「列方向ランキング損失」の前提を更新**: 動機だった「MSE は谷の勝者を駆動しない=影の回帰」は
   **train では偽**(MSE で 0.66 まで勝者が決まる)。よってランキング損失は「壊れた目的関数の修正」から
   **「汎化を改善*するかもしれない*賭け」に格下げ**。効くとしても **aliasing 壁(GR 非識別)の天井に拘束**される。
   ※「val でだけ崩れる」= train で覚えた GR→SDF 写像が井を跨いで転移しない(同じ GR パネルが井ごとに別 SDF)
   という aliasing そのもの。ランキング損失がここを改善する保証は本テストからは出ない。

3. **真の伸びしろは損失再設計でなく汎化**: ①aliasing 壁([[rogii-exp031-pf-hardness]])②小データ
   (ユニーク型井 ~54, [[rogii-typewell-dedup]] → 合成井プリトレ = Tucker「decent boost」)。次手はこちら。

4. ⚠️ **necessary-not-sufficient**: 本テストはラベルがある train 上の検証で **aliasing 壁は構造的に見えない**。
   「CNN-SDF が空間スタック(8.6)ティアに届く」ことは*意味しない*。示したのは「届かない理由はバグでなく汎化壁」。

**採否**: CNN-SDF 投資の判断軸は「損失を詰める(=分岐②なら有効だったが否定)」ではなく
**「合成井プリトレで小データ汎化を底上げ + honest 773-CV OOF が既存スタックと脱相関か」**に確定。
損失再設計(ランキング)は低優先・賭け扱い。

関連: [exp045](../exp045/README.md)（生きている枝=ランキング損失/CV較正の判定）/
[exp042](../exp042/README.md)・[exp043](../exp043/README.md)（CNN-SDF 移植・学習）。
メモリ: [[rogii-exp031-pf-hardness]]（aliasing 壁）。
