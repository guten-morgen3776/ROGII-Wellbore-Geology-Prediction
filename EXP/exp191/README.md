# exp191 — マルチゲート参照選択機構(距離/typewell group/平行度/局所構造フィット)

> ⚠️【土台訂正 → exp192】本 exp の base は素の距離top4(10.6414)だが、ユーザ本線 base は **exp117**
> (距離top4+group augment, 10.6217)。土台の取り違え。正しい exp117 土台での測り直しは [exp192](../exp192/README.md)。
> 結論は不変(GATE1 は exp117 土台でも −0.056 で有意、group aug と相加)。以下は dist_k4 基準の記述。

> 依頼(ユーザ): base(距離+typewell group)が最適とは思えない。距離/typewell group/平行度/局所構造フィット等を
> ゲートとして複数使い、閾値調整で参照選択を最適化するマルチゲート機構を構築し、base(10.6414)を超える最適解を探せ。

## 構成

- [compute_menu.py](compute_menu.py)(全773, 3分): 各 well で参照選択メニュー(base からの操作)を UK 評価して
  真の per-well RMSE + leak-free ゲート特徴(pre-PS knerr / backtest margin / group / 平行度 / 距離分布)を記録。
  メニュー = base(距離top4) / K3,5,6 / rad2000,4000,8000(eval帯フィルタ) / group_aug(同group1本追加) /
  par_aug(平行圏外1本) / knerr_aug(局所フィット圏外1本) / knerr_swap(最悪knerr入替)。
- [multigate.py](multigate.py): メニューから per-well に1つ選ぶ機構を構築・評価。
  oracle(真値で最良=完璧判定上限) / 全井同一 / rule(backtest margin ゲート) /
  multigate(rad4000ゲート + backtest augment ゲート) / learned_MG(typewell-group 5fold OOF)。
- ハーネスは exp188/189/190 の [uklib](../exp189/uklib.py)(検証済, dist_top4=**10.6414** 厳密再現)。
  評価: honest 773 pooled + **typewell-group 5fold holdout CV**(leak-free-CV楽観を排除) + bootstrap CI。

## TL;DR(★4エージェント敵対レビューで初版の誤結論を訂正済み)

**マルチゲートは base を有意に超える(小さいが実在)。** 中核は **GATE1 = backtest-gated rad4000**
(rad4000 の pre-PS backtest が base 以下の井=693/773 だけ rad4000 に切替、残り80井は base を維持)。
honest = **10.5882(−0.053)**、**閾値パラメータが無いので typewell-group holdout CV も −0.053(honest と厳密一致)**、
bootstrap CI[−0.135,−0.0025] **P(Δ<0)=0.985(有意)**。しかも **blanket rad4000(−0.032)を上回る**=backtest ゲートが
「rad4000 が害になる80井」を正しく除外して価値を足している。

> ⚠️ **初版の訂正**: 初版 README は「honest −0.05 は group-CV +0.002 で消える=閾値過学習=NO-GO」と誤結論した。
> 敵対レビュー(4エージェント)で判明: 価値源の GATE1 は**閾値フリー**で group-CV=honest が構造的に成立。
> +0.002 は私が余計に足した gate2 層(価値≈0)の per-fold 閾値自動選択の不安定さのアーティファクトで、
> fold1 が不安定な閾値を掴んで CV を正に反転させただけ。**base は −0.053 で有意に破られている**(訂正確定)。

ただし **−0.053ft は 10.64 の 0.5%・CI 上端 −0.0025 の薄利**で、当プロジェクトの thin-tail 則
([[feedback-thin-tail-is-variance-not-zero-expectation]])どおり **LB 転移は要実測**。学習型ゲート(learned_MG)は
+0.157 で悪化(ML 統合は選択ノイズ増)。メニュー oracle −1.11 の残りは winner's curse で実現不能。

## 結果(全773 honest, base=10.6414)

### 単一ゲート(全井同一メニュー) — rad系のみ小改善

| メニュー | pooled | Δ base |
|---|---|---|
| **rad4000**(eval帯4000ft制御点) | **10.6095** | **−0.032** |
| rad8000 | 10.6372 | −0.004 |
| par_aug / group_aug | 10.668 / 10.679 | +0.027 / +0.037 |
| K5 / knerr_aug | 10.702 | +0.061 |
| K6 / K3 / rad2000 | 10.79 / 10.86 / 11.08 | +0.15〜+0.44 |
| knerr_swap | 11.99 | +1.35 |

### マルチゲート vs oracle(★訂正済み)

| 手法 | honest 773 | group-holdout CV | bootstrap CI | 判定 |
|---|---|---|---|---|
| **oracle(完璧判定上限)** | **9.533(−1.11)** | — | — | 到達不能(winner's curse) |
| base(現行) | 10.6414 | 10.6414 | — | — |
| rad4000(全井一律) | 10.6095(−0.032) | 10.6095(−0.032) | [−0.11,+0.03] | 有意差なし |
| **★GATE1(backtest-gated rad4000, 閾値フリー)** | **10.5882(−0.053)** | **10.5882(−0.053)** | **[−0.135,−0.0025] P=0.985** | **★有意に改善** |
| gate2(backtest augment)追加 | ≈±0 | — | — | 価値なし |
| learned_MG(group-OOF HGB) | 10.7987(+0.157) | 10.7987(+0.157) | [+0.05,+0.27] | 有意に悪化 |

図: [fig_multigate.png](fig_multigate.png)(左=単一ゲート / 中=oracle vs 実現[GATE1 −0.053] / 右=oracle残余の winner's curse)。

## 何が効いて何が効かないか

1. **効く: backtest ゲートで rad4000 を出し入れ(GATE1)**。rad4000(eval帯4000ft制御点フィルタ)は全井一律だと
   −0.032 だが、pre-PS backtest が「rad4000 が害」と予測する **80/773 井を base に戻す**ゲートを噛ませると −0.053 に
   伸びる。backtest ρ は弱い(0.16 [[exp189]])が、**「切替 or 据置」の2択・保守発火なら弱信号でも正味プラス**を出せた
   (exp168 の per-well gate と同じ「diffuse に保てば弱信号が効く」構図)。閾値パラメータが無いので group-CV=honest。
2. **効かない: 学習型の全ゲート統合(+0.157)**。距離/group/平行/knerr を HGB で重ねて argmin 選択は悪化=
   [[exp189-leakfree-selection-zero-recovery]] と同じ(弱信号の連続重ね合わせは選択ノイズを増幅)。
3. **効かない: augment 系ゲート(gate2≈0)/ 平行度([[exp190]]=距離の言い換え)/ K 調整**。単独メニューは rad 系以外全悪化。
4. **oracle −1.11 の残余は winner's curse**。per-well で 11 メニューの真値最小を取る改善余地 中央0.42ft の大半は
   1-2 メニューが偶然 base を下回るノイズで、leak-free に識別不能(図右)。

## 結論

- **ユーザ仮説は部分的に正しかった: マルチゲートは base を有意に超える(GATE1 −0.053, leak-free, group-CV安定,
  bootstrap P=0.985)。** exp188-191 の参照選択ラインで **honest CV を生き延びる初の leak-free 改善**。
  機序は「距離ゲート(rad4000)を backtest ゲートで条件付き適用」= 距離 + 局所フィットの2ゲート協調。
- **ただし −0.053ft は 0.5% の薄利で thin-tail**。当プロジェクト則([[feedback-thin-tail-is-variance-not-zero-expectation]]
  /[[discussion-stop-reforking-712037]])どおり **LB 実測が必要**(honest CV の 0.05 級は LB 非転移の前例多数)。
  提出するなら rad4000 単体か GATE1 を1本、cv_lb_scores.md で確認。
- 大きな利得(oracle −1.11)は依然 winner's curse で実現不能=「どの参照が offset を当てるか」は距離/幾何/pre-PS
  fit に写らない([[exp188]][[exp189]][[exp190]])。**参照選択の残り headroom は小さい**が、ゼロではない(−0.05)ことを確定。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY -u EXP/exp191/compute_menu.py --procs 8   # メニュー UK評価(全773, 3分) -> exp191_menu.csv
$PY -u EXP/exp191/multigate.py                # oracle/rule/multigate/learned + group-CV + bootstrap
$PY -u EXP/exp191/analyze.py                  # fig_multigate.png
```

## 一行サマリ(★訂正版)

距離/typewell group/平行度/局所フィットを全ゲート化したマルチゲート参照選択を全773で構築。**GATE1(backtest で
rad4000 を出し入れ)が base を −0.053 で有意に破る**(leak-free・閾値フリーで group-CV=honest・bootstrap P=0.985・
blanket rad4000 −0.032 も上回る)=exp188-191 で honest CV を生き延びる初の改善。ただし 0.5% の薄利で **LB 要実測**。
学習型統合は +0.157 悪化、oracle −1.11 の残余は winner's curse で実現不能。**参照選択の headroom はゼロでないが小さい**。
(初版の「group-CV で消える NO-GO」は 4エージェント敵対レビューで誤りと判明・訂正済み。)
