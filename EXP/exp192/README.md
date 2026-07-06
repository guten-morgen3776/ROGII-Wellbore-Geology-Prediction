# exp192 —【土台訂正】正しい base = exp117 に対してマルチゲート(GATE1)を測り直す

> 経緯: exp188-191 で私は base を素の距離top4(10.6414)と取り違えていた。ユーザ本線 base は一貫して
> **exp117**(距離top4 + typewell-group augment, honest CV **10.6217**)。ユーザ指摘を受け、正しい土台で測り直す。

## 検算(最重要)

[multigate_e117.py](multigate_e117.py) は exp117 の augment 近傍選択([exp117/group_uk.py](../exp117/group_uk.py)
`select_neighbors(mode=augment,k=4,n_aug=1)`=距離top4 + 同group最近傍1本を圏外なら追加)を厳密移植。
**exp117 base pooled = 10.6217**(exp117 README と厳密一致)= 今度こそ正しい土台であることを数値で確認。

## 結果 — GATE1 は正しい土台 exp117 の上でも −0.056 で有意に改善(group aug と相加)

| 手法 | pooled | Δ vs exp117 | Δ vs 素dist_k4 |
|---|---|---|---|
| 素の距離top4(exp188 の誤base) | 10.6414 | +0.020 | 0 |
| **★exp117 base(距離top4+group aug)** | **10.6217** | 0 | −0.020 |
| exp117 + rad4000(全井一律) | 10.5840 | −0.038(P0.85 非有意) | −0.057 |
| **★exp117 + GATE1(backtest-gated rad4000)** | **10.5661** | **−0.056(P0.987 ★有意)** | **−0.075** |
| exp117 menu oracle(rad完璧判定) | 10.3191 | −0.30 | −0.32 |

- **GATE1 = backtest ゲートで rad4000 を出し入れ**: rad4000(eval帯4000ft制御点フィルタ)の pre-PS backtest が
  exp117 base 以下の井=**690/773 だけ rad4000 に切替**、残り83井は exp117 base 据置。閾値パラメータ無=
  **typewell-group 5fold holdout CV も −0.056(honest と厳密一致)**、bootstrap CI[−0.134,−0.004] **P(Δ<0)=0.987**。
- **GATE1 の改善は group augment と独立・ほぼ相加**: dist基準で group aug −0.020、GATE1 −0.056、両載せ −0.075。
  GATE1 は typewell group を使わず(rad4000=距離ゲート × backtest=局所フィットゲート)、別の井に効く。
- 改善量は dist基準の [[exp191]] GATE1(−0.053)と exp117基準(−0.056)でほぼ同じ = 土台に依らず GATE1 は
  独立に −0.05 級を出す(exp117 の group aug に食われない)。

図: [fig_e117_gate1.png](fig_e117_gate1.png)(左=正しい土台 exp117 に対する ladder / 右=GATE1 の per-well 効果, 690井切替)。

## 結論

- **ユーザ仮説は正しかった: 正しい土台 exp117 に対しても、マルチゲート(GATE1=距離ゲート×backtestゲート)は
  −0.056 で有意に超える**(leak-free, group-CV 安定, bootstrap P=0.987)。exp117 の group augment と相加で、
  素 dist_k4 比では −0.075。
- ただし **−0.056ft は 0.5% の薄利で thin-tail**。当プロジェクト則([[feedback-thin-tail-is-variance-not-zero-expectation]]
  /exp117 自身が LB 非転移だった)どおり **LB 実測が必要**。honest CV の 0.05 級は LB で消える前例が多い。
- **★LB 実測(2026-07-06 提出): public LB = 11.960 = exp117 baseline 11.523 → +0.437 悪化(NO-GO・REVERT)**。
  提出NB = [submission_exp192_gate1_nb.ipynb](submission_exp192_gate1_nb.ipynb)(生成元 [build_submission_nb.py](build_submission_nb.py),
  self-contained・CPU・ローカル検証: submission 14151行 id一致 NaN0 / NB GATE1 が multigate_e117 と bit一致)。
  **honest CV −0.056 が LB へ転移せず +0.44 逆噴射** = 事前警告(薄利 thin-tail・offset-UK系は CV≫LB)が的中し
  改善どころか悪化。機序=rad4000(制御点を評価ゾーン近傍に絞る=面推定の空間的性格を変える)が [[exp175]] 軸2
  「UK=spatial shift は public を罰する」に該当した公算。honest CV では 693井で内挿改善するが public 52井では
  面が test 周辺分布からズレて悪化([[exp024]] de-damp / [[exp021]] spatial CV楽観と同系、offset-UK 系の LB−CV は
  一貫して正ギャップ +0.9〜+2.5)。**GATE1 の CV −0.056 は本物だが「制御点を空間的に絞る」改変は LB 非転移**
  ([[exp029]] dip保持=転移 vs [[exp024]] de-damp=非転移 の後者側)。cv_lb_scores.md 追記済。
- 大利得(oracle −0.30)は依然 winner's curse で実現不能([[exp188]][[exp189]][[exp190]])。
- ★教訓(私のミス): ユーザ本線の土台(exp117)を勝手に素 dist_k4 にすり替えていた
  ([[feedback-instructions-are-absolute-flag-before-deviating]] と同型の再発)。**土台は常に exp117 と明記**。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY -u EXP/exp192/multigate_e117.py --procs 8   # exp117 base 検算(10.6217) + GATE1(0.5分) -> exp192_e117.csv
$PY -u EXP/exp192/analyze.py                     # fig_e117_gate1.png
```

## 一行サマリ

【土台訂正】正しい base=exp117(距離top4+group aug, 検算10.6217)に対し、GATE1(backtest で rad4000 を690井に出し入れ)は
exp117 を **−0.056 で有意に破る**(leak-free・閾値フリーで group-CV=honest・bootstrap P0.987)。group augment と独立・
相加(素dist_k4比 −0.075)。改善量は土台に依らず [[exp191]] と同じ −0.05 級。薄利ゆえ LB 要実測。
