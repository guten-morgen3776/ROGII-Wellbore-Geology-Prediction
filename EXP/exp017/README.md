# exp017 — PF + global縮小(c=0.78) + seed_std_max shrink-ramp(本番)

> 依頼: exp012 の純 global 縮小(c=0.78, 773 CV 10.55)に **seed_std_max の shrink-ramp** を足したものを本番化。
> 根拠: [exp016](../exp016/) の厳密比較で、縮小機構なら seed_std_max が seed_std_mean を一貫して上回ると確定。

## ゲート式

評価帯の各点で `pred = c_w · PF + (1 − c_w) · persistence(=last_tvt)`、井ごとの縮小係数:

```
z   = max((seed_std_max − GATE_MU) / GATE_SD, 0)
c_w = clip(GATE_C_HI − GATE_K · z, GATE_C_LO, GATE_C_HI)
```

| param | 値 | 意味 |
|---|---|---|
| GATE_C_HI | **0.78** | global 縮小の天井(低 disagreement 井はここ = exp012 の c) |
| GATE_K | **0.075** | ランプ傾き。seed_std_max が高い井ほどさらに persistence へ縮小 |
| GATE_MU / GATE_SD | 7.0179 / 5.5309 | mean/std(seed_std_max) over 773 train @128seeds |
| GATE_C_LO | 0.30 | 下限(train では非拘束: 最小 c_w=0.417。極端な test 外れ井の保険) |

`GATE_K=0` にすれば exp012 の純 global 縮小に一致。**seed_std_max(eval帯の seed 間不一致の最大値)** を使う点が
exp012(seed_std_mean・かつ未使用)との違い。

## 773 honest CV(較正・検証は再現可能)

| | pooled (773) | 出典 |
|---|---|---|
| raw PF (c=1) | 11.0791 | exp011 |
| 純 global 縮小 c=0.78 | 10.5518 | exp012 |
| **exp017: global + seed_std_max ramp** | **10.4867** | 本番 `gate_c` を 773 に適用([calibrate_seedmax_ramp.py](calibrate_seedmax_ramp.py) (2)) |
| per-well 理想縮小(オラクル) | 8.4729 | [exp016](../exp016/) |

- **in-sample: 10.4867**(plain global 10.5518 から **−0.065**, raw PF 11.08 から −0.59)。
- **honest gain vs plain global(fair, A学習→B適用): +0.043(min −0.017, 4/6 fold)**。利得は微小・worst-fold 負。
- c_w 分布: 36%(276/773)の井が c<0.78 に縮小、最小 0.417、中央 0.780。floor(0.30)は train で非拘束。

## ファイル

| file | 役割 |
|---|---|
| [predict_gated_seedmax.py](predict_gated_seedmax.py) | **本番**。PF lik-ensemble(exp011同一)+ seed_std_max ramp。`submission.csv` を書く。Kaggle/ローカル両対応 |
| [calibrate_seedmax_ramp.py](calibrate_seedmax_ramp.py) | k 再導出 + 本番 `gate_c` の 773 CV 検証(10.4867)+ honest gain |
| [validate_seedstd_max.py](validate_seedstd_max.py) | 本番エンジンの seed_std_max が diagnostics と一致するか(**Δ=0 確認済**, float64 決定的) |

検証ログ: validate で 3井(000d7d20/00bbac68/00e12e8b)とも prod seed_std_max が diagnostics と **|Δ|=0**、
seed_std_max>μ の 00e12e8b のみ c=0.763 に縮小(他2井は c=0.780)。

## 位置づけ / 注意

- **採否は pooled だけで決めない**: 利得は +0.065(in-sample)/+0.043(honest mean)と微小で worst-fold は負。
  exp012 §3 が指摘した「**勝ち井害**」(縮小は大dip勝ち井の利得も削る)も併せて確認すること。
- **大局は不変**: PF 縮小系(~10.49)は本線 offset-well cloud-plane スタック **9.98**([exp007](../exp007/))に及ばない。
  exp017 の価値は「PF を使う場合の最良前処理」+ アンサンブル多様性材料。standalone の最良提出は依然 cloud-plane。
- **次**: Kaggle で本番を Run([train on Kaggle 運用](../../CLAUDE.md))→ LB 確認(提出後 docs/cv_lb_scores.md に1行追記)。
  PF を本線へ混ぜるなら cloud-plane スタックの材料として(直交モデル)。
