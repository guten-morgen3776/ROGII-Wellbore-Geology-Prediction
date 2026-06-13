# exp054 — leak-free 特徴を ML で束ねて PF 信頼度を出し、persistence ブレンドに使えるか

> 前段: [`exp053`](../exp053/README.md)(低wander不安定の特徴は弱い多因子)/ ユーザー提案: HGB 等で束ねれば有効な PF 信頼度になり、leak-free だから *事前に* PF の信頼度を出して制約強弱や persistence 寄せを調整できるのでは。
> 実装: [`ml_reliability.py`](ml_reliability.py)(HGB予測+hard gate)・[`compute_pf_stats.py`](compute_pf_stats.py)(soft blend用 per-well統計)・[`soft_blend.py`](soft_blend.py)・[`figures.py`](figures.py)

## 結論(verdict 🔴 レバーとして NO-GO / 🔬 機序確定)

**ML束ねは『PF信頼度の*予測*』を確かに改善する(AUC 0.52→0.62, group-boot CI[.58,.67])。しかし『*スコア*』には変わらない**:

1. **hard gate(PF↔persistence 振り分け)= 利得ゼロ**: 最良τ(上限・楽観)ですら fixed PF と同じ(11.08)。oracle 8.98 に全く迫らない。
2. **soft blend(persistence へどれだけ寄せるか)で ML の*井別*適応の上積み = −0.007**: ML(FULL)駆動 10.509 ≈ *一定* global-w 10.516。**実利得は『全井一定シュリンク』の分(11.01→10.52)だけ**で、ML が井別に調整しても何も足さない。
3. しかもその**一定シュリンク自体が exp024 で LB 非転移(過学習)と判明済**([[rogii-exp024-uk-variance]] / [[rogii-exp027-error-trend]]: CV−1.0でもLB+0.13改悪)。

> **一言**: ユーザーの直感「ML で束ねれば信号になる」は**予測レベルでは正しい**(HGB は弱い特徴を非線形に束ね AUC 0.62 まで上げる)。だが**回収できる余地(oracle soft 8.50)は『PF が負ける井=confident-but-wrong / 低wander不安定』に住んでいて、それらは leak-free に名指せない**(exp053; AUC 天井 0.62)。だから井別の振り分け/ブレンド調整は、何も見ずに全井を少し persistence へ寄せる *一定* シュリンクを超えられない。

---

## 検証設計(罠回避)

- **honest CV = typewell 54群 GroupKFold**(`EDA/typewell_groups.csv`)。ランダムCVは同一型井がtrain/valをまたぎリーク([[rogii-typewell-dedup]])→必ず群分け。
- **特徴は leak-free のみ**(真TVT由来 tvt_*/mono_*/sse_*/gain/quad は features から除外, コードで assert)。
  - **STATIC**(40特徴, PFを*走らせず*計算可=真の事前信頼度): Z幾何/GRノイズ/typewell被覆/空間/既知ゾーン動態。
  - **FULL**(44, STATIC + PF内部 leak-free): + seed_std/post_std_max/eff_seeds/avg_loglik。
- target = gain = rmse_pers − rmse_pf(>0 で PF が persistence より良)。per-well で sign(gain)=sign(sse_pers−sse_pf)。
- **realizable** を予測力と分離して測る: hard gate は sse から厳密、soft blend は per-well 十分統計 `SSE_i(w)=w²A_i+2wB_i+C_i`(全773井 PF実走で算出)で任意の重み政策を厳密評価。

## 1. 予測力(OOF, honest group)([fig1](fig1_predictive.png))

| 予測器 | ρ(pred,gain) | AUC(pf_better) |
|---|---|---|
| **HGB FULL** | **0.198** | **0.622** [boot .58,.67] |
| 線形プローブ FULL | 0.191 | 0.626 |
| seed_std 単体 HGB | 0.112 | 0.585 |
| **HGB STATIC(PF不要=事前)** | 0.064 | **0.519** |
| 静的単体 z_range_eval | −0.008 | 0.518 |

→ **HGB束ねで AUC 0.52→0.62**(ユーザー直感は予測レベルで正)。だが **STATIC(PF走行前)は 0.519=ほぼ無力** = 「*事前に* PF信頼度を出す」は実質できず、効く信号は **seed_std(PF実走が前提)**由来。

## 2. realizable hard gate(PF↔persistence)= 利得ゼロ

| 政策 | pooled RMSE |
|---|---|
| fixed PF | 11.079 |
| HGB FULL gate(τ=0) | 11.088(+0.01) |
| HGB FULL gate(最良τ・上限楽観) | 11.087 |
| **ORACLE hard gate(min)** | **8.981** |

→ 予測 AUC 0.62 では、PFが負ける187井を *SSE重みで割に合うほど* 正しく拾えず、ほぼ全井をPFへ流す=fixed PF と同じ。

## 3. realizable soft blend(persistence 寄せ)= 一定シュリンクと同じ([fig2](fig2_realizable.png))

| 政策 | pooled RMSE | 種別 |
|---|---|---|
| fixed PF (w=1) | 11.008 | — |
| **最良 global-w(一定 0.79)** | **10.516** | 適応なし一定シュリンク(exp012/024系) |
| **ML(FULL)駆動 per-well soft** | **10.509** | realizable(honest群OOF) |
| ML(STATIC)駆動 per-well soft | 10.569 | realizable |
| ORACLE per-well soft w* | 8.499 | 非現実(下限) |
| ORACLE hard gate | 9.012 | 非現実 |

→ **ML井別適応 10.509 − 一定global-w 10.516 = −0.007** = 上積みゼロ。実利得(11.01→10.52)は全部「一定シュリンク」であり、それは [[rogii-exp024-uk-variance]] で **CV利得がLBに乗らない過学習**と確定済。oracle余地(→8.50)は回収不能。

## 機序(なぜ予測は上がるのにスコアは上がらないか)([fig3](fig3_pred_vs_gain.png))

OOF予測 vs 実gain は弱く拡散(ρ~0.20)。回収余地の住む「PFが負ける井(confident-but-wrong / 低wander不安定)」は、[exp053](../exp053/README.md)で示した通り **leak-free特徴で名指せない**(harmful vs helpful instability の分離 AUC≈0.5)。AUC 0.62 の弱い順位付けでは、PFが勝つ井を巻き込む SSE コストが上回り、*井別*調整が *一定*シュリンクを超えない。= [exp052](../exp052/README.md)「静的多値度はハザードでない・効くのは動的seed_stdだがCBW尾に盲目」/ [exp041](../exp041/README.md)「gated −0.222で飽和」の延長。

## スコアレバーとして

🔴 **NO-GO**。ML信頼度予測は本物(AUC 0.62)だが realizable 利得ゼロ。`事前(STATIC)`はさらに無力(0.519)。唯一動く一定シュリンクは LB非転移。⇒ **PF内部/PF-vs-persistence の選択的調整は閉じている**(exp012/015/041/053と一貫)。底上げは依然 PF を介さない **オフセット井空間構造**([[rogii-key-lever-offset-well]])側。

## ファイル

- [`ml_reliability.py`](ml_reliability.py) … HGB OOF予測(STATIC/FULL)+ hard gate + τスイープ。出力 `metrics_ml.csv`/`oof_predictions.csv`
- [`compute_pf_stats.py`](compute_pf_stats.py) … soft blend用 per-well統計(A,B,C, 全773井 PF実走 14.6分)→ `pf_blend_stats.csv`
- [`soft_blend.py`](soft_blend.py) … soft blend 政策別 pooled RMSE(oracle/global-w/ML適応)。出力 `metrics_softblend.csv`
- [`figures.py`](figures.py) … 3図(fig1 予測力 / fig2 realizable はしご / fig3 予測vs実gain)

## 関連

[exp053](../exp053/README.md)(低wander不安定=弱い多因子・有害/有益分離不能) / [exp052](../exp052/README.md)(seed_std=ハザード/静的多値=無害) / [exp041](../exp041/README.md)(gated −0.222飽和) / [exp012](../exp012/README.md)(seed_std gated ~10.5) / [exp024](../exp024/README.md)(一定シュリンクLB非転移)
