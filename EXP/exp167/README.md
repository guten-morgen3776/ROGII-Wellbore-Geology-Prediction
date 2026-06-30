# exp167 — その CV–LB ギャップ(honest 9.14 → public LB 7.24, −1.9ft)は本当に favorable draw で起こり得るか

> 依頼(ユーザ): exp162 で公開NB `rogii-lb7295-public-rebuild` の honest CV=9.14、override 除去版でも LB 7.244 と判明し
> 「差は PF 重テールの favorable public draw」と結論した。**だが −1.9ft はあまりに引きすぎでは？**
> **実際の予測値からこの CV–LB ギャップが起こり得るのか、どんな test 分布なら起こるのか**を分析(実装=exp167)。

## TL;DR ★結論: **−1.9ft は「引きすぎ」ではない。52井 favorable draw で普通に起こる(P≈13%)・全 PF 手法で同じ −1.9 が出ている**

- exp162 の**実際の per-well 予測**(773井 leak-free)を使い、52井ランダムドローの pooled RMSE 分布を bootstrap。
- **P(52井 pooled ≤ 7.244) = 13.4%**(無条件)、**8.9%**(persistence が観測同様 neutral な draw に限っても)。
  → 7.244 は 52井ドローの**~13パーセンタイル**。lucky だが**全く異常でない**(ドロー標準偏差 1.70ft, −1.9 は ~1.1σ)。
- **最強の傍証=クロス手法整合**: **同じ public 52井**が persistence/GBDT では gap≈0(±0.3)なのに、**全 PF 系で −1.6〜−1.9**
  (exp011 −1.93 / exp023 −1.59 / exp160 −1.80)。本NB(PF重)= **−1.89 は PF 一族の既知 draw 署名そのもの**で外れ値でない。
- 機序=**重テール**: final は worst5%井が**全SSEの48.6%**(per-well RMSE 中央5.1 / 最大54.6)。重テール手法は 52井ドローで
  失敗テールを取りこぼすと pooled が大きく下がる。persistence(worst5%=39%, 値15.9)は 7.24 に**到達不能(P=0%)**。
- **どんな test 分布なら 7.24 か**: **worst ~5% の井(PF発散テール)を外すだけで pooled 9.14→6.74**。public 52 はこの
  少数テールをほぼ引かなかった(テールは idiosyncratic で z_span に弱相関 rho0.15・井長等には ~無相関 0.085)。
- → **honest 9.14(=private 148井の期待値)は不変・正しい**。private はテールを含むので ~9 へ回帰。public 7.24 はミラージュ。

![bootstrap](fig_bootstrap.png)
![tail & size](fig_tail_and_size.png)

## Part A — 誤差の重テール構造(なぜ PF/blend は draw で大きく振れるか)

| 手法 | worst1% | worst5% | worst10% | medRMSE | p95 | maxRMSE |
|---|---|---|---|---|---|---|
| persistence | 16.7% | 39.0% | 52.2% | 10.67 | 29.0 | 70.6 |
| sub1(GBDT) | 20.8% | 42.7% | 56.7% | 6.34 | 18.8 | 54.6 |
| sub2(PF) | 22.6% | 48.7% | 61.7% | 5.98 | 21.0 | 56.7 |
| **final** | **24.6%** | **48.6%** | **61.4%** | **5.12** | 16.2 | 54.6 |

final は「中央値 5.1ft の良予測 + 少数の発散井(最大54.6ft)」=**典型井で強く・テールで破綻**。この形が draw 感度を生む。

## Part B — 52井 bootstrap: 7.244 は到達可能か(120k draws)

| 手法 | full-773 | draw平均±σ | p5 | p1 | min | best52 | **P(≤7.244)** |
|---|---|---|---|---|---|---|---|
| persistence | 15.910 | 15.77±2.10 | 12.71 | 11.81 | 9.90 | 3.40 | **0.00%** |
| sub1(GBDT) | 10.365 | 10.22±1.70 | 8.00 | 7.37 | 5.85 | 2.05 | 0.66% |
| sub2(PF) | 10.445 | 10.28±1.83 | 7.71 | 7.03 | 5.62 | 2.16 | 1.80% |
| **final** | 9.136 | 8.97±1.70 | 6.71 | 6.14 | 4.75 | 1.62 | **13.40%** |

- **final は 13.4% の確率で ≤7.244**。重テール手法ほど P が高い(persistence 0% → GBDT 0.7% → PF 1.8% → final 13%)。
- draw 数 K を増やすと収束: K=52 平均8.98 → K=200(=full test)平均9.09・p1=7.43。**full 200井でも稀に ~7.4 はあり得るが期待は ~9**。

## Part C — 観測 JOINT パターン(persistence 中立 + blend 7.24)も再現する

観測 public LB の特徴は「persistence は CV と同じ(15.88≈15.91, gap−0.03)なのに blend だけ 7.24」。これは「単に易しい井集合」
(それなら persistence も下がる)では**ない**。bootstrap で検証:
- per-draw gap の corr(persistence, final) = 0.678(易ドローは両者やや易=正相関)。
- **P(persistence neutral |gap|≤0.3) = 11%**、その条件下で **P(final≤7.244) = 8.9%**。
  → **persistence 中立 × blend 7.24 という JOINT も ~9% で起こる**=観測パターンは draw で説明可能。
- blend worst5%井での pooled: blend 28.0 / persistence 33.2(テール overlap 39%)=blend のテール井は**概ね普遍的に難しい井**
  (blend 固有発散だけでない)。ゆえ persistence とも正相関するが、PF の方がテールが**自分の平均に対して**重いので振れ幅が大きい。

### クロス手法 LB−CV gap(同一 public 52井, [docs/cv_lb_scores.md] より)
| 手法 | CV | LB | gap | 型 |
|---|---|---|---|---|
| persistence | 15.910 | 15.883 | −0.03 | thin-tail |
| exp075 blend(GBDT) | 8.311 | 8.640 | +0.33 | thin-tail |
| exp094 blend+proj | 8.236 | 8.545 | +0.31 | thin-tail |
| exp011 PF | 11.079 | 9.150 | **−1.93** | heavy-tail |
| exp023 selector-PF | 10.368 | 8.777 | **−1.59** | heavy-tail |
| exp160 PF | 10.725 | 8.929 | **−1.80** | heavy-tail |
| **本NB final** | 9.136 | 7.244 | **−1.89** | heavy-tail(PF重) |

**この public 52井は PF系に一貫して −1.6〜−1.9 を与える**=本NBの −1.89 は一族標準。「引きすぎ」ではない。

## Part D — どんな test 分布なら pooled 7.24 か

- **D1 worst井を外す**: 易しい順に上位 **95% 井だけ**残す → pooled **6.74**(worst5%=39井 を外すだけで 9.14→6.74)。
  90%→6.05 / 85%→5.52。**public 52 が worst ~5% テールをほぼ引かなければ 7.24 は自然に出る**。
- **D2 閾値**: per-well RMSE ≤ 19.8ft の井だけの test なら pooled 6.95(該当=train 井の 96%)=ほんの少数の発散井が支配。
- **D3 何が難しい井か**: per-well RMSE と井特徴の Spearman: z_span +0.148 / n_points +0.085 / eval長 +0.085。
  → **テールは『井長が長い』等の単純な幾何でなく、PF が発散する idiosyncratic な少数井**([[exp096]]/[[exp135]] 系)。
  test がこの少数テールを引くか否かの分散がそのまま CV–LB ギャップになる。

## 結論

1. **−1.9ft は favorable draw で普通に起こる**: 実 per-well 予測の bootstrap で **P(52井≤7.244)=13.4%**(条件付 8.9%)。
   重テール(worst5%=SSE49%)ゆえドロー分散が大きく、7.244 は ~13パーセンタイル=lucky だが異常でない。
2. **「引きすぎ」ではない**: 同一 public 52井で**全 PF 手法が −1.6〜−1.9** を記録済(exp011/023/160)。本NB −1.89 は一族標準。
3. **honest 9.14 = private 期待は不変**: public は worst ~5% テールを取りこぼした draw。private 148井はテールを含むので ~9 回帰。
4. **残る不確実性**: test が構造的に PF-easier(public だけでなく private も)なら private<9.14 もあり得るが、
   **persistence LB(15.88)≈CV(15.91)が test≈train(全体難易度同等)を示す**ため、全体 OOD-easy は否定的。
   → private 本命は依然 thin-tail 自前ブレンド([[exp075]] LB8.640 / [[exp152]] 8.160)。

実装: `analyze.py`(bootstrap/tail/joint/feature)、`results.json`、`fig_bootstrap.png`、`fig_tail_and_size.png`。

## §検証(3エージェント adversarial workflow, raw npz から独立再計算)

**verdict = draw-explanation-sound / confidence high**(3エージェント各々が別RNG・別サンプラで全数値を再現)。

- **数値再現**: full final=9.1364 / persist=15.9099(=公式CV) / P(≤7.244)=**0.134-0.136**(3 seed)/ 条件付=**0.090-0.095**。
  点重み付き=正しい Kaggle 集計(井重みなら6.80=2.3ft 別物)。without-replacement 正しい(with なら0.142)。id 完全整列。
- **z-score 枠**: 観測 LB は final ドロー分布で **z=−1.02**(平均8.97/σ1.70)=**~1σ の favorable draw**、多σ異常でない。
- **クロス手法は単一の共有ドロー**: per-draw corr(sub2_PF, final)=**0.963** → 複数 PF 手法の −1.9 は独立な 13%偶然でなく
  **1つの favorable draw を共有**。だから「全 PF が −1.9」は機序的に必然(リークでも個別偶然でもない)。
- **★seesaw(重要)**: favorable な public-52 を引いた条件下では、**補集合 private-148 は mean 9.20**(p5 7.69/p95 10.99)
  =CV よりむしろ**僅かに悪い**(public が避けたテール井が private に寄る)。直接 148井ドローは mean 9.08, P(≤7.244)=**1.4%**。
  → **private 期待は ~9.1-9.2 で、下振れしない**。
- **代替仮説は全て棄却**: (A)構造 OOD-easy=persistence アンカーが棄却(test≈train, 易ドローは PF発散井を0.38x で under-select=テール回避であり分布シフトでない)。(B)再構成悲観=oracle「真NB=自前最良8.02」でも残差−0.78、−1.9 は埋まらない・fleongg は保守側。(C)層化分割=ドロー分散を**縮める**(P 13.4%→5.8%)ので脅威の逆。
- **★正直な残差 caveat**: 観測の*特定の* joint(final favorable z=−1.02 **かつ** persistence 完全中立 z=+0.06)は marginal 13% より稀(raw joint ~1% / 条件付 ~7-9%)。persistence の絶対ドローσは実は最大(2.10)で blend worst井は persistence にも悪い(overlap39%)ため、「純粋に易しいドロー」なら persistence も ~1.4ft 楽になるはずが、ならなかった。この final 固有性は**blend が LB 分布に*穏やかで良性*の affinity を持つ可能性**を示唆(リークでも有害 overfit でもない・小さい)が、private 期待を ~9.1 から動かさない。
- **K 感度**: P(≤7.244) = 17.9% / 13.3% / 9.8%(K=40 / 52 / 65)。public 井数の仮定に緩やかに依存するが結論不変。

→ **総括**: −1.9ft は ~13%(z≈−1.0)の favorable 52井ドロー+PF一族の共有署名で、**良性**(leak/有害overfit/再構成 artifact でない)。
honest **~9.14 が正しい private 推定**(seesaw で private はむしろ ~9.1-9.2)。本NBは private で 7.2 を保てず、自前 thin-tail ブレンド([[exp075]] 8.64/[[exp152]] 8.02)に負ける。ユーザの懐疑は健全で、小さな良性残差(LB分布への mild affinity)はあるが結論は不変。
