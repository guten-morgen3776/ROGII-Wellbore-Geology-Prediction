# exp105 — 何が「精度のいい坑道」と「悪い坑道」を分けるのか(good vs bad の判別)

> exp104 の続き(ユーザ依頼: 「外挿なら悪い」が一律でないなら、**何が good/bad 坑道を分けているのか**より深く)。
> exp104 では「失敗の真因は外挿量でなく型井信頼度 knerr + 構造難易度」まで来たが、2つの落とし穴があった:
> **(1) in-sample の重要度は overfit(検証で per-well tree CV R²=−0.009)→ good/bad は必ず honest OOS で問う。
> (2) rmse_flat(=坑井が実際どれだけ暴れたか)は oracle(予測時不明)→ それを近似する leak-free 特徴は何か。**
>
> 本 exp は per-well 特徴を **leak-free / oracle に厳密分離**して生成し、**5エージェント並列分析 × 各主張を独立スケプティック
> (再計算+交絡)で敵対検証**(45エージェント, **21 confirmed / 9 partial / 1 refuted**)。主要3主張は私の独立再計算でも一致。

## 再現
```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp105/exp105_compute.py --procs 8   # exp105_well.{pkl,csv}(leak-free/oracle分離の per-well特徴)
$PY EXP/exp105/a_errtype.py   # ①誤差タイプ -> a_errtype.png
$PY EXP/exp105/b_oos_predict.py # ②honest OOS予測可能性 -> b_oos_predict.png
$PY EXP/exp105/c_knerr_calib.py # ③knerr較正/ゲート -> c_knerr_calib.png
$PY EXP/exp105/d_regional.py    # ④地域(group)構造 -> d_regional.png
$PY EXP/exp105/e_per_regime.py  # ⑤内挿/外挿レジーム別 -> e_per_regime.png
$PY EXP/exp105/master_fig.py    # 統合 -> fig_master_summary.png
```
検算: flat=15.9099 / final=10.6414(exp029一致)。`exp105_well.pkl` は **LEAK-FREE 特徴(knerr系/凸包幾何/dip/近傍幾何/
gr_tw代表性/group_size 等, 予測時に既知)** と **ORACLE(rmse_*/err_bias/level・drift・scatter_frac, eval真値使用=目的変数のみ)** を分離。

---

## 結論(先に)

**「good/bad を分けるもの」は3層に分かれる:**
1. **機序(何が起きているか)= レベルオフセット。** 悪い坑道は dip 外挿の行き過ぎでなく、**評価ゾーン全体が一定量ズレる**。
2. **leak-free 判別子(事前にわかる唯一の手掛かり)= UK が予測する構造変化量(`max_absdrift_pred`/dip)= 難易度の代理。**
   knerr(信頼度)は弱い二次信号、**外挿量・近傍幾何は OOS でほぼ無価値**。
3. **だが大半は予測不能。** leak-free OOS R²≈0.16 に対し oracle 天井 0.43 = **「なぜ難しいか」の大半は予測時に見えない固有のwander**。
   **ゲートで UK→persistence に出し分ける余地は 0.47ft しかなく、全 leak-free ゲートは OOS で悪化(非転移の蜃気楼)。**

---

## ① 機序 — 悪い坑道は「レベルオフセット」(CONFIRMED, fig a / master①)
誤差を per-well で **level(一定ズレ)/ drift(dip傾き誤り)/ scatter(ノイズ)** に分解(符号付 err を md で回帰):
- good→mid→bad→catastrophic で **level割合が 0.31→0.45→0.61→0.75 と単調増**、scatter は 0.52→0.09 と崩壊、**drift はほぼ一定 ~0.19**。
- pooled SSE の **65.5% が level**。catastrophic 39井(全体の5%・SSEの39%)は **77% が level**。レベルオフセットの std は good 2.1ft / bad 13.5ft。
- ★この offset は **両側対称**(48%が正, median bias −0.29ft)・**anchor_tvt と無相関**(r=0.004)→ **符号が予測できず、固定補正では消せない**。
- exp002(誤差の正体=レベルoffset std≈12.7)・[[exp101-gr-pos-is-tvt-relabeled]]/[[exp073-gr-match-ceiling]] の level-registration floor と同一の壁。
- ★重要: これは **oracle 量の事後分解**。「悪い井=レベルオフセット」は**機序であって予測子ではない**(level_frac を leak-free で OOS 予測すると R²=−0.13)。

## ② leak-free 判別子 — 「UK が予測する構造変化量」が筆頭(CONFIRMED, exp104を訂正, fig b / master②)
GroupKFold(tw_group, 5fold)の **honest OOS** で測定:
- ★**最強の leak-free 判別子は `max_absdrift_pred`(UK 自身が先で予測した構造変化の大きさ)。knerr でも frac_extrap でもない。**
  OOS 透過重要度 ΔR²: **max_absdrift_pred +0.178(次の10倍)**, knerr_wmean +0.05, knerr_min +0.03, **frac_extrap −0.0005(≈0)**。順位は seed/fold/model で頑健(magnitude は ~0.16 が中央)。
- 機序: `max_absdrift_pred` は **oracle 難易度 rmse_flat の最良 leak-free 代理**(Spearman **+0.560**)。"UK が大きく動かしたがる ≒ 実際に暴れる井 ≒ 難しい"。
  knerr は rmse_flat と **直交**(Sp≈0.004)= 別軸の弱い二次信号。→ exp104 の「knerr が主役」を訂正: **主役は予測drift(=難易度代理)、knerr は脇役**。
- **トリアージ(分類)は使える**: catastrophic(rmse>20)OOS AUC≈0.75、bad-well(上位1/4)AUC≈0.70。
  ただし高precisionでの recall は低い(catastrophic recall 0.08 @ prec0.50)。「UK が flat に勝つか」は AUC 0.54 で**判別不能**(83%が既に勝ち=分けるものがない)。

## ③ knerr 較正とゲート — 緩い信頼度・出し分けは非転移(CONFIRMED, fig c / master③)
- knerr は**方向は合うが緩い**: Spearman 0.28、分散の ~8–10% しか説明せず、帯内 std 大(最上位decileで CoV 0.90)。
- ★UK にも **confidently-wrong(自信満々に外す)** はある(PF [[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] より小): confident井(knerr下位1/4, 194井)の **17%が rmse>10ft, 20%が persistence に負け**。
  ただし絶対値では confident分位が**依然最良**=これはテール現象。その tell = **大きい max_absdrift_pred + 一方向偏在幾何**。
- ★**ゲートで UK→persistence を出し分けるのは蜃気楼**: oracle per-well 選択の **headroom はわずか 0.47ft**(10.64→10.17)。
  leak-free OOS ゲートは全て**悪化**(knerr閾値 10.65 / 学習 10.70–10.87)。UK は 83% の井で勝ち、負けは SSE の 8.6% のみ=出し分ける相手がほぼ無く、OOS で過剰switch。
  → [[pub-rebuild-lb7295-vs-exp075]] 系・exp012/015/019/024 と同じ「CV利得→LB非転移」。

## ④ 地域(typewell-group)構造 — 弱い・転移しない(CONFIRMED, 1主張 REFUTED, fig d)
- 弱く地域性あり(ICC 0.114, eta² 0.171, 並べ替え検定 p=0.002)だが **分散の 83–89% は group 内**=bad 井はわずかにしか塊らない。
- ★**新規 group には転移しない**: GroupKFold では held-out group の同群井がゼロ→group prior は全体平均に潰れ、leak-free 特徴に**何も足さない**(OOS R² 0.151→0.151)。
  「LOO group-mean prior が効く(R²0.016)」は **cross-fold リークの産物で REFUTED**(honest GroupKFold で R²=−0.006 と符号反転)。region は**記憶ラベルであって転移特性ではない**。
- 小/単独 group は悪い(Sp −0.147)が **半分は外挿/近傍疎との交絡**(PARTIAL)。地図エッジ位置は無関係(dist_center ρ=0.022)、効くのは局所近傍疎(nbdist 0.14)のみ。

## ⑤ レジーム別 — 外挿の good/bad は事前にほぼ読めない(PARTIAL, fig e)
- ★**内挿井は弱く予測可(OOS R²+0.12)、外挿井は予測不能(R²−0.10〜≈0)**。ただし検証で「completely unpredictable は言い過ぎ」(外挿 rank skill Sp+0.23 はある/R²−0.10 は n=157 の HGB過学習で脆い)。
  **正直な読み: どちらのレジームも per-well では大して予測できず、外挿は更に難しい。** = ユーザの「外挿でも良い時がある」の正体 = **構造難易度のくじ引き**(だから frac_extrap は最弱予測子)。
- 良い**外挿井のプロファイル**(弱いが): UK が先に**静かな構造を予測**(低 drift・ほぼ水平 dip)・eval が近傍へ向かう・型井GRが合う。一方向偏在/被覆幾何はほぼ無力。
- 良い**内挿井**: knerr + 予測drift が効き、幾何は完全に無力(コイン投げ, exp104 を OOS で追認)。
- ★**leak-free 2D 規則**「low knerr **かつ** low 予測drift」で **OOS precision 0.674**(base 0.50)の "UK 信頼ポケット"(全井の25%・~67%が実際good)を切り出せる。
  だが **good の2/3 はどんな clean 規則の外**=良い結果は事前に旗を立てられない。

---

## 敵対検証で訂正/補強した点
| 主張 | 結果 | 補足 |
|---|---|---|
| 悪い井=レベルオフセット(level割合が単調増) | CONFIRMED(3手法) | ただし oracle の事後分解=予測子ではない(level_frac OOS R²−0.13) |
| 最強 leak-free 判別子は max_absdrift_pred(>knerr>frac_extrap) | CONFIRMED(順位頑健) | magnitude +0.178 は上振れ、~0.16 が中央。exp104「knerr主役」を訂正 |
| good/bad は大半が irreducible(leak-free OOS 0.16 vs oracle 0.43) | CONFIRMED | 私の独立再計算でも 0.157/0.434 一致 |
| knerr ゲートで UK→persistence 出し分け | CONFIRMED 非転移 | headroom 0.47ft・全ゲート OOS 悪化 |
| LOO group-mean prior が効く(R²0.016) | **REFUTED** | cross-fold リーク。honest GKF で −0.006・符号反転=region 非転移 |
| 外挿は per-well 予測不能 / 内挿は予測可 | PARTIAL | 「完全不能」は誇張(rank skill 残る)、内挿の+0.12 もテール駆動。両者とも弱い |

## スコアへの含意
- **good/bad の事前判別で点を取る筋は薄い**: 大半が irreducible、ゲート headroom 0.47ft、全 leak-free ゲートが OOS 悪化。
  knerr/region/幾何での出し分けは exp012/015/019/024 と同じ非転移。**single UK(K=4)を弄って per-well 信頼度で救う路線は打ち止め**が妥当。
- **残る価値**: `max_absdrift_pred`(=予測drift=難易度代理)は **本線blend/stack の per-well 重み or 特徴**としてなら orthogonal に効く可能性([[exp093-blend-orthogonality-ceiling]] の直交アーム化)。standalone gate でなく **結合器側**で使うのが筋。
- **機序の確定**: 壁は level-registration([[exp101-gr-pos-is-tvt-relabeled]])。UK の bad 井は「全体が一定量ズレる」現象で、その符号は事前不明=空間情報だけでは塞げない。

## 一行サマリ
good/bad 坑道を分ける**機序はレベルオフセット**(全体の一定ズレ, scatter/dipでなく)。**事前にわかる唯一の手掛かりは「UK が予測する構造変化量(=難易度の代理), knerr は弱い脇役・外挿量と幾何は無価値**。
だが **good/bad は大半が予測不能**(leak-free OOS R²0.16 ≪ oracle 0.43)で、**地域性も転移せず、ゲートで出し分ける余地も 0.47ft しかない**(非転移の蜃気楼)。
= 「外挿が悪い」のでなく「**難しい(=大きく動く)井が, レベル方向に, 予測不能に外す**」。
