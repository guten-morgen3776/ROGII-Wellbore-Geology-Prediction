# exp101 — GR と pos(= TVT + Z)の関係の可視化(exp050 の GR↔TVT 版を pos で)

🔬 **可視化/診断 exp(スコア改善でなく、ユーザー仮説の図解・実測)**

## 0. 動機(ユーザー提案)

> これまでの GR 系の試みは全て **GR → TVT 回帰** に繋げようとしていた。だが PF は TVT でなく
> **変化の小さい pos(= TVT + Z)** を運動モデルで追い、GR で **dip を補正** することで弱い GR を
> うまく活用していた。従って見るべきは「GR と TVT 変化」でなく **「GR と pos の変化」** の関係であり、
> それを分析すべき。exp050 が GR↔TVT を解析したのと同様の方法で **GR↔pos を exp101 で**。

train 773 井(TVT 真値が全行ある)で実測・図解した。**結論を先に言うと、ユーザーの「pos を追うのが
正しい/GR が dip を直す」という直観は PF の挙動として正しい**が、その**機序は『GR↔pos変化』という
微分関係ではなく『GR↔pos水準』という累積 registration** である、というのがデータの答え(§4.3・§7)。

実行: `python3 EXP/exp101/analyze_gr_pos.py`(自己完結・生 CSV 直読み・全773井・約2分)
ローダ `_pos_data.py`(exp050 の load_well を踏襲し pos / Z / 評価ゾーン / persistence-TVT を追加)。
**独立な敵対的検証**は `probe2/3/4_*.py`(別実装・別手法で本体の結論を再現/反証試行 → §5)。

## 1. 中心の物理 — なぜ GR↔pos は GR↔TVT と「見かけ違うが情報は同じ」か

地質(= typewell GR 曲線)は **TVT で索引される**(pos ではない)。これが全ての出発点:

```
   forward model:  GR_h(MD) = GR_tw( TVT(MD) ) = GR_tw( pos(MD) − Z(MD) )
   chain rule:     ΔGR = GR_tw'(TVT) · ΔTVT = GR_tw'(TVT) · (Δpos − ΔZ)
```

`Z` は評価ゾーンでも **既知(実測)**。よって **GR の変化は Δpos でなく ΔTVT = Δpos − ΔZ に応答する**。
exp050 は `ΔGR ↔ ΔTVT` を見たが、pos に置き換えても `ΔTVT = Δpos − ΔZ` で `ΔZ` は既知差分なので、
**GR が pos について持つ情報は GR が TVT について持つ情報と(既知 Z による再索引を除いて)同一**
— これが本 exp の核心(§4.1・§5・§7)。

## 2. 評価ゾーンの regime(fig2)— 坑井は dip を追うので GR が見るのは小さな残差

| 量(窓W=8ft, 評価ゾーン, 773井プール) | 中央値 \|Δ\| | 備考 |
|---|---|---|
| **\|Δpos\|**(構造) | **0.26 ft** | dip に沿う動き |
| **\|ΔZ\|**(既知) | **0.26 ft** | ビット軌道 |
| **\|ΔTVT\| = \|Δpos−ΔZ\|**(GRが応答) | **0.09 ft** | 残差(ステアリング誤差)|
| `corr(Δpos, ΔZ)` | **+0.78** | 坑井は層に沿う ⇒ Δpos ≈ ΔZ |

評価ゾーンでは坑井が地層に沿って操舵されるため **Δpos ≈ ΔZ**(相関0.78、比≈1)。つまり **TVT ≈ 一定**で、
GR が応答する `ΔTVT = Δpos − ΔZ` は両者の**小さな残差**(0.09 ≪ 0.26)。**坑井が dip に完全追従すると
(Δpos=ΔZ)GR は一定**で、その時 GR は dip の大きさを**何も語らない**。⇒ **GR の変化は dip そのものに
ほぼ盲目**。スケールを上げても比は不変(W=64 でも \|Δpos\|≈\|ΔZ\|=2.1 ≫ \|ΔTVT\|=0.73)。

## 3. 図と読み

| 図 | 内容 | メッセージ |
|---|---|---|
| **fig1** setup | 1井で pos/Z/GR と typewell GR(TVT) + 連鎖律の式 | 地質は TVT で索引・GR は pos−Z を読む(土台) |
| **fig2** regime | Δpos vs ΔZ の hexbin / \|Δ\| 中央値 vs スケール | 評価ゾーンは Δpos≈ΔZ、GR が見るのは小さな残差 ΔTVT だけ |
| **fig3** predictor_test | `corr(ΔGR, 予測子)` の棒 + hexbin | **ΔGR は Δpos でなく ΔTVT=Δpos−ΔZ に応答(0.13)。ΔZを落とすと0.03に=Δpos単体では効かない** |
| **fig4** oracle_vs_operational | 連鎖律相関 真TVT位置 vs persistence位置 × スケール | 真位置では弱信号(0.07→0.40)、**運用 persistence 位置では全スケール≈0(循環)** |
| **fig5** registration | 既知Z掃引で観測GR再現 / オフセット掃引 misfit / argmin回収 | **本当の GR↔pos は『水準 registration』: 既知Zがtypewellを掃引し pos絶対位置を拘束。ただし floor 11.7GR・dominance 1.10 で aliased** |
| **fig6** identifiability | offset/dip 摂動 misfit / dip-grip vs セグメント長 | **GR は per-step では dip に盲目(0.03)。offset も dip も『区間全体の登録』でだけ拘束(dipは長区間で創発)** |

## 4. 主要な定量結果(全773井プール)

### 4.1 決定的検定(fig3 / probe2): GR の変化は Δpos でなく ΔTVT に応答する

`corr(観測ΔGR, 予測子)`(W=8ft, 評価ゾーン, n=1,979,439ペア, 感度 GR' は真TVTで評価):

| 予測子 | 相関 | 解釈 |
|---|---|---|
| `GR'·ΔTVT`(exp050連鎖律) | **+0.133** | 基準(eval限定なので exp050 全点0.24より低い) |
| `GR'·(Δpos−ΔZ)` | **+0.133** | ↑と**完全一致**(ΔTVT≡Δpos−ΔZ, 差0)|
| `GR'·Δpos`(ΔZを落とす) | **+0.031** | **1/4 に激減** ⇒ Δpos 単体は GR と繋がらない |
| `−GR'·ΔZ`(既知Z掃引成分) | +0.050 | 既知の寄与 |
| 生 Δpos / 生 ΔTVT | ≈0 | 感度重みなしは無情報(エイリアス) |

⇒ **GR の変化を pos に繋ぐには『既知 ΔZ を必ず引く』必要がある**。これは
**「GR↔pos変化」=「GR↔TVT変化」+ 既知ΔZ** であり、**target を TVT→pos に変えても GR の新しい
微分信号は出ない**(情報は同一)ことの直接証拠。

### 4.2 oracle vs operational(fig4): 弱い連鎖律も運用では≈0(循環)

| W | 真TVT位置(oracle) | persistence位置(operational) |
|---|---|---|
| 4 | 0.073 | −0.001 |
| 8 | 0.133 | −0.003 |
| 16 | 0.216 | −0.005 |
| 32 | 0.311 | −0.007 |
| 64 | 0.396 | −0.007 |

oracle 連鎖律は**スケールとともに育つ**(0.07→0.40)= 長窓では累積移動が大きく GR 変化に現れる。
だが感度 `GR'(TVT)` を使うには **今いる層序位置 TVT を知る必要があり、それは予測対象そのもの=循環**。
運用 persistence 位置で測ると **全スケールで≈0 に崩壊**(exp050 §8.3 の oracle 訂正と整合)。

### 4.3 本当の GR↔pos = 累積 registration(fig5 / probe3)

- **既知 Z が typewell を掃引** → 構造 pos を真値に置くと予測 GR_tw(pos−Z) が観測 GR を再現
  (例井 230eaaa3 で r=+0.64)。これが pos の**絶対位置**を GR に結びつける機序。
- **評価ゾーン全体でオフセット掃引** → 真オフセットが GR misfit 最小:**±2ft 以内 75.4% / ±8ft 79.0%**。
  ただし **misfit floor = 11.7 GR**(横不均質ノイズ)・**dominance(decoy/true)= 1.10**(真値が辛勝)= **aliased**。
- **★ただし運用 prior では persistence を超えない**(probe3, 80ft セグメント登録):
  | prior(=どれだけ正解付近を知っているか) | pos 登録 RMSE | persistence RMSE | GR の利得 |
  |---|---|---|---|
  | oracle ±2ft(真値付近を知る) | **1.33 ft** | — | 大(prior が良ければ GR が効く) |
  | oracle ±10ft | 5.34 ft | — | 中 |
  | **persistence ±2ft(運用)** | **9.92 ft** | 9.88 ft | **−0.05ft(改善せず)** |
  | persistence ±10ft(運用) | 11.55 ft | 9.88 ft | **−1.7ft(悪化)** |
  ⇒ **GR registration は『既に正解付近にいる(tight prior)』時だけ pos を ~1ft に絞れる。運用の
  persistence prior では persistence を超えない**(GR 単独で絶対測位はできない)。

### 4.4 identifiability(fig6): per-step は盲目 / 区間登録で offset・dip 拘束(dip は創発)

真値周りの摂動 GR misfit は区間全体では offset にも dip にも鋭い谷。だが **dip への拘束はセグメント長
とともに育つ**(一定 dip率 0.01ft/ft での misfit 上昇 = L=50ft で **0.09GR** → 1600ft で **4.98GR**)。
一方 **per-step `corr(ΔGR, GR'·Δpos) = +0.031` ≒ 盲目**。⇒ **GR の pos 情報は微分(per-step)でなく
累積(登録)に宿り、dip は登録の積み上げで創発**([[exp095]] fig7「1step=offset, 複数step=dip創発」と一致)。

## 5. 敵対的検証(probe4: ユーザー steelman を全力で反証)

リード仮説「GR↔pos変化 は GR↔TVT変化 と情報的に同一(既知 Z の再索引)」を**反証**するため、
ユーザー steelman「長スケール/累積で GR が per-step TVT より pos の dip を良く制約する」を独立実装で検証:

- **T1(per-step 連鎖律, W=3..50)**: 全スケールで `chain[dTVT]`(0.05→0.37)≫ `chain[dpos]`(0.01→0.07)。
  pos 枠組みは厳密に劣り、W を上げても改善せず(dZ ノイズ累積で悪化)。
- **T2(累積/積分, L=8..256ft)**: GR積分推定は **cumTVT のみ当たり**(r 0.16→0.21)、**cumPos には当たらない**(r≈0)。
- **★T2b(決定打=部分相関)**: 60井小標本で L=128 が `r(GRest,cumPos)=0.285 > r(GRest,cumTVT)=0.246` と
  **一見 pos 勝ち**の偽陽性。だが `cumPos=cumTVT+cumZ` で評価ゾーンは **`r(cumTVT,cumZ)≈−0.51〜−0.64`**
  (ビットが dip を追うため強い交絡)。**cumTVT を統制した部分相関で pos 優位は完全消滅(≈−0.05)**、
  フル773でも偽陽性は出ない。⇒ GR は cumTVT を超えて pos/dip の**独立情報をゼロ**しか持たない。
- **T3(dip-rate)**: GR由来 rate は TVT-rate(0.218)のみ捉え、pos-rate=本物のdip(0.012)は捉えない。
- **T4(恒等検算)**: `max|(dpos−dZ)−dTVT| = 0`(マシン精度)。

**Probe4 結論: リード仮説を反証できず=支持**。GR↔pos変化 は GR↔TVT変化 と情報的に同一。具体的・
再現的な反例なし。T2b の偽陽性 catch は「dpos≈dZ の交絡で pos が当たって見える」罠を定量的に潰した。

## 6. 既存 exp との交差検証(整合)

| 本exp の値 | 既存 exp | 整合 |
|---|---|---|
| 真TVT での GR misfit floor = **11.7 GR** | [[exp073-gr-match-ceiling]] GR残差 std **11.6 API** | ✅ |
| registration dominance = **1.10** | [[exp074-spike-only-matching]] dominance **1.10** | ✅ |
| GR registration は persistence prior で利得ゼロ | [[gr-registration-standalone-ceiling]] | ✅ |
| dip は累積で創発・offset が主 | [[exp095]] fig7 | ✅ |
| 連鎖律 oracle→operational 崩壊 | exp050 §8.3 oracle 訂正 | ✅ |

## 7. 結論(正直版)— ユーザーの問いへの答え

1. **ユーザーの直観(pos を追う/GR が dip を直す)は PF の挙動として正しい。** だが **その機序は
   『GR↔pos変化』という微分関係ではない**。GR の変化は `ΔTVT = Δpos − ΔZ` に応答し、評価ゾーンでは
   Δpos≈ΔZ なので **GR の変化は dip にほぼ盲目**(per-step pos 相関 0.03)。

2. **target を TVT→pos に替えても、GR の新しい信号は得られない**。`Z` が既知である以上
   `p(GR|pos) = p(GR|TVT=pos−Z)` で、**GR が pos について持つ情報は TVT についての情報と同一**
   (既知 Z による再索引)。fig3/probe4 がこれを定量化:`GR'·Δpos`(0.03)≪ `GR'·(Δpos−ΔZ)=GR'·ΔTVT`(0.13)、
   部分相関で pos の独立寄与ゼロ。**『既知 ΔZ を引く』ことが本質**で、それは「GR↔TVT を見る」のと同じこと。

3. **では PF はなぜ pos を追うのが正しいのか** = **GR の関係が違うからではなく、(a)pos の事前(prior)が
   滑らかだから**(dip でゆっくり=tight な運動モデル)、**(b)GR 尤度が本質的に『水準 registration』で、
   それが既知 Z と `pos = TVT + Z` で素直に合成されるから**。GR の役割は **pos の絶対水準を typewell に
   ピン留めする**ことで(fig5)、**dip 補正は水準ピン留めの累積から創発**する(fig6, exp095 fig7)。

4. **GR↔pos の『本当の』関係 = 累積 registration**:既知 Z が typewell を掃引し、観測 GR 列を合わせると
   pos の絶対位置が ±2ft で 75% 当たる(oracle)。**だが運用 persistence prior では persistence を超えず**、
   **floor 11.7GR・dominance 1.10 の aliasing 壁**は不変([[exp073-gr-match-ceiling]] / [[exp074-spike-only-matching]]
   の天井と同じ)。

**判定**: 🔬 可視化/診断として完了。ユーザー仮説「GR↔pos を見るべき」は**実測した上で精緻化**できた:
**微分(GR↔pos変化)では新信号ゼロ(=GR↔TVTと同一・dip に盲目)。GR の pos への効きは累積 registration
(水準)であり、dip は創発。pos が正しい状態量なのは GR の関係ではなく『滑らかな事前』ゆえ**。
スコアレバーとしては [[exp098]]/[[exp100]] の結着(PF/dip 補正路線は打切り、本命は HGB系)を覆さない。
**次に GR を使うなら「pos の変化」でなく「TVT の絶対 level を typewell に合わせる」([[exp073-gr-match-ceiling]]
の level 補正路線・persistence 事前併用で honest 4.9ft)を狙うべき。**

## 8. 出力ファイル

**本体(6図 + metrics)** — `analyze_gr_pos.py` / `_pos_data.py`(共有ローダ)
- `fig1_setup.png` 地質=TVT索引・GR=pos−Z / `fig2_regime.png` Δpos≈ΔZ、GRが見るのは残差ΔTVT
- `fig3_predictor_test.png` ★ΔGR は Δpos でなく ΔTVT に応答 / `fig4_oracle_vs_operational.png` 運用で≈0
- `fig5_registration.png` ★既知Z掃引の水準 registration / `fig6_identifiability.png` ★per-step盲目/区間でdip創発
- `metrics_summary.csv` ほか `metrics_{predictors,regime,oracle_operational,registration,dipgrip}.csv`

**独立な敵対的検証(別実装)**
- `probe2_chainrule_pos.py` / `probe2_results.csv` / `fig_probe2_corr.png` … 6予測子の独立再現
- `probe3_level_registration.py` / `probe3_summary_seg80.csv` / `fig_probe3_level_registration.png` … prior 別 registration(oracle vs persistence)
- `probe4_adversarial.py` / `t1..t4_*.csv` / `t2b_decisive.csv` / `fig_probe4.png` … steelman 反証試行(T2b 部分相関)
