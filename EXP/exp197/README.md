# exp197 — exp117 UK に exp195 の収縮ブレンド(ドナー距離適応 κ)を適用した提出

> 依頼(ユーザ): exp195 の洗練された収縮ブレンドを exp117 に適用した予測の提出用 ipynb を作成。

[exp196](../exp196/README.md) の結論＝「UK の生ドリフト信号は exp195 より良いが、UK 出荷時の収縮
(`damp×exp(−dist_from_PS/40000)` blend)が下手で ~1ft 捨てている」を受け、**UK のドリフト信号はそのままに、
収縮だけを exp195 の κ に差し替えた**提出物。

## 手法
exp117 UK（augment 近傍 + 6 地層面クリギング + PS anchor）で得た生ドリフトに、exp117 の damp×blend の代わりに:

```
pred = anchor + cumsum( κ[bin(donor_dist)] · Δdrift_step )
```
- **κ** = ドナー距離5ビン別ゲイン（geometric モデル ⇄ persistence の距離較正ブレンド、per-step, 全773 train で LS-fit）
- **donor_dist(軸A)** = 各 eval 点 → 最近傍参照井(augment で選んだ K=4 近傍井)までの距離
- κ=0→flat persistence / κ=1→UK モデル全開。遠ドナーで κ を下げて persistence へ退避。

VGM・train grouping・κ は NB に埋め込み（self-contained, ネット不要）。test group 照合は exp117 と同一の保守設計。

## 結果（honest 773 CV, `verify_uk_kappa.py`, nested-LOO κ で leak-free）

| 手法 | honest 773 pooled RMSE |
|---|---|
| persistence(flat) | 15.9099（検算一致=ハーネス健全） |
| exp117 UK deployed (damp×blend) | 10.6217 |
| exp195 (K16-kNN + κ) | 9.7766 |
| **★exp197 = UK ドリフト + κ（軸A 最近傍参照井）** | **9.4091** |
| （参考）軸B 最近傍15制御点 | 9.5676 |

- **exp117 UK 比 −1.213ft / exp195 比 −0.368ft** = 地質手法族の honest CV 新 SOTA。
- 収縮以外(近傍選択・クリギング・anchor)は exp117 と完全同一。差は「damp×blend → κ」だけ。
- global κ（軸A, 埋込）= `[0.772, 0.750, 0.850, 0.629, 0.336]`, KBINS=`[0,750,1500,2500,4000,∞]`。

## 提出 NB
[submission_exp197_uk_kappa.ipynb](submission_exp197_uk_kappa.ipynb)（生成元 [make_submission_nb.py](make_submission_nb.py)）
- cell0 にアタッチ必須データ表（コンペデータ `/kaggle/input/competitions/rogii-wellbore-geology-prediction`, CPU, 出力 `submission.csv`）。
- パスは明示候補ハードコード + `/kaggle/input/**` glob + ローカル `input/` フォールバック。
- **ローカル検証済**: 773 train で reference 構築 → 3 sample test を group 照合(3/3 matched) → `submission.csv` 14,151 行・
  id 完全一致・NaN 0・TVT 範囲 11589–12228。出力例 [submission_local_sample.csv](submission_local_sample.csv)。

## LB 実測(2026-07-07 提出): public LB = 11.367（CV−LB ギャップ +1.96 = 史上最大級）
- exp117 UK(LB 11.523)比 **−0.156 改善**だが、**元公開NB exp195(LB 10.793)より +0.574 悪化**。
- CV 順位(exp197 9.41 < exp195 9.78 < UK 10.62)は **LB で反転**(exp195 10.79 < exp197 11.37 < UK 11.52)。
- 予告どおり UK 族=public-unfavorable([[exp175]]軸2)の非転移だが、ギャップ +1.96 は「パラメータ差」では
  説明つかない大きさ。機序分析は **[gap_analysis.py](gap_analysis.py) / [fig_gap.png](fig_gap.png)**: exp197 は κ で **UK の空間ドリフトを
  exp195 より強く信じる**(κ遠bin 0.34 vs exp195 0.11)。UK ドリフト=絶対面クリギング+大域線形trend で
  **spatially fragile(端/疎で外挿暴走)**、public の spatial shift で崩れ、信じた分だけ損。exp195 は自分の
  弱い局所ドリフトを遠方で κ→0.11 で捨て persistence(gap≈0 の転移安全基線)へ退避 → gap 小。

## CV-LB ギャップの機序分析（[gap_analysis.py](gap_analysis.py) / [fig_gap.png](fig_gap.png)）

「train では UK が良いのに LB がここまで変わるのはパラメータ差では説明つかない」というユーザの直感は正しい。
**決定的テスト = 空間ブロック holdout**（773 井を均等 16 ブロック=各~48 井≈public 52 に分け、各ブロックを
丸ごと除外して予測 → そのブロック井のドナーは片側だけ＝**外挿条件**、public の spatial subset の相似形）。
vs 通常のランダム LOO（全方位に密ドナー＝**内挿**）。

| 手法 | ランダムLOO | 空間ブロックholdout | 劣化Δ | 実LB |
|---|---|---|---|---|
| persistence | 15.910 | 15.910 | **+0.00** | 15.883 |
| exp117 UK | 10.622 | 16.881 | **+6.26** | 11.523 |
| exp197 UK+κ | 9.360 | 14.900 | +5.54 | 11.367 |
| exp195 K16-kNN | 9.709 | 14.657 | **+4.95** | 10.793 |
| 平均ドリフト量 \|pred−anchor\| (LOO) | UK 7.06 / exp197 **9.11** / exp195 8.66 ft | | | |

**分かること**:
1. **CV-LB ギャップは実在する空間手法の脆さで完全に説明できる**（パラメータ差ではない）。空間シフト(片側ドナー)を
   与えると全空間手法が **+5〜6ft 劣化**、persistence だけ不変(Δ0)。ブロック holdout の順位(**exp195 14.66 < exp197 14.90 < UK 16.88**)は
   **実 LB の順位(exp195 10.79 < exp197 11.37 < UK 11.52)を再現**。ブロック holdout は実 LB より過激(donorを全除去)なので
   絶対値は大きいが、方向と順位が一致＝機序が本物。
2. **UK は最も脆い**: ブロック holdout で **16.88＝persistence(15.91)より悪い**。UK ドリフト=絶対面クリギング+**大域線形trend**で、
   端では trend が**外挿で暴走**(overshoot)。exp195 の**局所 kNN** ドリフトは bounded で、遠方は κ→0.11 で persistence へ退避＝
   最も劣化が小さい(14.66)。
3. **なぜ exp197 の実 LB ギャップ(+1.96)が最悪か**（UK のブロックΔの方が大きいのに）: exp197 は κ が **UK の脆いドリフトを最も強く信じる**
   (平均ドリフト量 9.11 > UK deployed 7.06)。UK deployed は皮肉にも出荷時の過剰収縮(実効ゲイン0.607)で**脆いドリフトへの依存を減らし**、
   LB ギャップを +0.90 に抑えていた。exp197 は「UK の脆い信号 × 高い信頼」＝最大露出で +1.96。

**結論**: exp197 の失敗＝「CV で良く見えた UK の空間ドリフトを κ で強く信じたが、そのドリフトは spatially fragile で
public shift に転移しなかった」。exp195 のギャップが小さいのは「**自分の弱い局所ドリフトを遠方で捨て persistence
(gap≈0 の転移安全基線)へ退避する保守設計**」ゆえ＝地質推定が優れているからではなく、**不確実な所で張らないから**。
これは [[exp175]]軸2「UK=spatial shift で public 罰」の直接的な作動機序。

## 信用度スイープ:「UK を exp195 くらいしか信用しないとどうなるか」+「private で回帰するか」
（[trust_sweep.py](trust_sweep.py) / [fig_trust_sweep.png](fig_trust_sweep.png)）

UK 生ドリフトを一度計算しキャッシュ、収縮の強さ(=信用度)を掃引して **内挿(ランダムLOO=従来CV)** と
**外挿(空間ブロック holdout=test/private の spatial shift 相似)** を両測。

| schedule | 平均\|drift\| | 内挿LOO | 外挿block | 転移損Δ |
|---|---|---|---|---|
| persistence(信用0) | 0.00 | 15.910 | 15.910 | **+0.00** |
| UK+exp197 κ(信用強=提出版) | 9.11 | **9.360** | 14.900 | +5.54 |
| **UK+exp195 κ(信用弱)** | 8.07 | 9.742 | **13.952** | +4.21 |
| UK×α=1.0(全信用=収縮なし) | 11.95 | 10.390 | **25.549** | +15.16 |
| UK×α=0.6 | 7.17 | 9.883 | 17.551 | +7.67 |
| UK×α=0.2 | 2.39 | 13.361 | 14.485 | +1.12 |
| exp195(自ドリフト+κ) | 8.66 | 9.709 | 14.657 | +4.95 |

**Q1「UK を exp195 くらいしか信用しないと?」→ exp195 と同じ regime に収束する（内挿CV 9.41→9.74 に悪化、
外挿は 14.90→13.95 に改善）。** UK+exp195κ は exp195 と内挿ほぼ同、外挿は **むしろ良い(13.95<14.66)**
＝UK の生ドリフトは exp195 より本質的に良い([exp196](../exp196/README.md))ので、同じ保守収縮なら exp195 を弱ドミネート。
→ 実 LB は exp195(10.79)近辺〜僅かに良い見込み。**提出版の 9.41 CV は捨てることになる**（内挿と外挿は trade-off）。
保守版 NB = [submission_exp197b_uk_kappa195.ipynb](submission_exp197b_uk_kappa195.ipynb)。

**Q2「private で回帰する失敗か / train でいいだけか」→ 系統的 spatial 失敗＝private でも回帰する。**
- 外挿(空間ブロック)劣化は **train のみで leak-free に測っても** 全 drift-信用スケジュールで大(+4〜+15)、persistence だけ 0。
  ＝public 52井の draw ではなく、**手法×フィールド空間構造の系統的な脆さ**。private(残り~148 test井)も同じ shift 分布から引かれる以上、同様に罰される。
- ★正体は「CV が偽(leak/overfit)」ではなく「**CV は内挿を測るが test は外挿を要求する**」ミスマッチ。9.41 は本物の内挿値だが test 予測子としては誤導。
- α=1.0(全信用)で外挿 **25.55**（persistence 15.91 より遥かに悪い）＝UK の大域線形trend が端で外挿暴走する物理を露呈。
- **結論**: この地質空間手法族の転移可能な天井は ~10.8 LB / ~9.7 CV で、信用度をどこに置いても超えられない
  （内挿と外挿の trade-off frontier 上を動くだけ）。exp197 の 9.41→11.37 は「内挿で稼いだ CV が外挿の test に乗らない」典型。

## 外挿ゲート:「内挿/外挿(事前に分かる)で信用度κを調整」の検証
（[extrap_gate.py](extrap_gate.py) / [hull_test.py](hull_test.py) / [fig_extrap.png](fig_extrap.png) / [fig_hull.png](fig_hull.png)、2敵対エージェント検証済）

ユーザ案: exp195 の κ は**ドナー距離**で収縮するが、距離は「遠いが全方位＝疎な内挿(UK可)」と
「近いが片側＝端の外挿(UK暴走)」を混同する。外挿検知は leak-free 幾何で test でも計算可 → 距離より良いゲートになるはず。

**検証**: UK 生ドリフトを3条件で計算(LOO=密ドナー/block=ブロック除去=遠+片側/**half=方向半平面除去=近いが片側だけ**)。
leak-free 検知量 = donor_dist(exp195軸) / one_sided(最近傍12井方向ベクトル和) / leverage / **krig_var(UKクリギング分散=原理的外挿信頼度)** / **convex-hull 符号付距離(=教科書的な内挿/外挿)**。

**[A] UK 破綻(per-well誤差)の予測力(corr / 距離統制の偏相関)**:
| 条件 | dd | one_sided | leverage | krig_var | hull_frac_out |
|---|---|---|---|---|---|
| block(遠+片側) | **+0.48** | +0.18 (偏0.065) | +0.23 (偏0.195) | +0.42 (偏0.065, dd相関0.81) | +0.39 (偏0.198) |
| half(近いが片側) | **+0.42** | +0.21 (偏**0.136**) | +0.13 (偏0.13) | +0.24 (偏0.057) | (偏<0) |

**[B] κ ゲート transfer(honest well-2-fold, LOO/block/half)**:
| gate軸 | LOO(内挿) | block(外挿) | half(片側) |
|---|---|---|---|
| **κ(donor_dist)=exp195軸** | 9.58 | **14.02** | **12.04** |
| κ(krig_var) | 9.57 | 14.05 | 11.99 |
| κ(one_sided) | 10.49 | 15.11 | 12.77 |
| κ(convex-hull) 単独 | – | 15.0–15.2 | – |
| κ(dd × krig_var/hull) 2D | 9.51 | 14.05–14.20 | – |

**結論(2エージェント検証)**: 🔴 **外挿ゲートは距離ゲートを超えない**。
- ★**ユーザの機序は本物**(距離＝外挿ではない): 距離を分離した半平面条件で one_sided の偏相関が倍(0.065→0.136)、
  hull_frac_out も距離独立の信号(+0.198)を持つ。「距離＝外挿性」は言い過ぎ。
- **だが弱すぎてゲートにならない**: one_sided/leverage/krig_var/convex-hull いずれも κ ゲートで距離に**同点か悪化**。
  hard binary ゲート(閾値超で強制persistence)でも距離が最良で、smooth κ(12.04)が全 hard ゲート(≥13.47)を上回る
  ＝破滅井は**段階的な集団で綺麗に切れない**。worst井の precision@20 も dd 0.50 > krig_var 0.40 > one_sided 0.30。
- → **距離は既にこのフィールドの外挿脆さのほぼ十分統計量**。exp195 のドナー距離 κ が近似最適で、明示的外挿ゲートの上積みは無い。

**⚠正直な限界**: block/half は one-sidedness を**全773井に一様に人工付与**するが、実 public/private の外挿は
**フィールド端の~20-50井に集中**する公算。pooled-RMSE(検知量間の差~0.05ft)はその少数集団の利得を解像できない
＝「**検出可能な改善は無い**」であって「**証明として皆無**」ではない。未検の唯一の筋＝真の hull 境界井の部分集団だけで測る。

## exp197b LB=11.094 の再分析: 信用度か、ドリフト予測か（[drift_vs_shrink.py](drift_vs_shrink.py) / [fig_drift_vs_shrink.png](fig_drift_vs_shrink.png)）

exp197b(UK ドリフト+κ) LB=11.094 が exp195(kNN ドリフト+同κ) LB=10.793 に届かない理由。
★**exp197b と exp195 は κ が完全同一** `[0.812,0.722,0.618,0.372,0.109]`。違いは**ドリフト源だけ**(UK 絶対面クリギング vs kNN 脱投影レート)。

**LB 分解**: exp197(11.367) →[**−0.273 信用度↓**]→ exp197b(11.094) →[**−0.301 ドリフト源 UK→kNN**]→ exp195(10.793)。

| | train honest LOO | public LB |
|---|---|---|
| UK ドリフト + κ195 (=exp197b) | 9.7418 | 11.094 |
| kNN ドリフト + κ195 (=exp195) | 9.7087 | 10.793 |
| 差 (UK−kNN) | **+0.033**(ほぼタイ) | +0.301 |

**★52井 bootstrap（train per-well 誤差で UK−kNN pooled RMSE 差の分布）**: mean +0.07, **sd 0.79**,
95%帯 **[−1.78, +1.40]**, P(差>0.30)=**0.41**。→ **実測 LB 差 +0.30 は 52井ドローノイズ帯にすっぽり収まる**。

**結論**:
1. exp197b→exp195 の差は κ 同一なので **100% ドリフト源**の差（信用度ではない）。
2. **だがそのドリフト源の差(+0.30)は 52井 public のノイズ(±~1.5ft)内**。train でも UK と kNN はタイ(9.742 vs 9.709)。
   → **UK ドリフトと kNN ドリフトは統計的に等価**。「exp197b が exp195 に届かない」は**実質ノイズ**で、UK<kNN の実差ではない。
3. ユーザ仮説「train は UK 優勢 / public は kNN 優勢」は**不成立**（train はタイ、public はノイズ）。※exp196 の「UK がやや優勢」は
   各信号に**最適な κ を個別 fit した場合**の話。共有 κ195(kNN 用に最適)では UK が僅かに不利になりタイ。
4. **実在しうる唯一の効果は信用度(shrinkage)**: exp197→exp197b の −0.273 は「信じすぎを緩めると転移改善」の予測方向と機序(gap_analysis)に一致（ただしこれも 52井ノイズ内で確証はできない）。
5. ★**大局**: 我々はこの数手、~0.3ft の LB 差に意味を読み込んでいたが、それは **52井 public の ±1.5ft ノイズ内**。
   地質空間手法族(UK/kNN・各収縮)は **train ~9.7 / public ~10.8-11.1** に張り付いており、この中の差はノイズ。実利は blend([[exp178]] 8.0)側。

![drift vs shrink](fig_drift_vs_shrink.png)

## 坑道別精度分布と public/private 見込み（[perwell_dist.py](perwell_dist.py) / [fig_perwell_dist.png](fig_perwell_dist.png)）

exp195(kNN+κ195) と exp197b(UK+κ195) の per-well RMSE 分布（train honest LOO, κ 同一）:

| | pooled(train) | LB(public) | median | p95 | max | 裾集中(worst5%/10%坑井が pooled SSE の) |
|---|---|---|---|---|---|---|
| exp195(kNN) | 9.709 | 10.793 | 6.18 | 17.1 | 55.9 | 39% / 52% |
| exp197b(UK) | 9.742 | 11.094 | 6.47 | 17.3 | 54.8 | 36% / 49% |

→ **2手法の坑道別分布はほぼ同一**（別手法でなく等価）。**重い右裾**で、pooled は worst 5-10% の破滅井に律速＝**52井プールはドローに極めて敏感**。

**public のずれ（train~9.7 → public 10.8-11.1, gap +1.1-1.35）の正体**:
- 52井(public相当) bootstrap（train per-well 誤差から）: pooled 帯 exp195 [7.4, **9.2中央**, 13.3] / exp197b [7.6, 9.4, 13.0]。
  **public LB は帯の右裾(exp195 P(≥10.79)=0.20≈80%tile / exp197b P(≥11.09)=0.13≈87%tile)＝帯内**。
- → **public のずれは"不運な重テールドロー"で説明可能**（系統shiftと断定できない）。persistence が public15.88≒train15.91(gap−0.03)で
  **level/offset の系統shift無**なのも整合＝test は概ね train 分布、public 52井がたまたま破滅井を多く引いた公算。

**private(148井) でどうなりそう**:
- public と private は 200test の**相補集合**。public が高ドローなら private は低い(相殺)。
- シナリオA(test~train, full200≈train 9.71 → 相補で復元): private ≈ **9.3**(両手法)。
- シナリオB(系統shift, full200≈public): private ≈ public 10.8-11.1。
- 実務レンジ **exp195 ~9.3–10.8 / exp197b ~9.2–11.1**。★persistence の gap−0.03 と 52井bootstrap(public=右裾ドロー)から **A 寄り＝private は public より下振れ(~9.3-10)し public LB は難易度を過大評価している公算**。
- ★2手法の private 順位は等価（差は[[drift_vs_shrink]]どおりノイズ）＝どちらを private 用に選んでもコインフリップ。

![perwell](fig_perwell_dist.png)

## 再現
```bash
python3 EXP/exp197/verify_uk_kappa.py    # honest 773 CV 検証 + global κ 出力(~1分)
python3 EXP/exp197/make_submission_nb.py # 提出 NB 2種生成(信用強 exp197 / 信用弱 exp197b)
python3 EXP/exp197/gap_analysis.py       # CV-LB ギャップ機序(空間ブロック holdout, ~3分)
python3 EXP/exp197/trust_sweep.py        # 信用度スイープ(内挿vs外挿 trade-off, ~2分)
python3 EXP/exp197/extrap_gate.py        # 外挿ゲート検証(検知量×holdout, ~6分)
python3 EXP/exp197/hull_test.py          # convex-hull 検知量ゲート(~6分)
```

## 関連
[[exp196-uk-vs-exp195-mechanism]] [[exp195-k16-spline-knn-honest-978]] [[base-is-exp117-not-dist-top4]] [[exp175-public-test-two-axis-reconstruction]]
