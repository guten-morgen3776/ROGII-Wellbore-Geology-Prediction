# exp175 — public test 集合/分布の逆推定(CV↔LB 関係から)

## 目的

提出を重ねて **各手法の CV(773 honest)↔ public LB(≈52井)対応が固まった**。主力手法で
- **PF 系統**: LB < CV(base 10.72→8.93, selector 10.17→8.67 …)
- **UK 系統**: LB > CV(exp117 augment 10.62→11.52, exp029 K4 10.64→12.00 …)
- **persistence**: LB ≈ CV(15.91→15.88)

この「各手法の LB がどの方向にどれだけズレるか」を **連立制約** とみなし、
**public test(52井)を train 773井の部分集合/再重み付けで再現するとどんな集合・分布になるか** を逆推定した。

## データと手法

- **per-well SSE**: `EXP/exp169/per_well6.csv` の 6-arm force-hidden 残差 Gram 対角 `g_i_i` を
  井別 SSE として使用。pooled RMSE(部分集合 S) = √(Σ_S g_aa / Σ_S n)。
  6 arm = [base(PF exp160), combined(PF), beam, selector(PF exp166), pers, uk(exp117 augment)]。
  **検算**: `g_i_i` を 773 で pool すると honest CV を厳密再現(base 10.7248 / combined 10.5195 /
  selector 10.1683 / pers 15.9099 / uk 10.6217)。※`se_*` 列は SSE ではない(符号付き)ので不使用。
- **LB ターゲット**: base 8.929 / combined 9.153 / selector 8.670 / pers 15.883 / uk 11.523。
- **物性**: `EXP/exp116/well_features.csv`(幾何・PS・型井) + `EXP/exp119/exp119_train_table.csv`
  (seedstd 発散代理・alias 等)を wid で join(773/773 一致)。
- **未fit 検証手法**: U2Net shipped(exp137, CV10.76/LB9.130, LB<CV) と HGB aug_top50
  (exp170, CV8.4275/LB8.853, LB>CV)を **out-of-sample** に予測(fit には未使用)。

スクリプト: `s1_bootstrap.py`(52-draw 分布)→ `s2_reconstruct.py`(min-KL 指数傾斜 + bootstrap
propensity)→ `s3_mcmc_sets.py`(52井部分集合 MCMC)→ `s4_mechanism.py`/`s5_two_lever.py`(機序)→
`s6_holdout_validate.py`/`s7_two_axes.py`(2軸検証)→ `s8_portrait_figs.py`(肖像 + 図)。

## 結果

### 1. signature: 各手法 LB の「random 52-draw 内 percentile」

| arm | family | CV | LB | LB %ile(random 52-draw内) |
|---|---|---|---|---|
| base PF | PF | 10.72 | 8.929 | **20.7%**(favorable) |
| combined PF | PF | 10.52 | 9.153 | 27.8% |
| selector PF | PF | 10.17 | 8.670 | 26.2% |
| **persistence** | anchor | 15.91 | 15.883 | **56.3%(≈中央)** |
| **UK (exp117)** | UK | 10.62 | 11.523 | **75.6%(unfavorable)** |

→ **persistence は中央値(56%)= public は「内在的に易しい井」の集合ではない**(井固有 wander は平均並み)。
PF だけ favorable、UK だけ unfavorable。

### 2. public LB は「favorable sampling とも covariance-aligned shift とも整合」= 片方に断定できない

5 LB を **単一の random 52-draw が同時に再現可能**(全arm |z|<0.5σ を満たす draw が **~1/33**、
最良 draw は base 8.929/uk 11.474 等ほぼ厳密一致)。観測 LB は draw 雲で **Mahalanobis²=1.94
(df5, p=0.857)= 80.7% より中心的 = 典型 draw**。

⚠**しかし敵対検証([major])でこの test は判別力が非対称と判明**(`s9_verify.py`):
- 52-of-773 の組合せ自由度が大きく、**射程内のほぼ任意の LB ベクトルが「到達可能」**(反実仮想
  uniformly易/PF易UK易/PF難UK易 も best-draw zmax<0.2)。
- しかも **逆符号の分布シフト(PF↑ UK↓)も Mahalanobis 1.93 ≈ 観測 1.94 で等しく到達可能**。
  test が棄却できるのは **arm 相関を破る**ベクトルだけ(base低×selector高で m²=50)。
- arm 冗長性で joint 制約は実質 **~1.8 独立軸**(Neff=1.79, base/combined/selector corr 0.93-0.97)。

→ **「public は favorable sampling」は整合的だが、「分布シフトではない」とは言えない**
(covariance 方向のシフトと観測上 区別不能)。**軸ごとに性質が違う**(§4・§7 で後述):
軸1(PF)は favorable **sampling**、軸2(UK)は exp005 の証拠から真の **spatial 分布シフト**の公算。

### 3. min-KL 逆推定(分布 view)= 穏やかな再重み付け

train 点分布に最も近く(KL 最小)5 LB moment を厳密一致させる分布 p_i ∝ q_i·exp(θ·mse_i) を解いた。
- 5 LB を **厳密再現**(gnorm 4e-8)。
- **point-ESS = 691 vs 自然 ESS 722(w=1, 井nが不均一なので基準は773でなく722)= 自然ESSの95.7%を保持
  = 傾斜は穏やか**(母集団を大きく歪めない)。
- propensity(>1=過剰代表)は `mse_base` と **−0.63**、PF `seedstd` と **−0.23**、`mse_uk` と **+0.37** 相関。

### 4. ★機序 = 2 つの直交軸(最重要)

「PF-tail を削るだけ」の単一ノブでは UK が同時に下がってしまい LB(UK↑)を再現できない。
正しくは **persistence を不変アンカー**にした 2 軸:

- **軸1(sampling / favorable)**: **PF-divergence 井(PF≫persistence)を過少代表**。
  train 点 9.7% → public 2.4%(~4x 減)。→ PF 系 LB↓。
- **軸2(spatial / unfavorable)**: **UK-failure 井(UK≫persistence)を過剰代表**。
  train 点 10.2% → public 21.3%(~2x 増)。→ UK 系 LB↑。
- **両者は別集合**(2-lever sweep で全5 LB を rms 誤差 0.20ft で再現; fA=0.20 down PF-div, fB=2.60 up UK-fail)。

**直交性の決定実験**(`s7_two_axes.py`, 敵対検証 CONFIRMED):
- **rank-1(単一方向)再重み付けでは 5 LB を再現不能**(最良 rms 0.68, uk を 1.27ft 外す)。
  **符号が逆の 2 軸**(PF-hard↓ −0.22, UK-fail↑ +0.10)が必要 = 単一軸の人工物ではない。
  PF-tilt と UK-tilt の per-well 重みベクトルは **ほぼ直交(corr −0.016)、別の井集団**上。
- **{base,selector,pers} fit → uk 予測 = 10.628 ≈ CV**(観測 11.523 でない)/ **{uk,pers} fit →
  base 予測 = 10.708 ≈ CV**(観測 8.929 でない)。
- ⚠**「厳密に CV に留まる」は共有 pers arm(uk↔pers corr 0.66)で持ち上げられた過大主張**([minor])。
  pers を落とすと PF-tilt は uk を 10.335(−0.29)へ動かす(PF/UK の MSE は corr ~0.35-0.40 で完全直交で
  ない)。**頑健な結論は弱い版**: 「**どちらの軸も他家系の gap の向き/大きさは再現できない**」。

### 5. ★OUT-OF-SAMPLE 検証(未fit 2手法)

| 手法 | CV | 観測LB | 支配軸 pred | 全5arm min-KL pred |
|---|---|---|---|---|
| U2Net(exp137, LB<CV) | 10.76 | 9.130 | PF軸 **−0.87**(符号◯) | −0.78 |
| HGB(exp170, LB>CV) | 8.4275 | 8.853 | UK軸 **+0.29**(符号◯) | −0.30(符号×) |

- **HGB pooled = 8.4275 が memory CV と厳密一致** → 残差計算の正しさを裏付け(※`d_sub1` は
  apply_pp 後の予測なので "raw-OOF" ラベルは誤記、pre-pp `r_raw`=8.4224。集計は正しい)。
- **各手法は「支配軸」で符号一致**(U2Net=batch回帰で PF軸、HGB=uk117由来で UK軸)。この軸割当は
  **手法の構成(特徴組成)から a-priori に決まり LB を覗いていない**。
- ⚠**重要な限界(敵対検証 [major] を反映)**: **deploy 版(全5arm min-KL)の予測は HGB の符号を外す**
  (−0.30, LB<CV 側; 観測は +0.43)。「UK軸だけ fit すれば +0.29 で符号一致」は **軸を先に選べば**の
  条件付きで、deploy された単一再構成が HGB を当てるわけではない。→ これは **2軸が別物**である
  証拠(単一再重み付けは両立できない)であって、deploy 集合の out-of-sample 検証成功ではない。
- また **HGB は真の out-of-sample でない**(fit arm uk117_d/pf_*_d を入力特徴に含む=fit arm の学習関数)。
  U2Net(exp137)の方が独立性は高い。**magnitude も弱い**(U2Net full-fit pred 9.975 vs LB 9.130=0.85ft
  ミス=favorable gap の約半分)。→ **単一 train 再重み付けで全手法の gap を同時説明はできない**(honest な限界)。

### 6. 物理的肖像(`s8_portrait.csv`)

| 物性(井平均) | PF-div(過少) | UK-fail(過剰) | neither | train |
|---|---|---|---|---|
| seedstd_mean | **6.11** | 2.92 | 3.55 | 3.75 |
| disagree_rms | 13.0 | 11.4 | 7.7 | 8.6 |
| tw_covers_band | 0.45 | 0.54 | 0.61 | 0.59 |
| rmse_pers | 9.24 | 8.23 | 13.6 | 12.8 |
| rmse_base | 19.4 | 7.68 | 6.63 | 7.82 |
| rmse_uk | 7.60 | 12.2 | 8.12 | 8.43 |

- **PF-div 井** = 高 seedstd(seed 発散)+ 型井が eval band を覆わない(過少決定, exp151 と整合)+
  persistence は易しいのに PF が漂流(exp171 "impotent" GR-無力 motion drift)。
- **UK-fail 井** = UK 固有失敗(spatial)、PF/persistence は問題なし。
- **注意**: 再重み付けは **error 空間で定義**され、bulk 幾何(ps_dist/lat_len 等)への写りは弱い
  (public vs train の重み付き平均: seedstd −3.1%, ps_dist +0.1%)。唯一頑健な物理ハンドル =
  PF-divergence 傾向(seedstd)。UK-fail は単一の明快な幾何署名を持たない。

## 結論

**public test の CV↔LB パターンは「PF-divergence 軸で favorable かつ UK-spatial 軸で unfavorable、
persistence は平均並み(むしろ中央より僅か難)」**。決定的なのは **2 軸が性質を異にする**こと:

1. **persistence 難度は train 中央(56%ile)**(易しい井の寄せ集めでは断じてない)。
2. **軸1(PF)= favorable SAMPLING**: PF-divergence 井(高 seedstd・型井 band 未被覆・GR無力漂流)が
   52-draw に少なく入っただけ。**train subset で忠実に再現可**。→ **private 148井では縮む**(大標本回帰)。
3. **軸2(UK)= 真の SPATIAL 分布シフトの公算**: test 井が train 近傍に対し周縁(exp005 で直接測定、
   最周縁 train subset 12.47 でも exp004 LB 14.419 を再現できず)。min-KL は高 mse_uk 井を過重み付けして
   **数値上は uk 11.523 を再現するが、その井は周縁性(ps_dist/lat_len)と無相関(−0.01)= 機序を捉えていない**。
   → **private でも縮まない**(母集団性質)。
4. 2 と 3 は **別集合(直交, weight corr −0.016)**。だから PF が良くて UK が悪い一見矛盾が両立する。

これは既存知見と **整合し統合**: exp005(spatial CV 楽観=test 周縁=軸2)、exp135(PF worst 5% heavy-tail
=軸1)、exp011/160(PF favorable draw −1.8=軸1)。

## 敵対検証(5-lens workflow, `EXP/exp175` scripts 上で実行)

- ✅**CONFIRMED**: Gram 意味論/集計/leak-free、**2軸構造の実在**(rank-1 不能・符号逆2軸必須・重み直交)、
  全数値の正確性、persistence 56%ile。
- ⚠**PARTIALLY_REFUTED(解釈の過大主張3点、上で訂正済)**:
  (a)「分布シフトでない」は非対称 test では言えない → 「favorable sampling と整合、shift も否定できない」に訂正。
  (b) deploy(全5arm)再構成は **HGB の符号を外す**(「UK軸+0.29」は post-hoc 軸選択)→ §5 で明示。
  (c) 軸2は **数値再現可だが機序は spatial shift**(min-KL の井は周縁性と無相関)→ §結論3・§7 で明示。
  → **核(2軸の実在と向き)は堅牢、断定的な母集団解釈のみ後退**。

## 実務含意(private ≈残り148井 への示唆)

- private は 148井 = より大標本 → **軸1(sampling favorable)は縮む**: PF 系の LB−CV −1.8 は
  private で ~honest CV(10.5-11)へ回帰(既存の「PF public 過信禁物」を定量裏付け)。
- **軸2(UK spatial unfavorable)は縮まない**(母集団性質・test 周縁は private でも継続)→
  UK 系は private でも CV より悪い側。**UK 単体を public LB で評価する罠**([[exp161]])の根拠。
- **persistence-internal 手法(GBDT batch, blend 本命 exp094/exp152)は 2 軸とも中立** → CV が
  最も信頼できる指標。**最終選択は 773 honest CV で**(既存方針を再確認)。

## 限界(honest)

- 制約は実質 3 独立軸(PF collinear 3 + UK + pers)で 773 次元重みは **劣決定** → min-KL は
  「最も無主張な」再構成であり **真の public 分布を一意には固定しない**(§5 の magnitude ミスが証拠)。
- 「train 部分集合で数値再現できる」ことは「public が train と同母集団」を意味しない。§5 は
  軸2 に **真の OOD(spatial extrapolation)成分**がある可能性を残す(train subset は周縁性を模倣は
  できるが、それが sampling luck か真の OOD かは LB のみからは分離不能; exp005 の直接幾何測定は
  後者を支持)。
- 図: `fig_exp175_public_reconstruction.png`。
