# exp151 — 無断層 PF発散の機序を onset局所で切り分け：「普通の地層でなぜ PF が大きくズレるのか」

## 動機(ユーザの問い)

[[exp150-faults-explain-minority-of-pf-divergence]] で「PF発散の **78%(196井)は評価ゾーン断層を
持たない**」と判明。**では普通の地層でなぜ PF が大きくズレるのか**。exp096/097/126 が
ある程度やっているが、より細かく原因を切り分けよ、というのが本exp。

既存の到達点と本expの新規性:
- [[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] = seed発散が主因(結果論の相関)
- [[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]] = wide prior支配・GR多峰は背景定数(井全体の集計回帰)
- [[exp126-pf-divergence-rescue-selection-vs-gr]] = 62%は「GR選好」で回復不能(注入ベース)
- **本exp = 各発散を onset局所の診断で機序にラベル付け**し、内訳・トリガー・可約性を出す(集計回帰でなく分類)。

## 方法

`compute.py`: 196無断層big-miss井で、発散onset窓 `[onset, onset+200ft]` の **GRマップ診断**を
真TVT・型井GR・観測GRから data-only 計算(PF非依存):
- `z_true` = |観測GR − 型井GR(真TVT)| / gs … 真TVTでも型井が合わない=**参照(map)失敗**
- `ltrue/max` = 真TVTの尤度 / TVT全域の最尤 … 1=真はGR的に最良
- `p_near` = GR尤度posteriorが真TVT±10ftに乗る確率 … 局在度
- `sd_post_rel` = posterior標準偏差 / 型井TVT幅 … 一様(=0.29)なら局在ゼロ
- `dist_best` = |GR最尤TVT − 真TVT| / `pred_follow_gr` = PFがGR最尤(誤)方向に動いた割合
PF側(seed0, 800粒子)= pred/gap/mindist。`baseline_diag.py`: 全773井の評価中央窓で同診断 →
**発散井 vs 非発散井**で比較(普遍性=背景定数か判定, exp097のsaturation trap回避)。
`classify.py`: 機序分類 + トリガー判別力(exp097/merged結合) + motion-vs-GR-noise検定 + 図。

> **サニティ**: persistence pooled = **15.9099**(exp001一致)、無断層big-miss=196井。

## 結果

### Q1 許容条件: GR は TVT を局在化できない（普遍・背景定数）（[fig1](fig1_permissive.png)）

onset での真の姿(196井中央): **z_true=0.27(小=真は型井GRに合う)・ltrue/max=0.95(高=真はGR的にほぼ最良)**
だが **p_near=0.03(真±10ftに尤度3%)・sd_post_rel=0.276 ≈ 一様分布の0.29**。
→ **GR尤度は型井TVT全幅(~900ft)にほぼ一様に広がり、TVTを絞れない**。真は型井に合うが、~240ft離れた所も
同じくらい合う。= **map失敗でも誤誘導でもなく『過少決定(under-determination)』**。

**しかもこれは普遍**: p_near 発散0.0288 ≒ 非発散0.0284、sd_post_rel 0.276≒0.276(MWU有意差なし)。
→ GR非局在は**全井共通の背景定数**(exp097のdominance≈1と同型)。**発散の判別子でなく、motionが漂流『できる』
許容条件**(GRの手綱が無い)。⚠️唯一 z_true だけは発散井で僅かに悪い(0.229 vs 0.200, MWU p=1e-4)が0.276床に対し微小。

### Q2 機序の内訳: 93% が「過少決定 × 無アンカー motion」（[fig2](fig2_mechanism.png)）

196井を機序ラベルに分類:

| 機序 | 井数 | 割合 |
|---|---|---|
| **U: GR平坦 → motion漂流** | 116 | 59% |
| **U: GR欠損 → motion盲目** | 67 | 34% |
| **過少決定(U)計** | **183** | **93%** |
| M: GR誤誘導(真でなく別TVTを尤度が選好) | 8 | 4% |
| R: map参照劣化(真でもGR合わず) | 5 | 3% |

→ **93%が過少決定+motion漂流**。GRが情報壁になる(M誤誘導+R参照失敗)のは**~7%だけ**。
閾値スイープ(Z_MAP∈0.4–1.0 × LT_LOW∈0.80–0.90)でも U は **80.6–98.5%** で支配的(検証で確認)。
U は『残り物バケツ』でない: 177/196(90%)が positive signature(z_true<0.5 かつ ltrue/max>0.85)を持つ。

### Q3 なぜ「大きく」外すか: 無アンカー momentum の一方向漂流（[fig3](fig3_drift.png)）

onset 前後の符号付き `pred−真` 中央: **−0.56 → −5.68 → −7.68**(pre→post1→post2)。
**段差でなく徐々に・符号一定の一方向漂流**。motionモデル(MOM=0.998 のmomentum乱歩)に **persistence/平均回帰の
アンカーが無い**ため、GR真空の中を一方向に流れ、TVTがほぼ平坦な評価ゾーンで**恒常offsetとして残り**、
toeまでSSEを稼ぐ = **thin-tail([[exp135-simple-pf-per-well-distribution]])/井別offset([[exp141-u2net-beats-hgb-real-not-cv-artifact]])**。

**motion か GR-noise追従か(検証で決着)**: 漂流は **motionで決定的**。d(pred_rel)のlag1自己相関 **0.862**(滑らかなramp)、
d(pred_rel)とd(GR最尤)は **無相関(0.004)** = GR-noiseを step追従していない。漂流の滑らかさ(粗さ0.031) vs
GR最尤の粗さ(433, ~14000倍ギザギザ)。`pred_follow_gr=0.65` は漂流が100%一方向な人工物(独立期待値と一致)で
**追従の証拠でない**。唯一のGR痕跡=型井posteriorの中央leanへの弱いnet-nudge(ρ0.15–0.23)。

### Q4 何が「どの井が発散するか」を決めるか: 弱く・leak-free予測困難（[fig4](fig4_triggers.png)）

649無断層井で Spearman(指標→big-miss): **frac_seed_div +0.28(最強だが循環=seed RMSE散布はPF発散の代理)**。
**循環を除くと leak-free 首位は GR-map劣化**: frac_argmax_far +0.19 / gr_match_oracle +0.18 が
motion/prior(pos_range +0.14 / pos_extrap +0.10 / dip_mismatch +0.08)を**僅かに**上回る。
**GR欠損は無関係(−0.03)**・dominanceは飽和。**どれも弱い(max0.19)**=どの井が発散するかは**leak-freeでほぼ予測不能**
(exp105/exp096 と整合, OOS R²~0.13–0.18)。

## 結論（無断層 PF発散の正体）

**「GRが弱すぎて TVT を絞れない(過少決定)× アンカー無き motion が一方向に漂流」。** 細かく:

1. **許容条件(普遍・不可約)= GR過少決定**: 型井GRは非一意で尤度が一様に近い(exp090スケール不変/exp074
   dominance1.1)。真は型井に合いGR的に最良だが、~240ft離れた所も同じく合う。**GRはどの方向にも手綱を引けない**。
   発散井も非発散井も同じ(背景定数)。これは情報壁で**不可約**([[exp073-gr-match-ceiling]]/[[exp101-gr-pos-is-tvt-relabeled]])。
2. **機序(93%)= motion漂流**: GRが空白なので、PFのmomentum乱歩(平均回帰事前なし)が一方向に滑らかに流れる。
   **段差でなくrampで決定的にmotion由来**(GR-noise追従でない)。←exp097-Bの「過剰移動=persistence事前の欠如」を
   onset局所で機序確認。
3. **「大きく」外す理由**: 真TVTが平坦ゆえ一度ずれた offset がtoeまで残り、少数井が全SSEを支配(thin-tail)。
4. **トリガー(どの井)**: 弱く・leak-free予測困難。seed/motion不安定が最強(循環)、leak-freeではGR-map劣化が僅差首位、
   GR欠損は無関係。→ **個別井の事前予測は望み薄**(exp105と整合)。

**exp126「62%はGR選好」の精緻化**: GRが**誤った層を選好(mis-attraction)**しているのは僅か4%。
正体は GRが**正しい層を選好できない(過少決定)**=93%。「GR-preference for a wrong layer」でなく
「**no preference for the right layer**」。

**可約性(正直に)**: GR弱さは不可約。motion漂流は **gated shrink/直交blend([[exp135]])や persistence-anchored
motion事前([[exp149]])で抑制可能**。**但し『persistenceが勝つ』意味ではない**: 196発散井でも PF は
persistence に52%で勝ち(中央 pf−persist=−0.52)、真は実際に~12ft動く(persist RMSE 11.78)。
=**bias-variance/過剰外挿のcalibration headroom**であり、**どの井が暴走するかleak-free予測が難しいため
実現利得は限定的**(thin-tail非転移の前科[[exp124-blend-search-joint-hgb-gate]]/[[exp132-pf-combined-reference-thin-tail]])。
**より粒子を増やす/GRを鋭くする/beam は効かない**(exp097粒子/seedスイープ無効・GR局在不能・
beamは回復可能tailのみ[[exp126]])。

## 敵対的検証(4レンズ×独立再計算)

数値は再現一致、core thesis 確認、**5点を本文に反映**:
- **独立再計算**: C1(普遍性)・C2(onsetプロファイル)・C3(93%)・C4(トリガー)・C5(漂流署名)すべて再現。
- **motion-vs-GR**: 漂流は motion で**決定的**(粗さ0.031 vs GR最尤433=14000倍/step無相関0.004/follow=独立人工物)。
- **反映した補正**: ①トリガー=frac_seed_div循環→leak-free首位はGR-map劣化(motion単独でない) ②z_trueは『幅』普遍だが
  真fitは僅かに悪い(MWU p1e-4) ③「93%可約」は『persist勝つ』でなくheadroom(PF52%勝) ④M/U境界は閾値に脆い
  (U支配は頑健) ⑤reducibilityのpf/persist値は196発散井サブセットの値(全井ではpf~5.3/persist~10.6)。

## ファイル

- [compute.py](compute.py) … onset窓GRマップ診断+PF → `onset_diag.csv` / `onset_traces.parquet`
- [baseline_diag.py](baseline_diag.py) … 普遍性比較 → `baseline_diag.csv`
- [classify.py](classify.py) … 機序分類+トリガー+motion検定 → `stats.json` / `mechanism_labels.csv` / fig1–4
- [fig1_permissive.png](fig1_permissive.png) / [fig2_mechanism.png](fig2_mechanism.png) /
  [fig3_drift.png](fig3_drift.png) / [fig4_triggers.png](fig4_triggers.png)
