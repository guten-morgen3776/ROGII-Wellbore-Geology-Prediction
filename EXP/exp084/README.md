# exp084 — saliency(顕著性)重み: 全点平等でなく目立つマーカーだけでlevelを決める honest 773フル

## 施策(ユーザ指摘: DTWは全点平等、人間は目立つものしか見ない)

ユーザ指摘: DTWは全点を平等に扱う。人間は目立つ(distinctive)マーカーしか見ない。平等に扱うな。
→ saliency(顕著性)で重み付けし、退屈な点(level方向にエイリアスする単一地層GR)を無視、際立つマーカーだけが
level/warp を決める。

核心の問い(exp083の決定打を受けて): exp083は「全点平等」で level識別 corr(δ*,δ_true)=0.019(無相関)→自由level探索が
+4.6悪化。**saliency重みにすれば真levelを識別できるか**(=corrが0.02から有意に上がるか)。

実装(exp083 free-level探索×形状DTW warp に saliency重みを追加):
- saliency w_h(列)= |bandpass(GR)| = |smooth(GR,σ40) − smooth(GR,broad250)|(broad trendからの突出=際立つマーカー)。
- 重みモード: equal(平等) / soft(顕著性比例) / hard30(上位30%のみ) / hard15(上位15%のみ)。
- level δ∈[−40,40] 自由探索 → saliency重みコスト最小の level。oracle(真level)+corr(δ*,δ_true)診断。

loader/部品は exp083/exp080 再利用。実行 `EXP/exp042/.venv/bin/python EXP/exp084/run_saliency.py`。

## 結果(honest 773フル) — saliencyでもlevel識別できず

```
[SANITY] persistence       = 15.9099
[ORACLE] 真level+warp       = 11.1981   (level探索完璧なら届く=ユーザ目標~11)

mode      honest pooled  Δ vs pers   corr(δ*,δtrue)  |δ*-δt|<=5
equal           20.5511    +4.6412           +0.019       22.9%
soft            20.5686    +4.6588           +0.040       23.8%
hard30          20.5577    +4.6478           +0.042       24.6%
hard15          20.6987    +4.7889           +0.049       25.6%
```

- **平等(0.019)→顕著性(0.049)で corr はほぼゼロのまま**(0.05は無相関)。hit≤5ftも22.9%→25.6%と誤差程度。
- honest pooled は全saliencyモードで ~20.5(persistenceより +4.6 悪化)。
- = **「目立つマーカーだけを見る」でも真levelを当てられない**。

## なぜ saliency でも効かないか

ユーザの直感(マーカー対比=実際のwell相関の手法)は正しいが、本データでは:
1. **評価ゾーンは単一地層内(exp066: 93%)** = その地層内のGRマーカーは絶対TVT-level方向に**エイリアス**
   (どのlevelでも似た顕著パターン)。distinctiveな縦マーカー(地層境界)は評価ゾーンが滅多に跨がない(exp068)。
2. **マーカーの correspondence が解けない**(exp074: dominance≈1.10で最大マーカーが2番目と1割しか違わず一意識別不可、
   naive対応148ft破綻)。顕著点に絞っても「どの顕著点がどの型井マーカーか」が決まらない。
3. 水平GRの顕著点は**横方向の岩相特徴**でもあり得る(縦TVTマーカーとは限らない, exp073横残差11.6API)。

→ 顕著性で重み付けしても、levelを一意に決める情報がそもそも評価ゾーンGRに無い。

## 結論・採否

**棄却。** ユーザの「全点平等でなく目立つマーカーで」は最も強い地質的直感(=well-log相関の本来の手法)だが、
honest 773フルで level識別 corr は 0.02→0.05(無相関のまま)、pooled ~20.5(persistence比+4.6悪化)。
exp074(スパイクだけのマッチ, correspondence壁)を exp083のlevel識別フレームで再確認。

**GR紐マッチ系 exp078/080/081/082/083/084 で完全網羅・全棄却**: 点/形 × 値/微分 × 自由/DTW ×
persistence中心/自由level探索 × 生/重smooth × ソフト/物理バンド × **平等/saliency重み**。
真levelを与えれば11.2ft(目標)に届く(exp083 oracle)が、その絶対levelはGRから — 平等でも顕著性でも —
識別不能。levelは幾何/近傍井(exp070 13.0)から来るのが唯一の道。
関連: [[gr-registration-standalone-ceiling]] [[exp074-spike-only-matching]] [[exp073-gr-match-ceiling]]
[[exp066-which-is-geometry-not-gr]] 前段 EXP/exp078,080,081,082,083。
