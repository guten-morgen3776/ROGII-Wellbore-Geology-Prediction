# exp083 — 大域TVT-levelシフト(値域を動かす)×形状DTW warp honest 773フル【系列の決定打】

## 施策(ユーザ指摘の核心: DTWだけでは不十分、TVT値域を動かせ)

ユーザ指摘: exp081/082はバンドをpersistence中心に置き「TVTの値域(level)を動かさない」。誤差主成分は
level offset(13.1ft)。DTWの引き伸ばし(warp)は良いが、それだけでは本質的改善にならない=「TVT値域そのものを
大域シフトして正しいlevelを探す」自由度が要る。

実装:
- **外側: 大域levelシフト δ∈[−40,+40]ft を自由探索(=値域を動かす, 先験penaltyなし, 純粋に形状一致で選ぶ)**。
- 内側: 各δで band中心=last_known+δ の小バンド(±8ft=within wander)内で形状DTW warp(z正規化微分=形)。
- δ* = 形状一致コスト最小のlevelを選択(honest)。
- **決定的診断(oracle)**: 真level δ_true=(eval真TVT平均−last_known) を与えてwarpした天井 + corr(δ*,δ_true)。

loader は exp080(torch非依存複製)再利用。実行 `EXP/exp042/.venv/bin/python EXP/exp083/run_level_dtw.py`。

## 結果(honest 773フル, pooled RMSE ft) — 系列の結論

```
[SANITY] persistence                       = 15.9099   (公式一致=健全)
[honest] free-δ level探索 + 形状DTW         = 20.5511   (Δ vs pers +4.64 悪化)
[ORACLE] 真level δ_true + 形状DTW warp      = 11.1981   ← ユーザ目標~11に到達!
[診断]   corr(δ*選択level, δ_true真level)   = +0.019    (≒無相関)
         |δ*-δ_true|<=5ft の井 = 22.9%, δ* RMSE=18.6ft (δ_true RMS=12.8より悪い=ランダム以下)
```

## 解釈(ユーザのアイデアの完全な分解)

1. **ユーザは正しい: 値域(level)を動かすのが鍵**。真levelさえ分かれば形状DTWで **11.20ft**(目標達成)。
   level offset(13.1ft)が誤差主成分で、ここを当てれば大改善する、という指摘は定量的に正しい。
2. **だが GR形状は絶対levelを識別できない**: corr(δ*,δ_true)=0.019≒0。自由探索は確信を持って間違ったlevelへ
   行き(δ* RMSE 18.6ft=δを0に置く12.8より悪い)、honestでは 20.55ft とpersistenceより大幅悪化。
   = exp073「GRは絶対測位でなくlevel補正」/robust-stats「corr(GRシフト,真level)≈0」を形状DTWでも再確認。
3. **warp(引き伸ばし)自体も within wander を救えない**: oracle(真level)+warp=11.20 は **within床9.04(真levelで
   flat予測)より悪い**=warpはノイズを足す。GRで縦wanderも復元できない。

→ 唯一の勝ち筋は「正しいlevelを当てる」ことだが、それは **GRでなく幾何(構造)の仕事**。
exp070の近傍幾何が level を部分的に当て persistence15.9→13.0。GRはその上に直交情報を持たない(exp070でGR+幾何=幾何)。

## 結論・採否

**棄却(だが系列の決定打=最も明快)。** ユーザの「値域を動かす(level shift)+DTW warp」は概念的に正しく、
**真levelを与えれば目標11.2ftに到達する**ことを実証。本質的な壁はただ一つ「**絶対TVT levelがGRから識別できない**」
(corr0.019)。評価ゾーンが単一地層内(exp066: 93%)でGR形状がlevel方向にエイリアスするため、どのlevelに置いても
形状一致度が似てしまい、正しいlevelを選べない。levelは幾何/近傍井から来る(exp070 13.0)のが唯一の道。
warpも within を救わない(oracle11.20>within床9.04)。

**GR紐マッチ系 exp078/080/081/082/083 で完全網羅・全棄却**: 点/形 × 値/微分 × 自由/DTW × 生/重smooth ×
ソフト/物理バンド × persistence中心/自由level探索。standalone GRで11ft不可、勝ち筋はlevel=幾何。
関連: [[gr-registration-standalone-ceiling]] [[exp073-gr-match-ceiling]] [[exp066-which-is-geometry-not-gr]]
前段 EXP/exp078,080,081,082。
