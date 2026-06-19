# exp086 — 「真のTVT値域(min〜max)」を与えた時のDTW推論 honest 773フル

## 施策(ユーザ指摘の修正 + 検証)

ユーザ指摘(正鵠): exp083の"oracle"は真levelとして「平均(中心)」しか与えず warp を ±8ft に制限していた
→ within wander(≈9ft)が±8を超える井で予測が頭打ち=平坦≒persistence張り付き(=実装欠陥)。
「真のTVT区間(値域)が分かるなら予測の値域もそれに合わせ広がるべき」。

本実験: per-well band = 真の[min,max](+margin), slope緩め(3ft/col) で DDTW。値域を埋められるか + 正しく埋まるか。
比較: persistence / within床(真平均でflat) / mean±8(exp083) / 真値域+DDTW。

loader/DDTW部品は exp083(run_level_dtw)再利用。
実行 `EXP/exp042/.venv/bin/python EXP/exp086/run_truerange.py`。出力 fig_truerange.png。

## 結果(honest 773フル, pooled RMSE ft)

```
[SANITY]  persistence            = 15.9099 (公式一致)
[within床] 真平均でflat            = 9.0354  ← levelを知り平坦予測 = 賞金の上限
[exp083]  mean±8 oracle(張り付き)  = 11.1981
[exp086]  真値域+DDTW(広がる)       = 16.1022  ← 広がったが persistence より悪化!
```

予測値域(span)の検証:
```
真span 中央値=26.4ft / mean±8予測 span=7.5ft(±8で頭打ち) / 真値域予測 span=19.5ft(広がった)
```

## 解釈(ユーザの2つの問いへの回答)

**Q1「真levelを与えてもpersistenceに張り付くのは何故?」**
→ A: ユーザ指摘どおり**実装欠陥**。exp083は真の「平均」しか与えず±8ftに制限したので、wander>8ftの井で
予測が平坦化(予測span 7.5ft « 真span 26.4ft)。真の値域を与えれば広がる(span 19.5ft)。

**Q2「真の値域が分かれば赤の値域も広がって合うはずでは? DTWがおかしい?」**
→ A: 値域を与えると赤は**確かに広がる**(7.5→19.5ft)。しかし RMSE は **11.20→16.10 と悪化**。
fig_truerange.png で赤は緑帯(真値域)を埋めるが、**緑(真TVT)の軌道に沿わず範囲内を誤って埋める**。
**DTW自体は正常**(GR形状一致が最大の配置を忠実に発見)。問題は目的関数=「GR形状一致」が「真TVT位置」と
対応していない(単一地層内のエイリアス+横方向不均質)。DTWは答えを含まない信号を忠実に最適化→値域を
与えても間違った位置に埋める。自由(値域)を与えるほど誤って埋め悪化する。

**決定的事実: 真平均を平坦予測=9.04 が level既知時の最良。mean±8=11.20, 真値域=16.10 ＝ どんなGR-warpも
9.04に勝てない。warpは常に害で、自由を与えるほど悪化。** within wander は値域を与えてもGRから復元不能。

## 結論・採否

**棄却(ユーザの実装批判は妥当で修正済)。** 「level/値域さえ与えれば」の続きは、GR形状でwarp埋めするより
**平坦に置く方が良い(9.04 < 11.20 < 16.10)**。DTWのアルゴリズムは正しく、壁は「GRにwithin位置情報が無い」こと。
exp083の11.20は±8クランプが偶然保護的だっただけ(真値域に開放すると16.10へ悪化)。

GR紐マッチ系の最終確認: level(値域)を完全に与えても、within分布はGRから埋められない(warpは常に害)。
levelは幾何が供給(exp070 13.0), within(9.04床)は誰も埋められないのが評価ゾーンの本質。
関連: [[gr-registration-standalone-ceiling]] [[exp073-gr-match-ceiling]] [[exp066-which-is-geometry-not-gr]]
前段 EXP/exp083(mean±8 oracle), EXP/exp085(ensemble)。
