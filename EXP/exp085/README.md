# exp085 — 近傍井level(幾何) × GR形状DTW のアンサンブル価値 honest 773フル

## 施策(ユーザ要望)

(1)level区間を近傍井から推定できないか → 既存=exp070 geom_drift(近傍井Rsurf内挿の構造level, exp075 d_sub1)。
(2)GR形状(今回の手法)をアンサンブル要因に組み込めるレベルまで持っていきたい。

exp083: 真level+形状DTW=11.2ft(levelが鍵, 近傍幾何で代替可)。warpはwithin救えずノイズ寄り。
→ GR形状の価値は「単独精度」でなく「幾何と脱相関した多様性(blend)」にあるはず。それを直接実測。

検証(honest 773フル, exp075幾何OOFと点整合):
- A. 整合: 私のローダ eval点 ↔ exp075 parquet target(真ΔTVT) を照合。
- B. 幾何アンカー形状DTW: band中心を persistence でなく **幾何予測 d_geom** に置き GR形状で±8ft warp(level=幾何,warp=GR)。
- C. blend: α·幾何 + (1−α)·GR形状 を掃引、幾何単独(10.41)を超えるαがあるか。

幾何OOF=exp075 oof_combined_top30(honest tw-fold, 10.41)。loader/DDTWはexp082再利用。
実行 `EXP/exp042/.venv/bin/python EXP/exp085/run_ensemble.py`。

## 結果(honest 773フル, pooled ΔTVT RMSE ft)

```
[ALIGN]  max|(eval_true-last)-parquet target| = 0.0009  (点整合 完全)
[SANITY] persistence(ΔTVT=0)                  = 15.9099 (公式一致)
[geom]   近傍井level(combined_top30 OOF)       = 10.4142  ← 「近傍からのlevel推定」は既に存在
[GR形状] persistence-anchored DDTW            = 16.0253
[GR形状] 幾何-anchored DDTW(level=幾何,warp=GR) = 14.3138  ← 幾何アンカーで16.0→14.3に改善
[blend]  α·geom+(1−α)·GR : best α=1.00 → 10.4142 (両アンカーとも改善なし, 単調)
```

- **幾何アンカーは効いた**: GR形状を persistence-anchored 16.03 → 幾何-anchored **14.31** に改善(ユーザの「level=近傍井, warp=GR」は機能)。
- **だが blend は単調で最良 α=1.0(幾何100%/GR形状0%)**。GR形状を少しでも混ぜると必ず悪化 → **アンサンブル価値ゼロ**。
- 単一幾何(10.41)で改善しないので、より強い stack(blend 8.258)では尚更改善しない(a fortiori)。

## なぜアンサンブルに効かないか

GR形状-anchored予測 = **幾何level(geomと共有) + GRのwarp**。
- levelは幾何と同じ(共有)なので新情報なし。
- warpは exp083 で示した通り **within wanderを救えずノイズを足す**(真level+warp 11.2 > flat床 9.04)。
→ GR形状 ≒ 「幾何 + ノイズ」。幾何にノイズをblendしても改善しない(=α=1.0)。脱相関した直交信号を持たない。
- 井別では助ける井/壊す井が混在(coin-flip)だが、honestに区別できない(confidence=sharpnessはoracle/無情報 exp084)
  ため、global α でも gated でも取り出せない。

## 結論・採否

**棄却。GR形状レジストレーションはアンサンブル要因にもできない。** 幾何アンカーで単独精度は改善(16→14.3)したが、
幾何(10.41)にblendすると最良weightは0(α=1.0)。GR形状は「幾何level+warpノイズ」で、幾何に対し直交情報を持たない。

ユーザ2点への回答:
1. **level区間の近傍井推定は既に実現済み**(exp070 geom_drift=近傍井Rsurf内挿, 単一10.41 / stack 8.258)。これが
   exp083の「真level」の honest 代替であり、システムの背骨。
2. **GR形状はそのlevelの上に直交情報を足せない**(blend α=1.0)。多様性は別モデル族(LGB/CB/AutoML/CNN-SDF系)や
   幾何level自体の内挿品質向上から得るべき。

GR紐マッチ系 exp078/080/081/082/083/084/085 で完全網羅: 標準精度(全方式≒persistence)もアンサンブル価値も無し。
理由は一貫=評価ゾーン水平で縦GR未サンプル, level(賞金)はGRから識別不能, warpはノイズ。levelは幾何が唯一の供給源。
関連: [[gr-registration-standalone-ceiling]] [[exp066-which-is-geometry-not-gr]] [[exp073-gr-match-ceiling]]
前段 EXP/exp078,080,081,082,083,084。
