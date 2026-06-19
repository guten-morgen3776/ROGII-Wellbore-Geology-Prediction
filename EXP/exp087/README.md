# exp087 — 真値域既知時「MD軸でmin/maxを線分で繋ぐだけ」の予測 + 線形構造の発見

## 施策(ユーザ提案)

「TVT値域(min,max)が分かるなら、横軸MDで maxTVT/minTVT を線分で繋ぐだけの方が、GR-warp(DTWで範囲内を
誤って埋める, exp086=16.10)よりマシでは」。複数の線分系 + 最小二乗の最良直線(線形天井)を honest 773フルで測定。
自己完結(CSV直読)。実行 `EXP/exp042/.venv/bin/python EXP/exp087/run_line.py`。出力 fig_line.png。

## 結果(honest 773フル pooled RMSE ft, oracleで真min/max/直線を使用)

```
pers          15.9099   persistence
flat_mean      9.0354   真平均で平坦 (within床)
ramp_best      9.5248   MD線形 min↔max(向きoracle)
line_extr     10.0452   min/max点を通る直線
endp          11.5188   最初/最後の真TVTを結ぶ直線
linfit         6.6972   ★最小二乗の最良直線(線形予測の天井)
─── 比較 ───
GR-warp DTW   16.10  (exp086 真値域+DDTW)   ← 線分系が圧勝
mean±8 DTW    11.20  (exp083)
```

## 発見

1. **線分 >> GR-warp(ユーザ正解)**: 単純MD線形(ramp9.52/line10.05)が形状DTW(16.10)を圧倒。
   図で緑(真TVT)はほぼ直線で、GR-warpはそれを範囲内ジグザグに誤って埋めていた。

2. **★評価ゾーンTVTはほぼ「MDの線形関数」**: 最小二乗最良直線 linfit=6.70ft が within床(9.04)を下回る。
   = 坑井内wanderの大半は構造dipに沿った**直線ドリフト**(ランダムwanderでない)。exp067モノクライン(平面dip2.1°)と整合。
   分解: **TVT ≈ level(13.1) ⊕ MD線形傾き(≈√(9.04²−6.70²)=6.1) ⊕ 非線形残差(6.70)**。

## 含意(次の本命方向)

- 全てoracle(真min/max・真直線使用)=そのままは予測でない。だが「TVTは坑井ごとMDの直線」という構造が判明。
- honest予測の課題は2つに絞られる: **切片level(近傍井構造=exp070 geom_drift)** と **傾きslope(=dip, 近傍井/build区間から)**。
  両方を近傍から honest 推定できれば linfit天井 6.70ft に向かえる(現状 幾何standalone 13.0 から伸びしろ大)。
- GRレジストレーション(exp078-086, 全てpersistence止まり/warpは害)より遥かに筋が良い。

## 結論

ユーザの「線分の方がマシ」は正解(線分9.5-10 vs GR-warp16.10)。副産物として**eval TVT=level+MD線形dip+小残差**という
構造を発見(linfit天井6.70)。次手はGR形状でなく「**近傍井から level と slope(dip) を honest 推定する線形構造モデル**」。
関連: [[exp087-eval-tvt-is-linear-in-md]] [[gr-registration-standalone-ceiling]] [[exp066-which-is-geometry-not-gr]] [[exp067?]]
前段 EXP/exp083, EXP/exp086。
