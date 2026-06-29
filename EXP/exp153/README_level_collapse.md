# exp153: Level-only-collapse — reframe as ONE level offset per well + fixed shape

## 施策
評価ゾーンTVTはほぼ一定(geosteered)。問題全体を `pred_delta(MD) = L_well + S(MD)` に分解。
S = 固定の滑らかな形状(persistence=0 または exp116ディップ形状)、L_well = 井ごと1つのレベル。
すべて delta空間・honest 773 CV。persistence sanity = 15.9099。

## 結果(RMS^2 = between(level)^2 + within(shape)^2, 4桁で閉じる)

| shape | full RMSE | between(level) | within(shape) |
|---|---|---|---|
| persistence (S=0) | **15.9099** | 13.0952 | 9.0354 |
| exp116 neighbor dip (C=0.6) | **12.1526** | 9.3998 | 7.7025 |

- exp116ディップ形状を厳密再現(12.1526 = 報告12.15)。
- **オラクル(level完全既知)+ exp116 dip = 7.7025**(within床)。
- **12.15→7.70 の 4.45ft ギャップは純粋に per-well レベルオフセット**。

## (2)(3) 単純レベル推定器はすべてNO-GO(exp116=L=0を超えられない)

| 推定器 | honest CV | corr(L_hat,L*) |
|---|---|---|
| persistence(L=0)=**exp116** | **12.1526** | — |
| group-mean(LOO) | 12.229 | 0.044 |
| neighbor-IDW(k=8,p=1) | 12.498 | 0.051 |
| group-restricted IDW | 12.650 | 0.012 |
| typewell-GR shift | 12.59(×0.25) | 0.016 |

corr≤0.05 → レベル分散の≤0.25%しか除けない → 「完璧な単純推定器」でも 12.14≈12.15で区別不能。

## (4) なぜ既約か
- L*(eval残差レベル)は**空間純ナゲット**: セミバリオグラム gamma が全距離(0-2k〜20k+ft)で
  ~70-84 ≈ sill(var=81.6)、短距離で下がらない。nearest-neighbor corr = **-0.008**。
- **GR不可視**: typewell-GR registration corr(L_gr,L*)=**0.016**(exp073/131/134のlevel壁)。

## (5) 形状側の純利得は小(within床)
persistence 9.04 → exp116 neighbor dip 7.70 → oracle C=0.45 7.58 → own dip(leak)6.57
→ per-well oracle linear(dz,md_since) **4.26**(幾何線形の絶対床)。

## 結論
- **clean reframe 最良 = exp116ディップ形状 + L=0 = 12.1526。単純レベル推定では超えられない。**
- 12.15→8 のギャップは支配的に per-well レベルオフセットで、空間純ナゲット&GR不可視 →
  **どんな単純式でも既約**。重モデルが詰めるのは likpf(PF GR-matching)という非clean信号。
- 転移: exp116 は LB-CV≈-0.16 で 1:1。本reframeは exp116 を超えないので新提出価値は無いが、
  **「問題=1井1レベルの既約オフセット」を数式恒等で確定**(within 7.70 が形状側理論到達)。
- → level-only-collapse は honest CV 改善 NO-GO。但し問題本質を確定した価値ある迂回診断。

スクリプト: exp153_level_collapse.py / exp153_level_estimators.py /
exp153_typewell_gr_level.py / exp153_floor_arithmetic.py / exp153_shape_floor.py
図: exp153_level_collapse.png
