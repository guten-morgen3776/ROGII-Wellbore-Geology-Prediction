# EDA 図一覧

`eda_analysis.py` が生成。全773well集計。

## データ概観
- **01_well_overview_*.png** — 単一well全景(TVT/Z/GR vs MD, PS点)。平坦/典型/高dipの3例。
- **02_gr_on_tvt.png** — GRをTVT軸に投影しTypewellと比較。既知ゾーンのGR一致。
- **03_map.png** — 全wellマップ(X,Y, 軌跡と評価ゾーン重心, 色=TVTレベル)。
- **04_well_dist.png** — well長/評価点数/GR NaN率/GR相関の分布。

## 知見の可視化
- **05_oracle.png** — オラクル分析。persist15.91 / const9.04 / linear6.70 / smooth0.36。
- **06_offset.png** — オフセット分布(std≈12.7)と、誤差が少数の高offset wellに集中する様子。
- **07_perwell_rmse.png** — per-well RMSE分布(中央値≪pooled)と、長いwellほど誤差大。
- **08_smoothness_*.png** — TVTは滑らか/GRはギザギザ。誤差はレベル/トレンドのみ。
- **09_build_vs_lateral.png** — ビルド区間(TVT大変動)とlateral(ほぼ一定)。GR相関の正体。
- **10_failed_predictors.png** — tail slope→offset(corr弱)、PS直前dip→評価dip(corr弱)。
- **11_examples_compare.png** — 真値 vs persistence vs oracle線形(平坦/典型/高dip)。

代表well: 平坦=54753541, 典型=53f23031, 高dip=1b1eba53
