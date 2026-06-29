# exp153 (angle: dip + GR-level): exp116 dip formula + GR-level registration

THE MAXIMAL CLEAN GEOMETRIC+GR FORMULA. exp116 のクリーン幾何式
`TVT = TVT_PS - c·(ΔZ - b·ΔN)`(honest 12.15)を自前再現し、最も単純な GR レベル
レジストレーション項(井ごと1パラメータの TVT シフト=評価ゾーン水平 GR を型井
GR-vs-TVT に合わせる closed-form)を足してどこまで押せるか。NO ensembling。

## 結果(honest 773 pooled CV, persistence=15.9099 検算済)

| 式 | honest CV | 備考 |
|---|---|---|
| persistence | 15.9099 | baseline |
| **exp116 dip 式 再現** `-c(ΔZ - b·ΔN)`, K=80 c≈0.55-0.6 | **12.149** | exp116 12.15 を再現 |
| dip + GR レベルシフト(naive smax20 kap1.0) | 16.68 | **悪化** |
| dip + GR シフト(局所窓5-12 + 信頼度ゲート kap0.15) | 12.05-12.08 | 実質ゼロ(−0.02ノイズ) |
| dip + 近傍 level IDW(K16 kap0.3) | **12.080** | 唯一効く clean 項だが非diffuse(−0.07) |
| ─ ORACLE dip + 真の per-well level | **7.62** | レベル補正の天井 |

## 決定診断: GR レベルレジストレーションは NO-GO
`corr(GR が見つけたシフト s*, dip が残す真のレベル誤差) = 0.069`(全773井)/
高カバレッジ&高信頼 190 井で **0.053**。s* の std 9.22 は真レベル残差 std 9.09 と同規模
なのに方向が合わない=純ノイズ。GR は絶対測位に過少決定(exp073/090/122/151)。
62% GR 欠損は主因でない(高カバレッジ井でも 0.05)。

## レベルが残り全部だが irreducible
ORACLE 7.62 = heavy ensemble(8.23)すら超える。12.15→7.62 はほぼ全部 per-well
レベルオフセットで、dip 式は形状を既に正しく捉えている。clean 共変量でレベルは当たらない
(exp105/106/141/151 OOS R²≈0.16)。GR/近傍 IDW/型井マッチ全部この壁で頭打ち。

## 唯一の clean 微改善=近傍 level IDW(非転移見込み)
12.149→12.080(−0.07)。弱い UK 再発明。diffuse でない(median +0.017, worst-K で符号揺れ)
=thin-tail 非転移(exp012/124 同型)。→ dip-only(12.15)のまま使う。

## 転移性
dip 式 vs persistence の diffuse screen: median per-well −2.18ft, 542/773 改善,
worst-50 除外後も pooled −2.38ft 残る=全域改善 → exp116 が LB-CV≈−0.16 で 1:1 転移と整合。
最良 clean 閉形式 = exp116 dip 式 12.15(GR は何も足さない)、期待 LB≈11.99。

## スクリプト
- exp153_repro_dip.py(→dip_cache.npz, 12.149) / exp153_gr_level.py(naive 悪化)
- exp153_gr_level_v2.py(局所窓+ゲート / 近傍 IDW) / exp153_gr_diag.py(corr 0.07, oracle 7.62)
- exp153_transfer.py(diffuse screen)
