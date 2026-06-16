# exp072 — exp071(単一HGB, 195特徴)から寄与小の特徴を刈り込み honest RMSE 再算出

## 施策(ユーザー依頼)

> これから何度も学習を回すので特徴量はある程度少ない方がいい。**寄与が小さい特徴量を無くして再度学習し RMSE を算出**して(exp072)。

exp071 の特徴重要度・冗長性分析([feature_breakdown](../exp071/README.md#195特徴の内訳特徴量探索--feature_breakdownpy))= 信号は実質 dense/PF/地層集約 の十数特徴に集中、GR系~67列と地層別TVTフィット48列(family内|corr|0.996)は寄与≈0、を踏まえて刈り込む。

## 刈り込み方針(2段階 + honest 実測検証)

permutation importance は**冗長特徴を過小評価**するので、単純な下位カットは危険。よって:
1. **冗長クラスタ畳み込み**: `|corr|>0.95` の特徴群を「importance×|corr_target| 最大の1本」に畳む(195→**115**, 近重複80本除去)。
2. **importance 下位カット**: 畳んだ代表を importance×|corr_target| でランクし **top-K**(K=50/30/20/12)。
3. **各セットを exp071 と完全同一の honest tw-fold OOF**(単一 HGB, warm_start well-holdout 早停止, 773井フル)で**実測 RMSE 検証** → 刈り込みの可否は最終 RMSE が真実(`exp072_run.py` は exp071_run の OOF 機構を import 再利用)。

評価 = sub_1 単体 honest pooled RMSE(raw delta / apply_pp後)。参考に exp041 出力との best blend も併記。baseline(195)= exp071 キャッシュ(11.0415)流用。

## 結果(773井フル honest tw-fold OOF)

| 特徴セット | n | apply_pp RMSE | Δ vs 195 | best blend(×exp041) | 学習時間 |
|---|---|---|---|---|---|
| full195(baseline) | 195 | 11.0415 | — | 8.3280 | (exp071) |
| dedup115 | 115 | 10.9553 | **−0.086** | 8.3168 | 1568s |
| **top50** | 50 | **10.6687** | **−0.373** | **8.2974** | 958s |
| top30 | 30 | 10.7519 | −0.290 | 8.3008 | 511s |
| top20 | 20 | 10.9100 | −0.131 | 8.3074 | 391s |
| top12 | 12 | 10.8275 | −0.214 | 8.3051 | 197s |

(raw delta RMSE も同傾向: 195=11.15 / top50=10.74 / top12=10.93。全 set で best blend は w(exp041)=0.90 が最適=不変。)

★**刈り込みは RMSE を「維持」どころか「改善」した**: **全 set が 195 baseline(11.0415)を下回る**。最良は **top50 = 10.6687(−0.37)**、学習時間は 195 比で大幅短縮。U字カーブ(`fig_prune_rmse.png`)で **top50 が底**、それより減らすと(top30→20)やや戻り、増やすと(115→195)ノイズで悪化。
★**top50 の best blend = 8.2974 @ w=0.90** は **195-HGB(8.3280)だけでなく exp059 の LGB×3+CB×2+Ridge アンサンブル blend(8.305)も上回る** → 特徴刈り込みは「モデルをアンサンブル化」するより効いた。
★**top12(10.8275)が top20(10.9100)を上回る**逆転あり=importance ランキングのノイズ帯(~0.08ft)内。top12 はコア信号(下記)だけで baseline を −0.21 改善し最速(197s, 195比 ~1/8 以下)。

## 解釈

- **195は大幅な過剰パラメータ**で、~150の特徴(WHICH向け GRノイズ + 近重複の地層平面推定)が **HGB の分割をノイズに浪費=オーバーフィット**させていた。これを除くと honest RMSE が下がる = 古典的なノイズ特徴除去の効果。
- 残った信号は **近傍構造(dense/地層)+ PFドリフト + 軌道幾何/傾き** = exp066-070「WHICH=幾何でGRでない」と完全整合。GR系・td*(GR不整合テレイン)の大半は刈っても無害(RMSE 改善)。
- **これから何度も回す運用**には: **top50(最良RMSE, ~16min)** か **top30(10.75, ~8.5min)**、最速プロトタイプには **top12(10.83, ~3min)** を推奨。いずれも 195版より速くかつ高精度。
- ⚠ 注意: 本指標は WHICH 中心の pooled RMSE。GR系は WHEN(移動検出)に情報があり([[rogii-exp066-which-is-geometry-not-gr]])、RMSE では出ないだけ。RMSE 最適化目的では刈って良いが、別目的(WHEN 検出・分類)では GR を残す判断もあり得る。

### コア信号(top12)
`tvt_dense50_d, pf_ancc_delta, pf_z_delta, form_mean_d, tvt_dense_d`(近傍構造+PF=信号の主軸)
`+ dx, dxdmd, dy, slp_50, slp_z, slp_b_d_50`(軌道幾何・傾き)`+ pf_vs_z, tda80, dense_dist, beam_*`(top20-50で追加)。

## ファイル

- `exp072_run.py` — 冗長畳み込み+top-K 刈り込み → 各 set を honest tw-fold OOF で実測(exp071_run を import 再利用)
- `prune_results.csv` — 全 set の n / raw・apply_pp RMSE / best_blend / 学習時間
- `feature_sets.json` — dedup115 / top50 / top30 / top20 / top12 の特徴リスト(そのまま次の学習に使える)
- `fig_prune_rmse.png` — 特徴数 × honest RMSE(U字, top50 が底)
- `oof_*.npz` — 各 set の OOF キャッシュ(再実行高速化)
- 実行: `python3 EXP/exp072/exp072_run.py`(全 set ~1h, キャッシュ後は即時)
