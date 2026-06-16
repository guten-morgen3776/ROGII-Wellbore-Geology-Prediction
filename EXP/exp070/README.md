# exp070 — exp050/066/067/068/069 の知見だけで設計した HGB 予測器(GR/近傍井の実予測効果)

🔬 **予測検証 exp**。これまでの分析(GR/近傍井の説明力)を **HistGradientBoostingRegressor** に入れて
実際に予測させ、各成分の予測効果をアブレーションで測る。**特徴設計は exp050/066/067/068/069 の知見のみ**を使用
(他 exp=PF/seed_std/特定スタック等は注入しない)。

## 0. 特徴設計(出典 exp ごと)

| ブロック | 特徴 | 出典 |
|---|---|---|
| **GR**(近傍不要) | 平滑GR(σ7), 井内ロバスト正規化GR, typewell異常(GR−tw_gr(follow-bitパス)), 多スケール ΔGR/\|ΔGR\|(8-128ft) | exp050/068/069 |
| **幾何(近傍不要)** | Δz, along-dip変位, strike変位, PSからのMD, 全域dip投影 \|dip\|·along−Δz | exp067/069 |
| **幾何(近傍)** | 近傍Rsurf内挿 PSアンカー構造ドリフト(clip±60,damp), 近傍距離, 近傍Rsurfばらつき, 近傍トップreldepthドリフト(EGFDL/EGFDU) | exp066/067/068 |
| **地層** | 近傍トップ内挿で推定した地層ラベル, 層内正規化GR | exp068 |

目的=ΔTVT(=TVT−last_ti)。評価=honest GroupKFold(typewell 54群)OOF pooled RMSE。
近傍特徴は **optimistic(全近傍)** と **conservative(同 typewell-group 除外)** の2通り(exp067)。
評価点は stride 間引き(pooled 重み保持)→ **persistence pooled RMSE=15.901(公式 15.91 と一致)**。

## 1. アブレーション結果(全773井, honest OOF)

| 構成 | OOF RMSE | Δ vs persistence | R² |
|---|---|---|---|
| persistence | 15.90 | — | 0% |
| **GR のみ** | **15.99** | **+0.09** | −1.1% |
| 幾何(近傍なし: 軌道+全域dip) | 16.35 | +0.45 | −5.8% |
| **幾何(opt: +近傍構造)** | **12.98** | **−2.93** | **33.4%** |
| GR + 幾何(opt) | 12.97 | −2.94 | 33.5% |
| **FULL(opt: GR+幾何+地層)** | 12.98 | −2.92 | 33.4% |
| 幾何(cons: 同group除外) | 15.78 | −0.12 | 1.5% |
| FULL(cons) | 15.83 | −0.07 | 0.9% |

**特徴重要度(FULL opt, permutation; fig_importance)**: 上位は全て幾何 — `geom_drift`(近傍構造ドリフト, 最大)、
`reld_EGFDL`(近傍トップreldepth)、`geom_drift_global`(全域dip)、`along`、`nbr_dist`、`reld_EGFDU`、`nbr_rstd`、
`md_from_ps`、`dz`。**GR 系は最下位**(唯一 `tw_anom`=typewell異常 が僅かに反応するが幾何の ~1/12)。**地層ラベルも ≈0**。

## 2. 読み(各成分の実予測効果)

1. **GR 単体はほぼ persistence のまま(RMSE 15.99, R²−1%)** = GR で WHICH(レベル)は下げられない。
   exp066/068/069 の「GR≈0 for WHICH」が **実予測でも再現**。重要度でも GR は最下位。
2. **GR は幾何に上乗せしない**: GR+幾何(12.97) ≈ 幾何(12.98)。**地層も上乗せしない**: FULL(12.98) ≈ 幾何。
   = exp066-069 の「GR/地層は幾何に直交寄与しない」が予測でも成立。
3. **WHICH を実際に下げるのは近傍井の『構造(幾何)』だけ**: 近傍構造を足した瞬間に **15.9→13.0(R²33%)**。
   exp067/068 の WHICH 説明率(31-36%)が **そのまま予測ゲインに転写**。
4. **幾何でも『近傍なし(軌道+全域dip)』はダメ(16.35)**: exp067 の「全域dip は Δz と相殺=効くのは近傍の局所構造」を実証。
5. **optimistic 33% ↔ conservative 1.5% の大ギャップ**: 同フィールド近傍が無い(新フィールド)と幾何ゲインは
   ほぼ消える。= **予測器の価値は『隠し test に同フィールド train 近傍があるか』に全依存**(exp067 の楽観/保守と整合)。

## 3. 結論

**このチャットで測った説明力は、実 HGB 予測にそのまま転写された**:
- **GR(値・変化・typewell照合・層内正規化)/ 地層ラベルは WHICH 予測をほぼ動かさない**(GRのみ +0.09ft, FULL≈幾何)。
- **唯一効くのは近傍井の連続構造(幾何): RMSE 15.9→13.0(R²33%, optimistic)**。だが新フィールドでは ~15.8(R²1.5%)に崩落。

GR の貢献は(分析どおり)WHICH でなく WHEN 側にあり、RMSE という WHICH 中心の指標では現れない。
**WHICH を伸ばす唯一のレバーは近傍井の局所構造の内挿品質**(≒ [[rogii-key-lever-offset-well]])。

**位置づけ**: 本 exp は exp050/066-069 の知見『だけ』で組んだ素の予測器で、他 exp の手法(PF・スタック等)は未注入。
ここからのスコア改善は近傍構造の内挿精度向上(密度/外挿/非平面ズレの捕捉)に絞られる。

## 4. 出力

- `predict_hgb.py`(特徴構築 + アブレーション + 重要度; exp066 loader / exp068 geo_common を import)
- `fig_ablation.png`(構成別 OOF RMSE) / `fig_importance.png`(FULL opt 特徴重要度) / `metrics_ablation.csv` / `feature_importance.csv`
- 実行: `python3 EXP/exp070/predict_hgb.py`(全773, ~60s)。exp066 `cache_v1.npz` 利用。
