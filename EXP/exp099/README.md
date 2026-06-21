# exp099 — PFのGR補正をML(step単位の学習済み補正)に置き換える

## 動機(ユーザ提案)
exp096/097/098で「PF失敗=運動モデルのdip誤差が逐次累積、GR尤度補正が弱くて直せない」と判明。
ただし**PFの枠内で改善する**フェーズとして、ボトルネックである **GR補正そのものをMLに置き換える** 案。

- 運動モデル(dip外挿)と粒子散布・物理制約は**流用**(初期外挿の精度向上はexp098で頭打ちと確認済、ここは触らない)。
- 各stepで、**粒子群から得られる診断量**(確率分布・尤度・分散・seed発散)＋**外部の幾何特徴**(近傍井, exp075)を入力に、
  **その時点で因果的に分かる情報だけ**から「正しい補正(=真TVT)」を学習させる。
- 狙い: (a) 固定のGR尤度より賢い適応的補正(GRが効かない時は幾何へ退避), (b) exp075はGR系特徴がほぼ死んでおり
  最良アンサンブルもwell単位融合のみ → **step単位の融合で多様性**を稼ぐ。
- モデル: HGB(軽量NNより堅牢)。

## 設計判断: まず「ML readout(非再帰)」で決定的に切り分ける(Stage A)
純粋な「ループ内でGR尤度をMLに差し替える再帰フィルタ」(Stage B)は、推論時に自分の過去補正で
特徴分布がずれる露出バイアス/循環学習を孕み、honest検証が重い。**その投資の前に、必要条件を安く厳密に試す**:

> **Stage A(本exp)**: 正準PF(dip外挿+GR, exp096で11.17)を再帰実行し、各stepの**PF診断特徴**を抽出。
> これに exp075 の幾何/GR特徴を結合し、**HGBで真TVTを回帰(well単位GroupKFoldでhonest OOF)**。
> = 「PF状態＋幾何」から、生PF(11.17)やexp075(10.41)より良いstep推定を作れるか?

非再帰なので循環なし・露出バイアスなし(実PF軌道の特徴＝学習/推論が同分布)・honest。
**決定的アブレーション**で「PF診断特徴の幾何に対する限界寄与」を測る:

| モデル | 特徴 | 問い |
|---|---|---|
| M0 | 幾何+GR(exp075相当) | サニティ(≈10.4) |
| M1 | M0 + PF診断特徴 | PF状態は幾何の上に signal を足すか? |
| M2 | PF診断特徴のみ | PF状態単体でどれだけ運べるか |
| M3 | hgb_tvt(exp075予測) + PF診断 | 強い予測の上でPF状態は効くか |

加えて**多様性検証**: standaloneで10.4を超えなくても、step単位readoutを exp075 d_sub1 と
ブレンドして pooled RMSE が下がるか(ユーザの多様性仮説 / exp093 8.26 と比較)。

判定: M1 > M0 なら PF診断に限界信号あり → Stage B(ループ内ML補正)へ進む価値。
M1 ≈ M0 なら PF状態は幾何に対し冗長(exp090/097と整合) → 多様性のみ評価して結論。

## PF診断特徴(各step, 16seed集約)
- `pf_ens_pred`(尤度加重アンサンブル予測=11.17の出力), `pf_pred_mean`(seed平均), **`seed_spread`(seed間std=発散指標)**
- `prior_pred_mean`(GR前=運動のみ予測), `gr_shift_mean`(=post-prior, GRの動かした量)
- `particle_std_mean`(粒子TVT分散), `neff_mean`(有効粒子数/ESS), `loglik_mean`(GR適合度)
- `gr_resid_ens`(=obsGR-g(pred), GRミスマッチ), `gr_sens_ens`(=|g'|/gs, 位置感度), `resamp_frac`
- `drift_anchor`(=pred-last_known_tvt, アンカーからの漂流)

## ファイル
- `extract_features.py` … 正準PF再帰実行→step特徴抽出→`pf_step_features.parquet`(773井フル honest)
- `train_correction.py` … exp075結合→GroupKFold HGB→アブレーション/多様性/重要度→図
- `README.md`(本書)

実行: `/Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp099/extract_features.py`

## 結果

### Stage A — ML readout(非再帰)773井 honest GroupKFold
サニティ: flat=**15.9099**(=公式773 CV)✓ / 正準PF pf_ens=**11.31**(exp096 11.17と整合)✓ / exp075 d_sub1=**10.41**

| モデル | 特徴 | pooled RMSE |
|---|---|---|
| M0 | 幾何+GR(exp075相当 50特徴) | 10.372 |
| **M1** | **M0 + PF診断11** | **9.417** |
| M2 | PF診断のみ | 11.072 |
| M3 | d_sub1 + PF診断 | 9.888 |

**利得の正体(切り分け)**: M0=10.372 → **M0+pf_ens_d(=PF予測1本)=9.495**(M0→M1利得の**91.9%**を回収)→ M1=9.417。
一方 **M0+軟診断のみ=10.333 ≒ M0**(利得の4%)。**= 利得のほぼ全部は「PF予測=直交なstacking arm」**で、
ユーザが効かせたかった粒子分布/尤度/分散の軟診断ではない。

**gating信号(軟診断はPF失敗を予知できるか)**: corr(特徴,|PF誤差|)は **seed_spread=+0.37 / particle_std=+0.17** のみ実在、
**GR尤度系(loglik −0.04 / gr_resid +0.02 / gr_sens +0.03 / neff/resamp ≈0)は全てnull**。8特徴合算HGBで|PF誤差|R²=0.12、
seed_spred除去で0.052・GR尤度のみ6特徴で**0.029(≈null)**。Spearmanでも同結論=GR尤度の位置情報は非線形でも取れない(exp090/097と整合)。

**直交性(既存最良ブレンドへ3本目として足すか)**: readout↔arms相関0.77-0.84(大半は既存部分空間)。
**凸ブレンド 8.258(exp093の2本天井)→ 8.202(+readout 3本, 凸重み0.21)= Δ−0.055**。実在するが小さい(天井は破れない)。

### Stage B — 逐次ML-in-PF の「純粋な実力」(ユーザの本来の問い)773井 honest
GR尤度を **ML測定** `exp(-0.5((tvt−m_i)/σ_m)²)` に置換、運動モデル(dip外挿)流用、逐次予測。`m_i`=step毎ML予測。

| 測定 m_i | σ_m→0(=ML測定そのもの) | σ_m=1 | σ_m=3 | σ_m=8 |
|---|---|---|---|---|
| B-geo (exp075) | **10.414** | 10.413 | 10.427 | 10.446 |
| B-full (M1 readout) | **9.417** | 9.428 | 9.448 | 9.455 |

**逐次ML-in-PFの実力 = 使った測定ML(10.41/9.42)に等しく、それを一切超えない。σ_m>0(運動モデル混入)で単調悪化。**
理由: PFの出力は測定の情報量を超えられない。もう一方の情報源=運動モデル(dip外挿)は単独で破滅的(~90ft, exp095)で
**独立な修正情報を持たない**(アンカー間を内挿/平滑するだけ)。よって「MLをPFに包む」は「MLを直接使う」に厳密に劣る。

### 検証(exp099-verify workflow, 3プローブ独立 全て confirmed)
1. **リーク無し**(差分検定: `hw['TVT']+=999`でPF特徴がビット一致, fold は773井0跨ぎ)。
2. **利得=PF予測のstacking**(91.9%) ＞ 軟診断(4%); 凸ブレンド +readout=Δ−0.055。
3. **Stage Bに燃料なし**(GR尤度診断null R²0.029)。※敵対的指摘: particle_std(step内分散, in-loop利用可)はSpearman0.35の
   弱い信頼性信号 — ただし分散(不確実性)でありGR尤度ではない、かつ弱い(R²~0.09)ので結論は不変。

## 結論
- **PFの枠内に standalone の改善余地は無い**。逐次ML-in-PFの実力は測定MLで頭打ち(10.41/9.42)、運動モデルは正の寄与ゼロ(σ_m>0で悪化)。
- ユーザの中核仮説「粒子分布/尤度/分散の軟診断で補正を賢くする」は**不発**(GR尤度診断はnull, 信頼性信号はseed_spread/分散のみで弱い)。
  step単位融合の価値は実在するが、**それは『PF予測を直交armとして混ぜる』stacking**であって診断ではない。
- 唯一の actionable: **PF予測(pf_ens)を3本目の凸ブレンドarmにすると 8.258→8.202(−0.055ft)**。小さく天井は破れない(exp093の直交性天井と整合)。
- 完全な再帰学習フィルタ(自軌道で特徴再計算+DAgger)は、Stage Bの結果(運動モデルが正の寄与ゼロ＋診断null)から期待値が低く、保留。

## ファイル
`extract_features.py`/`train_correction.py`/`verify_orthogonality.py`/`diag_soft.py`/`stage_b.py`、
`make_fig2.py`(fig2_anatomy.png: 利得の正体/gating/直交性)、`make_fig3.py`(fig3_stage_b.png: 逐次ML-in-PF頭打ち)、
`pf_step_features.parquet`/`readout_oof.npz`/`stage_b_well.csv`。
[[exp098-hgb-motion-pf-gr-hurts-good-prior]](dip推定改善は効くがGRは害) / [[exp093-blend-orthogonality-ceiling]](直交性天井8.26) /
[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]](seed発散) / [[exp090-gr-spectrum-is-scale-free-redbnoise]](GR非一意) と整合。
