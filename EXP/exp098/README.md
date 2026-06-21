# exp098 — 運動モデルを「dip外挿」→「exp075 HGB予測」に置換したPF

## 動機(ユーザ提案)
exp096/097で「PF失敗の主因=運動モデルのdip誤差(持続バイアス)、GRは弱くて直せない」と判明。
ならば**運動モデルのdip外挿を、より信頼できる予測器(exp075 HGB, honest ΔTVT RMSE~10.4)に置換**すれば、
GRで修正できるstepが増えて改善するのでは。本exp= **HGB軌道を事前に、GRが残差(slow level/trend)を補正するPF**。
決定的テスト: **HGB単体(10.41)を上回れるか**(=GRが良い事前に価値を足せるか)。

## 方法
- HGB予測 = exp075 `oof_combined_top30.npz` の `d_sub1`(honest OOF ΔTVT, apply_pp後)。**再学習不要**。
  parquet(well/target/md_since)と行整合・PF評価点と位置整合を検証済(anchor+target==真TVT, 誤差0.0005ft)。
  ※d_sub1はapply_pp(wpf0.09)で小さなPF成分を含む点は注記(最良のHGBベース予測10.41として使用)。
- 残差PF: state=(b, rate_b)=HGBからの残差オフセットと残差dip。rate_b=MOM·rate_b+vn_b·noise; b=b+rate_b·ΔMD+pn_b·noise;
  tvt_p=HGB_TVT[i]+b; GR尤度→resample(b,rate_b)。pred=HGB_TVT[i]+E_w[b]。GRオフ/弱でb≈0→pred=HGB。
- 773井フル honest, 24seed×300粒子, σ_b 3水準(tight/med/loose)+GRオフ。`build_hgb_motion.py`。

## 結果(honest pooled RMSE, 773井)

| 手法 | RMSE |
|---|---|
| flat persistence | **15.9099**(サニティ✓) |
| 現行PF(dip外挿+GR, exp096) | 11.169 |
| **HGB単体** | **10.414** |
| HGB-motion PF **GRオフ**(=HGB事前のみ) | **10.420**(=HGB, サニティ✓) |
| HGB-motion PF GRオン **tight** | 12.564 ← **悪化** |
| 〃 GRオン med | 14.850 |
| 〃 GRオン loose | 21.085 |

井別(GRオンtight vs HGB単体): **改善306 / 悪化447 / 中立20**、改善の中央+2.31ft < 悪化の中央+3.19ft(純悪化)。

## 結論

1. ✅ **「dip推定を良くすれば良い」(ユーザの主張)は正しい**: HGBを運動事前にすると **現行PF 11.17 → 10.42** に改善
   (dip外挿の持続バイアス/発散が消える)。GRオフ=HGBが現行PFを上回る。
2. ❌ **だがGRを乗せると単調に悪化**(10.42→12.56→14.85→21.09、GRに与える自由度が増えるほど悪化)。
   GRが効ける σ_b は**存在しない**(σ_b→0でHGBに漸近、少しでもGR影響を入れると劣化)。
   = **GRは良い事前の上では価値を足さず、ノイズ/誤誘導を注入する**。
3. ★**総合判定**: GRベースの逐次フィルタは、(a)壊滅的に悪い事前(dip外挿→90)を平均的に引き戻す時だけ有用に見えるが、
   (b)良い事前(HGB 10.4)の上では**有害**。GRは非一意・弱い(exp096/097)ので、事前が既に正しいと
   「GRマッチ(多くは誤り)」へ引っ張って劣化させる。**dip推定が予測の全て**で、HGB(tabular, 非逐次)が
   PFのdip外挿より遥かに優れる。
4. **→ 進むべき道はPF/GRでなくHGB**。HGB単体10.41、**HGB+projection後処理 8.18(exp094)**、
   HGB×exp041 blend 8.26(exp093)が既にPF系(11+)を圧倒。**PF/GR路線はここで打ち切ってよい**。

## ファイル
`build_hgb_motion.py`/`make_fig.py`、`hgb_motion_well.csv`、`fig1_hgb_motion.png`。
HGB予測は EXP/exp075/oof_combined_top30.npz(再学習不要)。
[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]] / [[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]] /
[[exp093-blend-orthogonality-ceiling]] / [[exp072-feature-pruning-improves-rmse]] と整合。
