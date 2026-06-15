# exp062 — 粒子フィルタ(PF)の強さの秘訣の解剖(説明資料)

> ユーザ依頼: EXP 各所で PF 予測をやっているが、GR 自体は弱い特徴なのに良い精度が出る。その**強さの秘訣**を知りたい。
> また、exp 最初の方の **GBDT スタッキングの PF 特徴は弱かった**が、その後の **多数シード PF・selector-PF は強い**。
> この違いを分析して説明資料(md)を作る。

新規実験はせず、既存 exp(001–059)の実測値・キャッシュから機序をまとめた**説明資料**。

## 成果物

- **[pf_strength_explained.md](pf_strength_explained.md)** … ★本体。PF の強さの秘訣を 6 節で解剖。
- [make_figs.py](make_figs.py) … 図生成(leak-free 773、exp012/exp023 キャッシュから)。
- 図: `fig1_pf_vs_pers.png`(PF 76%井で持続超え) / `fig2_seedstd.png`(seed_std が誤差の唯一の有効信号 ρ=+0.51) /
  `fig3_selector_tail.png`(selector が攻めPFの壊滅テールを刈る) / `fig4_hierarchy.png`(手法階層)。

## 要点(3行)

1. **PF の本体は GR マッチャでなく「滑らかなドリフト付き persistence トラッカー」**(運動モデル `MOM=0.998` の rate 慣性が仕事の大半)。GR が弱くても persistence(15.91)を超える(PF 11.08)。GR は gs床・d²cap・ソフト乗算で**毎ステップ弱く効く逐次タイブレーカ**として多ステップ積分され、aliasing(非識別)を粒子雲+多シードで受け流す ＝ ハードGRマッチ(exp037)が全滅する一方で PF が効く理由。
2. **初期スタックの PF が弱かったのは "使い方"**。`w_pf≈0.07` 薄加重 + 指数ランプ + SavGol 平滑で PF 唯一の取り柄(鋭い dip 追従)を殺し、結合器不変性で単一特徴の寄与≈0。質も単発・狭初期分散・GR欠損スキップで粗かった。**後の版は PF を希釈せず standalone エンジンとして丸ごと使い、多シード化 + selector でテール保険**。
3. **honesty**: PF/selector-PF は persistence は確実に超えるが honest CV では stack(8.6–10.0)に未達。LB 8.781/9.15 は 52井 favorable-draw の幸運で private は CV へ回帰(exp031)。PF の価値はスコア更新でなく **stack に対する直交アーム**としての多様性。

## 参照 exp
exp001(persistence) / exp009・exp011・exp012(PF-only・128seed) / exp014(多シード化+seed_std) /
exp023(selector-PF) / exp031(PF難しさ=seed_std) / exp037(ハードGRマッチ全滅) / exp050(GR値=aliasing) /
exp034(結合器不変性・stack 8.62)。
