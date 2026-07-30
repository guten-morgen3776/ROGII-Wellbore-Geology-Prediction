# exp276 — exp269 ModelB(LGBM stack)を「全アーム geo_kmeans fold」で再学習(confound除去)

> ユーザ依頼(2026-07-23→24): [exp275](../exp275/README.md) で全アームが geo_kmeans fold に揃った土台で、
> [exp269](../exp269/README.md) でやった LGBM メタ学習(ModelB)を回す。全アーム同一 fold にすることで、
> exp269 が v5na=6.60 で警戒した **fold-mismatch peer confound を除去**したクリーン測定を得る。

## 0. 結論

**全て 773井 honest OOF・geo_kmeans fold・drift 空間 pooled RMSE。全アーム(full249=exp270 / WARP=exp271 /
SDF=exp264 / HMM=exp223)+ ModelB が同一 geo fold(peer confound 除去、実行時に foldmap 一致を assert)。**

| geo variant | anchor | +sdf(⑦d) | 列 | **CV** | level | swing |
|---|---|---|---:|---:|---:|---:|
| geo_v4 | exp249 | no | 368 | 7.4242 | 5.416 | 5.078 |
| geo_v5base | exp265 | no | 368 | 6.9270 | 4.997 | 4.797 |
| geo_v5 | exp265 | yes | 411 | 6.8867 | 4.943 | 4.795 |
| **geo_v5na** | exp249 | yes | 411 | **6.7735** | 4.865 | 4.713 |
| (参考) geo 線形ブレンド exp275 | — | — | — | 6.8073 | — | — |
| (参考) geo アンカー exp265(凍結W) | — | — | — | 6.8087 | — | — |

1. ★**exp269 の v5na=6.60 の「線形超え」の 85% は fold-mismatch peer confound だった。**
   - exp269(well-fold, confound込み): v5na **6.601** − exp265 anchor 6.795 = **−0.19**。
   - exp276(geo-fold, peer confound除去): 最良 v5na **6.7735** − geo線形/anchor 6.80 = **−0.03**。
   - → −0.19 のうち **~0.16(85%)= peer confound(消えた)** / 残り **~0.03 = best-epoch/露出 confound込み**で線形超えは実質ノイズ。
2. ★**2×2 の構造は exp269 と定性的に一致**(井単位ペア bootstrap n=10000, seed=20260723):
   - ⑦d @ exp249(弱アンカー, v5na−v4)= **−0.651**, 95%CI[−0.936,−0.351], P=1.000 = sdf は弱アンカーで有意に効く。
   - ⑦d @ exp265(強アンカー, v5−v5base)= **−0.040**, 95%CI[−0.118,+0.035], P=0.86 = **非有意**(exp265 が既に sdf を w=0.40 で内包)。
   - 交互作用 = **+0.610**, 95%CI[+0.318,+0.894] = 有意(⑦d 効果は強アンカーで消える)。(exp269: +0.007/−0.719/+0.726 と同型)
3. ★**強アンカー土台(v5base 6.927 / v5 6.887)は geo 線形ブレンド(6.807)を下回る。** GBDT 再学習はアンカーを
   再生産できず overfit する。ModelB が線形を超えるのは弱アンカー v5na のみ(それも −0.03 = ノイズ域)。
4. 🟢 監査: 全アーム per-well fold == foldmap_geo(exp270/271/264/HMM)、persistence=15.9099、
   anchor exp265=6.8087 / exp249=7.5221(geo アームで再計算)、全列 --expect-cols 一致、行順 bit assert。

★**CV 判定: fold-mismatch を除くと GBDT 非線形スタックの線形超えは実質消える(honest 773 CV では ModelB ≒ 線形 tie)。**
exp269 の「⑦d は exp265 が回収済み・v5na は confound」という結論を、fold揃えの直接測定で追認した。

### ★★LB 実測(2026-07-24)— public では geo_v5na が team 最良更新

| 提出 | anchor | 773 CV(geo fold) | **public LB** | LB−CV |
|---|---|---:|---:|---:|
| **geo_v5na** | exp249 + SDF 特徴 | 6.7735 | **5.939** | −0.834 |
| geo_v5 | exp265 + SDF 特徴 | 6.8867 | 6.039 | −0.848 |
| (参考) exp265 線形ブレンド | — | 6.7947(well-fold) | 6.004 | −0.791 |

★**geo_v5na LB 5.939 は exp265(team 最良 6.004)を −0.065 上回り public LB 最良更新**(exp269 SUMMARY §7 の予測「v5na 期待 LB ≈ 5.9-6.0」が的中)。
- 機序 = **SDF を 43列特徴として露出**すると public 52井が SDF-favorable(gap −1.78)なので露出量が favorable-draw を増幅([[exp248]] の UK 露出が public を殺すのと**符号が逆**、SDF は favorable なので効く)。gap −0.834 が exp265 −0.791 より大きいのがその露出ぶん。
- ★**しかし honest 773 CV(confound除去)では ModelB ≒ 線形 tie**。→ **LB の勝ちは public-favorable draw の産物**であり、private 148井(honest)は CV ≒ tie へ回帰する見込み([[exp175]]/[[exp236]])。**public 上振れ賭けが public で当たった形**。
- geo_v5(exp265 anchor)は 6.039 で exp265 を +0.035 下回る = 強アンカーは既に SDF を w=0.40 内包し「二度目の露出」で薄い。★**同じ SDF でも「強アンカーに焼込」より「弱アンカーに特徴露出」の方が public で強い**という CV 構造が LB でも再現。
- ★**private 選定**: 773 CV 基準([[exp175]] 原則)なら exp265 据え置き。public LB を取るなら geo_v5na。両者は「public-favorable をどこまで賭けるか」の判断。

![exp276 結果](exp276_geo_modelb.png)

## 1. アーキテクチャ(exp269 ModelB を fold・アーム源のみ差替)

- ModelB = **スタック回帰**(残差学習でない)。target = drift、GBDT で 5-fold honest OOF。
  入力 = base249(exp242 Xy.parquet)+ アンカー/アーム OOF(base_d)+ sg_path sidecar(sg17/memb29/warp_sg17/hmm_sg17/sdf_sg17)+ cross(warp17+hmm21+sdf25)。v5=411列。
  anchor は減算せず特徴として入る(`*_base_d` + cross の `*_minus_{anchor}_base` 差分列)。
- ★**geo 移植の差分(exp269→exp276)**:
  - **fold**: `train_modelb.py:705` の `GroupKFold(groups=well)` 実行時生成 → **foldmap_geo.json 駆動**([foldmap_geo.json](foldmap_geo.json), `--foldmap-geo`)。
  - **arm源**: full249 `oof_full249.npz`(exp242 well-fold)→ **exp270 oof_geo.npz**、WARP `exp207/oof_raw.npz`(legacy)→ **exp271 oof_raw_geo.npz**。HMM(exp223)/SDF(exp264)は fold非依存/geo native で不変。
  - **full249_source**: 既定 `yiyu`(well-fold)→ **`exp242`(=exp270 geo)**。★これを直さないと anchor が fold混在(6.797)になる移植バグ(発見・修正済)。
  - **anchor**: exp265/exp249 の重みは**凍結**(deploy 実績値)して geo アームに適用(exp265→6.8087)。geo OOF 上で再最適化しない(in-sample weight-selection leak を避ける。[[simplex-grid-must-be-cross-checked-with-slsqp]] 系)。
  - sidecar は 5本とも geo アームで再生成(warp_sg も WARP が geo で変わるため再生成)。
  - cross ロジック・sg 機構・LGB params(lr0.02/n_est4000/leaves127/mcs80/…)・全ゲートは**不変流用**。

```bash
PY=~/.pyenv/versions/3.13.0/bin/python3
./run_geo_step1_sidecars.sh   # STEP1: sidecar+anchor 全 geo 再生成(~75分)
./run_geo_step2_train.sh      # STEP2: geo_v5base/v5/v5na/v4 学習(~2.7h)
EXP/exp008/.venv/bin/python eval_geo.py   # STEP3: 2×2 + bootstrap + 線形比較
python3 plot_results.py
```

## 2. fold揃えで除去された confound / 残る confound

| confound | exp276で | 根拠 |
|---|---|---|
| **fold-mismatch peer** | ★**除去** | ModelB-geo が exp264/exp270/exp271 と同一 geo fold(実行時 foldmap 一致 assert)。exp269 は ARI(ModelB well-fold, exp264 geo)≈0 = 完全 mismatch だった |
| **best-epoch on val** | 残る | SDF は `exp264_argmin`(val-argmin epoch)、WARP-geo も best-ckpt。fold独立なので fold揃えでは消えない |
| **exp248型 feature露出** | 残る | sdf 43列全井露出・public52 favorable偏りは geo でも不変。LB でしか決着しない |

→ exp276 の清算は **peer 経路のみ**。v5na の残る −0.03 は best-epoch/露出 confound込みで、LB 転移は不確実。

## 3. 実装記録

- fork 元 = exp269 の train_modelb.py / build_sidecars.py / arms.py(+ eval を新規 [eval_geo.py](eval_geo.py))。
- 検証: 構文OK / STEP0(全アーム per-well fold == foldmap_geo, standalone 7.9543/11.0542/8.083/11.0444)/
  smoke(anchor exp265=6.8087, full249_source=exp242, persistence 15.9099)/ train早期(v5base TOTAL=368, foldmap分布一致)。
- 所要: STEP1 ~50分(5 sidecar sg/sgmember)+ STEP2 ~2.4h(4 variant × 5 fold)。RSS ピーク 8.7GB(411列)。
- 移植バグ1件(full249_source 既定 yiyu → anchor fold混在)を smoke で検出・修正。

## 4. 留保

- **geo 6.77 と exp269 well-fold 6.60 を直接比較しない**(fold違い=測定値の移動、[[warp-ab-variance-floor]])。comparable は geo 空間内。
- 最良 v5na vs geo 線形(6.807)の −0.03 は bootstrap CI 未計算(線形の OOF を組めば可能)。ModelB deltas の CI(±0.3)に対し極小=ノイズ域。
- 単一 seed。ModelB の seed ガチャは未評価(exp262 系は seed ノイズ床 ±0.04-0.09)。−0.03 はこの床の中。
- anchor は exp265 凍結重み(6.8087)。exp275 最適重み(6.8017)を使っても差 0.007 で結論不変(重み選択 leak を避けて凍結を採用)。

## 5. 次手

- ★**SDF はスタックで飽和**(exp269 §7 と同じ結論を confound除去で追認)。線形ブレンド(exp265/exp275, LB6.004)据え置き。
- 新規利得は SDF 再注入でなく**新しい脱相関アーム**([exp260](../exp260/README.md) GRU 等)から。[[blend-gains-come-from-decorrelation-not-arm-polish]]。

## 6. 追試 — アンカーを特徴から抜くとどうなるか(ユーザ依頼 2026-07-24)

「exp249/exp265 をそもそも特徴として使わなかったら?」を **同一 geo fold・同一レシピ**で測った(clean A/B)。
アンカーは `sg_base_d`(=アンカー実値, max|Δ|=2e-6)/ `memb_base_d` / `*_minus_{a}_base` cross /
sg・member path(base_source=アンカー)/ `src_stack_*`(S9/S11/S13 に anchor を含む)として入っている。

| 変種 | 列 | **CV** | 対 geo_v5na |
|---|---:|---:|---:|
| A: アンカー由来を**全除去**(base249+アーム系のみ) | 290 | **6.8823** | +0.109 |
| B: アンカー**実値+差分crossのみ**除去(path提案は残す) | 397 | **6.8169** | +0.043 |
| **geo_v5na(弱anchor exp249 + SDF特徴)** | 411 | **6.7735** | — |
| geo_v5(強anchor exp265 + SDF特徴) | 411 | 6.8867 | +0.113 |
| (参考) geo線形ブレンド exp275 / exp265 anchor単体 | — | 6.8073 / 6.8087 | |

1. **アンカーは効いている**(全除去で +0.109)。GBDT は base249+アームから線形ブレンドを**完全には再構築できない**
   (fold3 の best_iter が 189→1979 と10倍に膨張=ゼロから作り直している)。
2. ★**しかし強アンカー(exp265, 単体 6.8087)は「アンカー無し」と同等**(6.8867 vs 6.8823, +0.004)。
   **6.81 の強力な予測子を与えているのに何も足していない** = 木が滑らかなアンカーを階段近似するコストが情報利得を相殺する
   (§5 の swing 悪化と同じ機序)。
3. ★**効くのは「弱いアンカー + 足りないアーム」の組み合わせ**。exp249(SDF抜き)+ SDF を特徴で与える geo_v5na が最良。
   **GBDT に混合比を決めさせる余地**が要り、完成品(exp265)を渡すと余地が無い。⑦d の交互作用(+0.610)と同じ構造。
4. λ* は全変種で <1(0.79 / 0.81 / 0.85)= **どれもまだ動きすぎ**(§5 の収縮テストと整合)。

![アンカー除去](exp276_anchor_ablation.png)
