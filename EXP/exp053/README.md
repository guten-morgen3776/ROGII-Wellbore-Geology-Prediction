# exp053 — 「移動が少ないのに PF が不安定」な坑道の特徴

> 前段: [`exp052`](../exp052/README.md)(PF精度↔エイリアスの 2x2)/ 実装: [`analyze_lowwander.py`](analyze_lowwander.py)・[`figures.py`](figures.py)(4図)

## 問い

exp052 の 2x2(wander×stable)で**最悪の実用問題**は **低wander×不安定**(168井, gain=−1.90, **56%が persistence に負ける**)= 地層が動かないのに PF が**偽の動きを捏造**する象限。**この坑道は何で特徴づけられるか**を 773井 leak-free 特徴で判別分析する。

## 結論(verdict 🔬 機序解明・スコアレバー無)

1. **特徴は『Z幾何の縦変動 + GR不適合/ノイズ + 空間孤立』だが、いずれも*弱い*淡い多因子シグネチャ**(単一最良 AUC 0.59、多変量 leak-free 5-fold CV-AUC 0.58=上積みほぼ無し)。強い単一指紋は存在しない。
2. **機序 = `pos=TVT+Z` の偽の動き注入**: PF の rate は既知ゾーンの `d(TVT+Z)/dMD` で種付けされ慣性 `MOM=0.998` で弾道外挿。**Z が縦に変動する**(高 z_range)と真 pos も動くが慣性 rate は追えず、**GR が非情報**だと補正できない → seed が発散し**架空の TVT 移動**を作る。[fig3](fig3_false_motion.png) が代表井で実証。
3. **★実用上の壁**: 不安定井の中で『**有害な不安定**(low-wander, gain−1.9)』と『**有益な不安定**(high-wander, gain+7.3)』を **leak-free 特徴で見分けられない**(全 AUC≈0.5)。= seed_std ゲートを「有害な不安定だけ避ける」よう精緻化するのは**閉じている**([exp041](../exp041/README.md) gated が −0.222 で飽和する理由)。

> **一言**: 「動かないのに PF が暴れる」坑道は、**坑跡(Z)が縦に動くのに GR がそれを地質移動と区別できない**坑道。PF は `TVT+Z` の動きを見て、GR で補正できないまま「地層が動いた」と誤解する。ただしこの特徴は弱く、しかも*役に立つ不安定*と見分けられないので、検出して避けることはできない。

---

## 1. 判別力(低wander井 387 で 不安定168 vs 安定219)([fig1](fig1_discrim.png), [fig2](fig2_quad_dist.png))

family 別 AUC(bootstrap 95%CI):

| 特徴 | family | AUC | 95%CI | 向き(不安定で) |
|---|---|---|---|---|
| **z_range_eval** | Z幾何 | **0.594** | [0.538, 0.652] ✓ | ↑(坑跡の縦変動大) |
| **zdip_eval** | Z幾何 | **0.573** | [0.512, 0.626] ✓ | ↑ |
| **gs** | GR不適合 | 0.558 | [0.504, 0.613] ✓ | ↑(typewell-GR残差大) |
| **n_within_5k** | 空間孤立 | 0.433 | [0.378, 0.492] ✓ | ↓(近傍井が少) |
| gr_std_eval | GRノイズ | 0.552 | [0.497, 0.611] 弱 | ↑ |
| nn5_dist | 空間孤立 | 0.557 | [0.498, 0.613] 弱 | ↑(近傍が遠) |
| avg_loglik | GR適合 | 0.432 | — | ↓(GR適合悪) |

✓=CIが0.5を含まない(頑健)。**多変量 leak-free 線形プローブ 5-fold CV-AUC = 0.578**(単独最良0.594と同等=**上積みほぼ無し**)。→ 3系統(Z幾何/GR不適合/空間孤立)が一貫して*僅かに*効くが、**強い判別子はない淡いシグネチャ**。

## 2. 機序 = `pos=TVT+Z` の偽の動き注入([fig3](fig3_false_motion.png))

PF の状態は `pos=TVT+Z`(地質+構造の縦位置)。各ステップ `tvt_p = pos − z`(既知Zを減算)で TVT を得るが、**pos は慣性 rate で弾道外挿**される。真 TVT が平坦なら 真 pos≈z(波打つ)だが、momentum-locked rate は**直線的にしか pos を動かせない**ので z の波打ちを追えず、`tvt_p = pos − z` がズレる。GR が情報を持てば尤度が tvt_p を平坦へ引き戻すが、**gs 大(不適合)だと補正不能**。⇒ Z変動 × GR非情報 の合流で seed が発散=**偽の動き**。弱いシグネチャなのは「単一原因でなく合流条件」だから。

**代表井 fa31da94**: 真の正味移動 **1.6ft** / persistence rmse **5.2** / **PF rmse 16.9**(gain −11.7) / z_range **243ft** / seed_std 17.7。→ 地層はほぼ動かず persistence が正解なのに、Z が大きく変動し GR(gs14.9)が補正できず、PF が **~17ft の架空移動**を捏造。f40cd091 も同型(真移動2.9ft→PF rmse18.0)。

## 3. ★実用上の壁: 有害な不安定を見分けられない([fig4](fig4_actionable.png))

不安定井(386)の中で、PF が**有害**(low-wander, gain−1.9)か**有益**(high-wander, gain+7.3)かを leak-free 特徴で当てる AUC:

| 特徴 | AUC | 95%CI |
|---|---|---|
| eff_seeds | 0.565 | [0.506, 0.623] |
| avg_loglik | 0.552 | [0.491, 0.610] |
| z_range_eval | 0.481 | — |
| gs | 0.510 | — |
| seed_std_mean | 0.448 | — |

→ **全て 0.5 近傍 = 分離不能**。有害/有益を決めるのは *wander*(地層が実際どれだけ動くか)=**真TVT由来の隠しラベルで test 時に不可知**。だから「不安定だが動かない(=避けるべき)」井を test 時に名指せない。**seed_std ゲートは『不安定なら一律に persistence へ寄せる』しかできず**、有益な不安定(高wander)まで巻き込むので利得が飽和する。

---

## 検証

- **bootstrap 95%CI(2000回)**: z_range_eval 0.594[.538,.652]・zdip_eval 0.573[.512,.626]・gs 0.558[.504,.613]・n_within_5k 0.433[.378,.492] は CIが0.5を含まず**頑健**。gr_std_eval/nn5_dist は CI が0.5を含み弱い。実用分離(harm vs help)は最良 eff_seeds でも 0.565[.506,.623]=実用閾値に届かず。
- **リーク監査**: 判別子は全て test 既知列のみ — Z幾何(Z 全行既知)/GR系(既知ゾーンGR+typewell+観測GR)/空間(X,Y 全行既知)。群定義の wander(tv_disp)のみ真TVT由来=群分け/採点に限定(検出器入力でない)。

## スコアレバーとして

🔬 機序解明・**新レバー無**。価値は「低wander不安定(PF が偽の動きを作り persistence に負ける最悪象限)の正体 = `pos=TVT+Z` の Z変動×GR非情報の合流」を特定し、かつ「それを leak-free に名指して避けることは不可(有益な不安定と分離不能)」を CI 付きで確定したこと。⇒ PF 内部での選択的回避は閉じており、底上げは PF を介さない**オフセット井空間構造**([[rogii-key-lever-offset-well]])側に残る(=本線 stack が当てている方向)。

## ファイル

- [`analyze_lowwander.py`](analyze_lowwander.py) … 判別分析(family別AUC/方向/多変量CV/実用分離)+代表井PFトレース。出力 `metrics_discrim.csv`/`metrics_actionable.csv`/`example_trace.npz`/`merged_wells_jag.csv`
- [`figures.py`](figures.py) … 4図(fig1 判別AUC / fig2 4象限分布 / fig3 偽の動き例示 / fig4 実用の壁)
- [`make_false_pattern.py`](make_false_pattern.py) → [`false_pattern/`](false_pattern/) … 偽の動きパターンの追加例5枚(別の代表 wanderLO_unstable 井, fig3 と同構図)。型に多様性: 確信的に誤る型(低seed_std)〜発散型(高seed_std)・最大z_range・真移動ほぼ0など。代表 b8c49c1a(gain−23最悪)/940e709a(真移動0.9ft→PF架空17ft)

## 関連

[exp052](../exp052/README.md)(2x2の出典・低wander×不安定=gain−1.9) / [exp031](../exp031/README.md)(seed_std/quad/空間孤立) / [exp037](../exp037/README.md)(`a`項=Z揺れがTVTの数倍で誤差注入=本exp機序の前出) / [exp041](../exp041/README.md)(gated −0.222飽和=本exp分離不能が裏付け)
