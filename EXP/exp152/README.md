# exp152 — 「迂回路(detour)」探索: モデルクラス多様性ブレンド + 全detour掃引

## 施策（ユーザ依頼）

> GRの多峰性・近傍井との必然的ギャップに**真っ向から立ち向かう**のではなく、いい感じの**近似式**を
> 見出す/**問題を単純化**する等の**迂回路**を、考えうる限り全て試す。トークンのあるかぎり思いっきり。

確立した「壁」(per-well level offset の不可約性 [[exp105]]/[[exp106]]/[[exp141]]、GRマッチ非一意 [[exp074]]/
[[exp090]]、PF過少決定 [[exp151]])を**避け**、転移する梃子(モデル多様性ブレンド [[exp093]]/近似式 [[exp116]]/
幾何後処理 [[exp094]])を最大限活用する方向で網羅検証した。

実施: ①OOF即検証([detours_oof.py](detours_oof.py))②11エージェントworkflow `rogii-detour-sweep`
(verification 3 + detour family 7 + synthesis 1)で全detour family を honest 773 CV + diffuse screen + 敵対検証。

## ✅✅✅ 提出結果: **public LB = 8.160**（team honest stack 最良更新, 2026-06-29）

`submission_exp152_blend_nb.ipynb`（stack ⊕ refined31_proj, w_stack 0.75）を Kaggle 提出 → **LB 8.160**。

- ★**team honest stack の LB 最良を更新**（exp119 8.399 → **8.160, −0.239**）。**予測レンジ 8.25–8.40（best~8.30）を上回る好結果**。
- **LB−CV = +0.09（clean ~8.07 基準） / +0.14（leaked headline 8.019 基準）= stack 系（exp041〜119 の +0.17〜+0.51）で最小ギャップ**。
  exp119 の +0.17 が「honest CV −0.007 vs LB −0.146 = 20倍 over-transfer = favorable public draw 公算」だったのと対照的に、
  exp152 は**ギャップ自体が小さく素直な honest 転移** → private でも崩れにくい。
- ★**決定的=ブレンド LB 8.160 < 両 arm の LB（stack 8.399 / refined31 9.158）**。**モデルクラス多様性([[exp093]])が 773 honest CV だけでなく
  public 52井 LB でも実利得を生んだ**（残差直交 corr 0.767 → 凸ブレンドで誤差がキャンセル）= 本exp の中心仮説が実LBで実証された。
- ★**U2Net arm が full64（LB11.673 失敗）でなく転移実証済の refined31（LB9.158）だったのが奏功** = 下の「⚠⚠ 重大訂正」が正しかったと実LBで確認。
  もし当初の full64 arm で提出していれば破滅井部分伝播で LB 悪化していた公算。
- 凸ブレンドは誤差 ≤ max(arm) の構造保証（OOF 3,783,989点で検証 True）+ 両 arm 個別転移 + ギャップ最小 の三重で、従来 stack 系より信頼度が高い → **private 本命候補**。
- ⚠ public 52井 ±1.6 ノイズは残るが、上記三重の根拠で従来より過信リスクは低い。
- 記録: [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) exp152行 / [docs/all_exps.md](../../docs/all_exps.md)。

## ★本命結果: U2Net ⊕ stack の多様性ブレンド（モデルクラス多様性=[[exp093]]系の転移する梃子）

### ⚠⚠ 重大訂正(2026-06-28): arm は full64 でなく **転移する refined31** を使う

当初 exp144 **full64** U2Net（CV8.579）⊕stack で blend **7.96** と見積もったが、**full64 は提出済 LB=11.673 失敗**
（[[exp144]]更新, CV→LB +3.1ft大乖離）。原因=追加 cross-well 特徴 `uk_dist_d`(corr0.746)/`tvt116_dip_d`(corr0.647)
が **test 周辺井で破滅**（良井5-8ft→20-30ft, `dip=b_nb·dN−dZ` の上限なし線形外挿が+50~113ft発散）。773均衡OOFでは
希釈（net−0.89）も、**テール支配の52井LBで増幅**（9.313→11.673）= exp004/005「空間特徴はCV~2pt楽観」と同型。
**→ diffuse_screen では不可検知**（両モデル共通worst井を抜くため full64 が*新たに*生む破滅井を見ない）。

**訂正版＝base特徴のみで転移実証済の U2Net arm を使う**:

| ブレンド | honest CV(OOF) | 備考 |
|---|---|---|
| stack 単体 (exp119 proj_aug, OOF) | 8.151 | clean CONSIST-only ~8.229 / **LB 8.399** |
| 🔴 full64 (exp144 ks) | 8.579 | **LB 11.673 失敗・使用禁止** |
| U2Net **refined31** (exp137 keep_pos) | 9.304 | **LB 9.158 転移**, base31特徴のみ=破滅特徴なし |
| **stack ⊕ refined31_proj** (w_stack 0.75) | **8.019** | clean ~8.07。diffuse(median−0.06/419of773/excl50−0.090) |
| 参考: stack ⊕ full56_proj (w0.80) | 8.075 | full56 LB9.313 転移 |

- **「stack⊕U2Net honest 8.03」は最初から refined31/full56 ベース**（exp137 が元々言っていた値, raw w0.77で8.030 一致）。
  私の 7.96 headline は full64 の幻だった。**転移する真の値は ~8.02-8.07**。
- residual corr(stack, refined31)=**0.767**（full64 0.838 より直交=多様性は十分）。

### ★安全性の構造保証: 凸ブレンドは新たな破滅井を生まない
凸ブレンド p=w·a+(1−w)·b は per-point 誤差=w·e_a+(1−w)·e_b ⇒ **|誤差| ≤ max(|e_a|, |e_b|)**
（OOF 3,783,989点で True 検証）。**両 arm（stack LB8.399 / refined31 LB9.158）が個別に転移する限り、ブレンドは
新たな破滅井を作れない**＝full64 のような失敗は構造的に起きない。max per-well RMSE もブレンド47.4 < stack 53.2。

### ⚠ leak補正（honest CV の数値訂正）
proj_aug OOF=8.151 は surface特徴 gate **リーク版**（[[exp119-gate-blend-cv-leak-surface-feats]]）。clean
CONSIST-only=~8.229。**leak補正後のブレンド honest CV ≈ 8.07**（leaked比 +0.05）。★**LBは無影響**=提出NBは
clean CONSIST-only gate を使う。refined31 arm(LB9.158)は完全 clean・転移実証済。**敵対検証3本(leak/alignment/
transfer)で headline の整列・leak は確認済**（但し transfer agent は full64 OOF を見ており、LB失敗は OOF からは不可検知だった＝この教訓こそが本訂正）。

## ★新規の転移する勝ち筋: U2Net arm の projection（exp094 が stack しか射影していなかった）

exp094 の robust dU=(tvt+Z) deg4 射影は **GBDT stack blend にしか適用されていなかった**。**CNN系U2Net arm**
は per-point jitter を持ち、同じ射影で劇的に平滑化:
- full64 で初確認: u2net_ks 8.579 → 8.413（−0.166, fully diffuse）。**転移する refined31 でも同効果**: 9.304 → 9.096。
- ブレンドへ伝播（**refined31版**）: stack ⊕ refined31_proj が raw 8.030 → projected **8.019**。
- leak-free・retrain不要・CPU一瞬。exp094 の over-transfer 前例(CV−0.076→LB−0.095)で転移見込み。
- ⚠ **per-arm射影 と final-blend射影 は二重適用しない**(double-extrapolationでovershoot, 7.905→7.909悪化)。

## 全detour family の掃引結果（honest 773 CV + diffuse screen）

| family | 最良 | 判定 | 機序 |
|---|---|---|---|
| **geometric-postproc** | **7.927** | ★**WIN** | U2Net arm projection（上記）。physical(tvt+z)空間が正・piecewise/SavGolは無効 |
| blend (headline) | 7.977 | ★採用 | モデルクラス多様性。likpf/hgb50はstackと冗長(likpfはU2Net 56特徴に内包[[exp143]]) |
| approx-formula | 8.13/重み0 | NO-GO | level offset 不可約(leak-free OOS R²−0.009)・曲率項はlever-arm増幅で悪化・anchorはstack span内(corr0.765) |
| decomposition | 8.029 | NO-GO | **決定打S3**: joint blendの自前per-well mean=level R²0.771 > 専用level model R²0.703 → level/shape分離は構造的に勝てない |
| new-arm | 7.941 | NO-GO | **直交性律**: break-even ρ=r_cur/R, 全所有モデルクラスがρ0.77-0.85。LGBM/HGB/pos回帰は同subspace。level-offset arm OOS R²−0.079 |
| data-structure | 7.977/悪化 | NO-GO | group共通datumは各arm内に既含・残差offsetはgroupでpoolせず(corr0.005)・断層はinference時検出不能 |
| robust-output | 7.978 | NO-GO | RMSE最適重みが数学的に支配・adaptive slope=0・clip悪化(大|Δ|は真の断層step)・shrink悪化 |
| gated-blend | 7.978 | NO-GO | exp041 recipe(diffuse GBDT/nested-CV/λ)でも最良λ=0=global blend。stack⊕U2Net最適混合は井間でほぼ定数=gateに学ぶものなし |

詳細スクリプトは [exp152_*.py](.) 群（各 family が EXP/exp152/ に保存）。

## 残された未探索角度（completeness critic, すべて要 heavy training, EV中-低）

1. **U2Net 入力チャンネル手術**（最高EV）: 新 between-targeting ch（UK-residual-of-neighbors / group-LOO-anchor）を
   **U2Netの入力chに足して再学習** → GRと CNN 内部で非線形相互作用（別armにすると直交性で死ぬが、chなら回避）。60% level headroomを内側から狙う。
2. **U2Net 3–5 seed アンサンブル**（安価）: shipped重みは準最適draw([[exp140]])。再学習seed平均で run分散(~±0.5ft)を削る。
3. **空間2D近傍残差 conv/GNN arm**: 唯一未着手の入力モダリティ(近傍井の(X,Y,known-TVT)場)。level offsetを直接狙うが exp106/108/110 で cross-well面はほぼ不可約の前科 → diffuse screenで厳格gate。
4. **片側「易井を傷つけない」reversion**: ブレンドは易Q1を+0.10悪化。leak-free易井検出で該当井をstackへ戻す片側gate（thin-tailリスクあり）。

## 提出

[submission_exp152_blend_nb.ipynb](submission_exp152_blend_nb.ipynb)（28cell, [build_submission_nb.py](build_submission_nb.py)生成）:
- **Part 1** = exp119 stack pipeline → `stack_df`（projected stack）。**Part 2** = **exp137 refined31** U2Net pipeline → `u2net_df`（raw, LB9.158 転移実証済）。
- **Part 3** = U2Net arm を exp094 projection(deg4/raw_w0.35) → `0.75·stack + 0.25·u2net_proj` → `submission.csv`。
- Part 3 は harness `H.project` と**数式的に同一**（dU=(tvt+Z)−anchor 空間・正規化 denom=末尾eval md_since=end−ps を代数的に確認）→ honest CV **8.019** を構成的に再現。
- 両 arm のセルは exp119/exp144 の検証済 NB から verbatim。名前空間衝突は最終セルが DataFrame のみ参照で無害。
- **要 Kaggle 実行**（U2Net推論 + PF/UK/HGB計算, GPU推奨）。出力 `submission.csv`。LB提出で転移実測（予測 LB 8.25–8.40, 最良~8.30）。

## 成果物
- [harness.py](harness.py) … 全アーム整列(3,783,989点delta, well一致/persist 15.9099検証)+pooled/perwell RMSE+diffuse_screen+projection+nested-blend。
- [detours_oof.py](detours_oof.py) / [lock_recipe.py](lock_recipe.py) … OOF掃引・提出レシピ確定。
- [plot.py](plot.py) → [exp152_blend.png](exp152_blend.png) … ブレンド掃引/アーム比較/diffuse判定。
- [build_submission_nb.py](build_submission_nb.py) → [submission_exp152_blend_nb.ipynb](submission_exp152_blend_nb.ipynb)。
- workflow各familyのスクリプト群 exp152_*.py（approx/decomp/new-arm/data-structure/robust/geometric/gated）+ README_*.md。
