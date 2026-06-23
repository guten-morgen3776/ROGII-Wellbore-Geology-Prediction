# exp117 — offset-UK の近傍選択に typewell-group(地質類似性)を使う

> 依頼(ユーザ): 同じ typewell group = 空間構造が示さない地質類似性([exp112](../exp112/README.md)-[115](../exp115/README.md):
> 共通底TVTデータム/地質コンパートメント)。exp029 の offset-UK は近傍井を**距離だけ**で選んでいる。これに
> 「同group か」の情報を加えて近傍選択したり、選択数 K・重みを変えて複数実験してほしい。

exp029 の harness(reference/variogram/krige_uk/anchor/damp)を**完全据え置き**、`predict_well` の
**近傍選択ブロックだけ**を group-aware 化して全773 honest CV で測定([group_uk.py](group_uk.py))。
検算: flat=**15.9099** / 距離のみ K=4=**10.6414** / K=3=10.864 / K=5=10.702 を**完全再現**(harness 健全)。

group は `EDA/typewell_groups.csv`(typewell GR マッチ由来 = **input、TVT リーク無**。test 井も typewell から同定可)。

## TL;DR(結論: スコアレバーにはならない。だが地質直感は機序的に正しい)

- **置換系(距離近傍を同group井に差し替え)は全て悪化**: penalty(soft同group優先)は γ↑で単調悪化
  (γ1.25 +0.01 → γ10 +0.21)、same_first/same_only(hard優先)は **+0.21〜+0.49 で大幅悪化**。
- **唯一プラスは augment(距離4近傍は維持 + 同group最近傍を1本『追加』)= 10.6217(−0.0196)**。
  だが a2=−0.006、a3=+0.003 と追加本数で薄れ、効果は**ノイズ規模(0.2%)**。
- **機序(per-well 解剖で判明)**: augment_a1 が実際に同group井を追加するのは **19/773 井だけ**で、その **19井は
  全て exp115 の『逸脱坑道』**(最近傍が別group=フィールド境界)。残り 754 井は**同group最近傍が既に距離top4内**
  (group は空間的にコンパクト=exp112)or singleton で、group 情報は**冗長**。
- 19 の境界井では mean Δ=**−0.65ft**(12改善/7悪化)= **地質≠空間の所でだけ geology が効く**(直感は正しい)が、
  該当が少なく per-well も拮抗 → pooled では −0.02ft の微利得に薄まる。

→ **「距離 + 同group」で近傍選択しても honest CV はほぼ改善しない**。理由: UK の `form_f(X,Y)` 推定は
**空間内挿**で、近い制御点が要る。同group でも**遠い**井は面推定の制御点として劣り(置換で悪化)、level の
地質類似性は既に **anchor(PS既知TVT)** が吸収済み。group が効くのは「空間近傍が別コンパートメント」の
**境界井(~19/773)に限られ**、数が少なく LB 非転移公算(CV≫LB, exp024/027)。[exp107](../exp107/README.md)
(局所バリオグラム NO-GO)/[exp108](../exp108/README.md)(近傍set ensemble NO-GO)と同系。

## 図

- [fig_matrix.png](fig_matrix.png) — 全26config の pooled RMSE(augment_a1/a2 のみ baseline より左=改善、他は悪化)。
- [fig_sweeps.png](fig_sweeps.png) — penalty γ スイープ(単調悪化)/ K スイープ(距離 vs same_first)。
- [fig_augment_perwell.png](fig_augment_perwell.png) — augment が動かす 19 境界井の per-well 効果(net −0.65, 12改善/7悪化)。

## 実験マトリクス(全773 honest, baseline dist_k4=10.6414)

| モード | 代表 config | pooled | Δ vs dist_k4 |
|---|---|---|---|
| **augment**(距離4 + 同group1本追加) | augment_k4_a1 | **10.6217** | **−0.0196** |
| augment a2 / a3 | augment_k4_a2/a3 | 10.635 / 10.644 | −0.006 / +0.003 |
| distance(baseline) | dist_k4 | 10.6414 | 0 |
| penalty(soft同group優先) | g1.25 → g10 @k4 | 10.652 → 10.853 | +0.01 → +0.21(単調悪化) |
| distance K sweep | k3/k5/k6/k8 | 10.864/10.702/10.791/10.769 | +0.06〜+0.22 |
| same_first(hard優先) | k4 → k6 | 10.856 → 11.013 | +0.21 → +0.37 |
| same_only(同groupのみ) | k4 → k6 | 10.955 → 11.135 | +0.31 → +0.49 |

（全結果は [matrix_results.csv](matrix_results.csv)）

## なぜ効かないか(機序)

1. **group は空間的にコンパクト(exp112)** → 同group最近傍は 97.5% の井で既に距離 top4 内。距離選択が
   暗黙に group 選択をほぼ含んでおり、明示の group 情報は**冗長**。
2. **UK は空間内挿** → `form_f(X,Y)` を近い制御点で推定。同group でも遠い井は劣る制御点なので、
   近い別group井を**置換すると悪化**(penalty/same_first/same_only)。
3. **level の地質類似性は anchor が吸収済み** → group が持つ「共通データム/コンパートメント」の主効果(level offset)は、
   予測を PS既知TVT に固定する anchor 機構で既に処理されており、surface kriging に上乗せ余地が小さい。
4. **唯一の効きどころ=境界井**(空間近傍が別コンパートメント, ~19/773)。ここでは geology>space で augment が
   net 改善(−0.65/井)だが、母数が小さく pooled では −0.02ft。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY -u EXP/exp117/group_uk.py --procs 8     # 26 config 全773 honest CV → matrix_results.csv(~8分)
$PY EXP/exp117/plot_matrix.py               # fig_matrix, fig_sweeps
$PY -u EXP/exp117/analyze_augment.py        # 境界井の per-well 解剖 → augment_perwell.csv, fig_augment_perwell
```
※ macOS の multiprocessing は **standalone モジュール + 既定 spawn** で動かす(importlib 再import や fork-after-BLAS は worker 詰まり)。

## 提出用ノートブック([submission_augment_uk.ipynb](submission_augment_uk.ipynb))

最良 config **augment_k4_a1** の提出 NB(生成元 [make_submission_nb.py](make_submission_nb.py))。self-contained
(variogram と train grouping を埋め込み、ネット不要)。

**test の group 未知への保守設計(ユーザ要件)**:
- test の typewell を train の各 group 統合プロファイルへ best-lag で照合(overlap≥200ft)。**RMSE<2.0 GR なら group 確定**→augment。
- **照合できない(新規 typewell 等)test 井は未照合(grp=−1)→ 同group井を追加しない = exp029 と完全に同じ挙動**。

**ローカル検証(全て pass)**:
- 3 sample test を群 19/2/19 に **RMSE=0.000(lag0)** で照合(2nd-best は 15–19 GR=閾値2.0で明確に分離)。
- **未照合 fallback(grp=−1)の予測は exp029 と bit 一致**(全14,151 id で max|Δ|=**0.00**)= 要件を厳密に満たす。
- augment-add 路線も動作確認(逸脱井 91db7070/grp3: exp029 25.54 → augment 18.67ft, exp117 per-well と一致)。
- 出力 `submission.csv` は sample_submission と同 id・欠損なし。

> 注意: honest CV は 10.6217(−0.0196 vs exp029 10.6414)。利得は境界井に律速され小さく、**CV≫LB([[rogii-exp010-edge-extrap]])
> のため LB は要実測**。提出したら [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) に1行追記する。

**LB 実測(2026-06-23 提出)**: public LB = **11.523**(exp029 12.005 → **−0.482**)。**だが 52井ノイズ(±1.6)内で
exp029 と有意差なし** = honest CV の −0.0196(ノイズ規模)と整合し、group-aware augment は LB を実質動かさない。
LB−CV=+0.90 は offset-UK 系の spatial CV 楽観の系譜(exp029 +1.36 / exp021 +1.33 と同系)。**offset-UK 単体としては
exp047凍結(11.844)に及ばず、本線 NB/stack(LB 8.5–8.7)には遠い** → 結論不変=スコアレバーにならない。

## 結論

ユーザの仮説「同group=空間が示さない地質類似性を近傍選択に使う」は **機序的には正しい**(空間近傍が別
コンパートメントになる**境界井で geology>space が効く**ことを per-well で実証)。しかし(1)group は空間コンパクトで
距離選択に概ね内包され、(2)効くのは境界 ~19/773 井に限られ、(3)level 類似性は anchor が吸収済みのため、
**honest 773 pooled では最良でも −0.02ft(ノイズ規模)で実用レバーにならない**。置換系は悪化。距離選択が UK 面推定には
最適、という [exp029](../exp029/README.md)/[exp107](../exp107/README.md)/[exp108](../exp108/README.md) の結論を別角度から再確認。
**最も筋が良いのは augment(置換でなく追加)**で、もし将来使うなら「境界井のみ・追加1本・距離cap付き」に限定するのが妥当
(ただし利得は境界井数に律速され小さい)。
