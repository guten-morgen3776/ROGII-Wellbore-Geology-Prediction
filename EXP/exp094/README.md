# exp094 — lb7295 公開NB の後処理を現状best(exp075 blend)に適用し honest CV で検証

## 施策(ユーザー依頼)

> 現状bestである **exp075 blend**(honest CV 8.2582)の出力に、lb7295 公開NB の後処理
> (**apply_pp / projection(deg4)+SavGol / Gold prefix-cal**)を**それぞれ適用**して、
> **honest CV でどの程度改善するか**を検証する(実装は exp094)。

後処理4種の操作内容は [[pub-rebuild-lb7295-vs-exp075]] / pub_nb/rogii-lb7295-public-rebuild.ipynb の精読結果に基づく。

## 入力 = exp075 blend の honest OOF(再学習なし・全て Δ空間)

honest 773井フル / **3,783,989点** / typewell 5-fold(exp041 combiner と同一 protocol)。

- `EXP/exp093/analysis_bundle.npz` … `d41`(exp041Δ), `sub75`(exp075 sub_1=combined_top50 Δ), `target`, `well`, `group`
- `EXP/exp059/sub1_features.parquet` … `last_known_tvt, md_since, z, dz`(npz と**厳密整列**を assert)
- `input/train/*__horizontal_well.csv` … Gold の可視prefix(MD/Z/TVT_input)

**blend = `0.85·d41 + 0.15·sub75` → pooled = 8.2582**(cv_lb_scores の exp075(blend) と一致を assert)。
**集計健全性**: flat persistence pooled = **15.9099**(公式773 CV と一致)を毎回 assert。

### Δ空間での後処理の導出(生CADは projection/SavGol では不要)
projection の `dU = (tvt+Z) − anchor`(anchor = PS点の `TVT_input+Z`)は Δ空間で
**`dU = blend_delta + dz`**、正規化MD `s = md_since / max(md_since)`(eval zone は PS後の連続tail
なので md_since は well内単調増加)。逆変換 `delta_fit = robust_poly(s, dU; deg) − dz`、
`final = raw_w·blend + (1−raw_w)·delta_fit`。**md_since の CSV↔parquet 差 = 0.0**(eval点が CSV行順=npz順で厳密一致)を確認済。

## 結果(honest 773井プール RMSE / typewell-group bootstrap P(gain) 2000回)

baseline = exp075 blend **8.2582**。`fig_exp094.png` / `exp094_results.csv`。

| 後処理 | 最良設定 | pooled | Δ vs blend | P(gain) | CI(Δpooled) | 判定 |
|---|---|---|---|---|---|---|
| **projection** | **deg4, raw_w=0.45** | **8.1824** | **−0.0758** | **1.00** | **[−0.096, −0.054]** | 🟢 **明確改善** |
| projection(NB既定) | deg4, raw_w=0.25 | 8.1913 | −0.0669 | 1.00 | [−0.096, −0.035] | 🟢 改善 |
| apply_pp 再scale | α=1.05(τなし) | 8.2166 | −0.0416 | 0.92 | [−0.102, +0.020] | 🟡 僅か(CI0跨ぎ=非頑健) |
| SavGol | win101, poly3 | 8.2564 | −0.0018 | 1.00 | [−0.002, −0.002] | ⚪ 実質無効(~0.002ft) |
| Gold honest | conservative | 8.5523 | **+0.2941** | 0.00 | [+0.188, +0.416] | 🔴 **悪化** |
| Gold honest | balanced / aggressive | 9.57 / 12.68 | +1.31 / +4.42 | 0.00 | 厳密正 | 🔴 大悪化 |
| proj+SavGol | deg4_raw0.4 + sg17 | 8.1828 | −0.0754 | 1.00 | [−0.098,−0.051] | 🟢(SavGolは上乗せ無し) |
| proj+Gold | deg4_raw0.4 + goldC | 8.4876 | +0.2294 | 0.00 | [+0.120,+0.351] | 🔴 Goldが射影を潰す |

### 各後処理の所見

1. **🟢 projection(dU空間 robust deg-4)= 唯一の明確な honest 改善 = −0.076ft(8.2582→8.182)**。
   - **deg が肝**: deg2/3 は**悪化**(線形/2次では eval zone の構造を捉えきれず生blendより劣化)、deg4 で反転、deg5/6 は deg4 と同等〜僅か劣化。**公開NB の "patched degree=4" は正しい選択**。
   - **raw_w は deg4 で 0.40–0.50 の広く平坦なプラトー**(raw0.30 −0.071 / **raw0.45 −0.076** / raw0.50 −0.075 / raw0.60 −0.070)。NB既定 0.25(−0.067)よりやや内側が最適だが**差は小さくプラトー = 過適合でない頑健な改善**。
   - **P(gain)=1.00・CI が厳密に負**([−0.098,−0.051])= typewell-group bootstrap でも確実な改善。
   - **効く理由**: 生 blend(=井別gated物理 + 単一HGB)は eval zone の予測に点ごとのうねり/枝違い残差を持つ。
     `dU = tvt+Z−anchor`(地層に沿う幾何残差・PS点で0アンカー)空間で低次多項式に**robust(Cauchy重み)で当て直す**と、
     滑らかなdip/curvatureが復元され、wrong-branch外れ点(GRマッチ非一意 [[exp074-spike-only-matching]] dominance≈1.1)が
     ダウンウェイトされて消える。**= モデル予測の "幾何的に妥当な低次成分への射影"**。

2. **🟡 apply_pp 再適用は本質的に無効**(blend に既に焼き込み済)。
   - **τ 再ダンプは全て悪化**(τ150 +0.008 / τ600 +0.181)= 既にダンプ済の予測を二重ダンプ。
   - **α<1(persistence へ縮小)は悪化**、**α>1.0(1.03–1.05)で僅か改善**(−0.03〜−0.04)だが **CI が0を跨ぐ(非頑健)**。
     = blend が drift を僅かに過小評価しており global +3〜5% が微利得だが、773 bootstrap では確証なし。LB チューニング厳禁の対象。

3. **⚪ SavGol はほぼ無効**(win101 でも −0.002ft)。公開NB の "効果~0.01ft" コメントを honest CV で裏付け。
   生 blend は既に十分滑らか(点ジッタが小さい)ため、平滑の余地がほぼない。

4. **🔴 Gold prefix-cal honest は悪化**(conservative でも +0.29ft、267井に適用し33%の点を動かして劣化)。
   - **機序**: ①可視prefixで poly が persistence を上回っても、その勝ちが **eval zone(ill-posed)に転移しない**
     (prefixで勝つ ≠ eval本体で勝つ; 後処理解説で予告した落とし穴が実証された)。
     ②default tracker を persistence にせざるを得ない(blend を prefix で再実行できない)が、persistence は弱すぎて
     poly が容易に勝ち**誤発火**する。③そもそも生blendは exp041(gated物理)+HGB で drift を既に良く捉えており、
     cruder な poly 外挿に寄せると劣化。
   - **公開NB で Gold が(僅かに)効いたのは**: (a) default が selector-PF(強baseline→誤発火少)、
     (b) **contact候補(overlap leak)**が再出現井で真値同然に効く、(c) public anchor が我々の honest blend より弱い。
     **honest かつ leak 候補を抜くと Gold の枠組みは net 負** = [[pub-rebuild-lb7295-vs-exp075]] の「枠組みはhonest化可能」期待を**否定**(少なくとも poly/persistence 版では)。

## 結論 = 🟢 projection(dU空間 robust deg-4)を採用 → honest CV **8.2582 → 8.182(−0.076ft)**

- **採用**: `projection(deg=4, raw_w=0.45)`(または NB既定 0.25 でも −0.067、プラトー内でどちらも可)。
  **leak-free・後処理のみ(再学習不要)・CPUで一瞬**。CI厳密負で 773 honest に乗る。
  **LB 転移見込み**: 後処理系の CV→LB 転移率は不確実だが、幾何平滑は well-internal で draw 依存が低く、
  cv_lb_scores の「強NB系後処理は CV改善の約半分が LB」目安なら **LB −0.03〜−0.04 程度**を期待(要提出確認)。
- **不採用**: SavGol(無効)、apply_pp 再適用(非頑健)、Gold honest(悪化)。
- **次手**: ① exp075 blend NB(`submission_blend_top50_nb.ipynb`)に projection を1セル追加して提出し CV→LB 転移を実測。
  ② projection を **exp041 単体 / exp059 / exp034** にも当てて汎用後処理として効くか(後処理は予測器非依存の幾何補正の可能性)。

## 多エージェント敵対監査(4レンズ独立再計算)= 確定欠陥0件

leak / 集計忠実 / projection独立再現 / 数値正当 の4レンズで独立再計算(`EXP/exp008/.venv`)。

- **leak = clean**: 全後処理が target を採否・補正に不使用(signature検査+grep全列挙)。**Gold は scramble テスト**
  (eval zone の blend_delta を乱数に差し替えても gain/best_name/consistency がバイト一致)で**ゲートが可視prefixのみ依存**を実証。
  gold_geom_cache に eval 真値TVT は不在(known_tvt=CSV TVT_input notna / eval_md,eval_z=isna のみ)。
- **集計忠実 = pass**: 独立再計算で flat=15.9099(公式773一致)/ blend=8.2582 / pooled=全点プール、parquet↔npz整列、
  md_since well内単調・773連続ブロック、bootstrap P(gain) 向き正(P(method<base))。
- **projection独立再現 = clean(最重要)**: postproc を import せず**絶対TVT空間で cell20 を忠実再実装**し
  deg4 raw0.25=8.1913 / raw0.45=8.1824 を再現、**Δ空間(postproc)出力との差 max 4.6e-12** = 導出 `dU=blend+dz`,`delta_fit=fit-dz` が数学的に正しい。deg2/3悪化→deg4改善も独立確認。
- **数値正当 = clean**: savgol の Δ空間等価(savgol(c+δ)−c=savgol(δ), well内 last 一定 → 差 6.3e-11)、applypp α=1.0/τなし=baseline完全一致、
  Gold conservative 適用267井の **62.9%が悪化(per-well 平均 +0.799ft)** を再現。
- **指摘=cosmetic 1件のみ(修正済)**: README headline の raw0.45 CI が当初 raw0.4 のもの[−0.098,−0.051]だった →
  raw_w 0.45/0.5 を記録グリッドに追加し再実行、**正しい CI [−0.096,−0.054]** を results.csv に記録して反映。点推定 8.1824 は当初から正しい。

## 提出NB(`submission_blend_proj_nb.ipynb`)— exp075 blend + projection

exp075 blend 提出NB([EXP/exp075/submission_blend_top50_nb.ipynb])に **projection 後処理セルを1つ追加**した提出NB
(`build_proj_submission_nb.py` で生成)。

- **構成**: 既存の検証済み blend NB(Part A sub_1=combined_top50 単一HGB / Part B exp041 gated / Part C 0.85·exp041+0.15·sub_1 → submission.csv)
  に、末尾セルで **dU空間 robust deg-4 射影(deg=4, raw_w=0.45)を submission.csv に適用して上書き**(公開NB lb7295 cell20 と同型・**絶対TVT空間**)。
- **後処理のみ・再学習不要・CPU可**。井別 `try/except` + 既知prefix<5・非有限はその井を blend 維持 + sample_submission への完全性フォールバックで 9h ランを壊さない。
- **ローカル端到端 smoke**(input/test 3井, projection セルを **verbatim exec**): 14151行=sample一致・NaN無し・id順一致・tvt∈[11600,12230]・`mean|proj−blend|`=1.319。フォールバック発火も確認(パス不正時に blend 保持)。
- **アタッチ**(exp075 blend NB と同一): ①コンペデータ ②`exp075_train_top50.parquet` ③`exp041_train_table.csv`。koolbox/LGB/CB 非依存。
- **★LB 実測(2026-06-21)= public LB 8.545**(CV 8.1824)。**= 我々の honest stack で LB 最良更新(exp075 blend 8.640 → 8.545, −0.095)**。
  honest CV −0.076 が **LB −0.095 へ ~1.25倍 over-transfer**(事前見込み「CV改善の約半分≈−0.03〜−0.04」を上回る好結果)= **後処理(幾何平滑)も honest CV 改善が LB に素直に乗る**。
  LB−CV=+0.36 は exp075 blend(+0.38)よりギャップ漸減=projection 利得が目減りせず転移。well-internal・leak-free のため private でも崩れにくい見込み(public 52井ノイズ±1.6内の可能性は残る)。詳細 [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md)。

## ファイル
- `submission_blend_proj_nb.ipynb` — **提出NB**(exp075 blend + projection 後処理, 19セル)
- `build_proj_submission_nb.py` — 提出NB生成器(exp075 blend NB に projection セルを追加)
- `postproc.py` — 後処理4種の自己完結実装(savgol_blend / projection / applypp_redamp / gold_honest_well, numpy/scipy のみ)
- `exp094_run.py` — blend OOF 読込→sanity assert→各後処理スイープ→honest pooled + bootstrap→`exp094_results.csv`
- `plot.py` → `fig_exp094.png`(後処理別 best / projection ヒートマップ / apply_pp α曲線)
- `exp094_results.csv` — 全スイープ結果(method/params/pooled/Δ/P_gain/CI)
- `gold_geom_cache.npz` — Gold 用の可視prefix幾何キャッシュ(773井)
- `run.log` — 実行ログ。再現: `EXP/exp008/.venv/bin/python EXP/exp094/exp094_run.py && python EXP/exp094/plot.py`

### honest 性・健全性(assert で強制)
- flat persistence = 15.9099(公式773 CV 一致 = 集計バグなし)、blend = 8.2582(exp075 blend 一致 = 入力正しい)。
- parquet↔npz 整列(well配列一致 assert)、md_since CSV↔parquet 0 差。
- **leak なし**: projection/SavGol/apply_pp は eval点の予測と幾何(MD/Z)のみ使用、target は評価にのみ使用。
  Gold は採否判断に**可視prefix(TVT_input既知)のみ**使用し eval真値(target)を一切見ない。
