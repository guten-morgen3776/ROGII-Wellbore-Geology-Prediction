# exp188 — UK近傍選択の動的化に向けた per-well oracle 探索（井選択×使用部分×地層選択）

> 依頼(ユーザ): exp117 の UK は「単純距離 + typewell group」で点群を作り kriging している。
> 近傍選択を**動的化**したい。その前段として、**well 単位でどういう選び方を UK に入れれば誤差最小になるか**を
> oracle(評価ゾーン真値で per-well 最良を選ぶ)で探索する。変数化する軸:
> **(1) どの坑道を選ぶか (2) 坑道のどの部分を使うか (3) どの地層(6 FORMS)を推定に使うか**。
> 統一的に選べるか(学習可能性)は問わない = ceiling の測定が目的。

実装 [oracle_uk.py](oracle_uk.py)(全773井 9.2分 / 8procs)、集計 [analyze.py](analyze.py)。
ハーネスは [exp117/group_uk.py](../exp117/group_uk.py)(=exp029転記)を**厳密踏襲**し、変えたのは制御点選択のみ。

**検算(全pass)**: flat=**15.9099** / dist_k4=**10.6414**(厳密一致) / K-sweep全10点がexp029表と一致 /
oracle-K(exp029 grid)=**9.5841**(exp029の9.584を独立再現)。さらに双対解法(lam値非依存+A対称を利用した高速化)は
元krige_ukと max|Δ|=3e-11 ft(`--exact-check`)、レビュー3視点(忠実性/oracle集計/数値)でも確定バグゼロ。

## TL;DR

**oracle ceiling は 10.64 → 6.15(−4.49ft)と巨大。ほぼ全てが「どの井を選ぶか」軸(B単独で6.75)で、
地層選択(D)は固定cloudの上ではほぼ無力(−0.12)。** ただし選択は truth 由来であり、機序的には
「target の level offset(空間 pure-nugget, exp029/exp153)に合う井を答えを見て選ぶ」行為を含むため、
全量が学習可能なわけではない。oracle が選ぶ井は **60%が距離rank<12 に収まる**(候補集合はコンパクト)一方、
**現行top4に含まれる率は37%のみ**=「距離順そのもの」が悪い、が構造。

## oracle ladder(全773 pooled RMSE)

| 軸 | 構成 | pooled | Δ vs base |
|---|---|---|---|
| — | flat(persistence) | 15.9099 | +5.27 |
| — | **base dist_k4(現行UK)** | **10.6414** | 0 |
| A | K-prefix oracle(exp029 grid) | 9.5841 | −1.06 |
| A | K-prefix oracle(K=1..30) | 9.1909 | −1.45 |
| **B** | **井 greedy 部分集合 oracle(≤8本/候補=近傍16∪同group4)** | **6.7529** | **−3.89** |
| B | 最良**単一井** oracle | 7.5961 | −3.05 |
| C | 使用部分 oracle(dist4固定) | 8.3110 | −2.33 |
| C | 使用部分 oracle(greedy set上) | 6.4922 | −4.15 |
| C | per-neighbor 部分 oracle(d4, 座標greedy) | 8.3935 | −2.25 |
| **D** | **地層部分集合 oracle(dist4固定, 63通り)** | **10.5183** | **−0.12** |
| D | 最良単一地層(dist4) | 10.5296 | −0.11 |
| D | 地層部分集合 oracle(greedy set上) | 6.7442 | −3.90 |
| F | 地層別に別制御点セット(per-form合成) | 6.1712 | −4.47 |
| — | Joint(全評価config×63 form部分集合) | 6.1797 | −4.46 |
| — | **Joint+F(+flat)** | **6.1534(6.1521)** | **−4.49** |

図: [fig_ladder.png](fig_ladder.png) / [fig_choices.png](fig_choices.png) / [fig_perwell.png](fig_perwell.png)、
全数値 [summary.txt](summary.txt)、per-well [exp188_well.csv](exp188_well.csv)、
全評価config(13.5万行) exp188_records.parquet。

## 主要な発見

### 1. 支配軸は「どの井を選ぶか」(B)。K数(A)でも部分(C)でも地層(D)でもない
- B単独 6.75 は、A(9.19)・C on dist4(8.31)・D(10.52)を大差で下回る。**最良単一井だけで 7.60** =
  「正しい1本」を知っていれば現行の距離4本より3ft良い。greedy選択本数の分布も **1本が327/773井で最頻**
  (median 1-2本)。exp029の「K=4最適」は「距離順prefixの中では」の話であり、**自由選択の空間では
  少数精鋭が圧倒的**。
- C・D軸の見かけの利得の大半はB軸の混入/選択自由度: parts(C)は greedy set 上では −0.26 しか足さず
  (6.75→6.49)、D on greedy は −0.009(6.75→6.74)。F(地層別に別セット)も Joint に対し −0.026 のみ。

### 2. 地層選択(D)は固定cloudの上では無力(−0.12、per-well median 0.007ft)
同じ制御点群から推定した6地層面はほぼ平行(dTVTが共通; [[exp116-tvt-egfdl-z-identity]])で、
knerr重みブレンドと大差ない。**「どの地層を推定するか」は動的化のレバーにならない**。
per-formに mask される情報は「どの井のcloudか」であって「どの地層か」ではない
(D on greedy 6.74 ≈ B 6.75 が直接証拠)。form別頻度は EGFDU(353)/ASTNL(269) が多く単一form最良は
EGFDU(297井) — 使うなら「EGFDU重視」程度の静的傾向のみ。

### 3. oracle が選ぶ井の所在 = 候補は近い、順位は距離順でない
- 選ばれた井の距離rank: **median 6、60%の井で全選択がrank<12内**、rank≥16(同group追加枠)は0.47%
  = [[exp117-group-aware-neighbor-selection-nogo]]の「group情報は冗長」を再確認。**探索候補は最近傍~12本で足りる**。
- しかし **greedy集合⊆top4 は 20.8%のみ、top4と全く交わらない井が38%、最近傍(rank0)を含む率32.7%**。
  size1勝者のrank median=7。= 「近さ」は必要条件だが、**その中の序列は距離と無相関**。
- 機序解釈: 井間disagreementの98%は共有nugget([[exp108-neighbor-set-ensemble-nogo]])だが、残る井固有
  offset(√c0≈8ft, [[exp029-variogram-nugget-sill]])が井選択で「たまたま合う井」を拾える。oracle は
  この offset 一致を truth で選んでいる = [[exp153-approximation-formula-ceiling]](offsetは空間pure-nugget・
  GR不可視で式回収不能)の壁そのもの。**B軸の−3.9ftの大半はこの「offset当てクイズ」であり、学習可能とは限らない**。

### 4. 利得はテール集中だが中間帯にも広い
- SSE削減の集中度: top5%井=37.5%、top10%=53.1%、top25%=77.4%。base十分位 D9 は 24.0→14.3(−9.7)。
- 一方 D4-D6(base 6-9ft)でも −2〜−4ft 改善し、699/773井が>0.5ft改善。ただしこの「広い」成分には
  **winner's curse(per-wellで~175config×63 form部分集合の最小を取る選択ノイズ)が乗っている**ことに注意。
  flatが最良の井は6/773のみ。corr(base, per-well利得)=0.77 = 壊れている井ほど直る。
- 使用部分variant(C)の勝者分布は md_q2/nf0.25/md_q4/md_h1… が拮抗して**支配的variantなし**
  = per-well 特異的(ノイズ収穫の疑い濃, 671/773井で改善するのに向きが揃わない)。

## 解釈と次への含意(動的選択の設計指針)

1. **動的化するなら「候補=最近傍~12本から井を選ぶ/重み付ける」一点に投資**。K数・部分・地層の動的化は
   ceiling が小さい(A: −1.45が上限、Cはgreedy上+0.26、Dは+0.01)。
2. ただし oracle −3.9ft の実現可能部分は不明で、先行は悲観的: 最適Kは学習不能ノイズ
   ([[exp029-variogram-nugget-sill]] exp029)、set選択の価値関数が壁([[exp127-beam-keep-easy-select-is-bottleneck]]
   /[[exp128-selection-capped-by-reference-blend-is-ceiling]]、PF文脈)。**leak-free に試すなら、
   pre-PS 区間での per-井 knerr(既にform重みに使っている量)を「井の選択/重み」に昇格させるのが最短の次手**
   (本expでは未実施・別expで)。
3. 6.15 という床は exp154 の線形床6.70・上位LB 5.6 と同オーダー = UK arm 単体でも「正しい近傍」を
   選べれば上位帯に届く情報は面データ内に存在する。壁は情報でなく選択関数(exp127と同じ構図)。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY -u EXP/exp188/oracle_uk.py --exact-check 5   # 双対解法 vs 元krige_uk 照合(~3e-11 ft)
$PY -u EXP/exp188/oracle_uk.py --procs 8         # 全773 oracle 探索(~9分) -> exp188_well.csv / _records.parquet
$PY -u EXP/exp188/analyze.py                     # ladder/choices/perwell 図 + summary.txt
```

- 軸: A=K-prefix{1,2,3,4,5,6,8,10,12,16,20,30} / B=greedy forward(候補: 距離top16∪同group最近傍4, ≤8本,
  1本目無条件・以降改善時のみ) / C=使用部分11変種(md半分2+四分位4+near_half+半径3+近傍割合2)を
  dist4/greedy set に適用+per-neighbor座標greedy(d4, {md_h1,md_h2,near_half}) / D=63 form部分集合
  (knerr重み・dampを部分集合内で再計算=ハーネス準拠, 全configで常時) / F=per-form最良configの合成。
- oracle は評価ゾーン真値で per-well 最小を選ぶ(=意図的リーク)。**honest CV ではない**。
  damp/anchor/drift cap/N_CAP/変数重み等ハーネス側は一切不変。

## 一行サマリ

UK近傍選択の per-well oracle は **10.64→6.15(−4.5ft)** と巨大だが、その実体はほぼ**「どの井を選ぶか」1軸**
(B単独6.75、単一井でも7.60)。地層選択は固定cloud上で無力(−0.12)、使用部分はgreedy上で+0.26のみ。
oracle井は距離rank<12に収まる(候補はコンパクト)が top4包含は37%のみ=距離順という序列が悪い。
ただしB軸利得の大半は井固有offset(pure-nugget)を truth で当てる成分を含み、学習可能性は別問題
(次手: pre-PS knerr による井選択/重みの leak-free 検証)。
