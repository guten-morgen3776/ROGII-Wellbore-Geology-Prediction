# exp190 — 「ターゲット水平区間との平行度」による近傍選択の精度調査

> 依頼(ユーザ): fig_section を見ると水平区間でターゲット井と参照井が概ね平行。post-PS でも X,Y,Z は
> 事前にわかる(TVT のみ未知)ので、**ターゲットの水平区間とどれくらい平行か**という軸で近傍選択の精度を
> 調査してほしい。

## 背景と仮説

- post-PS の幾何(MD,X,Y,Z,GR)は既知、未知は TVT のみ。よって「ターゲット評価ゾーンの 3D 方向」と
  「参照井水平区間の 3D 方向」の**平行度は完全に leak-free** に計算できる(exp189 では未使用の新軸)。
- 仮説: 平行 = 同じ地層を同じ角度で貫入 → formation surface のサンプルがターゲット評価ゾーンの
  (X,Y) をよく被覆/整合 → UK 面推定が正確・offset が転移。特に **dip(Z勾配)の一致**が効くはず
  (TVT ≈ EGFDL − Z + C [[exp116]])。
- 判断軸: exp189 と同じ per-well Spearman ρ(信号→真の arm 品質)と選択 pooled RMSE。
  基準線: 距離 ρ=0.258 / knerr ρ=0.20 / oracle 単一 o12=8.08 / base(dist4)=10.6414。
  ※ exp029 の「被覆≠精度(corr +0.09)」との異同も確認(平行度は被覆とは別定義)。

## 設計

- 平行度メトリクス(well=target の評価ゾーン方向 vs cand=reference の水平区間方向, incl≥85):
  - `par3d` = |û_ev · û_hz|(3D 方向コサイン, 向き無視)
  - `parxy` = |û_ev,xy · û_hz,xy|(水平方位コサイン)
  - `dipdiff` = |dip_ev − dip_hz|(Z勾配 = dZ/水平 の差)
  - 局所版 `par_loc` = 評価ゾーン各点で最近参照点の局所接線との平行度平均
- Phase A(既存ラベル再利用, UK再計算なし): exp189_arm_feats.csv の arm_rmse(per (well,cand) 単独UK)と
  平行度の per-well ρ。距離・knerr と比較。単一選択/重み付けの pooled(exp189_arms.npz の arm final)。
- Phase B(有望なら): 平行度 top-m → pooled UK 再計算、距離+平行度の学習型(typewell-group OOF)、
  平行度を UK hetero-nugget 重みに。

## 結果 — 平行度は距離を超えない(par3d は距離の言い換え)

実装: [parallelism.py](parallelism.py)(Phase A: ρ診断) / [compute_selection.py](compute_selection.py)
(Phase B: UK再計算, 全773で1.6分) / [analyze.py](analyze.py) / 図 [fig_parallelism.png](fig_parallelism.png)。
検算: base dist_top4=**10.6414** 厳密再現。

### TL;DR

**ユーザの観察は正しい(平行な井≒良い井)。だがそれは距離が既に捉えている。** par3d(3D方向コサイン)の
ランク力 ρ=**0.301** は距離 0.287 を僅かに上回るが、**par3d と距離は per-well ρ=−0.52 相関**(近い井ほど平行)、
そして **par3d を距離で回帰した残差(距離から独立な平行成分)の ρ=0.056 ≈ 0**。= par3d の信号は
**ほぼ全て距離のエンコード**で、独立情報はほぼゼロ。複数本 pooling(UK)で par3d 選択は全て base 悪化、
距離独立成分(parresid)は最悪(+3.47)。

### Phase A: ρ 診断(per-well Spearman, 信号→真のarm品質)

| 信号 | ρ median | argmin一致率 | 単一選択 pooled |
|---|---|---|---|
| **par3d(3D方向)** | **0.301** | 0.157 | 13.50 |
| 距離 | 0.287 | 0.239 | 13.76 |
| parxy(方位) | 0.273 | 0.153 | 14.20 |
| knerr | 0.252 | 0.124 | 18.59 |
| par_loc(局所接線) | 0.210 | 0.125 | 15.32 |
| dipdiff(Z勾配差) | 0.168 | 0.128 | 16.52 |
| **par3d 残差(距離除去後)** | **0.056** | — | — |

- par3d は ρ で距離を僅かに上回るが argmin一致率は距離(0.239)に劣る。**独立成分 ρ0.056** が本質。
- dip(Z勾配)一致は弱い(0.168) = 仮説「dip一致が効く」は不発。方位も距離未満。

### Phase B: 選択の UK 再計算(全773 pooled, base=10.6414)

| 手法 | pooled | Δ base | bootstrap判定 |
|---|---|---|---|
| oracle井選択(exp188 参照) | 6.75 | −3.89 | — |
| **base = 距離 top4** | **10.6414** | 0 | — |
| dist4 + par追加1本(augment) | 10.7487 | +0.11 | 有意差なし |
| wpar hetero-nugget(α=1) | 10.8739 | +0.23 | 悪化 |
| dist×par 混合ランク | 10.8782 | +0.24 | 悪化 |
| par3d top4 | 11.3317 | +0.69 | 悪化 |
| **par残差 top4(距離独立成分)** | **14.1087** | +3.47 | 悪化(最悪) |

- **par3d 単独選択で base を超えるものは無い**。距離を主にして par を弱く足す(augment)だけが中立。
- **距離独立の平行成分で選ぶと壊滅**(14.11)= par3d の「距離を超える 0.014」はノイズ収穫だった。

### 図([fig_parallelism.png](fig_parallelism.png))

左=ρ比較(par3d≈距離, 残差0.056)/中=par3d vs 距離散布(近い井ほど平行=冗長, ρ−0.52)/
右=選択ladder(全て base 以上)。

## 結論

- **平行度は近傍選択の独立レバーにならない**。fig_section の「ターゲットと参照井が平行」は本物だが、
  **平行な井は既に近い井**であり、距離選択(base)が同じ情報を先取りしている。距離から独立な平行成分は
  真の arm 品質と無相関(ρ0.056)で、選択に使うと有害。
- ユーザ仮説「post-PS 幾何(既知)の平行度で選ぶ」は leak-free に測れる点で正しいアプローチだったが、
  結果は [[exp189-leakfree-selection-zero-recovery]] を補強: 「どの井が正しいか」は幾何(距離/平行/dip)に
  写らず、post-PS の**井固有 offset**([[exp029-variogram-nugget-sill]] pure-nugget)にのみ宿る。
  幾何軸(距離・平行度・被覆[[exp029]])はどれも同じ弱い信号の言い換え。
- dip(Z勾配)一致が最も期待されたが ρ0.168 で最弱。TVT≈EGFDL−Z+C の Z 側の傾きが揃っても、
  offset(切片 C)の一致は別物、という [[exp116]]/[[exp153]] と整合。

## 追加調査(ユーザ質問): 失敗パターンの分解(Q1)と 使い方=全体/一部(Q2)

### Q1 — 失敗は「高平行なのに外す(A)」か「そこそこ平行を無理やり選ぶ(B)」か → **A が支配(91.5%)**

[failure_decomp.py](failure_decomp.py)(既存データのみ)/図 [fig_failure_decomp.png](fig_failure_decomp.png)。
par_top4 が base に負ける超過SSE(=Σ(par²−base²)·n_ev, 負け井373/773)を、採用4井の最小平行度で層別:

| 群 | 定義 | 井数 | 超過SSE寄与 |
|---|---|---|---|
| **A** | 採用4井が全て高平行(minpar>0.98)なのに負け | 355 | **91.5%** |
| 中間 | 0.95<minpar≤0.98 | 11 | 1.6% |
| B | 採用に中平行(minpar≤0.95)混入=無理やり | 7 | 6.9% |

- **答: A(めっちゃ平行なのに外す)が圧倒的支配**。機序=**候補井の大多数が既に高平行**
  (par3d>0.98 が 7869/9276 ペア=85%)。同フィールドの水平井は皆ラテラルを地質dip方向へ掘るので
  「みんな平行」。平行度が井を区別せず、平行度top4を選んでも全部高平行、その中で offset が合わない井を掴む。
- 裏付け: 高平行(>0.98)井でも arm_norm 中央0.25・**「悪いarm」率28.6%**(平行でも3割は外す)。
  最高平行井が最近傍井に arm で勝つ率**27%**(=73%は最近傍の方が良い)、regret 中央2.80ft。
- B(そこそこ平行を無理やり)は 7井・6.9% のみ = そもそも候補が皆平行で「中平行を掴む」状況が稀。

### Q2 — 使い方: 参照井「全体」か「平行区間だけ切り出し」か → **切る区間が無く中立**

[partial_parallel.py](partial_parallel.py)(全773, 1.3分)/図 [fig_partial.png](fig_partial.png)。
各参照井の点ごと局所接線 vs 評価ゾーン方向のコサイン>thr の点だけ制御点に(不足時全体 fallback)。
検算: dist4_full=**10.6414** 厳密再現。

| 手法 | pooled | Δ base | bootstrap |
|---|---|---|---|
| **base = 距離top4 全体** | **10.6414** | 0 | — |
| 距離top4 → 平行区間 thr0.7 | 10.6114 | −0.030 | 有意差なし[−0.06,+0.04] |
| 距離top4 → 平行区間 thr0.9 | 10.6301 | −0.011 | 有意差なし |
| 距離top4 → 平行区間 thr0.99 | 10.7643 | +0.12 | 有意差なし(切りすぎ) |
| 平行度top4 → 平行区間(全thr) | 11.32〜11.34 | +0.68〜0.70 | 悪化(=Q1のpar選択) |

- **答: 一部切り出しは全体参照と実質同じ(中立)**。理由=**thr0.9 での平均採用率96.1%**=ラテラルは
  全長ほぼ平行で「切る区間がほとんど無い」。全体≒平行区間なので使い方の差が出ない。
- 最良(thr0.7で −0.03)は bootstrap で有意でない(exp188 の part 系ノイズ規模と同じ)。thr を上げて
  強く切ると悪化(制御点が減る)。**「平行な一部だけ使う」は情報を捨てるだけで得しない**。

## 結論(Q1/Q2 統合)

- **失敗は A(高平行でも外す)が支配的**。根本原因は「候補井が皆平行」で平行度が井を区別しないこと
  (Phase B で par3d が距離を独立に超えなかったのと同じ現象を per-well で確認)。
- **使い方(全体 vs 一部)も差が無い**。ラテラルは全長平行だから「平行区間だけ切る」に切る対象が無い。
- 両質問とも、平行度が offset(井固有 pure-nugget)を予測しないという [[exp189-leakfree-selection-zero-recovery]]
  /本 exp Phase A-B の結論に帰着する。平行は必要条件(皆満たす)だが十分条件でない。

## 再現

```bash
PY=EXP/exp008/.venv/bin/python
$PY -u EXP/exp190/parallelism.py            # Phase A: ρ診断 -> exp190_parallelism.csv
$PY -u EXP/exp190/compute_selection.py --procs 8   # Phase B: UK再計算(1.6分) -> exp190_selection.csv
$PY -u EXP/exp190/analyze.py                # 図 fig_parallelism.png
$PY -u EXP/exp190/failure_decomp.py         # Q1: 失敗分解 -> fig_failure_decomp.png
$PY -u EXP/exp190/partial_parallel.py --procs 8    # Q2: 全体/一部切り出し(1.3分) -> exp190_partial.csv
$PY -u EXP/exp190/analyze_partial.py        # 図 fig_partial.png
```

## 一行サマリ

「ターゲット水平区間との平行度」で近傍選択を全773調査。par3d の ρ0.301 は距離0.287を僅かに上回るが、
**par3d は距離と−0.52相関=近い井ほど平行で、距離独立の平行成分は ρ0.056≈無情報**。UK 再計算でも par3d 選択は
全て base(10.6414)悪化(距離独立成分は+3.47で最悪)。平行度は距離の言い換えで独立レバーにならず、
[[exp189-leakfree-selection-zero-recovery]](幾何は井固有offsetを予測しない)を補強。

