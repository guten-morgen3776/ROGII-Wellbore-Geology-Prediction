# exp024 — Universal Kriging 予測分散 σ²(x) の抽出と活用検証

土台: exp021 の offset-UK 予測器(honest 773 CV pooled = **10.864**, flat-persistence = **15.9099**)。
machinery は一切いじらず、UK のクリギング分散 σ²(x) を抽出して「予測器内部の手調整ヒューリスティックを
原理的な不確実性で置換できるか」を検証した。**結論: 分散の2用途はどちらも NO-GO。ただし副産物として
"persistence への大域 shrink" という分散非依存の実利得(CV −0.9, リーク非依存 ~−0.5)を発見。**

---

## Phase 1 — 算出可能性: **YES(1行追加)**

UK 連立系 `A·sol = rhs`(`sol=[λ;μ]`, `rhs=[g0;f0]`)の解から、バリオグラム形式の予測分散は
`σ²(x₀) = λ·g0 + μ·f0 = (sol*rhs).sum(0)`。sol/rhs は計算済みなので追加コスト ≈ 0、予測はビット一致。
σ は誤差を単調追跡する正しい信号(σ_wmean 分位 0→9 で RMSE 8.26→18.71)。

## Phase 2 — 活用法の検証(全773 honest CV, 集計健全性は flat=15.9099 で公式一致を検算)

ユーザの2用途(他モデルとのアンサンブルではなく、**予測器内部の手調整定数の置換**):
- **Idea1 (flat blend):** exp021 の `wgt = damp·exp(-dist/BLEND_L)`(手調整で「遠い/既知フィット悪→flat」)を
  「σ²(x) が大きいほど自動的に flat へ寄せる」式に置換。
- **Idea2 (formation weight):** 6地層合成の `wts = 1/(knerr+1)`(過去あたり具合のみ・点に依らずスカラ)を、
  「予測点での理論的不確かさ σ²_c(x)」も使う per-point 重みに拡張。

### Idea1 結果(形重み=base 固定)— 分散は **帰無対照(定数 shrink)に負ける**

| scheme | σ²使用 | 773 CV | Δ vs base | grpKfold hold-out Δ |
|---|---|---|---|---|
| `base`(exp021 `damp·exp(-dist/40000)`) | no | 10.864 | — | — |
| `none`(flat-blend 無し) | no | 10.986 | +0.12 | — |
| `var_only`(`exp(-σ²/τ)`) | **yes** | 10.283 | −0.58 | −0.59 |
| `std_log`(`1/(1+(σ/s0)^p)`) | **yes** | 10.127 | −0.74 | −0.74 |
| `const`(`w=0.73` 一定) | no | **9.943** | −0.92 | −0.91 |
| `dist_only`(`exp(-dist/11000)`) | no | **9.893** | −0.97 | −0.98 |
| `cdist`(`0.9·exp(-dist/16000)`) | no | **9.875** | −0.99 | −1.00 |

- **分散シグナルの正味価値 = +0.18ft(best const 9.943 vs best 分散 std_log 10.127)→ 定数 shrink に劣る。**
  分散スキームが一見効くのは「中庸の大域 shrink(w≈0.7-0.8)を偶然実装する」から。正味は有害。
- var_damp/calib_var/var_dist は τ→∞(ゲートoff)に最適化。adversarial に追加8形(within-well σ残差/zスコア/
  total-variance/misfit較正/dist交互作用)を honest fold 下で試しても全て dist shrink に支配 or 変数off。
- **根本原因: σ²(x) は点の位置と global variogram のみに依存し data 値に非依存** → corr(σ,dist)≈−0.01(有用な距離信号と直交)、
  corr(σ, flatが効く場所)=−0.06(逆向き)。σ で flat 退避先を切り出せない。

### Idea2 結果(flat=base 固定)— **≈0(NO-GO)**

全 per-point 変数重み(invvar / knerr×invvar / total-var ほか)が **−0.02ft**(grpKfold でも −0.02)、
trivial な大域 down-shrink 床と同値。**理由: σ は misfit を捉えない。** corr(σ_med, knerr) pearson +0.065 /
spearman +0.122 ≈ 0。地層合成で効くのは misfit(=knerr)で、σ はそこに情報を持たない。

## 副産物の本命 — persistence への大域 shrink(分散とは無関係の実利得)

検証の過程で、**exp021 の手調整 flat-blend が ~0.9ft の shrink ヘッドルームを取り残している**ことが判明:
`damp·exp(-dist/40000)` は実質 mean_w≈0.94(ほぼ off, none=10.986 と base=10.864 の差 −0.12 のみ回収)。
一方 offset-UK 予測を **各井の PS-anchor persistence へ ~27% 縮める**だけで CV −0.92ft。
理由は ensemble の分散低減(C3): pure-UK(c=1)=10.986 と pure-persistence(c=0)=15.910 の凸結合が
内点 c≈0.73 で 9.943 に底打ち。閉形式 w*=(B−C)/(A−2C+B)=0.727(RMSE 9.943, グリッド一致)。
UK 誤差分散の ~66% は井単位の系統バイアス(datum/anchor オフセット)で、各井の anchor へ縮めると消える(回帰平均)。
**"UK は全 σ 帯で flat に勝つ" と矛盾しない**(per-bin 優劣と pooled 共分散は別物)。

### リーク制御分解(nnd = 最近接オフセット井距離で層別)— ★重要

| nnd≥(ft) | wells | base | const | **Δconst** |
|---|---|---|---|---|
| 0 | 773 | 10.86 | 9.94 | **−0.92** |
| 500 | 359 | 11.99 | 11.46 | **−0.53** |
| 1000 | 135 | 14.99 | 14.55 | −0.45 |
| 2000 | 44 | 14.21 | 15.76 | **+1.55(反転)** |

- **shrink 利得は nnd↑ で縮小し、最孤立井(44)では反転して有害。** リーク非依存の正直な利得は
  exp021 と同じ leak-control(500ft内オフセット無し=359井)で **~−0.5ft**(headline −0.9 の約半分)。
  残り ~−0.4 は近接オフセットの存在に相関(proximity/leak寄り)。
- 反転の含意: 大域 w=0.73 は孤立井には **UK 寄りすぎ**。孤立井ほど persistence を厚く(w 小)したい。
  → LB(test=より難しい/孤立寄り)では **w を CV 最適より下げる(persistence 多め)** のが安全。
- 注: ある検証 subagent は「leak-control で利得が −1.59 に拡大」と報告したが、**本体の忠実再現では再現せず**
  (359 井数は exp021 文書と一致=nnd定義は正しい)。本 README は実測 −0.53 を採る。

### 頑健性(name-hash と typewell-group の両 5-fold)

両 fold で const/dist/cdist は hold-out Δ −0.9〜−1.0、分散シグナルは −0.6〜−0.7(常に shrink に劣る)、
Idea2 は −0.02。**結論は fold 定義に不変。** ただし const/dist/cdist 間の差(−0.92/−0.97/−0.99)は
well-bootstrap CI がゼロを跨ぐ(subagent 実測)→ **実質同値**。"dist が最良" とは言えない。

## 結論と次手

1. **算出可: 1行。σ は正しい不確実性信号(誤差を単調追跡)。**
2. **Idea1(分散→flat blend): NO-GO。** 定数 shrink に正味 +0.18ft 劣る。σ⊥dist・σ⊥knerr で逆向き。再挑戦不要。
3. **Idea2(分散→形重み): NO-GO。** ≈−0.02ft。σ は misfit を捉えない。再挑戦不要。
4. **副産物(分散非依存): persistence への大域 shrink は実利得。** CV −0.92(リーク非依存 ~−0.5)。
   exp021 の `damp·exp(-dist/L)` は shrink を取り残している。次手:
   - exp021 submit に `dist_only`(L≈8000-11000)or `const`(w≈0.65-0.70, CV最適0.73より保守的)を適用し **LB 実測**
     (現状 exp021 LB=12.20; CV≫LB 楽観のため magnitude は要確認)。w=0.70/0.65 の2本でブラケット推奨。
   - σ²(x) を活かす唯一の未否定路は本予測器の **外**(σ で UK→PF/KNN/cloud-plane を steer; seed_std が PF→KNN を
     steer した [[rogii-exp018-three-way]] [[rogii-exp019-stack]] と同型)。ユーザ意図(他モデル不使用)の外なので保留。

---

## 解説 — cdist 施策の中身と「なぜ効くか」の考察

### 予測の作り(分解)
1点ごとに予測は `予測TVT = anchor + drift` と書ける。
- **anchor** = PS点で既知の最後の `TVT_input`。これを横引きしたのが **flat(persistence)** = 強いベースライン(地層に沿い TVT ほぼ一定)。
- **drift** = 近傍井の地層面を UK で復元し坑井方向の TVT 変化を予測した**補正項**(anchor からのズレ)。

最終ブレンドは `最終 = wgt·(anchor+drift) + (1-wgt)·anchor = anchor + wgt·drift` と整理でき、
**`wgt` は「クリギングが出した drift 補正を何%採用するか」** という係数そのもの。

### cdist 施策の正体 = 「ドリフトを縮める」
`cdist` は `wgt = 0.9·exp(-dist/16000)` = **drift 補正を 100% ではなく ~73%(平均)だけ採用**(遠ざかるほどさらに減らす)。
実測したドリフト倍率 vs 773CV(diag.npz):

| drift を何倍採用 | RMSE |
|---|---|
| ×1.0(exp021 実質これ) | 10.99 |
| ×0.9 | 10.38 |
| ×0.8 | 10.02 |
| **×0.73(最適)** | **9.94** |
| ×0.5 | 10.67 |
| ×0.0(=flat) | 15.91 |

きれいな U 字で、**ドリフトを ~3割削った所が底**。一言で言えば exp024 の施策は
「**クリギングの地質補正を信じすぎていたので 2〜3割割り引いた**」だけ。

### なぜ効くか(誤差内訳の実測に基づく考察)
1. **drift は系統的に「効かせすぎ」。** 0.73倍が最良 → UK 外挿は変化量を過大評価(1次トレンドの坑井方向外挿が発散、近傍井が局所地質を完全代表しない)。「方向は合うが振幅がノイジー」→ 縮小推定が勝つ。
2. **UK 誤差の 66.4% は井ごとの一定オフセット**(実測; 残り 33.6% が井内ばらつき、|井バイアス|中央値≈4.5ft)。各井の自分の anchor(PS点で正しい)へ縮めるとこの一定ズレが相殺される=**回帰平均**。shrink が大きく効く主因。
3. **persistence は強く leak-free な錨。** TVT はほぼ一定で anchor 横引きが元々近い。UK 補正は小さな上乗せで外すと危険、縮める先は安全側 → 部分採用が低リスク。
4. **「UK は全 σ 帯で flat に勝つのに混ぜると改善」の正体** = corr(UK誤差, flat誤差)=**+0.232**(弱い)。誤差の出方が違う2推定器の凸結合は分散低減(=アンサンブル)。per-bin 優劣と pooled 共分散は別物で非矛盾。最適 73%UK+27%flat は内点。
5. **手調整 `damp`・`BLEND_L=40000` は空回り**(実効 wgt≈0.94=ほぼ縮めず)。過剰な作り込みより素直/定数の shrink が良い、という教訓。

### より大きな含意
- **「分散」は本件の本質でなかった。** 誤差の正体は井ごと系統バイアス(②)で、σ²(幾何的不確かさ)はそれを見られない。だから σ² は効かず一律縮小が効いた。「不確かさの形」より「補正全体を割り引く」が正解だった。
- **CV は楽観なので割引く。** −0.99 は spatial CV。リーク制御で 359井 −0.5、最孤立井で反転 → LB は **C 下げ(persistence 厚め 0.65–0.70)が安全**。
- **この種の shrink は本来 stack が自前で学習する。** PF/KNN を混ぜる本番 stack([[rogii-exp019-stack]] CV9.50)に offset-UK を材料投入するなら最適ブレンドはスタッカーが学ぶので部分冗長。**単体提出を安く底上げする手**という位置づけ(単体では SOTA 9.5 に未達)。

## ファイル
- `exp024_uk_variance.py` — Phase1 + part1(collect/analyze/gate)。diag.npz 生成。
- `exp024_schemes.py` — part2 本体。全スキーム(Idea1/Idea2 + 対照 + リーク分解 + 両fold)を1パスで評価。
  `EXP/exp008/.venv/bin/python EXP/exp024/exp024_schemes.py --procs 9`(~25s)。
- `exp024_submit_cdist.py` — **提出用**。exp021 の machinery 据え置きで最終ブレンドだけ cdist(SHRINK_C=0.9, SHRINK_L=16000)に置換。
  `--mode cv --procs 9` で **773CV=9.8752 を再現**、`--mode submit` で submission.csv 生成。`partA_variogram.json` を同梱し自己完結。
- `partA_variogram.json` — exp021 のバリオグラム(9.875 厳密再現のため同梱)。
- `diag.npz` — 全773評価点の診断量(true/pred_dc/anchor/dist/kvar_×3/well 等)。
- 検証: adversarial workflow(leakage監査/帰属skeptic/ensemble-LB/completeness)で C1/C2/C3 を独立確認済。
