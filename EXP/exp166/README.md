# exp166 — PF 亜種それぞれの「得意不得意」を exp160 高速版 base で paired 検証

> 注: ユーザ依頼は当初 exp165 だったが、exp165 には既に別の完了済み実験
> (exp164 続き「selector-PF 腕を proper-signal で改善できるか」=NO-GO)が入っていたため、
> 上書きを避けて exp166 に配置した。最終目標(=亜種をうまく組み合わせる)に向けた **第一段:
> 各手法がどの井で効き/効かないかを揃った base で測る**。組み合わせ(blend/oracle/routing)はここでは扱わない。

## 施策(ユーザ依頼)

PF の亜種を **うまく組み合わせたい**。その前段として、まず各亜種が **どの程度 得意不得意が違うか** を
検証する。[[exp160]] 高速化で base のスコアが変わっているので、**全亜種を exp160 base に揃えて paired 再実装**
(同一 seed 集合、同一 grid、同一前処理)し、seed 交絡なしで比較する。

### 対象 = base に対して「1 軸だけ」変える 4 つの PF 亜種(+ 参照 beam/pers/selector)

| arm | 変える軸 | 内容 | 原典(旧 PCG base 11.08 上) |
|---|---|---|---|
| **base** | — | gaussian 尤度・gauss-momentum 提案・型井参照・spread2・scale5 | exp160 numba_grid = **10.7248** |
| **t8** | 尤度 kernel | Student-t `(1+d²/8)^(-4.5)`(誤modeへの過信collapse抑制) | [[exp159]] 10.73(−0.36)・**LB転移確認** |
| **combined** | 尤度 参照 | exp132 ramp `eg=w·GR_build+(1-w)·GR_tw`, w=clip(1−d/2400) | [[exp132]] 10.78(−0.49)・LB微悪・thin-tail |
| **kde** | 提案分布 | exp149 kde_heavy(データ学習 heavy-tail dip innovation, fold-excluded bank) | [[exp149]] 10.63(−0.45)・thin-tail・LB未測 |
| **selector** | 事後 結合 | exp023 selector(base PF を scale-routing + beam-mix + persistence-hold) | [[exp163]] 10.29(本質=ブレンド) |
| beam | (参考) | exp023 14-config beam ensemble(GR 追従の独立経路) | — |
| pers | (床) | flat persistence(last_tvt) | 15.9099 |

ユーザ補足を反映: t8=LB転移確認 / combined=LB微悪だが CV 改善は本物(NO-GO 決めつけ禁止)/
selector の本質は PF 単体でなく他とのブレンド / kde_heavy は thin-tail で NO-GO とされるが LB 未計測。

## なぜ全部 exp160 base で測り直すか

exp160 numba_grid base = **10.7248**(scale5/128seed/SeedSeq(12345))で、正準 PCG 版(vec=11.08)より
**0.35 良い**(grid 補間 + numba-MT の seed draw 差 = seed realization variance ±0.2-0.35, [[exp160]]/[[exp023]])。
よって原典 CV(別 base・別 RNG)はそのまま比較できない。**同一 base・同一 seed(paired)** で測れば
亜種間差が seed 交絡なしで出る。原典 t8 −0.36 等は「base が 11.08 で発散余地が大きい時」の値で、
base が既に 10.72 の上での余地は別物になりうる(本 exp で実測)。

## 設計(効率と厳密さ)

- **統一エンジン** [pf_engine.py](pf_engine.py): exp160 pf_numba を内包し 3 軸(kernel/参照/提案)をフラグ切替。
  base パス(全既定)は exp160 と **RNG draw 順まで一致**。4 亜種は同一 seed 配列で paired。
- selector は base PF の scale{3,5,8,12} 事後 combine + beam + persistence で組む(spread=2.0 で他 arm と paired)。
- **per-well 残差を保存**([run_variants.py](run_variants.py)): `Gram[7,7]=Σ_pts r_a·r_b` と `sumerr[7]`。
  得意不得意の判定(arm別 pooled / between-within / 層別 / thin-tail / 改善の重なり)が 1 つの csv から出る
  (Gram 対角=arm別per-well SSE, 非対角は将来の組み合わせ用に保持のみ)。

## 検証(parity, [verify.py](verify.py) → [verify.log](verify.log))★全合格

| check | 結果 |
|---|---|
| (A) numba base vs exp160 pf_numba(同一コード・同一 seed) | max\|diff\| **1.3e-11**(= bit, numba 並列 reduction の FP のみ) |
| (B) numba base vs numpy-twin(legacy MT・同一 RNG 順) | seed0 **4.4e-11** / combine **3.3e-11** / pooled 完全一致 |
| (C) numba {t8/combined/kde} vs numpy-twin | 全て **~1e-11**・pooled 完全一致 → 変種 3 軸が twin と数式一致 |
| (E) persistence pooled(全 773) | **15.9099**(= exp001 公式)→ 集計が公式 773 CV と同一 |

→ 各 arm は exp160 base に対し **意図した 1 軸だけ** を正しく変える実装。numpy ツイン
([pf_twin.py](pf_twin.py))が numba を 1e-11 で再現 = 可読 numpy 側で数式照合済。

## 結果(honest 773 CV, 128 seed, 全て exp160 base・paired)★確定

集計健全性: persistence=**15.9099**(exp001 公式と完全一致)/ base=**10.7248**(exp160 と完全一致)。

### 各手法サマリ([fig_strengths.png](fig_strengths.png) 左)

| arm | pooled | between | within | medWell | worst5% | %改善vs base | vs base |
|---|---|---|---|---|---|---|---|
| **base** | 10.7248 | 8.124 | 7.001 | 5.594 | 20.49 | — | — |
| **t8** | 10.6324 | 8.074 | 6.918 | 5.495 | 20.71 | **57.7%** | −0.092 |
| **combined** | **10.5195** | 7.892 | 6.955 | 5.517 | 20.91 | 49.4% | **−0.205** |
| **kde** | 10.6930 | 8.090 | 6.992 | 5.591 | 22.15 | 52.7% | −0.032 |
| beam | 15.6972 | 12.85 | 9.01 | 10.11 | 28.39 | 24.8% | +4.97 |
| pers | 15.9099 | 13.10 | 9.04 | 10.67 | 29.01 | 23.9% | +5.19 |
| **selector** | **10.1683** | 7.764 | 6.566 | 5.837 | 19.40 | 52.3% | **−0.557** |

### ★最重要: exp160 base 上では亜種の利得が原典から **大幅縮小**

| arm | 原典 CV(旧 PCG base 11.08) | **exp160 base(10.72)上** |
|---|---|---|
| t8 | −0.36 | **−0.092** |
| combined | −0.49 | **−0.205** |
| kde | −0.45 | **−0.032(ほぼ消滅)** |

理由: 旧 base(11.08)→exp160 base(10.72)の改善 **0.35 はほぼ発散井テールの削減**で、亜種の利得も
**発散井救済**(thin-tail)が主体。base が既にテールを削った分、各亜種の **救済余地が縮んだ**。
特に kde は救済 100% 依存ゆえ **ほぼゼロに**。combined だけは比較的残る(−0.205)。

### 得意不得意①: base 難易度層別([fig_strengths.png](fig_strengths.png) 右)

| 層(base RMSE) | 井数 | 点% | base | t8 | combined | kde | selector |
|---|---|---|---|---|---|---|---|
| 易 <8 | 527 | 68% | 4.79 | +0.05 | +0.13 | **+1.10** | +0.46 |
| 8-12 | 117 | 16% | 9.81 | ≈0 | +0.10 | +0.75 | −0.52 |
| 12-18 | 75 | 9% | 14.97 | −0.18 | −0.05 | +0.07 | **−1.51** |
| 18-30 | 40 | 5% | 23.32 | −0.46 | ≈0 | **−2.64** | −2.60 |
| 発散 >30 | 14 | 2% | 42.06 | −0.41 | **−3.35** | **−3.24** | −1.96 |

→ **全亜種が易井(68%)を悪化させ、難・発散井で取り返す**(典型 thin-tail)。kde は易井税が最大(+1.10)。
combined/kde は発散井で −3ft 級。selector だけは 8ft 超の井で広く効く(易井税は中程度)。

### 得意不得意③: 転移キャラクタ(thin-tail screen, vs base)

| arm | pooledΔ | %改善 | **excl発散(>30)Δ** | 読み |
|---|---|---|---|---|
| t8 | −0.092 | **57.7%** | **−0.074(残る)** | 最も broad・易井税最小([[exp159]] LB転移確認と整合) |
| combined | −0.205 | 49.4% | **+0.057(消滅)** | 利得 100% 発散井依存=thin-tail([[exp132]]) |
| kde | −0.032 | 52.7% | **+0.251(反転)** | 純 thin-tail・易井で悪化([[exp149]]) |
| selector | −0.557 | 52.3% | **−0.490(残る)** | 最も broad(persistence-hold で bulk 縮小+beam で発散井) |

### 得意不得意④: 改善は **別々の井** で起きる(per-well dSSE-vs-base 相関)

|  | t8 | combined | kde | selector |
|---|---|---|---|---|
| t8 | 1.00 | **0.04** | 0.29 | −0.04 |
| combined | 0.04 | 1.00 | 0.09 | 0.41 |
| kde | 0.29 | 0.09 | 1.00 | 0.12 |
| selector | −0.04 | 0.41 | 0.12 | 1.00 |

→ **t8 ⟂ combined(0.04)・combined ⟂ kde(0.09)・t8 ⟂ selector(−0.04)= ほぼ直交**。
亜種は **異なる井で効く**(得意分野が本当に違う)。改善井 Jaccard も 0.34-0.41 と低い。
= 「組み合わせれば両端を上回りうる」素地は実在(ただし組み合わせ自体は本 exp の範囲外)。

## 結論(得意不得意のまとめ)

1. **t8** = 最も穏当で broad。易井税ほぼ無し、中〜難井を薄く改善(%改善 57.7% 最大・excl発散でも残る)。
   exp160 base 上の利得は小さい(−0.092)が **最も LB 転移しやすいキャラクタ**(exp159 LB 確認と整合)。
2. **combined** = pooled 最良(−0.205)だが **発散井救済 100%**(易井中立〜微悪・excl発散で消滅)。
   build 参照がヒール近傍の divergence guard として働く([[exp132]])。code2(s12 井)でも −1.2。
3. **kde** = exp160 base 上では **ほぼ無利得(−0.032)**。発散井で −3ft 級だが易井を +1.1 悪化させる純 thin-tail。
   base がテールを削った今、救済余地が枯渇=「CV で効いた」のは旧 base の発散余地が大きかった分。
4. **selector** = 単独最強(−0.557)で **最も broad**(persistence-hold で全 bulk 縮小 + beam で発散井)。
   ただし本質は PF 単体でなく persistence/beam との **事後ブレンド**(ユーザ指摘通り)。
5. **共通構造**: どの亜種も「易井(点の 68%)を悪化させ、難・発散井(点の 7%)で取り返す」thin-tail。
   かつ亜種間は **ほぼ直交**(別々の井で効く)→ 得意分野は確かに異なる。

図: [fig_strengths.png](fig_strengths.png)(pooled + 難易度層別) / [fig_profile.png](fig_profile.png)(per-well 分布 + 改善相関)。
結果: [per_well.csv](per_well.csv)(per-well Gram+sumerr) / [report.txt](report.txt)。

## 提出ノートブック(LB 実測用, exp160 高速版 base)★

どの手法も exp160 base 上では LB 未計測だったので、4 変種の提出 NB を生成([build_submissions.py](build_submissions.py))。
**全て exp166 で検証した同一 numba_grid エンジン**(spread2・128seed・scale5)を共有し、deploy は exp011/exp160 と同一
(可視井=物理モデル / 隠し井=PF変種)。**自己完結**(コンペデータのみ・外部 attach 不要)・CPU・出力 `submission.csv`。

| NB | 変える軸 | honest CV(exp160 base) | 自己完結の作り |
|---|---|---|---|
| [submission_t8_nb.ipynb](submission_t8_nb.ipynb) | 尤度 kernel = Student-t(ν8) | 10.632(−0.092) | エンジンのみ |
| [submission_combined_nb.ipynb](submission_combined_nb.ipynb) | 参照 = ramp 自ビルド×型井 | 10.520(−0.205) | 各井の自ファイルから ramp 構築 |
| [submission_kde_nb.ipynb](submission_kde_nb.ipynb) | 提案 = heavy-tail KDE | 10.693(−0.032) | global bank を train から**インライン再構築**(exp149 と一致: innov_std0.00273/rate[−0.0956,0.1056]) |
| [submission_selector_nb.ipynb](submission_selector_nb.ipynb) | 事後結合(scale-route+beam+hold) | 10.168(−0.557) | beam/selector を inline(exp023) |

- **smoke 検証済**(ローカル sample test, FORCE_HIDDEN): 4 本とも **14151 行・NaN/inf 無し**・numba_grid 動作。
- 各 NB cell0 にアタッチ表(コンペデータのみ必須・外部不要)。numba 不可時は numpy フォールバック(同一数式)。
- 本番は `FORCE_HIDDEN=False`・`N_SEEDS=128`(可視井=物理 / 隠し井=PF)。Kaggle 4 コアでも 9hr 余裕。

## ファイル
- `pf_engine.py` … 統一 numba_grid PF(base は exp160 とビット一致)/ `pf_twin.py` … numpy ツイン(parity)
- `build_submissions.py` … 提出 NB 4 本生成 / `smoke_nb.py` … 提出 NB の end-to-end smoke
- `run_variants.py` … memsafe streaming driver(per-well Gram[7,7]+sumerr → `per_well.csv`)
- `verify.py` … parity 検証 / `analyze.py` … 得意不得意の特徴づけ + 作図
