# exp201 — process-noise-scale 違いの 2 構成 PF 凸ブレンド

## 動機

`writeups/wiggle_is_free_writeup.md`(別チーム Malyshev Danil の研究ノート)の**最初の
transferable gain** が「decorrelated PF ensemble」だった:

> Blend the base PF with a stiffer configuration (**lower process noise**) at **0.65/0.35**.
> The two make independent errors, so averaging cancels variance. → 7.230 → 7.096
> (below the seed-noise floor 7.168).

彼らの主張は「新規モデリングでなく**分散削減**で伸びた」。核心は base PF と process noise を
下げた stiff PF が**独立な誤差**を出すので平均で分散が相殺される、という点。

我々は PF 亜種のブレンドを [[exp093]](2-arm blend 天井 8.257)・[[exp099]](pf_ens 3本目で
8.258→8.202)・[[exp184]](Student-t/combined/KDE は全て base とビット一致の忠実移植だが
thin-tail)で試してきたが、**「process noise スケールだけを変えた素朴な 2 構成ブレンド」**という
最も単純な軸は明示的に測っていなかった。exp184 で否定したのは尤度モデル/事前分布を変えた
PF 単体の質であり、この単純な硬さ違いブレンドは独立に検証していない。→ 本 exp で検証。

## 手法(exp160 numba_grid を土台)

- **base = exp160 正準 PF**: `MOM=0.998, VN=0.002, PN=0.005, RP=0.1, RR=0.001, RESAMP=0.5`,
  128 seed / 500 粒子 / scale=5 / grid=True。full773 honest CV = **10.7248**(アンカー)。
- **stiff 相手 = 「process noise スケール」を単一係数 `pn_mult<1` で一律縮小**:
  遷移雑音 `VN, PN` とリサンプル・ラフニング `RP, RR` の 4 つに `pn_mult` を掛ける。
  - init spread(2.0, 0.01)・momentum(MOM)・resample 閾値(RESAMP)は**雑音スケールでないので不変**。
  - `pn_mult=1.0` で base と **bit 一致**(RNG 呼び出し順・回数不変。数井で max|diff|=0 確認済)。
- **seed は base/stiff 共通**(SeedSequence 12345)。ユーザ指示「process noise スケール**だけ**を
  変えた」に忠実。writeup の Student-t 相手が corr 0.90 だったのと同じ「同 seed・雑音のみ変更」
  レジーム(seed decorrelation は混ぜない)。
- **凸ブレンド** `w_base·base + (1−w_base)·stiff`。writeup の 0.65/0.35 を中心に w_base∈[0.40,1.0] を掃引。
- **判定は 773 フル**(CLAUDE.md 鉄則)。persist pooled=15.9099 で集計健全性を検算。
  thin-tail 誤判定を避けるため well 単位 bootstrap で利得の有意性を評価([[feedback-thin-tail-is-variance-not-zero-expectation]])。

## ファイル

- `pf_numba_pn.py` … exp160 pf_numba の process-noise パラメータ化版(`pn_mult`/`seed_root` を実行時ノブ化)。
- `run773_blend.py` … 773 全井で base + stiff 各構成を走らせ全予測を `blend_cache.npz` に保存。
- `analyze_blend.py` … キャッシュから重み掃引・誤差相関・bootstrap・作図(PF 再計算不要)。
- `build_sub_nb.py` → `submission_exp201_decorrelated_pf_blend.ipynb` … 提出ノート
  (可視井=exp011 物理 / 隠し井=base+stiff(pn0.7) を 0.65/0.35 ブレンド)。ローカル実行で
  submission.csv 生成 + blend 出力が `blend_cache.npz` と **bit 一致**を検証済(max diff 0.0)。
  隠し井につき PF を 2 回走らせるため推論 ~2h 目安(exp160 の 2x, 9h 制限内)。CPU/numba。

## 検証構成

`pn_mult ∈ {1.0, 0.7, 0.65, 0.55, 0.45}`。20 井の予備確認から:
- pn≥0.7 は誤差相関 corr≈0.97 で decorrelation 利得なし
- pn≤0.4 は単体が崩壊(13.7/33.9)し相手として弱すぎ
- 有用域は 0.45–0.65。writeup 相手の corr≈0.90 水準に対応する **pn=0.65** を含め、
  彼らの 0.65/0.35 レシピを直接検証できるようにした。

## 予備知見(20 井, ★判定不可・方向確認のみ)

部分集合は発散テール井が過少で楽観化する([[exp135]])。あくまで構成選択のための方向確認:
- stiff は全構成 base より単体で弱い(decorrelation の代償)。
- pn=0.55(corr 0.69)で **最適ブレンド重み w_base=0.95**(stiff は 5% のみ)、利得 −0.0145、
  bootstrap P(改善)=0.58 ≈ コイン投げ。writeup の 0.65/0.35 とは大きく異なる重み。
- → **フル 773 の発散テールで分散削減が効くか**が本番の争点。

## 結果(773 フル, 128 seed, 8268s)

**アンカー完全一致**: persist pooled=**15.9099**✓(集計=公式773CV)、base pooled=**10.7248**✓
(=exp160 numba_grid)。集計とエンジンの忠実性を確認。

| pn_mult | stiff 単体 | 誤差相関 corr | 最適 w_base | 最良 pooled | Δbase | w=0.65 |
|---|---|---|---|---|---|---|
| 0.45 | 14.4274 | 0.671 | 0.90 | 10.6750 | −0.050 | 11.017 |
| 0.55 | 12.0086 | 0.781 | 0.75 | 10.5570 | −0.168 | 10.585 |
| 0.65 | 11.1185 | 0.877 | **0.65** | 10.5499 | −0.175 | 10.550 |
| **0.70** | **11.0844** | **0.880** | **0.65** | **10.5480** | **−0.177** | **10.548** |

- **★ writeup の 0.65/0.35 レシピが 773 フルで最適だった**。pn=0.65/0.7(mild stiffer,
  corr≈0.88 = writeup の Student-t 相手 corr0.90 とほぼ同水準)で **w_base=0.65 が谷底**、
  base 10.7248 → **10.5480 (−0.177 ft)**。20 井予備確認(w_base=0.95・利得ほぼ0)は
  完全に誤誘導で、[[exp135]]「部分集合はテールを取りこぼし楽観化」を鮮明に再現。
- stiff は全構成で単体は base より弱い(decorrelation の代償)。**最良相手は base に最も近い
  mild stiff (pn=0.7)** = 過度な硬化は逆効果。「stiffer configuration」を素直に踏むのが正解。

### 利得の正体は「テール救済」(thin-tail 診断)

| 診断 | 値 |
|---|---|
| 改善井 / 悪化井 | 449 / 324 (中央値 −0.045ft, 平均 −0.114ft) |
| pooled SSE 削減の worst10井(1.3%)寄与 | **72.1%** |
| 同 worst40井(5.2%) | 82.1% |
| 同 worst77井(10%) | 105.8% (=非テール696井は正味わずか悪化) |
| bootstrap(well単位, B=2000) | Δmean −0.176, 95%CI[−0.410, **+0.018**], **P(改善)=0.963** |

利得の 72% が worst10井に集中 = **base PF が偽尾根/momentum drift で暴走したテール井を、
持続性に錨づいた stiff 相手が引き戻す**効果(writeup の機序そのもの、[[exp151]]/[[data-tvt-contains-fault-steps]])。
広範なフリーランチではなく「**広範な微小劣化 × テール救済**」のトレードオフで net −0.177。
bootstrap は P(改善)=0.963 と正の期待値だが 95%CI 上端が +0.018 とわずかに正に触れる
=テール井の draw 依存で実現値は振れる([[feedback-thin-tail-is-variance-not-zero-expectation]])。

図: `blend_weight_sweep.png`(pn別 重み掃引, 0.65 が谷底) / `decorrelation.png`(corr と利得) /
`per_well_delta.png`(井別効果)。

## ★提出 LB(2026-07-09 確定)

- **submission_exp201_decorrelated_pf_blend.ipynb → public LB 8.604**。
- **clean A/B vs exp160 base LB 8.929(同engine・同 SeedSeq seeds、process noise のみ差替)= −0.325 改善**。
  → **decorrelated PF blend が実 LB でも効くことを確認**(writeup 主張の再現)。
- **LB 利得 −0.325 > CV 利得 −0.177 = CV より LB で大きく転移**。利得の 72% が worst10井の
  テール救済(上記)なので、public 52井の発散テールを favorable に引き戻した公算(PF 重テール
  favorable-draw 系譜、LB−CV=−1.94)。**pure-PF 族で LB 最良**(exp160 base 8.929 / exp168 gate
  8.901 / exp166 selector 8.670 を上回る)、exp169C(PF×UK 8.593)と実質タイ。本命 blend
  (exp178 8.014)未満。[docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) に記録。

## 結論

- **GO(honest CV −0.177, ★実 LB −0.325 で確認): writeup の decorrelated PF ensemble(mild stiff
  + 0.65/0.35)は 773 フル + public LB の両方で再現**。機序も彼らの主張どおり = 分散削減による
  テール救済。同 seed・process noise スケールのみの最小構成でも有効。
- ただし **利得の 72% が worst10井集中の thin-tail 構造**。base が bare PF(10.72)で未削減
  分散が多いため利得が大きく出た。writeup が full stack(7.2)上では利得が −0.021(holdout)
  〜−0.134(LB)に縮んだのと整合 = **既に分散削減済みの我々の本線ブレンド
  ([[exp178-lb-optimal-3arm-blend]] 8.014 / [[exp152-u2net-stack-diversity-blend]] 8.160)に
  bare PF の代わりにこの blend を差すと、限界利得はさらに小さくなる公算**(テール井が
  他アームで既に救済済のため)。
- **次手**: (a) 本線パイプラインの PF アームを exp201 blend(pn0.7,w0.65)に差し替え、テール
  救済が他アームと非冗長か測る(冗長なら利得消失=writeup の full-stack 縮小の再現)。
  (b) seed も変えた stiff 相手(seed decorrelation 追加)で corr をさらに下げれば利得が伸びるか
  ——ただし本 exp は「process noise スケールだけ」の忠実版に留めた(seed 変更は別 exp で切り分け)。
