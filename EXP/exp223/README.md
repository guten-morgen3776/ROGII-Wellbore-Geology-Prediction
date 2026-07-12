# exp223 — 公開NB "HMM smoother grandmaster" を移植して 773 honest CV + PF相関

## 目的
公開NB [`pub_nb/rogii-hmm-smoother-grandmaster.ipynb`](../../pub_nb/rogii-hmm-smoother-grandmaster.ipynb)
(ユーザ申告 **public LB 7.970**)の HMM スムーサーを忠実移植し、
(1) **773フル honest CV** を測る、(2) **PF系統(exp160 canonical)との相関** を出す。

HMM の正体 = 状態 (TVT位置, dip-rate) の**厳密2次 forward-backward**。運動モデル
(mom=0.998 persistence + GR emission)は PF と同一で、**粒子サンプリング→格子marginalization**
にした「**PFの厳密・双方向版**」。NB submission 設定(step=0.20, band_pad=150)を採用。

- 移植: [hmm2.py](hmm2.py)(`_hmm2_fb`/`run_hmm2`/`prefix_stats` を NB cell-4/cell-2 から逐語コピー)
- harness: [run773_hmm.py](run773_hmm.py)(well並列 8proc、numbaスレッド=1固定)
- PFアーム = exp160 canonical `pf_numba.run_ens`(128 seed × 500 粒子, grid=True)

## 結果(773フル honest CV, pooled RMSE ft)

| method | pooled CV | 備考 |
|---|---|---|
| persistence | **15.9099** | ✅ exp001 公式と完全一致 = 集計健全 |
| PF (exp160 canonical) | **10.7248** | ✅ exp212 記載 base=10.7248 と一致 = harness忠実 |
| **HMM standalone** | **11.0444** | PFより **+0.32 悪い**(標準単体では非改善) |
| HMM+PF blend 50/50 | **9.6757** | PF比 **−1.05** / HMM比 −1.37 の大幅ブレンド利得 |
| 最適 blend (w_hmm=0.47) | 9.6695 | ほぼ 50/50 が最適 |

**corr(HMM, PF)** — 残差(誤差)相関 **0.5789** / per-well RMSE相関 **0.5341** /
生予測相関 0.9999(levelに支配され無意味)。runtime 97分(8proc)。

図: [exp223_hmm_vs_pf.png](exp223_hmm_vs_pf.png)

## 解釈

### 1. HMM は標準単体では改善ではない(11.04 > PF 10.72)
「PFの厳密化で seed発散/winner-take-all([[exp199]])を潰す」という事前期待は
**honest CV では実現せず**。むしろ +0.32 悪い。理由の推定: 格子marginalization=事後平均は
**過剰決定でない井では過度に平滑化**され、PFの尤度加重アンサンブルが拾う鋭い定位を鈍らせる。
exp181/exp184「MC分解能は飽和」= 128seed で既にMC収束済なので、厳密化しても
「もっと良い推定」にはならず、単に**別の推定器**になっただけ。

### 2. public LB 7.970 は「favorable draw」で説明でき、改善の証拠ではない
HMM+PF blend の honest CV = **9.68**。PF系は public が favorable sampling で
**honest−LB ≈ 1.5〜2.5**([[exp175]]軸1, [[exp201]]10.55→LB8.604)。9.68 → LB≈7.5〜8.2 に落ちるのは
**同クラス favorable draw そのもの**。
実際 [[exp219]] は honest CV≈9.35(< 9.68)で**より良い**のに LB 8.098(> 7.970)で**悪い**。
= 「public LBはノイズ、private忠実指標は honest CV」の再実証([[exp178]]2軸)。
**→ 7.970 に釣られてはいけない。private では exp219 が上。**

### 3. 本当の収穫 = HMM は PF から強く脱相関(残差相関 0.58)
PF内部の変種(stiffness/seed)は **相関床 0.88**([[exp203]])が壁だった。HMM は **0.58** で
それを大きく下回る=**PF族で初めての質的に別クラスの脱相関軸**。脱相関度は
WARP(ρ0.46-0.51, [[exp213]])に匹敵。だからこそ標準単体で負けても 50/50 で −1.05 も落ちる。

## 結論・次手

- **HMM standalone は不採用**(honest 11.04、PF base に負け)。7.970 は favorable draw の錯視。
- **脱相関アームとしては有望**(残差corr 0.58)。ただし今回測ったのは *HMM × base PF(10.72)* の blend。
  本命は **HMM を実戦最良スタック([[exp211]] winner 9.571 / [[exp219]] 〜9.35)や
  WARP([[exp213]])に足して additive か redundant か**。
  - additive なら honest CV を 9.35 未満へ押し下げる芽。redundant(WARPと同じ「非PF」方向)なら無利得。
- 次: cv773_hmm.npz の HMM 予測を exp211/exp219/exp213(warp)の per-well 予測と付き合わせ、
  ①相関、②スタックへの上積みを測る(新規計算不要、既存OOFと突合のみ)。

## 提出NB(HMM standalone, LB確認用)
[submission_exp223_hmm_nb.ipynb](submission_exp223_hmm_nb.ipynb)([build_submission_nb.py](build_submission_nb.py) で生成)。
**HMM単体・PF/blend無し**の提出。honest CV 11.0444 が LB でどこに出るかを見るための単体提出。
- アタッチ = コンペデータのみ(外部重み不要, HMMは各well自己完結)。Accelerator=**CPU**。出力=`submission.csv`。
- パスは冒頭「🗂️ パス設定」1セルに集約(COMP_DIR デフォルト=コンペ標準パス, glob自動探索なし)。
- ★Kaggleノート用に inline njit の `cache=True` を除去(source locator不在で失敗するため, CLAUDE.md)。
- 提出は **id照合で map**(公開NB cell-9 の「順序貼り付け」バグは不採用)。全eval行被覆を assert で担保。
- 想定 ~3-4h(test≈200本, Kaggle 4コア)。**ローカル input/test で end-to-end 検証済**
  (14151行/NaN0/id完全一致, [submission_local_check.csv](submission_local_check.csv))。

## 生成物
- [hmm2.py](hmm2.py) / [run773_hmm.py](run773_hmm.py) / [plot_results.py](plot_results.py) / [build_submission_nb.py](build_submission_nb.py)
- `cv773_hmm.npz`(wid, n, true, hmm, pf, per, per-well RMSE)= スタック突合用
- [run773_hmm.out](run773_hmm.out)(実行ログ)/ [exp223_hmm_vs_pf.png](exp223_hmm_vs_pf.png)
