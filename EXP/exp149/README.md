# exp149: PluRaListic論文（KDE学習PF）の本コンペ適用 — 実装と honest 773 検証

## 施策
論文（Muhammad et al. 2025, SPE J「Geosteering Robot ...」）の新規性 = **①KDEで提案分布（model
dynamics）をデータ学習しPFに適用 / ②landing有無の精度比較** を、本コンペ（ROGII Wellbore Geology
Prediction）に適用・実装し、**honest 773 CV で実測**した。

- 論文整理: [pf_summary.md](pf_summary.md) ／ 適用設計: [application_to_rogii.md](application_to_rogii.md)
- 実装: [extract_dist.py](extract_dist.py)（S1 提案分布学習）/ [run_pf_kde.py](run_pf_kde.py)（S2 honest 773 ハーネス）/ [analyze.py](analyze.py)（S3 解析）
- 図: [dist_summary.png](dist_summary.png)（学習した提案分布）/ [analyze.png](analyze.png)（結果分解・diffuse判定）

## 実装：論文を本コンペPFに移植する際の2つの本質的修正
1. **状態の再パラメータ化**: PFの滑らかな潜在は TVT でなく **`pos = TVT+Z = EGFDL+C`（地層マーカー深度,
   [[exp116-tvt-egfdl-z-identity]]）**。TVT直接追跡は既知の坑井うねりZと地質を混ぜて**発散(34ft)**。→ pos を
   進め、各ステップ **既知Zで `TVT = pos − Z[i]`** を導出する pos-form に修正。
2. **長水平区間での安定化**: 論文の iid 角度変化Δθをそのまま積分すると、本コンペの**数千ステップの評価ゾーン**で
   dipが無限ランダムウォーク（論文の井は短く露呈せず）。→ **データ較正AR(1)** `rate = MOM·rate + innovation(KDE)`
   に。データのdip自己相関 **OLS-MOM=0.99746 ≈ baseline 0.998** で、baselineの慣性は既にデータ整合と判明。
3. 断層（[[data-tvt-contains-fault-steps]]）は論文の単一KDEでなく **pos への別ジャンプ過程**として分離（本コンペ向け精緻化）。

実装は[敵対的検証workflow（8エージェント）](application_to_rogii.md)で **leak-free（fold mapビット一致・LOFO・
ev.TVTは採点のみ）/ baselineはexp135とバイト一致 / between・within式正しい(b²+w²=pooled²)** を確認済。

## 結果（honest 773, 128 seeds, same-split, sanity persist=15.9099✓ / baseline=11.0791=[[exp135]]✓）

| motion | pooled | between | within | vs base | 内容 |
|---|---|---|---|---|---|
| baseline | 11.0791 | 8.448 | 7.168 | +0.000 | 手調整Gaussian momentum (VN=0.002) |
| **kde_heavy** | **10.6306** | 8.072 | 6.917 | **−0.4485** | データ学習・重テール提案（論文忠実） |
| gauss_matched | 11.3611 | 8.558 | 7.472 | +0.282 | 同分散Gaussian（重テール除去の対照） |
| kde_build | 12.8808 | 10.200 | 7.866 | +1.802 | 真の狭いdip分散（denoise）= 過小分散 |

**diffuse判定（LB転移スクリーン, [[exp135-simple-pf-per-well-distribution]]/[[exp124-blend-search-joint-hgb-gate]]）**:
kde_heavy vs baseline は per-well **median Δ=+0.003（≈0）・frac改善=49.8%（コイン投げ）**、worst-5%baseline井を除くと
利得は **+0.227 に反転**（=worst5%が利得の**100%超**を保持、易い95%はむしろ悪化）→ **THIN-TAIL**。

## 結論：🔴 score採用はNO-GO（thin-tail非転移）／ 但し論文の機序は実証

- **論文のKDE提案はhonest CVで実際に効く（baseline 11.08→10.63, −0.45）**。さらに対照 **kde_heavy −0.73 vs
  gauss_matched** が示すとおり、効果は**分散でなく重テールの“形”**＝論文の核心そのもの。機序は**重テール提案が
  稀に大ジャンプして発散/スタックしたPFを救出**（heavy-tailed proposalによるロバスト化, 既知のPF定石）。
- **だがLBには転移しない**: 利得は worst5%（発散井）に100%超集中する **thin-tail**で、易い95%は微悪化。これは
  [[exp124-blend-search-joint-hgb-gate]]（CV良→LB+0.43悪化）/[[exp132-pf-combined-reference-thin-tail]]/
  [[exp133-ramp-on-selector-pf]] が踏んだ非転移パターンと同型。[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]]/
  [[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]]（発散＝テール問題）・[[exp148-mtp-multimodal-paper-no-go-measured]]
  （diffuse誤差＝irreducible between-offset）と整合。→ **diffuse判定が提出前にthin-tailを捕捉**（exp124型のLB劣化を回避）。
- 副次の確定知見:
  - **baselineの運動モデルは既にデータ最適近傍**。MOMはデータ整合(0.997)、VN=0.002は data較正スケール(0.0027)の
    gauss_matched より良い（+0.28勝ち）＝手調整ノイズが最適点。「baselineが過剰移動する」は**MOMでなく探索スケールの話**で、
    [[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]]の素朴な読みを精緻化。
  - **PFの提案ノイズは“探索スケール”であって“真のdynamics”ではない**: 真の狭いdip分散(0.00095)をそのまま使う
    kde_build は過小分散で**大破綻(+1.80)**。論文の前提（真の角度変化分布を学べば良い）はフィルタリングの定石とズレる。
  - 重テール(kurtosis 5062)の大半は平滑化×0.01ft量子化のアーティファクト＋断層リーク（検証workflow指摘）だが、
    **機能的には発散救出として効く**（=形が効くのは事実、但しthin-tail）。
- **②landing比較**は設計のみ（[application_to_rogii.md](application_to_rogii.md) §3）。standalone PFの天井（GR
  registration ~12.8ft, [[gr-registration-standalone-ceiling]]）と本thin-tail結論より、landing-anchor特徴化は
  優先度低（発散井救済＝thin-tailと同じ非転移リスク）。実装せず保留。

## 採否
🔴 **score NO-GO（thin-tail）→ 🔬 機序は実証**。論文のKDE提案PFはhonest CVで−0.45・重テール形が原因と確証できたが、
利得は発散井（worst5%）限定で**LB非転移**。本命（[[exp093-blend-orthogonality-ceiling]] blend / [[exp144-kitchen-sink-u2net-860]]
U2Net arm）は不変。再現: `extract_dist.py` → `NWELLS=0 NSEEDS=128 NCHUNK=6 ./run_cv.sh` → `analyze.py`。

## 提出（LB実測）— [submission_exp149_kde_heavy_nb.ipynb](submission_exp149_kde_heavy_nb.ipynb)
diffuse判定では thin-tail で NO-GO だが**未提出だったため LB を実測**する（[[feedback-thin-tail-is-variance-not-zero-expectation]]：
public LB は favorable draw でもあり、判断軸は honest CV だが実測値は残す）。

- **構成**: 可視井=物理モデル(exp011同一) / 隠し井=**kde_heavy**（full bank + データ較正AR(1)dip提案、init=build、fault無し）。
  baseline との違いは**提案分布のみ**（尤度/リサンプ/読出しは exp011 deployed と同一）。seeds=128, scale=5.0, CPU。
- **提案バンクは competition train 全773井からインライン再構築**（= `extract_dist.py` の global/f==−1 と同一ロジック、
  fault不使用ゆえ faults.csv 不要 → **外部アタッチ不要の自己完結NB**）。dist_banks.npz をアタッチすれば 'g' を優先使用。
- **検証済**: ① 再構築バンク = dist_summary.json global と完全一致（innov_std=0.0027345 / rate=[−0.09556,0.10556] / kurt=5062.01）、
  ② PFループは CV ハーネス `run_pf_kde`(kde_heavy) と **ビット一致**（train井 max abs diff=0.0）、
  ③ ローカル sample test で 14151行・id完全一致・NaN/inf無しを確認。
- **LB**: ✅ **8.993**（2026-06-30 提出）。**exp011 baseline(LB 9.15)を −0.157 改善**＝A/Bは clean（同 PCG seed family・提案分布のみ差替）。
  [[exp159]] t8(8.999)とほぼタイ・exp160 numba(8.929)と ±1.6井ノイズ内＝PFロバスト化系で横並び。LB−CV=−1.64 は PF重テール
  favorable-draw 系譜（exp011 −1.93 / exp160 −1.80 / exp159 −1.73）。
- **★diffuse判定『thin-tail→NO-GO』は public で反証された**: honest CV −0.45 の利得は発散井 worst5% 集中だが、**public でも
  baseline を −0.157 改善**（[[exp159]] t8 と同型、[[feedback-thin-tail-is-variance-not-zero-expectation]]）。ただし standalone PF系
  （honest 10.63）は本命 blend（exp152 8.160 / exp075 8.640）に private で負ける公算＝**機序実証＋robust化 arm 価値**であってブレンド本線ではない。
  詳細 [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) exp149 行。
