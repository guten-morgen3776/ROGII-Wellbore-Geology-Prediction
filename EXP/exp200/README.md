# exp200: GRマスクの悪化 & 外れseed支配経路の調査（PFベース=exp160 numba高速版）

## 問い（ユーザ, exp199の続き）
1. **調査A**: GRマスク（欠損区間の尤度スキップ）によって**悪化する井/区間がないか**。
2. **調査B**: exp199 a4f989c2 のように「**単一seedが他と揃っていないのにそのseedの重みが
   大きくなっている経路**」がどの程度あるか。

## エンジン
`pf_numba_gap.py` = exp160 `pf_numba.py`（numba_grid, CPU最速7.46x）を土台に、
①ギャップ尤度マスク（skip点は尤度更新をスキップし遷移のみ通過）②per-seed の preds/liks/weights 露出、
を追加。**baseline（skip全0）は exp160 `run_ens` とビット一致**を検証済。seedは exp160 同様
`SeedSequence(12345)` で良分散（連番相関バグ回避）。128seed。

集計検算: **persistence pooled=15.9099 で exp001 と厳密一致**（＝公式773 CV 同集計）。
baseline PF pooled=**10.7248**（128seed numba_grid）。

## 調査A: GRマスクは悪化させるか → **YES**（`figA_mask_worsening.png`, `figA2_worst_well.png`）
| マスク | pooled Δ | 影響井 | 改善/悪化 | 最悪悪化 |
|---|---|---|---|---|
| 長尺≥30点のみ | **+0.0016（wash）** | 34/773 | 15 / **19** | +1.53 (2bff06cf) |
| **全補間点** | **+1.6258（有害）** | 773/773 | 277 / **496** | **+48.9 (df73b8f3)** |

- **長尺≥30マスクは wash だが悪化井は実在**（19井悪化, 最悪+1.53ft, 最良−4.83=edf885a3）= thin-tail（exp199再現）。
- **全補間点マスク（＝実測GRのみ使用）は明確に有害**。496井が悪化・293井が>0.5ft悪化・最悪+48.9ft。
  → **補間GRは大半の井で情報を運んでいる**（短ギャップの内挿は近接実測点を繋ぐ＝有益）。
  代表 df73b8f3: baseline RMSE4.8 追従 → 全補間マスク RMSE53.7 発散（`figA2`）。
- **結論A**: GRマスクは「無害に情報を捨てる」ものではない。長尺だけでも一部悪化、広く切ると壊滅。

## 調査B: 「揃った多数から外れた単一seedが大重み」経路 → **実在（害13〜42井）だが両刃**（`figB_outlier_seed.png`）
- **seed集中の全体像**: neff中央値106/128（大半は良分散）だが **neff<5 が46井 / <10が79井**、
  最大seed重み wmax>0.5 が **28井**、>0.3 が56井。
- **パターン件数**（bulk締り median_dist<3 & 勝者外れ top_dist/median_dist>3× & wmax>0.1）:
  **42井**、うち**害あり(harm>0.5ft)=13井**。厳しめ閾値で22井/害8井。＝**約13〜42井(2〜5%)** が該当。
  最悪: 19871e7f(base15.5→seed中央値2.0), 43b06c70(17.5→6.1), edf885a3(10.3→1.9)。
  代表 19871e7f（`figB` B-1）: 128seed の大多数は bulk に集結し真値近傍だが、単一の外れseed(重み0.30)が
  最大重みで **lik加重blendが引きずられ発散**（RMSE15.5, seed中央値なら2.0）。
- **★但し robust集約(seed中央値)は net で悪化**: pooled 11.98 vs baseline 10.72（**+1.26 悪い**）。
  per-well: 中央値集約が勝つ196井 / 負ける503井（harm>0.5=70井, harm<−0.5=211井）。
  ＝**winner-take-all は「多数seedが揃って発散し少数の良seedを lik加重が拾って救う」ケースも多い**
  （最小harm −37.51=8f201368）。単純に中央値集約へ替えると救済を失い全体悪化。
- **結論B**: ユーザ指摘の経路は実在し a4f989c2/edf885a3 は一般化する（~13井が明確に害）。
  だが**大域的に robust集約へ替えるのは NO-GO**（両刃）。効かせるなら**該当パターン井のみを検知して
  bulk へ寄せる選択的 downside保護**（[[exp168-per-well-blend-gate]] のseed選択版）＝ thin-tail 賭け・LB要実測。

## 位置づけ・含意
- exp199（長尺ギャップ内は localizing 信号≈0）の続き。真の律速は**GR欠損そのものより
  lik加重アンサンブルが winner-take-all で発散seedを選び得ること**（[[exp096-pf-failure-is-seed-divergence-not-gr-or-anchor]]
  seed発散 / [[exp127-beam-keep-easy-select-is-bottleneck]][[exp128-selection-capped-by-reference-blend-is-ceiling]]
  選択の壁 と同根）を773で定量化した。
- GRマスクは律速レバーではない（Aで有害〜wash）。seed選択のロバスト化も大域적には両刃（Bで+1.26）。
  唯一の芽=**選択的 downside保護（該当~13井のみ bulk へ）**だが thin-tail・LB要実測。

## 生成物
- `pf_numba_gap.py` … exp160 numba_grid ベース + gap-mask + per-seed露出（bit一致検証済）
- `run_investigate.py` … フル773本調査（baseline / mask≥30 / mask-all + seed診断, 128seed, ~74分）
- `investigate773.csv` / `.log` … per-well スカラー + pooled
- `analyze.py` … 調査A/B の集計
- `viz.py` … `figA_mask_worsening.png` / `figA2_worst_well.png` / `figB_outlier_seed.png`
