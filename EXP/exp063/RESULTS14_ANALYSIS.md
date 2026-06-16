# exp063 results-14 分析 — RMSE≈15 は「persistence一様」か「勝ち負け混在」か

**対象**: [results-14/](results-14/) の OOF dump（`oof_predictions.parquet` 378万点 / `oof_per_well_rmse.csv` 773井）。
**この run の設定**（results-14/config.py）: `STAGE="B"`（dGR cost 6ch + 連鎖律損失）, **USE_SAM=True, RHO=0.05**,
`CHAIN_W=0.1`+warmup5, 選択=best単一epoch hard RMSE。**CV grouping = 54-typewell-group CSV 添付済（honest）**。
**CV**: 各fold best-epoch RMSE = 13.94 / 14.85 / 16.50 / 14.73 → **平均 15.005**（pooled OOF 15.026）。
再現: [analyze_results14.py](analyze_results14.py) → [out_results14/results14_analysis.png](out_results14/results14_analysis.png)。

![analysis](out_results14/results14_analysis.png)

---

## 0. 結論（先出し）

**🟠 答え = 「混在」。persistence 一様ではない。** pooled が 15 ≒ persistence なのは「全井を横引きした」からではなく、
**改善井(40%)と壊滅井(36%)の利得が相殺**した結果。モデルは**能動的に動いている**（79%の井で軌跡が動く）が、
**動くべき静止井で移動を捏造して自壊**し、**動く井での弱い利得を打ち消している**。
= exp031/exp050 の「GR aliasing で WHEN/WHICH が弱い」を CNN が再現。**PF と同型の失敗だが PF より悪い**。

| 観点 | 数値 | 意味 |
|---|---|---|
| pooled CNN / persistence | **15.026 / 15.910** | 見かけ上 persistence 近傍（−0.88）|
| 井ごと RMSE 中央値 CNN / pers | **10.53 / 10.67** | 典型井は persistence と互角 |
| 井ごと RMSE レンジ | **2.32 〜 62.87** | 極端に広い＝混在の証拠 |
| persistence を上回る井 | **50.7%** | ほぼコイン |

---

## 1. 検算（解析の妥当性）

- **pooled persistence = 15.9099**（私の PS-TVT 抽出 + SSE 加重）が**公式 15.9099 と一致** → 集計は正しい（CLAUDE.md の検算ルール）。
- per-well persistence 中央値 10.67 も exp031 と整合。CV は 54群 honest（leak対策あり）。

## 2. pooled は persistence に見えるが、井ごとに見ると別物

pooled CNN 15.03 ≈ pers 15.91。だが**井ごと RMSE は中央 10.53、p10 5.3、p90 21.9、最大 62.9**。
pooled(15.0) ≫ 中央値(10.5) = **SSE加重で重テールに引っ張られている**（pooled は二乗・点数加重なので壊滅井が支配）。
→ 「pooled≈15」だけ見て persistence 一様と即断するのは誤り。

## 3. ★勝ち負けの内訳（決定的）

persistence と井ごとに比較（±1ft マージン）:

| クラス | 井数 | CNN-SSE 占有 | CNN中央 vs pers中央 | 中央 gain |
|---|---|---|---|---|
| **改善** (CNN < pers−1) | **306 (39.6%)** | 47.6% | 10.33 vs 14.27 | **+3.54** |
| 互角 (±1) | 191 (24.7%) | 14.3% | 8.33 vs 8.35 | −0.09 |
| **壊滅** (CNN > pers+1) | **276 (35.7%)** | 38.2% | 12.07 vs **8.42** | **−3.70** |

- **改善 306 井**は本物の利得（中央 +3.54ft）。だが **壊滅 276 井**は、**persistence が 8.42ft で当てている井を CNN が 12.07ft に悪化**＝
  「何もしなければ良かった井を自分で壊している」。改善と壊滅がほぼ相殺し pooled ≈ persistence。
- これは「一部が壊滅して全体を引き下げている（残りは良好）」とも違う＝**改善と壊滅が拮抗する広い混在**。

## 4. モデルは flat(=persistence) ではない — 能動的に動いている

- **79% の井で |pred−PS| ≥ 2ft**（軌跡が動く）。pred の PS からの乖離中央 **4.72ft**（真は 8.73ft）。
- flat 井(21%, |pred−PS|<2ft) の pooled 13.78 vs 動く井(79%) 15.32。
- → **persistence 一様仮説は棄却**。モデルは「横引き」していない。問題は「動かない」ことでなく「**動き方**」。

## 5. なぜ動いても良くならないか — WHEN / WHICH の壁（aliasing）

| 指標 | 値 | 解釈 |
|---|---|---|
| 方向正答（真に動く点で, runtime） | **63.7%**（コイン50%）| dGR で**弱い方向信号は出た**（exp050 の runtime コイン論を僅かに上回る）|
| 静止点での誤移動率（\|true−PS\|<2ft の点で >3ft 動く）| **59%** | **静止井で移動を捏造**＝自壊の正体 |
| 点別: 動く点(68%) RMSE | pred 15.73 vs pers 16.94 | 実移動点では移動が**微益** |
| 点別: 静止寄り点(32%) RMSE | pred 13.44 vs pers 13.51 | ほぼ互角（flat=persistence）|

→ **弱い方向信号(+)** と **静止井での捏造(−)** が拮抗。dGR/連鎖律は「いつ・どっち」を**少しだけ**改善したが、
aliasing 天井（exp050 の AUC~0.70 / 横不均質ノイズ床~4GR）を破れていない。

## 6. 象限別（exp031 wander × PF不安定）— 失敗が住む場所

| 象限 | n | CNN | pers | PF | 壊滅率 |
|---|---|---|---|---|---|
| wanderLO_stable | 219 | **8.72** | 7.41 | 7.70 | 44% |
| wanderLO_unstable | 168 | **9.05** | 7.46 | 10.40 | 48% |
| wanderHI_stable | 168 | 18.89 | **20.65** | 9.15 | 26% |
| wanderHI_unstable | 218 | 19.31 | **21.29** | 14.85 | 26% |

- **wanderLO（真に静止）**: CNN > pers ＝ **自壊**（壊滅率 44-48%）。静止井で移動を捏造する exp031「偽の動き」を CNN が再現。
- **wanderHI（真に動く）**: CNN < pers ＝ **微改善**（移動を部分追従）。だが **PF(9.2-14.9) に遠く及ばない**。
- → モデルの誤差は **PF と同型**（静止井で捏造・動く井で追従不足）。**しかも PF より悪い**：PF は persistence+慣性の背骨で
  静止井を守るが、CNN は背骨が弱く過剰移動する。

## 7. 誤差質量の分布（重テールだが少数支配ではない）

top10 worst 井 = 全 CNN-SSE の **16.4%** / top25 = 27.8% / top50 = 38.9% / top100 = **53.9%**。
→ 中程度の集中。「数本の壊滅井」ではなく、**276 井の広い壊滅層**が pooled を作っている。

## 8. ★スタック価値（採否ゲート, oof_orthogonality.py）

honest OOF を空間スタック lin2(selPF+UK, 8.5676) に足す:

| | 値 |
|---|---|
| CNN OOF 単体 | 15.026 |
| corr(CNN残差, lin2残差) | **+0.514**（中程度の相関＝PFアームと部分的に冗長）|
| 3アーム refit [selPF, UK, CNN] | RMSE **8.5676 → 8.4486**, w_cnn=0.252, **Δ −0.119ft** |

- 単体 ~persistence でも**残差は部分的に直交**（corr 0.51）し、**小さな realizable 増分（−0.12ft 上限）**はある（結合器不変性の逆）。
- ただし (a) corr 0.51 は「弱い多様性」（CNN は GR 系で selPF と同型失敗→相関高め）、(b) Δ−0.12 は**global refit の上限**で
  honest typewell-grouped + LB 転移後はさらに目減りする見込み。**＝限界的・不確実**（明確な勝ちでも厳密ゼロでもない）。

---

## 9. 総合解釈と次の一手

- **persistence 一様ではなく「能動的に動くが、いつ・どっち が弱く、静止井で捏造して自壊する」混在**。
  pooled≈15 は **改善(wanderHI) ≒ 壊滅(wanderLO捏造)** の相殺。
- **SAM / dGR / 連鎖律は天井(GR aliasing)を破っていない**：dGR で方向 63.7%（コイン超）の微 signal は出たが、
  静止井の捏造を止められず純益ゼロ。SAM は汎化(平坦極小)を狙うが、ここの壁は**最適化の鋭さでなく aliasing/表現**（監査の指摘どおり）。
- **改善の本質的な鍵 = 「動くべきか」を選別して静止井で動かない**（selective persistence / 信頼度ゲート）。
  だがこれは exp031/041/053/054 で **leak-free に判別不能（aliasing）** と繰り返し示された壁で、CNN 単体でも同じ。
- **PF に負ける理由が明確化**：PF は慣性背骨で静止井を守る。CNN にはその背骨が無く過剰移動 → dead-reckoning prior(1ch)は
  弱すぎた可能性（強化＝移動を prior へより強く拘束する余地はあるが、天井は変わらない見込み）。
- **採否**: GR 相関ファミリーの天井（≈PF）を再確認。スタック増分は **限界的(−0.12上限・corr0.51)** で第2提出ヘッジ未満。
  本命は依然オフセット井空間（[[rogii-key-lever-offset-well]]）。

### 付記（実務）
- 「RMSE≈15 は壊れている」ではなく「**40%は改善・36%は自壊で相殺**」が正確な像。次に効くのは**静止井で動かない判別**
  （= aliasing 壁の内側）か、**移動の direction を上げる**（exp050 天井 AUC~0.70 まで）。どちらも GR 系の天井に拘束される。
- SAM の効果単独評価には `USE_SAM=False` の同一 STAGE run と比較が必要（本 run だけでは SAM の寄与は分離不能）。

生成物: [analyze_results14.py](analyze_results14.py) / [out_results14/results14_analysis.png](out_results14/results14_analysis.png) /
[out_results14/per_well_analysis.csv](out_results14/per_well_analysis.csv)。
