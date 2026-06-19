# exp081 — DTW(単調)+Sakoe-Chibaバンド+重いスムージング でGR紐マッチ (honest 773フル)

## 施策(ユーザ三本柱の忠実実装)

ユーザ提案(exp078/080の改良): ①ノイズ頑健性=GRを**重くスムージング(低周波=大構造のみ)してから**比較
(★生GRでなくsmooth後にかける、が肝)、②全体整合性=**DTW(単調アライン)**で複数山谷の関係から候補を絞る、
③物理制約=**Sakoe-Chibaバンド**でTVT可動域を地質的範囲に限定。機構=PS点を最初のアンカーとし紐(TVT-GR曲線)を
GR固定でTVT方向にスライド、全スライドパターンでズレ最小を探す。

exp078(点ごと自由Viterbi)/exp080(形状NCC)との違いを実装:
- **重いガウシアン平滑を t_gr/h_gr 両方に**(σ_ft=20-80掃引) ← ①
- **単調DTW**(down/up 両向きアライン→GRコスト最小の向きを選択=honest) + 自由banded比較 ← ②
- **PS中心の大域バンド** `|TVT-last_known|<=B`(honest, truth中心でない) + 傾き上限 slope_ft/col ← ③

honest 773フル pooled RMSE。persistence併測=健全性。loaderはexp080(torch非依存複製)再利用。
実行: `EXP/exp042/.venv/bin/python EXP/exp081/run_dtw.py`。出力 summary.json / fig_dtw_result.png。

## 結果(honest 773フル, pooled RMSE ft)

- **[SANITY] persistence = 15.9099**(公式一致=健全)
- **DTW最良 = 17.40(s40 B10 sl0.5)= persistence比 +1.49ft 悪化**。
- **★バンドを狭めるほど良くなる**: B10=17.40 < B15=19.15 < B20=20.49 < B25=23.34。
  = **TVTを動かす自由を与えるほど悪化、バンド→0で persistence に収束**(=動かさない方がマシ)。
- 重いスムージング(σ20→80)でも改善せず(むしろσ大で悪化)。単調DTWも自由Viterbiも同傾向。

## 三方式すべてで同一結論(二重三重の実測確証)

| 方式 | honest 773フル 最良 | vs persistence |
|---|---|---|
| persistence(横引き) | 15.91 | — |
| exp078 点ごと自由Viterbi | 15.81 | −0.10(誤差) |
| **exp081 DTW+重smooth+Sakoe-Chiba** | **17.40** | **+1.49 悪化** |
| exp080 形状NCC+物理 | 18.30 | +2.39 悪化 |
| (参考)近傍幾何HGB | 10.41 | 効くのは幾何 |

スムージング・単調DTW・Sakoe-Chibaバンド・PS物理アンカー・全スライド探索を全部入れても persistence を割れない。
**どの方式も「GRでTVTを動かすほど悪化」**で、最良は「ほとんど動かさない=persistence近傍」。

## 結論・採否

**棄却。** ユーザの三本柱(ノイズ頑健smooth/DTW全体整合/Sakoe-Chiba物理制約)を忠実実装しても honest 773フルで
persistenceを割れない。スムージングが失敗原因ではなかった(σ掃引で改善せず)。根本は **情報の不在**:
- 評価ゾーンはジオステアで坑井ほぼ水平=GRの**縦profileをサンプルしていない**。水平GRの大構造ですら大半は
  ほぼ一定TVTでの**横方向**の岩相変化(exp073: 真TVT既知でも横残差std11.6API, 空間相関ありsmoothで消えない)。
  = 紐をTVT方向にどうスライドしても、合わせる相手(縦signal)が無い。
- 縦GRをサンプルするのは坑井が縦移動する build/landing(TVT既知)のみ。
- 実際のジオステアラーも flat lateral を eval-GR単独では置けず、**構造モデル(dip)+近傍井+steepなbuild相関**に頼る
  (=本パイプラインの近傍幾何 exp070 13.0 がその役割)。GRは絶対測位でなくWHEN検出/level補正(exp067-073)。

exp078/080/081 で「standalone GRレジストレーションは点ごと/形状/DTW いずれも≈persistence・11ft不可」を
三方式で実測確証。最適化(DTW/反復/大域整合)では無い情報を生めない。
関連: [[gr-registration-standalone-ceiling]] [[exp073-gr-match-ceiling]] [[exp066-which-is-geometry-not-gr]]
前段 EXP/exp078, EXP/exp080。
