# exp078 — GR曲線を「紐」として弾性マッチ(大域整合Viterbi) honest 773フル検証

## 施策(ユーザ提案の直接検証)

人間の地質家的直感:「TVT-GR曲線で位置的に連続する点を紐(string)のようにつなぎ、
"この特徴的構造は typewell のここにマッチしそう"という対応付けを大域整合性が最大に
なるよう解けば、もっとまともな TVT 予測になるのでは」。standalone で honest ~11ft を狙う。

これを直接実装・測定:
- **コスト場(=視覚的ズレの定量化)**: 生GR差分場 `field[i,j]=|GR_hw[j]-GR_tw[i]|`(=exp077
  fig_heatmap_sdf.png の素)。変種: `raw` / `calib`(well単位level差除去) / `deriv`(微分domain
  でlevel offset消去) / `combo`(raw+deriv)。スケール正規化して λ を変種間比較可能に。
- **TVTの動かし方(=大域整合)**: build区間の既知 `last_known` にアンカーし、連続性ペナルティ
  `λ·|ΔTVT|` 付きの**最適 Viterbi(動的計画法, 後戻り付き)**で経路を通す。λ大=persistenceに収束、
  λ小=点argmin。比較に exp077 相当の貪欲decodeも。
- **評価**: exp077 と同一パネル幾何の loader を torch非依存で複製、honest 773フル pooled RMSE。
  persistence を同一ハーネスで併測。

これは exp077 の anchored decode を (a)CNN場でなく生GR場に、(b)貪欲でなく大域最適DPに、
(c)6本可視化でなく773フル honest 集計に、拡張したもの。CNN学習不要=決定論で数分(773フル130s)。

実行: `EXP/exp042/.venv/bin/python EXP/exp078/run_string_match.py`(λスイープ),
`.../diag_winloss.py`(井別勝敗)。出力: summary.json / fig_lambda_sweep.png。

## 結果(honest 773フル, pooled RMSE ft)

- **[SANITY] persistence = 15.9099**(公式/exp001と完全一致 → 集計ハーネス健全=複製loader正しい)
- **最良: raw λ=3.2 → 15.8102(persistence比 −0.10ft だけ)**。しかも λ=3.2 は連続性が極めて強く
  経路をほぼ平坦(≒persistence)に固定したとき。**GRに実際にTVTを動かす自由を与える(λを下げる)と急悪化**:
  raw λ0.8=16.71 / λ0.2=20.54 / argmin λ0=35.32。
- 変種比較(各最良λ): raw 15.81 ≧ deriv 15.99 ≧ calib/combo はさらに悪い。微分も校正もlevelを救えない。
- 貪欲decode(exp077相当, raw λ0.1)=17.25(persistenceより悪い)。
- **目標 standalone 11ft には全く届かず**(最良15.81)。single HGB(honest)10.41 / blend 8.258 とは別次元。

### なぜ「当たる井もあるのに」勝てないか(diag_winloss.py)
- raw λ0.8(経路が動く領域): **改善 340井(平均+5.54ft) ≒ 悪化 351井(平均−5.89ft)**。最大改善35.6ft/
  最大悪化43.6ft。助ける井とほぼ同数の井を同程度壊し、二乗で相殺 → pooled 16.7。
- raw λ3.2(ほぼ平坦): 改善307 ≒ 悪化292、経路がほとんど動かないので辛うじて15.81。

= **GR紐マッチは"コインフリップ"**。大域整合の最適解でも、正しい対応と"自信ありげな誤対応"を区別できず、
さらに**どの井で当たっているかを honest に知る術がない**(対応付け/信頼度の壁, exp074 dominance≈1.10と整合)。

## 結論・採否

**棄却。** ユーザの「紐の大域整合最大化」は GRレジストレーションの最強形だが、honest 773フルで
persistenceを実質超えられない(最良 −0.10ft)。これは exp073(GRマッチ上限・真値中心gridのoracle)、
exp070(GR全部入りHGB=15.99≈persistence)、exp077(CNN-SDF+Viterbi床越えず)と完全整合し、
[[gr-registration-standalone-ceiling]] の「standalone honest GR の下限~12.8-13ft、11ft不可」を
**直接の773フル実測で確証**した(本実験は12.8にすら届かず、純粋GR紐は≈persistence)。

理由: 評価ゾーンTVT = level(13.1ft, GRと無相関) + wander shape(9.04ft, 点単位復元不能)。
大域整合は経路を滑らかにするだけで、GRに無い情報(真の対応)を生み出せない。
GRを活かすなら絶対測位でなく幾何/persistenceのlevel微補正特徴として stack に渡す(ensemble部品)。
関連: [[exp073-gr-match-ceiling]] [[exp074-spike-only-matching]] [[exp066-which-is-geometry-not-gr]]
