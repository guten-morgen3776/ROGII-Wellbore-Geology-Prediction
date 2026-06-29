# exp148 — 論文 MTP マルチモーダル逆問題を「コンペで勝ち筋に変える」設計と実測 headroom

**対象論文**: Alyaev & Elsheikh (2022) *Direct Multi-Modal Inversion of Geophysical Logs Using Deep Learning*,
Earth and Space Science, DOI 10.1029/2021EA002186（要約 [geo_DL_summary.md](geo_DL_summary.md)）

**このexpの立ち位置**: 「効かない理由のカタログ」ではなく、**論文を本コンペに効かせるための具体設計を3本立て、
その各々が拾える headroom を実データで測り、敵対的に検証した**記録。文献感想でなく**実測値で意思決定**する。

> 全数値は workflow（9エージェント, 3段=接地測定→設計→敵対検証）が `EXP/exp124/arms.npz`(全3,783,989 eval点)・
> `EXP/exp143` likpf OOF・`EXP/exp122/faults` から**実測**したもの。検算: flat-persistence pooled = **15.909866**
> （公式773ハーネス定数 15.9099 と一致）が全スクリプトで再現＝集計は健全。

---

## 0. 結論（一言）

> **「論文の機構（差分ヒートマップ→多峰MDN→MTP損失）をフルに実装しても、本コンペ指標(pooled RMSE)の
> LB転移する改善はほぼ 0ft」を実測した**。理由は悲観でなく測定値: **我々の予測誤差は"多峰"ではない**。
> 誤差の **60.9% は滑らかな井別DCオフセット**（スカラー1個/井、多峰でない）、**残り39.1%も滑らかなscatter**
> （within の lag-1 自己相関 **0.99997**、"ジャンプ領域"は within-SSE の **0.016%** しかない）。
> 論文が前提とする「複数の離散的地質解釈＝モード」は、我々の誤差の中に**物理的に存在しない**。
>
> ただし**ユーザに渡せる果実は2つ**ある（§5）：
> 1. **本当に効くレバーの再特定**＝「モード/within」でなく「**井別オフセット特徴**」（likpf −0.88ft / kitchen-sink
>    −0.70ft、どちらも diffuse で転移実績）。論文は誤差の**間違った成分**を攻めている。
> 2. **MDNヘッドを作る前に10〜30分で白黒つく desk-check**（§6）。GPU学習に数日溶かす前にユーザ自身が反証可能。

![headroom summary](exp148_headroom_summary.png)

---

## 1. 何を測ったか（接地測定 3本）

論文の4本柱（ヒートマップ入力／多峰MTP出力／合成学習／ahead-of-data）のうち、コンペ価値を決めるのは
**「多峰性が pooled RMSE のどこに効くか」**。これを3角度から実測した。

### 1.1 誤差は多峰か？（multimodal-error-structure）→ **NO**
deployed blend(8.056) の残差を分解（[analyze.py](analyze.py) / [analyze.json](analyze.json)）：

| 成分 | SSE占有 | pooled | 性質 |
|---|---|---|---|
| **between-well**（井別DCオフセット） | **60.9%** | 6.285ft | 滑らかなスカラー1個/井＝**多峰でない** |
| within-well | 39.1% | 5.040ft | — |
| └ うち滑らかscatter | ≈39.1% | — | lag-1 自己相関 **0.99997**＝連続 |
| └ うち**ジャンプ領域**（モードが触れる所） | **within-SSEの0.016%** | — | thr2ft で 185ステップのみ |

- 近-断層点でも within-RMSE は **上がらない**（near 6.31 vs far 6.69, [jumps.json](jumps.json)）＝within誤差は断層由来の多峰でなく**地層面レジストレーションの滑らかなmush**（[[exp106]]）。
- **オラクル**（全点で5アーム pf/uk/hgb/e116/blend から真に最良を選択）でも **4.92ft**、between除去天井 5.04 を **0.12ft しか** 下回らない＝モード選択の天井が低い（[[exp128]] の「選択がボトルネック」を再現）。実装可能な median-of-arms は **+0.61ft 悪化**。

### 1.2 断層なら効くか？（fault-ceiling）→ **頭打ち＆検出不能**
論文が最も勝つのは断層（best-mode MAE 3.08→1.40）。本コンペの断層を実測（[fault_ceiling2.json](fault_ceiling2.json) / [detect.json](detect.json)）：

- 断層 **step band 自体**（±50ft）を完全解決しても pooled **≈0ft 改善**。誤差は step でなく**下流の恒久level shift**にある。
- 最楽観（下流全部を pre-fault baseline へ解決）＝上限 **0.81ft**。だがこれは**断層と無関係な井別DCオフセット**（[[exp105]]/[[exp106]] で irreducible 確定）を一緒に消した数字。
- 断層井 = 全点の **17%** に SSE の **29%** 集中＝**thin-tail**（[[exp124]]/[[exp132]]/[[exp133]] で LB 非転移の型）。
- **leak-free で検出不能**: 断層位置 AUC **0.525**（偶然）、断層井flag AUC 0.614、throw符号 corr **0.14**（[[exp105]] 符号予測不能を再現）。
  → モードを置いても**正しく選べない**（選択の価値関数が無い、[[exp126]]–[[exp128]]）。

### 1.3 likpf の後に MTP特徴の余地は？（likpf-residual-headroom）→ **飽和済**
最強レバー likpf（128-seed lik-PF 読み出し＝多峰PFの圧縮、−0.88ft [[exp143]]）は **MTPモードの先取り**。
その**後に**残るか測定（[mtp_headroom.json](mtp_headroom.json) / [upper_bracket.json](upper_bracket.json)）：

- likpf後の**符号付き**残差を rich spread基底 {seed_std, log, sq, pf-disagree} で回帰 → **R²=0.003**（情報ゼロ）。
- oracle 100-bin f(seed_std) で拾える追加利得 **0.043ft**、ridge **0.017ft**＝どちらも run間ノイズ ±0.5ft 床の内側。
- MTPモードは likpf と**共線**: corr(seed_std, |likpf寄与|)=0.367、likpf は「seed_std が高く base が外していた所」を動かす（corr0.438）＝MTP特徴は [[exp124]] 4thアーム罠（UK共線0.796で梃子ゼロ）の一段深い再来。
- 「seed_std と |残差| の相関 0.34」は**実在するが irreducible**な facies/level誤差が多峰性と**共起**するだけで、符号は回収不能。

---

## 2. 設計した3つの適用案と敵対検証の評定

「論文を効かせる」具体設計を3本作り（各々 §1 の実測値に紐づけ）、転移実績（exp093/124/128/132/133/143）を持つ
敵対レビュアーが**数値を再現して**評定した。**3本とも kill**。

| 設計 | 機構 | 実測の現実利得 | 敵対評定 | kill理由(最強の反論) |
|---|---|---|---|---|
| **A. MTPモード→特徴**（likpf較正版） | モード予測/確率/エントロピーをU2Net/HGBの新ch化 | **0.00ft**(−0.04〜+0.04) | thin-tail-nogo / **kill** | likpfが多峰chを飽和(R²0.003)・共線・残差は井別offset(top5%井=between-SSEの55%) |
| **B. 断層特化特徴** | 差分ヒートマップMDN→「断層尤度/|throw|/zero-cross数」をstacker特徴 | **0.00ft** | thin-tail-nogo / **kill** | **二重kill**=飽和(A)＋thin-tail(断層17%点/29%SSE)・検出AUC≈0.5・符号予測不能 |
| **C. MTP arm + 距離×spread信頼度** | best-mode arm化＋(md_since×seed_std)でpersistence収縮 | **+0.00ft**(−0.01〜+0.02) | thin-tail-nogo / **kill** | 唯一 headroom があった2D shrink(oracle−0.059ft)も**worst-K除外で反転** |

**C の決定打（敵対レビュアーが自分で再現）**: 2D (md_since × seed_std) oracle shrink は確かに −0.0594ft 出る。
だが設計自身の worst-K スクリーンを通すと **+0.0594(全井) → −0.0099(worst5%除外) → −0.0238(10%) → −0.0549(20%)**
＝**利得の100%が worst-5%井に集中し、抜くと反転**。これは [[exp124]](LB+0.43)/[[exp132]]/[[exp133]] と同じ非転移シグネチャ。
対照に **likpf は同スクリーンで +0.88→+0.16(worst20%除外) と生存**＝diffuse の正例。両者の差が「転移する/しない」を分ける。

---

## 3. なぜ論文は良いのに効かないか（機序の核）

論文の指標は **best-mode MAE / NLL**（真値が M 個の候補に**含まれれば**加点）。コンペは **単一予測の pooled RMSE**。

- pooled RMSE を最小化する単一予測は**条件付き平均** E[TVT|data] で、これは MSE 学習の現行 U2Net（[[exp144]] 8.60）が
  既に近似。モードを**平均**すれば条件付き平均に戻り（現行と同じ＝[[exp121]] 平均NO-GO）、**argmax**すれば
  不確実性下でむしろ悪化。**選択**は参照精度で頭打ち（[[exp128]] closest 9.48 > winner 8.06）。
- ＝マルチモーダルの華（候補を広く張る）は、コンペで**一本に畳む段階で価値が消える**。
- そして§1で測ったとおり、**畳む前の段階ですら我々の誤差に多峰構造が無い**（between=スカラー、within=滑らかscatter）。
  論文の前提（離散的な複数地質解釈）が**データに現れない**ので、MTP が読むべきモードがそもそも存在しない。

**＝論文は誤差の"within/多峰"を攻める道具だが、本コンペの誤差は"between/滑らかDCオフセット"が主役**。道具と的が合っていない。

---

## 4. 合成データ（論文の学習基盤）について

論文は2800万合成サンプルが前提。本プロジェクトは合成データをオフセット復元・汎化の両用途で実測 NO-GO 済
（[[synthetic-data-nogo-both-uses]]）。論文の最大の武器（フォワードモデルで真分布を作る）が、本コンペの支配誤差
（テスト井固有のDCオフセット＝私的抽選）には**原理的に届かない**。再提案しない。

---

## 5. ★ それでも論文から持ち帰る2つの果実（建設的結論）

### 果実① レバーの再特定 — 「モード」でなく「井別オフセット特徴」へ
この調査が確定させた最大の収穫は **"どこを攻めれば動くか"**。

- 動かない（測定済 ~0ft）: モード／within構造／多峰読み出し（likpf が既に飽和）／断層救済（thin-tail）。
- **動く（diffuse 転移実績）: 井別 between-offset を当てる特徴**。likpf −0.88ft（[[exp143]]）・kitchen-sink UK+dip
  −0.70ft（[[exp144]]）はいずれも between を埋めて median 井を動かした。
- 残差は今や **70% が between-offset・tail集中**（top5%井=between-SSEの55%, worst井 86454a6f −52ft 等）。
  ここを攻める新特徴＝**held-out井自身の pre-PS アンカー／近傍幾何で井別level offset を推定する**方向（[[exp106]]/[[exp141]] 領域）が、
  論文のモード路線より**桁違いに期待値が高い**。論文を読んだ上での正しい次手はこれ。

### 果実② 較正された不確実性 = 信頼度"出力"（収縮でなく）
論文の真の強みは「不良設定逆問題の不確実性を**較正して出す**」こと。本コンペで実測した最良の不確実性信号は
**2D (md_since × seed_std)**（oracle −0.059ft = 1D の倍）。これは**予測を収縮させる**用途では thin-tail（§2-C）だが、
**per-point の信頼度を出力する**用途（リスク提示・将来の正しいゲート設計・アンサンブル重みの理解）では本物。
収縮に使うな（blend の λ≈1.0 で既に較正済＝収縮はテール過学習）、**信頼度の読み出しに使え**。

---

## 6. ユーザが10〜30分で白黒つけられる desk-check（MDNを作る前に）

「本当に 0 か」をGPU学習なしで**ユーザ自身が反証**できる順序（全て既存 npz と venv で完結）：

1. **STEP-0a（~10分・最も決定的）**: likpf後の符号付き残差（`EXP/exp143/oof_plus_likpf.npz`）を
   MTPプロキシ基底 {seed_std, pf_disagree, log, sq, entropy_proxy} で ridge 回帰。
   **incremental pooled drop > 0.10ft かつ worst-5%井除外で生存**なら先へ。実測予測 **+0.017ft → FAIL（停止）**。
2. **STEP-0b（~10分）**: 差分ヒートマップの **zero-contour数**（`EXP/exp092/_panel.py` は torch不要）を作り、
   seed_std を既に基底に入れた上で **incremental 符号付き R²** を測る。断層特異な非一意性カウントが
   汎用 seed_std を超えるか。**< 0.002 なら NO-GO 記録して終了**。
3. **STEP-1（通った時のみ）**: MTP特徴を `EXP/exp144/features_cache_aug.pkl`(64ch) に追加 → `retrain.py` で
   **同一fold A/B**（[[exp141]]）。合格= **−0.15ft 以上かつ diffuse（median井Δ<0 ＆ worst-K生存, [[exp144]]型）**。
   `[-0.10, +0.10]` は run ノイズ（[[exp145]]）＝NO-GO。

> どの STEP も **flat-persistence 15.909866** の再現をハーネス健全性の検算に使う。
> STEP-0 が通らない限り MDNヘッド学習・LB提出に時間/枠を使わない（実測予測は不通過）。

---

## 7. 成果物

| ファイル | 内容 |
|---|---|
| [analyze.py](analyze.py) / [analyze.json](analyze.json) | between/within分解・spread単調性・within多峰性・ahead-of-data減衰 |
| [point_localization.py](point_localization.py) / [abs_md.npy](abs_md.npy) | md_since→絶対MD復元（断層を eval点に紐付け, 0 NaN/3.78M） |
| [fault_ceiling.py](fault_ceiling.py) / [fault_ceiling2.py](fault_ceiling2.py) / `*.json` | 断層 step band と下流shift の ceiling |
| [detect.py](detect.py) / [detect.json](detect.json) | 断層の leak-free 検出力（AUC・throw相関） |
| [jumps.py](jumps.py) / [jumps.json](jumps.json) | within の lag-1自己相関・ジャンプ領域SSE比 |
| [mtp_headroom.py](mtp_headroom.py) / [upper_bracket.py](upper_bracket.py) / `*.json` | likpf飽和・MTP特徴の上限 bracket |
| [headroom.py](headroom.py) / [headroom.json](headroom.json) | オラクル天井（remove-between/pick-best-arm/decile-shrink） |
| [plot_summary.py](plot_summary.py) / [exp148_headroom_summary.png](exp148_headroom_summary.png) | 4面サマリー図 |

---

## 8. 総括

論文の機構を**本気で実装する前提で設計し、その headroom を実データで測った**。結果は悲観でなく測定値で
**LB転移する利得 ≈ 0ft**。核心は「我々の誤差が多峰でない（61% 滑らかDCオフセット＋39% 滑らかscatter）」こと、
そして「多峰読み出しは likpf が既に飽和させた」こと。**論文は誤差の間違った成分（within/モード）を攻めている**。

価値ある持ち帰り＝**攻め所の再特定**：時間を使うなら論文のモード路線でなく、**井別オフセットを当てる diffuse 特徴**
（果実①, likpf/kitchen-sink の系譜）か、**較正不確実性の"出力"**（果実②）。そして MDNヘッドを作る前に
**§6 の10分 desk-check で反証**できる——これがこの調査が user に渡す最大の実利（数日のGPU節約）。
