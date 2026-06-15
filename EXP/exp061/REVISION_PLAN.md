# exp061 修正計画書 — コストボリュームに「変化率(dGR)」を組込み + 連鎖律(フルカーブ)整合損失

exp060（CNN-SDF コストボリューム化）の **Stage 0 / Stage 1 とも honest-CV ≈ 15（persistence 床）で失敗**を受けた
リベンジ設計。ユーザ提案の2点を [exp050](../exp050/README.md) の知見で裏づけて具体化する。**本書は設計案（実装は次段）。**

---

## 0. 結論先出し

- **exp060 が動かなかった核心 = コストボリュームを「生 GR *値* のコサイン類似度」で作ったこと。** GR の *値* は
  エイリアスで地質位置をほぼ決めない（[exp050](../exp050/README.md): `corr(GR値, 地質位置)=+0.06`）。識別信号は
  **GR の *変化率*（適度に平滑化した勾配）**にある。
- **修正A — dGR コストボリューム**: 専用チャネルを足す。**GR記述子 3ch ＋ dGR記述子 3ch = [6,T,W]**。
  値コサインと変化率コサインが**別セル**で並ぶので、後段 UNet が両者を別々に重み付けできる。
- **修正B — 連鎖律(フルカーブ積分)整合損失**: 軌跡を（微分可能に）デコード後、その軌跡が連鎖律と整合するかを
  損失で閉じる。**局所接線 `GR'·ΔTVT`(corr 0.24) でなくフルカーブ積分 `GR_tw(TVT後)−GR_tw(TVT前)`(corr 0.37)**
  を使う（exp050 §追補2）。`loss += w·robust(ΔGR_pred − ΔGR_obs)`。
- ★**正直な天井見積り**: これらは GR 相関ファミリーの施策で、天井は **≈PF 11.08 / aliasing 壁(AUC~0.70)**。
  狙いは「**persistence 床(15) → GR/PF ティアへ動かす**」ことであって、空間スタック(8.57)突破ではない。
  **採否は raw CV でなく honest 773-CV OOF 残差の 対 lin2(8.57) 直交性**（exp060 の `oof_orthogonality.py` 流用）。

---

## 1. なぜ exp060 は失敗したか（何を直すか）

| 観測 | 解釈 | 本書の対処 |
|---|---|---|
| Stage 0（cost 1ch・損失そのまま）で val が 15 から動かない | proposal §6 の判定では「**表現が足りない**」。生 GR 値コサインは転移する識別信号を足せていない（値=エイリアス）| **A: 入力の信号を「値」から「変化率」へ** |
| Stage 1（全部入り）でも 15 | 値ベース cost + prior + aux でも床。SDF-MSE↓でも Viterbi 軌跡は床（objective–metric 乖離, exp043/045）| **B: 軌跡そのものに物理(連鎖律)整合を課す損失** |

→ exp050 が「**値はダメ・変化はいける（ただし感度ゲート/平滑化が要る）**」を実測済み。その2つのレバー
（dGR チャネル / フルカーブ連鎖律）を exp061 で投入する。

---

## 2. 修正A — dGR コストボリューム（値 3ch + 変化率 3ch = 6ch）

### 2.1 何を足すか
exp060 は `cost = cosine(desc(GR_tw), desc(GR_h))` の 3スケール = 3ch だった。exp061 は **記述子を2系統**持つ:

```
desc_val (Siamese)  : GR_tw,  GR_h_fine            → cosine ×3スケール → cost_val [3,T,W]
desc_dgr (Siamese)  : dGR_tw, dGR_h_fine           → cosine ×3スケール → cost_dgr [3,T,W]
cost = concat([cost_val, cost_dgr], dim=1)          → [6,T,W]
```

- **別チャネルにする理由（ユーザ指定）**: 値コサインと変化率コサインを混ぜずに並べると、後段が
  「この井/この帯では変化率を信じ、別では値を」と**別々に重み付け**できる。混ぜると分離不能。
- `in_c = 21(panel) + 6(cost) + 1(dead-reckoning prior) = 28`（Stage1相当）。

### 2.2 dGR の作り方（exp050 の処方に従う）
- **平滑化が必須**: 生 GR の差分はノイズ床(~4GR)に埋もれる。exp050 smoothing sweep の**スイートスポット σ≈6–8ft**
  でガウシアン平滑 → 勾配。`dGR = grad( gaussian_smooth(GR, σ) )`。
  - 型井: 0.5ft 格子なので σ_rows = σ_ft/0.5（σ8ft→16行）。`dGR_tw = d(GR_tw_smooth)/d(TVT)`。
  - 水平: fine ~1ft 格子（exp060 の `h_gr_fine`, 長さ W·H_S=12288）を σ 平滑 → 勾配 `dGR_h_fine`。
- **リークフリー**: GR のみ使用（GR は評価ゾーンでも観測可）。TVT 不使用。
- **フリップ整合（実装注意）**: 水平フリップ時、dGR は**反転＋符号反転** `dGR_h_fine ← −dGR_h_fine[::-1]`
  （`d/d(逆MD) = −(d/dMD) を反転`）。型井 dGR は T軸なのでフリップ不変。← smoke で検証必須。
- σ は config（`CV_DGR_SMOOTH_SIGMA`）。ablation で {4,6,8,12} 掃引（exp050 では σ48 で崩壊＝過平滑に注意）。

### 2.3 設計判断・ablation
- **値 3ch を残すか**: ユーザ案どおり**残す**（値も型井位置の弱い手がかり・後段が選べる）。ただし
  **ablation で dGR-only(値抜き 3ch)** も測り、値が害/無益なら落とす。
- desc_val と desc_dgr は別重み（モダリティが違う）。計算コスト増（fine 12288 × 2記述子 × 3スケール）に注意 →
  §6 でコスト見積り。

---

## 3. 修正B — 連鎖律(フルカーブ積分)整合損失

### 3.1 定式化（ユーザ指定）
```
予測軌跡 TVT(p)（列 p ごと）から
  ΔGR_pred(p) = GR_tw_smooth( TVT(p+δ) ) − GR_tw_smooth( TVT(p) )      # ★フルカーブ積分（接線でなく曲線評価）
  ΔGR_obs(p)  = GR_h_smooth(p+δ)        − GR_h_smooth(p)               # 観測（leak-free）
loss += w · robust( norm(ΔGR_pred) − norm(ΔGR_obs) )                   # eval列のみ・複数δ平均
```
- **フルカーブが肝**: `GR_tw_smooth(·)` を予測 TVT で**評価して差を取る**＝typewell 曲線の非線形(鋭さ)を丸ごと使う。
  exp050: 局所接線 corr 0.24 → フルカーブ corr **0.37**/gain 0.62。だから接線版でなくこの形にする。

### 3.2 微分可能デコード（必須）
Viterbi は非微分。学習で損失を SDF へ流すため **soft-argmin 期待 TVT** を使う:
```
p_ij = softmax_i( −|sdf[i,j]| / τ_chain )            # 列 j で型井行 i の確率（padded行マスク）
TVT_soft(j) = Σ_i p_ij · t_seg_tvt(i)                # (B,W) 微分可能な予測軌跡
GR_tw_smooth(TVT_soft) = 微分可能1D線形補間( (t_seg_tvt ソート, t_gr_smooth) , TVT_soft )
```
- `GR_tw_smooth` は型井クロップ (t_seg_tvt, σ平滑 t_gr) への補間。TVT_soft は t_seg_tvt の凸結合なのでクロップ域内（外挿なし）。
- **ghost への作用**: 2峰の中間に出る soft-argmin 幽霊は `GR_tw(中間)` が観測と不整合 → 本損失が**幽霊を罰し
  峰へ commit させる**（望ましい副作用）。ただし τ_chain 感度に注意（過大τ→幽霊支配）。

### 3.3 スケール・正規化・ロバスト化
- **δ**: 列ステップ。exp050 の中距離（実効 16–32ft）が最良 → δ∈{1,2} 列（1列≈16ft）。複数δ平均。
- **GR スケール不一致**: 型井 GR と水平 GR は affine 差がありうる（exp037）。**差分 ΔGR で加法オフセットは相殺**、
  残る乗法スケールは **per-well のロバストスケール(MAD)で正規化**してから比較（`norm(x)=x/(MAD+eps)`）。
- **robust**: Huber（~4GR 横不均質ノイズ床の外れ値に頑健）。
- **重み/マスク**: 評価ゾーン列のみ（scored）。`w=CHAIN_W`。任意で `|ΔGR_obs|` 上位（高 SNR=急峻×大移動）を重く。

### 3.4 ★リークフリー性と「向きコインフリップ」回避の整理（exp050 の訂正を踏まえる）
- **leak-free**: TVT_soft=予測 / ΔGR_obs=観測GR / GR_tw=既知typewell。**真 TVT を一切使わない**＝
  ラベル無しで held-out でも効く**自己教師(self-consistency)**。汎化壁(exp046)を直接突ける点が本損失の強み。
- ★**exp050 の重要訂正との関係**: exp050 は「**向き(WHICH WAY)の *逆* 回収は真TVTを知る時(oracle)だけ・
  運用ではコイン0.50**」を示した。本損失はそれと別物＝**順(forward)方向の整合罰**（候補軌跡が生む GR 変化が
  観測と合うか）。逆問題(ΔGRから向きを当てる)でなく、PF の GR 尤度を ΔGR 空間で課すのと同義なのでコインフリップを
  踏まない。**ただし同じ SNR 床(~4GR)・aliasing 天井(AUC~0.70)に拘束**＝利得は急峻×大移動域に限定・控えめ。

### 3.5 （任意・補完）テスト時 k-best 再ランク
学習損失(B)に加え、推論で **Viterbi の k-best 経路を chain 整合スコアで再ランク**する手も（非微分・decode側）。
exp049 が「k-best 再ランクが中核リスク」と指摘した筋。まずは B(学習損失)を主、k-best は後続オプション。

---

## 4. 統合損失

```
loss = do_masked_hybrid_loss(SDF, 真SDF)                       # 既存(MSE+0.5L1+谷重み)
     + CV_AUX_W   · column_match_ce(match_logits[6ch由来])      # 既存(相関面の列内競争)
     + CHAIN_W    · chain_rule_consistency(soft軌跡, GR_tw, GR_obs)   # ★新規(修正B)
```

---

## 5. 実装差分（exp060 → exp061）

> 実装は exp060/_build を土台にコピーして改修（exp061/_build）。**全新flag OFF で exp060 と完全一致**を不変条件に。

| ファイル | 追加 |
|---|---|
| `config.py` | `CV_USE_DGR`(bool) / `CV_DGR_SMOOTH_SIGMA`(ft,既定6) / `CHAIN_W`(既定0) / `CHAIN_DELTAS`((1,2)) / `CHAIN_TAU` / `CHAIN_SMOOTH_SIGMA`(ft,既定6) / `CHAIN_HUBER` / `CHAIN_EVAL_ONLY`(True)。`cv_extra_channels` を `len(scales)*(2 if CV_USE_DGR else 1) + (1 if prior)` に更新。STAGE プリセットに dGR/chain を追加 |
| `dataset.py` | `t_dgr`(T) / `h_dgr_fine`(W·H_S) を供給（σ平滑→勾配・**フリップは符号反転**）。`t_gr_chain`(σ平滑 typewell GR, クロップ) / `h_gr_chain`(σ平滑 水平GR, 列) を chain 損失用に供給 |
| `cost_volume_sdf.py` | `desc_dgr` 追加・`build_cost_volume` を値/変化率で2回・concat 6ch。`differentiable_interp(curve_tvt,curve_gr, q)` と `chain_rule_consistency(...)` を追加 |
| `model.py` | cv_front が 6ch cost を返す・in_c=28・forward で soft-argmin TVT_soft → chain 損失を sdf_loss に加算（`CHAIN_W>0` 時） |
| `smoke_test.py` | 6ch cost shape / dGR leak-free / **dGR flip=符号反転** / soft軌跡が sdf に勾配 / chain 損失 finite & **真TVT不使用(leak-free)** / 全flag off=exp060 パリティ |

---

## 6. 段階実験計画（honest 54-group CV・OOF直交性で判定）

| 段 | 設定 | 目的・判定 |
|---|---|---|
| **A1** | dGR cost 6ch（値+変化率）, chain off | exp060 と同じ「val が 15 から動くか」ゲート。動けば変化率が効く |
| **A2** | dGR-only cost 3ch（値抜き） | 値チャネルの寄与/害を切り分け |
| **A3** | σ ∈ {4,6,8,12} 掃引 | 平滑スイートスポット確認（exp050 σ6-8 予想） |
| **B1** | A の最良 + chain loss（δ,τ,w 掃引） | 連鎖律整合の上積み。象限別(wander×不安定)で効きを見る |
| **B2** | (任意) テスト時 k-best 再ランク | 学習なしの decode 改善 |

各段で `oof_predictions.parquet` → **`oof_orthogonality.py` で 対 lin2(8.57) 増分**（採否ゲート）。
クリーン比較は `ABLATION_FIXED_EPOCHS=12`。

---

## 7. リスクと失敗時の解釈

- **dGR cost でも床(15)なら**: GR 系の識別天井(aliasing, exp031/050)が真の壁で、入力工夫では破れない →
  **GR 相関ファミリー打ち止め**を確定（exp042–046 の汎化壁結論を強化）。本命はオフセット井空間へ。
- **chain loss が flat に寄せる罠**: body は ΔGR_obs≈0（ΔTVT≈0）。Huber + per-well 正規化 + 高SNR重みで緩和、
  ablation で確認。flat へ崩れたら w/δ/τ を見直し。
- **soft-argmin ghost**: chain 損失が罰する想定だが τ_chain 感度。soft 期待TVT の幽霊は exp045 でも既知 → τ 掃引。
- **train(soft-argmin)↔infer(Viterbi) 乖離**: 損失は soft、推論は Viterbi。SDF 場を整える前提だが gap はあり →
  必要なら soft-DP/k-best(B2) で詰める。
- **計算コスト**: 2記述子 × fine 12288 × 3スケール。重ければ (a) dGR-only、(b) fine 長を抑える、(c) scale 削減。

---

## 8. 検証・受入基準

- **smoke（全 PASS が実装完了の条件）**: §5 の項目（特に dGR フリップ符号・chain の真TVT不使用・全flag off パリティ）。
- **honest CV**: 54-group（exp060 と同じ外部 CSV 自動探索）。pooled persistence 15.9099 一致で集計検算。
- **★採否**: raw CV でなく **honest OOF 残差の 対 lin2(8.57) 直交性 + 非負3アーム refit 増分**（`oof_orthogonality.py`）。
  GR 系単体が 15→改善しても、既存スタックと脱相関でなければ寄与ゼロ（結合器不変性, exp034/041）。

---

## 9. 根拠（exp050 実測値・全773井）

| 量 | 値 | 含意 |
|---|---|---|
| corr(GR値, 地質位置) | **+0.06** | 値はエイリアス＝無情報 → cost を値だけで作る exp060 が動かない理由 |
| corr(局所接線 GR'·ΔTVT, 観測ΔGR) | +0.24 (W8) / 0.28 (W5) | 接線でもやや効く |
| **corr(フルカーブ ΔGR_tw, 観測ΔGR)** | **0.367** / gain 0.62 | ★chain 損失はフルカーブ形を使う |
| 横不均質ノイズ床 median\|ΔGR\|(移動≈0) | **~4.06 GR**（全40%） | robust 化・正規化が必須・利得が限定される天井 |
| 平滑化スイートスポット | **σ≈6–8ft**（過平滑 σ48 で崩壊） | dGR・chain の平滑 σ 既定 6–8 |
| WHICH WAY 向き正答 | oracle 0.86 / **運用(persistence位置) 0.50=コイン** | 逆問題は不能。本損失は**順方向整合**で回避（§3.4） |
| 検出 AUC 天井 | **~0.70**（coherence² 0.45=aliasing壁） | GR 系の構造的上限 |

---

## 10. ファイル（予定）
`REVISION_PLAN.md`(本書) / `_build/`(config/dataset/cost_volume_sdf/model/train/infer/smoke_test, exp060から改修) /
`lb-cnn-sdf-train-exp061-*.ipynb` / 検証は exp060 の `oof_orthogonality.py`・`quadrant_analysis.py`・`window_clip_check.py` 流用。
関連: [exp050](../exp050/README.md)（dGR/連鎖律の実測根拠）/ [exp060](../exp060/README.md)（土台・失敗・採否軸）/
exp031・exp037（GRエイリアス壁）/ exp034・exp041（結合器不変性=採否軸）。
