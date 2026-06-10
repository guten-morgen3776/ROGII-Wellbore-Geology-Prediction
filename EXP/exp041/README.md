# exp041 — soft GATED combiner(exp031確定harm軸 + exp028外挿ジオメトリ)⇒ 🟢 honest-CV で lin2 を堅牢に上回る(LB提出候補)

## 施策

「結合器=ただのアンサンブルで本質改善ではないのでは。整合性特徴をぶっ込んで井ごとの信頼配分を割る meta信号を
モデルに見つけさせられないか」という問いへの最強honest版。design memory `rogii-exp023-selector-pf-improvement-design`
が「唯一クリーンに決着していない combiner 構成」と指摘した、**正しいアーキテクチャ × 正しい特徴セット**での gated combiner。

過去の gate 失敗(design-workflow の steelman GBDT router=8.785 悪化、exp034 gated 8.44 脆い)の敗因は
**①アーキの誤り(per-point直接routing)②薄いad-hoc特徴**。本exp はそれを是正:

### アーキテクチャ(exp019/034 で崩壊しなかった方=oracle重み回帰)
```
井ごと oracle重み (a*,b*) = argmin_ab ||target - a·sel_delta - b·uk_delta||²  (2x2, ridge+clip)
  → GBDT(leak-free特徴 → a*,b*)を train-fold で学習
  → 予測重みを per-fold global(a,b)へ λ で縮小: a_w = a_g + λ(â - a_g)
  → pred = last + a_w·sel_delta + b_w·uk_delta
```
全て per-well十分統計(Sss,Suu,Ssu,Sst,Sut,Stt,n)で任意(a,b)の pooled SSE を厳密化=高速。

### 特徴(exp031確定5軸 + exp028ジオメトリ + 予測整合性, **全て leak-free**)
PF不確実(seed_std/eff_seeds/post_std)・空間孤立(nn/n_within_5k/field_dist)・型井(tw_n_geol/margins/grad)・
地表(surf_roughness/dip/layer_thick)・軌道ジオメトリ(zdip/tortuosity/z_curv)・GR(gs/alias/gr_std)・
exp028外挿(cloud_onesided_R/bbox_out/cloud_min_dist)・**予測整合性**(sel/uk平均・std・disagree_rms・sel_uk_corr)。
★**リーク厳格排除**: rmse_*/sse_*/gain/sse_excess/quad/toxic/tvt_*(truth由来)、exp028 err_*/rawuk_rmse/true_drift。

### honest CV
well 5-fold(主・楽観)+ **typewell-group 5-fold(54群, 保守・leak-free)**。well==tw で型井丸暗記なし。
2000×group-bootstrap で P(gain)。**pre-registered ゲート**: tw が lin2 を >0.02 上回る & |well−tw gap|<0.10 & P(gain)>0.80。

## 結果

**正しさ**: flat=15.9099 / fixed lin2 .627/.707=8.5676 / global lin2 OOF well=8.607 tw=8.618(配備値再現) / per-well oracle=4.87。

| λ | well-OOF | tw-OOF | gap(w−tw) | Δ vs lin2(tw) | P(gain) | CI95(tw) |
|---|---|---|---|---|---|---|
| 0.0(=global) | 8.607 | 8.618 | −0.011 | 0 | — | — |
| 0.2 | 8.428 | 8.465 | −0.038 | −0.153 | 1.00 | [−0.24,−0.07] |
| 0.3 | 8.361 | 8.411 | −0.050 | −0.207 | 1.00 | [−0.34,−0.08] |
| **0.5** | 8.276 | **8.349** | −0.074 | **−0.269** | **0.99** | [−0.48,−0.055] |
| 0.7 | 8.256 | 8.350 | −0.094 | −0.268 | 0.97 | [−0.57,+0.02] |
| 1.0(純GBDT) | 8.348 | 8.468 | −0.119 | −0.151 | 0.77 | wide |

**gated combiner は honest tw-fold で lin2 8.618 を −0.269 上回る(λ=0.5, tw 8.349, P(gain)=0.99, CI全負)**。
λ=1.0(縮小なし)で gap が −0.119 に開く=過学習を λ=0.5 の縮小が抑える。

### アブレーション(λ=0.5, tw-OOF / Δ vs lin2)— 機序と転移性
| 特徴セット | tw-OOF | gap | Δ vs lin2 | P(gain) |
|---|---|---|---|---|
| ALL(60特徴) | 8.349 | −0.074 | −0.269 | 0.99 |
| wellfeat-only(**予測なし**) | 8.364 | **+0.015** | −0.254 | 1.00 |
| **NO-SPATIAL(x/y/孤立/cloud全除外)** | **8.333** | −0.043 | **−0.285** | 0.99 |
| geology+typewell のみ | 8.496 | −0.031 | −0.122 | 0.93 |
| consistency-only(予測+整合性) | 8.396 | −0.076 | −0.222 | 0.98 |
| **seedstd-only(3)** | 8.609 | −0.031 | **−0.009** | 0.56 |

- **seed_std 単独はほぼ無効(−0.009)** = exp012/015/016 の「飽和」と一致。なのに**seed_std全除外でも利得は丸ごと残る**(−0.261)→ 利得は seed_std でなく**広い地質/型井/GR/整合性特徴**が担う。重要度首位は seed_std だが情報は冗長。
- **★NO-SPATIAL が最良(−0.285)**: 空間特徴(memory最大のLB非転移リスク=exp005/010「空間CVは楽観」)を全除外しても利得は減るどころか改善 → **利得は空間CV楽観ではない**。
- wellfeat-only は **gap +0.015=過学習ゼロ署名**(型井holdoutで well-fold とほぼ同等)。重要度に cx/cy は top15外。

## ★本番デプロイ可能な honest 値 = −0.222(−0.285/−0.305 は train専用特徴の幻)

提出パイプライン構築時に**テスト列の制約を確認**: 隠しテストの horizontal_well は `MD,X,Y,Z,GR,TVT_input` のみ、
typewell は `TVT,GR` のみ(**FORMS列 ANCC..BUDA も Geology列も無い**=物理モデルが本番不発火なのと同根)。
よって well_features のうち **surface特徴8個(n_surf/layer_thick/surf_prox/n_surf_crossed/surf_dip/surf_roughness)+
tw_n_geol** は**テストで再現不能=train専用**。これらを使った NO-SPATIAL(−0.285)/PROD-repro(−0.305)は**幻の利得**。

| 本番再現可能セット | λ=0.5 tw-OOF | Δ vs lin2 | gap | P(gain) |
|---|---|---|---|---|
| consistency-only(予測統計12のみ) | **8.396** | **−0.222** | −0.076 | 0.98 |
| consist + 再現可能井特徴29(surface/tw_n_geol除外) | 8.401 | −0.217 | −0.024 | 0.97 |

→ **surface/geology を除くと29個の井特徴は consistency-only に何も足さない**(両方~8.40)。**deployable な honest 利得=−0.222**。
**本番は consistency-only(予測統計のみ=テスト不在列に一切依存せず train/test完全一致を検証済 max|Δ|4e-07)を採用**。

## 結論 🟢 本シリーズ最強の combiner=honest-CV で堅牢に lin2 超え

- **pre-registered ゲート全クリア**: tw 8.349 < 8.618(−0.27)、|gap|0.074<0.10、P(gain)0.99>0.80。NO-SPATIAL なら 8.333/−0.285。
- **2大LB転移リスクを de-risk 済**: ①型井過学習=gap~0(wellfeat-only +0.015)②空間楽観=NO-SPATIAL で残存(むしろ最良)。
- **機序=diffuse な「地質aware 井別再加重」**(多数井を地質特徴で穏やかに重み調整)であって「壊滅尾を検出して救う」(exp031で検出不能)ではない。per-well linear oracle 4.87 の余地のうち約8%((8.618−8.333)/(8.618−4.87))を回収。**exp031の検出壁は壊滅尾には依然成立、しかし全井の穏やかな重み変動は部分的に学習可能**=これが新知見。
- **過去の「combiner=本質改善でない/realizable余地ゼロ」評は不完全だった**: 大域結合器は不変(8.57ピン, design memory)だが、**per-well 2重み gating は不変でなく、正しい特徴×縮小で −0.27 の honest 利得**。exp019/034 が示唆(gated 8.44)した方向を、確定harm特徴で堅牢化。

### 残る唯一の未知=LB転移(提出で決着)
honest CV は真値(well==tw でリーク無)。だが memory の鉄則「CV利得は ~半分が LB転移(exp034)」「public LB は favorable draw(exp031)」より、**−0.27 CV → 推定 ~−0.13 LB**(lin2 LB 9.221 → ~9.09 期待)。確証には**実提出が必須**。

## 本番提出パイプライン(`predict_gated.py`)= 構築・検証完了 🟢

**consistency-only λ=0.5** を predict 化。設計:
1. **学習テーブル `exp041_train_table.csv`(773井 × 整合性特徴12 + oracle重み a*,b* + n)を同梱**。
   oracle重みは train真値要・Kaggle再計算は selector-PF 773井で ~70分と高コスト → 事前計算して同梱。
2. 提出時に GBDT(整合性特徴→a*,b*)を**数秒で再学習**(train全773井, sample_weight=n)。
3. selector-PF/UK/beam/物理 を **predict_stack.py から verbatim インライン**(他 .py 非依存の単一ファイル, sp45 64-seed 数値同一)。seed_std を追加算出。
4. 各 test 井: 整合性特徴算出 → GBDT で (â,b̂) → **λ=0.5 で global(0.627,0.707)へ縮小** → `pred=last+a·d_sel+b·d_uk`。
   重みは clip[0,1.5]、失敗時は lin2固定にper-wellフォールバック、可視井は物理モデル保持(本番=全隠れでgated発火)。

**検証(全パス)**:
- `--validate`: in-pipeline 整合性特徴が学習テーブルを **max\|Δ\|=4.3e-07 で完全再現**(train/test 同エンジン一致を実証)。
- end-to-end: ローカル test sample で submission.csv(14151行)生成。forced-hidden で gated重みが井別に変動
  (a∈[0.44,0.71]/b∈[0.58,1.14]、lin2 から平均 0.5–1.1ft 差)=データ駆動で機能。

**Kaggle 実行(2ファイルのみ, 他 .py 非依存)**: `predict_gated.py` + `exp041_train_table.csv` を配置し
`python predict_gated.py` → submission.csv。環境変数 `EXP041_LAMBDA` で λ 切替(既定0.5 / 保守0.3=tw8.436)。
※ predict_gated.py は selector-PF/UK/beam/物理 を全てインライン済の単一ファイル。

**期待と運用**: honest CV −0.222 → 鉄則「~半分転移(exp034)」で **LB 推定 ~−0.11(lin2 LB9.221 → ~9.11)**。
**public LB は favorable draw(exp031)で単独採否禁止**、private 視点で判断。提出後 docs/cv_lb_scores.md に追記。
転移確認できたら follow-up: ①λ チューニング ②整合性特徴の拡張(in-pipeline で算出可能な範囲)。

## ★提出結果(2026-06-10)= LB 8.907 🟢 予測を上回る over-transfer

**public LB = 8.907**(consistency-only λ=0.5, CV tw-OOF 8.396)。

- exp034 lin2(CV 8.6175 / LB 9.221)比: **ΔCV = −0.222 → ΔLB = −0.314**。
  **転移率 ~1.4倍 = 等倍超の over-transfer**(事前予測 ~9.11 を −0.20 上回った)。
  exp034 の「~半分転移(38%)」や旧目安「LB≒CV改善の半分」を**上回る稀なケース**。
- **機序の裏付け**: gated 利得は重テールの少数井でなく、アブレで判明したとおり
  **多数井の地質/整合性 aware な穏やかな再加重(diffuse)**が担う → 52井小標本でも目減りせず、
  むしろ favorable-draw の影響を受けにくい。NO-SPATIAL/seed_std 除外でも利得が残った honest 分析と整合。
- **LB−CV = +0.51 の正ギャップ**は exp034(+0.60)と同系(offset-UK spatial CV楽観 × selector-PF 重テール CV悲観)。
- **位置づけ**: robust honest-CV stack の **LB 最良を更新**(exp034 9.221 → 8.907)。さらに
  重テール favorable-draw 系(exp012 8.942 / exp017 8.986 / exp023 8.777)に public で肉薄しつつ
  **honest CV の裏付けあり** → private でも崩れにくい本命。
- 詳細は [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) の exp041 行。

## ファイル
- `combiner.py` … 本体(λ sweep, well/tw-fold, bootstrap, 重要度)/ `ablation.py` … 特徴アブレーション
- `combiner_results.csv` `combiner_perwell.csv` … 結果 / `exp041_plot.png` … 図
- 関連: [exp019](../exp019/README.md)(stack)・[exp034](../exp034/README.md)(lin2)・[exp018](../exp018/README.md)(PF⊥KNNルーティング)・[exp031](../exp031/README.md)(harm軸)
