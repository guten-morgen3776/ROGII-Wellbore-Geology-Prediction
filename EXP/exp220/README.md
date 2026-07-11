# exp220 — SEGN(cost-map)再現: 「新規脱相関アームか / WARP・PFの再パラメータ化か」を最小コストで確定

> 対象writeup: [writeups/segn_cost_map_tvt.md](../../writeups/segn_cost_map_tvt.md)（Vishal Kishore, public LB 6.1）
> 要約/照合: [summary_segn_cost_map_tvt_ja.md](../../writeups/summary_segn_cost_map_tvt_ja.md) / [investigation_segn_cost_map_tvt_ja.md](../../writeups/investigation_segn_cost_map_tvt_ja.md)
> 設計: 13エージェント設計ワークフロー(scout→design→judge→synthesize)の統合結果。

## 施策(何を・なぜ)

SEGN を**我々の環境で再現**し、その中核機構が我々のスタックに何を足すかを確定する。SEGN の掲示スコア(standalone ~6.7 / blend 6.1)は**別環境かつ公開成果物(sp45/fleongg)ブレンド**で我々には**転移しない**(我々のアームは honest CV ~9–11 / LB ~8、team最良 exp213 7.348)。従って狙いは**スコアの模倣ではなく、SEGN の"cost-map + mean-decode + 学習fusion"が exp213 ブレンドに脱相関アームを1本足せるか**である。

### ★KEY QUESTION(この exp が答えるべき唯一の問い)

> SEGN の **学習 cost-map + 事後平均デコード** trunk は、
> **(A) 新しい脱相関アーム**(WARP がそうだったように)なのか、
> **(B) 我々が既に持つ PF/尤度族 + 点回帰 WARP の再パラメータ化**(cost-map+mean ≒ PF、mean>mode は汎用readoutアーティファクト)なのか。

判断軸は **standalone RMSE ではなく**、exp213 の5アーム Gram に足したときの **honest 773 CV blend-uplift + rho-between**。WARP が枠を得たのと同じ物差し(exp209 8.009 → exp213 7.348)。

## SEGN 分解 → 我々のリポジトリ対応

| SEGN 部品 | 我々の既存 | 新規性 |
|---|---|---|
| cost-map `C_t(z)` over 候補TVT | **PF grid**(exp160 `_build_grid`/`_interp1`, exp180 GPU)= 候補TVT上の GR-emission 尤度そのもの | 低(枠組みは既存) |
| 事後平均デコード `Σp·z` | PF weighted-mean decode(`out_pred`) | 低 |
| mode/DP デコードの脆さ | exp073/122/159(GR argmin/NCC は非一意), exp199(winner-take-all) | 低(既知) |
| AR chunked trunk(dTVT積分) | **WARP**(exp204 `warp_model.py`, exp207) | 中 |
| bilinear TCN×typewell ch | WARP は `TypewellCrossAttn` を既に持つ / likpf(exp143)は cosine 側 | **中〜高(唯一の新規候補)** |
| multi-head cosine matching ch | likpf(exp143), multi_scale_ncc(exp140) | 中 |
| 学習 soft fusion gate | exp168(per-well gate), exp211(gate dis), exp191 | 中(我々は cross-arm 不一致 AUC0.98 を持つ=SEGN gate の弱点を補える) |
| K仮説アンカー選択 | exp127/128(選択の壁: oracle天井でも blend −0.26のみ), exp199 | 低(未出荷は同じ壁) |
| gain補正(g·Δ+b) | exp089(shrinkは律速でない)/exp153/196/197/208(gainはtest特徴不可視 r≈−0.11) | **NO-GO(SEGN の r=−0.107 が我々を追認)** |
| 脱相関外部ブレンド | exp178/201/211/213 | ─ |

要するに **cost-map・mean-decode・K仮説・gain補正は我々が既に踏破/否定済**。**唯一の新規レバー候補は「学習した bilinear TCN×typewell マッチ・ストリーム」が {PF, U2Net, WARP, HGB} と脱相関した信号を運ぶか**。

## North Star(採用条件)

exp213 の5アーム `{pf, hgb, cnn, warp, pers}` に `segn` を6本目として足し、**6アーム affine_box(min-priv)の honest 773 CV が5アームを上回り**、かつ `strategies213.boot_transfer` で **P(improve) ≥ 0.9 かつ p95 < 0**(exp124/132/133/149 の thin-tail 基準クリア)。
※脱相関源があるとすれば、それは学習マッチャが運ぶ**井間 level 信号**(exp143 likpf between-well +0.80)であって shape ではない(within-well は U2Net で既出)。exp153/196/197/208 と整合。

## 段階(最も安く情報が出る順=無駄打ち回避、exp012鉄則+過投下回避)

> 段階は「早期に打ち切るためのゲート」ではなく**最小コストで真値に到達するための順序**。各段は**実測**を出し、採否は honest CV + bootstrap で**データが決める**(thin-tail は分散であって期待0ではない=即NO-GO断定はしない)。上位の芽(脱相関アーム)は負け実験で潰さない。

### Stage 0 — FREE(学習なし): cost-map decode の mean vs mode を我々のデータで確認
- **build**: [decode_meanmode.py](decode_meanmode.py)。PF grid emission(exp160)から候補TVT上の**固定 cost-map**を各評価点に張り、mode(argmin)/mean(Σp·z)/soft でデコード → 773 pooled RMSE。persistence(15.9099検算)/PF arm(exp201 base)と併置。rho(mean-decode, PF)。
- **狙い**: SEGN の「同trunkで mode→mean が 15.17→11.36」の**方向**を無料で再現し、cost-map枠組み自体は我々の PF と同型で mean-decode は汎用readoutであることを settled fact 化。GR argmin の非一意性(exp073/122/159)と接続。
- **where**: local(exp008 venv, 秒〜分)。

### Stage 1 — 安い fold0 collapse ゲート: armR(readout)‖ armC(channel) を FREE WARP 対照で並行A/B
- **armR(readout probe)** = [warp_costmap_head.py](warp_costmap_head.py): 凍結 WARP backbone + **分布ヘッド** Conv1d(64,K) 絶対offsetビン(K=161, ±80ft@1ft) → softmax 事後平均デコード + soft-binned-CE(+小 aux RMSE-on-mean, λ報告)。「学習 cost-map+mean は点回帰WARPに崩壊するか?」
- **armC(channel probe)** = [warp_segn_model.py](warp_segn_model.py)+[bilinear_match.py](bilinear_match.py): WARP の cumsum 点ヘッド+loss を**bit同一**に保ち、**bilinear TCN×typewell マッチ・ストリーム**(matched_delta/confidence/margin/entropy を ~4入力ch, in_ch 15→19)を追加。`--no-bilinear/--no-gate` ablation。「学習マッチchは WARP と脱相関して情報を足すか?」
- **対照 A** = exp207 `oof_raw.npz`(FREE, 再学習なし, CV 11.309, PF corr 0.378)。
- **判定は rho のみ**(fold0 の絶対RMSEは heavy-tail脆弱=exp012。采否には使わない)。両armとも **~100ep収束**が必須(exp207: 40epは undertraining で偽値)。
- **where**: local(MPS, arm ~30–60分/本; armR の K=161 softmax は memory重→必要なら Kaggle)。

### Stage 2 — 采否: full 5-fold 773 honest OOF + exp213 6アーム blend uplift
- **build**: [train_segn.py](train_segn.py)(生存config を exp140 recovered_fold で 5-fold×~100ep, patience-7 early-stop=正則化のみ, CV-min checkpoint選択はしない=exp210)→ [build_segn_oof.py](build_segn_oof.py)(exp034 canonical順 `oof_segn.npz`, flat==15.9099 hard-assert)→ [blend_segn.py](blend_segn.py)(ARM_NAMES に segn 注入, rho行列 + affine_box uplift + boot_transfer)。
- **判定**: 上記 North Star。add-6th か swap-warp か NO-GO を決定。
- **where**: local-then-kaggle(重ければ Stage2 学習のみ Kaggle GPU)。

### Stage 3 — 条件付き(Stage2 GO時のみ): 忠実版の上積み + 実LB
- 2本目localize ch(multi_scale_ncc→per-depth cost-profile)+ **学習 soft gate に我々の cross-arm 不一致(exp168 AUC0.98)を追加**(SEGN gate が持たない edge)。gate は exp211 `adv_gate.py`(shuffle/random/AUC)で検証。[deploy_segn.py](deploy_segn.py)(exp207 fork, 単一COMP_DIR path cell, inline njit は cache=True除去)で standalone LB 1読み(exp175 favorable/unfavorable軸)。V2 chunked rolling-anchor は**診断のみ**(SEGN 8.0→5.8 再現)で**非出荷**(選択の壁 exp127/128/199)。

## CV プロトコル(leak-free honest 773, exp204/207/140と bit比較可能)
1. exp140 `recovered_fold.npy`(seed-free決定的)で各井を**除外foldモデル**が予測(model-level leak-free)。
2. per-fold は **train井のみで norm**。global mean/std parity leak は A/B で相殺されるので**維持**(直さない)。
3. eval点(`TVT_input` isna)を pool → `pooled_rmse` = 公式773指標。
4. **毎回 flat-persistence pooled == 15.9099**(exp001)を print(集計バグ検知)。
5. OOF は必ず fold-OOF(train-others/predict-held-out)、train-on-all-773 は使わない(leaky)。
6. **~100ep収束後**にのみ順位づけ(K-bin/bilinear は scalar より収束遅い; fold0近道は偽NO-GO)。
7. checkpoint = 固定 patience-7 early-stop(正則化)。CV-min/EMA/best-over-N は使わない(exp210 anti-transfer)。
8. leak-free: bilinear/cost-map は**その井の既知zone GR/Z/MD + 自typewell のみ**参照。cross-well の form_*/tvt_dense を足した瞬間 leak。
9. 整合: exp034 first-appearance井順, within-well MD順, delta=pred−last。`np.repeat(wid,n)==exp034['well']` を hard-assert。
10. **鉄則(exp012 −1.6ft)**: fold0 の采否は rho のみ(subsample頑健)。絶対RMSEでの采否/GOは full 5-fold 773 に限る。

## 脱相関 & blend テスト(判定の中核)
- 指標 = `calib178.corr_and_cv`(pooled残差相関 rho-between)+ `blend178.build_gram/cv_of`(affine mix の honest 773 CV)。
- 見る数字: **rho(segn, warp)**(make-or-break)/ rho(segn, {pf,cnn,hgb})/ 6アーム affine_box − 5アーム uplift / boot_transfer。
- **接地予測**: rho(segn,warp) prior 0.6–0.9(共有 U2Net backbone + 15ch + 固定PSアンカー + delta target; WARP の TypewellCrossAttn が既に typewell 相互作用を学習済 → armC でも rho→1 に崩れうる)。rho(segn,pf) 0.4–0.7(exp203 の PF族 corr 床 ~0.88 が likelihood族の下限)。rho(segn,cnn) 0.5–0.8(U2Net は likpf/ncc を既に飲む=冗長ハザード, exp143)。
- 採用の分岐: rho(segn,warp)<~0.7 & standalone≈WARP級 → **6本目追加**(期待 uplift −0.05..−0.15, 最頻 ~0)。rho高いが pf/hgb/cnn からより脱相関 & standalone≤warp → **warp→segn swap**。それ以外 → **NO-GO(記録)**。

## 正直な期待値(上振れ/下振れ両方、priors接地)
- **上振れ(建てる理由)**: bilinear が rho(segn,warp)≈0.5 で boot_transfer を通れば**新脱相関メンバー**。脱相関は繰返し効いた唯一のレバー(exp143/201/211/213, WARP は rho0.46–0.51 で −0.37..−0.44 → team最良 7.348)。thin-tail は分散であって期待0ではない。
- **下振れ(honest)**: armR は rho(armR,warp)≥0.95 で**崩壊**の公算(★2/exp216 loss-change net-neg/exp089 shrink非律速/exp148 multi-output≈0/exp121 bimodal null)。armC も WARP の TypewellCrossAttn が既に相互作用を捉えていれば冗長化。最頻 Stage2 uplift ~0(exp093 直交性天井)。
- **いずれにせよ**: Stage0(無料)+ Stage1 fold0 2本で、**KEY QUESTION に数時間で実測回答**が出る。SEGN の 5.8/6.1 は再現目標ではない(転移しない)。

## ファイル
- [decode_meanmode.py](decode_meanmode.py) — Stage0 固定cost-map mean/mode/soft decode(773)
- [warp_costmap_head.py](warp_costmap_head.py) — armR: WARP+分布ヘッド(cost-map trunk)
- [bilinear_match.py](bilinear_match.py) — armC 部品: bilinear TCN×typewell マッチ・ストリーム
- [warp_segn_model.py](warp_segn_model.py) — armC 配線: WARP + bilinear入力(loss bit同一)
- [build_segn_features.py](build_segn_features.py) — 特徴(exp204継承 + per-well known-zone GR template)
- [train_probe.py](train_probe.py) — Stage1 fold0 armR/armC 学習 + rho/blend-delta
- [train_segn.py](train_segn.py) / [build_segn_oof.py](build_segn_oof.py) / [blend_segn.py](blend_segn.py) — Stage2
- [gate_confidence.py](gate_confidence.py) / [deploy_segn.py](deploy_segn.py) — Stage3(条件付き)
- [analyze.py](analyze.py) — 収束/rho/uplift/decode 図(japanize-matplotlib)
- `oof_segn.npz` — ★成果物: 生存アームの honest 773 fold-OOF(exp213 6本目)

## ユーザ確認事項(Stage2以降に影響、Stage0/1は不要)
1. **compute**: Stage2 full 5-fold×100ep を MPS 一晩でよいか / Kaggle GPU(CLAUDE.md既定)か。armC は local可、armR の K=161 softmax は Kaggle かも。
2. **exp213 5アーム出所**: 6アーム Gram の apples-to-apples 化のため cnn=exp176 refined31, pf/hgb/warp/pers=exp213 source と解釈。canonical arms npz の確認希望。
3. **deliverable範囲**: CV-only(oof_segn.npz + blend判定)で十分か / Stage3 の実LB提出枠を1つ確保するか(CV↔LB gap は exp175 で favorable/unfavorable、cross-well overfit は LB でしか出ない exp144)。
4. **bin grid**(armR/Stage0): K=161 abs-offset ±80ft@1ft(深部27–35ft + 断層step カバー)で良いか。
5. **Stage1 優先**: armR/armC を**両方並行**(A/B が綺麗)か、investigation が推す **armC のみ先行**(最安で唯一の芽)か。

## 結果

### Stage 0(FREE, 学習なし)— 完了 2026-07-11 [decode_meanmode.py](decode_meanmode.py)

773フル固定 cost-map decode(候補TVT窓 ±80ft@1ft, PF emission と同一尤度):

| decode | pooled RMSE |
|---|---|
| flat persistence(集計検算) | **15.9099** ✓(=exp001 公式CV; ハーネス健全) |
| cost-map **MODE**(argmin) | 41.64 |
| cost-map **MEAN**(Σp·z) | 15.93 |
| cost-map SOFT(T=2) | 15.60 |
| **PF arm**(exp201 base, 実PF=motion有) | **10.72** |

residual(pred−persistence)診断:
- mean-decode: rho_resid(PF)=**0.241**, |persistから移動| RMS=**7.46ft**
- mode-decode: rho_resid(PF)=0.097, |移動| RMS=40.33ft(自己相似GRを chase して暴走)

**settled facts(KEY QUESTION の半分を無料で確定)**:
1. **mean ≫ mode(15.93 vs 41.64, +25.7ft)** = SEGN の「同trunkで mode→mean が 15.17→11.36」の**方向を我々のデータで再現**。mean-decode は自己相似GR(exp073/122/159)の曖昧さを**hedgeする汎用readout**であって SEGN 固有機構ではない。
2. **固定 cost-map MEAN(15.93)≈ persistence(15.91)**。GR emission の cost-map は motion prior が無いと **persistence を超えない**(softmax がほぼ一様→事後平均が窓中心=last_tvt)。=exp073 の GR-standalone 天井の純粋形。
3. **cost-map の残差は主にノイズ**(rho_resid(PF)=0.24, 7.46ft 動くが net で persistence 級)。**PF(10.72)の −5.2ft は motion prior + 尤度加重(trunk)の仕事**であって cost-map 枠組みではない。
→ **SEGN の "cost-map framing" 自体は我々のリポジトリで inert**。価値があるとすれば **persistence を超える情報を足す学習 emission/channel**(=Stage 1 armC の bilinear マッチ)に限る。

### Stage 1(fold0 probe)— 完了 2026-07-11(local MPS, ~8s/ep steady)

fold0(169井 held-out)。判定は **rho**(exp012鉄則: fold0 絶対RMSEは heavy-tail脆弱で采否に使わない):

| arm | standalone CV(fold0) | rho_resid(WARP) | rho_resid(PF) | PF×arm 凸ブレンド(pf10.49→) |
|---|---|---|---|---|
| **control**(純WARP, `--no-bilinear`) | 12.65(ep27 早停) | 0.658 | 0.485 | −1.08 → 9.41 |
| **armC**(bilinear TCN×typewell) | **9.69**(ep78) | 0.867 | 0.657 | **−1.96 → 8.53** ★ |
| **armR**(分布ヘッド cost-map) | 11.70(ep54) | **0.594** | 0.525 | −1.25 → 9.24 |

**読み(fold0 で確実な部分)**:
1. **どのアームも collapse しない**(rho(arm,WARP) が KILL閾 0.97 に届かず)→ 全て Stage2 へ escalate。
2. ★**armR は点回帰WARPに崩壊しない**(rho 0.594、WARP自己再学習の 0.658 すら下回る)= priors の「cost-map+mean は WARP に崩壊」を fold0 は**反証**。分布ヘッドは別方向を向く。
3. ★**armC(bilinear)が明確なリード**: standalone 最良 + PF×arm ブレンド最良(−1.96)。**bilinear TCN×typewell マッチ・チャネルは WARP 族に実信号を足す**(investigation が推した唯一の芽)。

**⚠ 方法論 caveat(重要, Stage2 で是正)**: control(純WARP)は 12.65 で **exp207 の 11.31 を再現しなかった**。原因=(a) fold0単独(full5-foldでない)+(b) 本 `train_probe.py` は簡易再実装で **EMA 無し**→val が ep15 以降 12.6→15.5→15.9 と振動し ep27 で早停(undertraining/不安定)。→ **fold0 絶対値は信用しない**(exp012)。**Stage2 は exp207 の `train_ema` recipe(EMA=学習安定化)をそのまま使い、control=11.31 を bit 再現した上で +bilinear の clean A/B を測る**。
- ★**flag(設計からの技術的修正・要承認)**: README 当初の「EMA は使わない(exp210)」は **checkpoint選択規則**としての EMA を指す(exp210 は EMA=CV中立/LB anti-transfer)。ここで使うのは **学習の安定化**目的の EMA(exp207 が 11.31 を出した正準 recipe)であって checkpoint選択ではない。両者は別物なので Stage2 では exp207 recipe を採る(control を 11.31 に揃える為)。

### Stage 2 armC(bilinear)— 完了 2026-07-11: 🔴 NO-GO

full 5-fold(exp207 EMA recipe, harness bit同一)→ [blend_segn.py](blend_segn.py) で exp213 6アーム blend:

| 指標 | 値 | 判定 |
|---|---|---|
| standalone(full 773) | **12.54** | fold0 の 9.69 は**楽観化**(exp012鉄則) / WARP 11.31 より悪 |
| **rho(segn, warp)** | **0.785** | ★高い=WARP と冗長 |
| rho(segn, pf/cnn/hgb) | 0.576 / 0.529 / 0.577 | WARP族(特別低くない) |
| blend uplift(6arm−5arm) | full **−0.001** / box **+0.025** | ≈ゼロ〜悪化 |
| boot_transfer P(改善) | well **0.57** / group 0.59, p95>0 | North Star(P≥0.9)に遠く届かず |

**🔴 armC NO-GO(bootstrap 判定, 独断でない)**。★**機序=ユーザ指摘の構造的欠陥**: armC は WARP backbone の上に bilinear 入力を1本足しただけ(19ch中18が WARP と同一, decode/loss/target 同一)ゆえ出力が WARP の manifold に引き戻され、**bilinear の照合信号が吸収されて WARP と冗長化**(rho 0.785)。WARP は既に exp213 アームなので冗長アームは無価値。かつ standalone が WARP より悪く swap も不可。**「WARP から脱相関したいなら WARP の上に建ててはいけない」**。
- 接続: exp093 直交性天井 / exp143(likpf=マッチ信号は既に cnn/hgb が飲む)/ exp029/153(井別 nugget)。SEGN の evidence(GRマッチ+typewell)は我々の PF/likpf/WARP が既に exploit 済 → 同じ span 内に落ちる。

### Stage 2 armR(分布 cost-map ヘッド)— pivot(実行中)

armC の構造的欠陥を受け、SEGN の "cost-map + mean-decode" 本質により忠実な armR([warp_costmap_head.py](warp_costmap_head.py))へピボット。fold0 で **rho(WARP)=0.594**(armC 0.785 より脱相関=出力の decode を分布化して別方向を向く)。[train_segn_R.py](train_segn_R.py)(EMA安定化, full 5-fold)→ oof → exp213 6アーム blend。
- ⚠ 留保: armR も U2Net backbone を共有するため WARP族に寄る公算(ユーザ指摘は armR にも程度弱く該当)。真の脱相関は **WARP backbone を使わない standalone マッチ/cost-map アーム**。armR が blend でも marginal なら、それが本命の次段(または「SEGN の機構は我々の既存 span 内=新軸なし」という結論)。
