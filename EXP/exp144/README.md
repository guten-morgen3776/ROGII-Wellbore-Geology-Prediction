# exp144 — 全特徴入りの「standalone-complete」SCA-U2Net（kitchen-sink）

## ★LB結果と原因特定（2026-06-28）★ — full64_lr5e3 **提出 LB=11.673**（CV 8.579 から +3.1ft の大乖離）

**結論: deploy/parity バグではない。追加した2つのクロスウェル特徴（`uk_dist_d`/`tvt116_dip_d`）の
純粋な CV→LB 汎化失敗**（本プロジェクトが何度も踏んだ「空間特徴のローカルCV楽観」+「pooled はテール支配」）。

### バグでないことの確認（4点すべて clean）
1. **base 56ch の deploy は LB検証済**: exp137 full56 CV9.469→LB**9.313**(Δ−0.16) / refined31 CV9.30→LB**9.158**(Δ−0.15)。
   `build_test_features` は LB-faithful。よって乖離源は追加8chに限定。
2. **追加8chの deploy 再計算は bit-exact**: 60 train井で `augment_well`(visible経路 exclude_self) を訓練cacheと突合
   → `uk_dist_d` max|Δ|=**0.0000**, pf系=**0.0**, dip≈0.002, C corr0.999。|Δ|>1.0 の井 **0/60**。
3. **genuine-private 経路(refから当該井を完全除外)でも bit-exact 再現**(max|Δ|≈0)= test-branch 固有バグなし。
4. **正規化に zero-std 由来 NaN なし**・学習は honest(各fold leave-fold-out, 特徴は leave-one-well-out)。
   → 添付ミス/parity崩れ/整列ズレ/NaN混入は**全て否定**。CV 8.579 は train分布上では正当な値。

### 真の原因＝追加クロスウェル特徴の汎化失敗（OOFで実証）
- `uk_dist_d`(corr0.746)/`tvt116_dip_d`(corr0.647) は**近傍井ベースの空間/外挿特徴**。U2Net はこれらを強く信頼
  するよう学習するが、両者は**重テールの井別誤差**(exp104/105/106: UKの irreducible レベルoffset)を持つ。
- **full64 は full56 に無い「破滅井」を新たに生む**: full64 vs full56 OOF で、良井(rmse56 5-8ft)が full64 で
  **20-30ft に破綻**する井が多数(例 5f4d2a52: 7.8→26.6, a6b8ac67: 5.1→18.8, 9dfff011: 5.6→17.0)。
  破滅井は**長いeval区間(4000-9500ft)×周辺(高nn4)** に集中し、`dip = b_nb·dN − dZ` の**上限capなし線形外挿**が
  dN比例で +50〜113ft に発散(UKは drift cap±100/減衰ありで相対的に頑健)。近傍推定 b_nb が外れる周辺井で
  モデルが dip に引きずられる(exp123/exp100「dip線形外挿はovershoot」と整合)。
- **773均衡OOFではこの破綻が希釈**され net −0.89(8.579) に見えるが、**pooled はテール支配**([[exp135]]: worst5%=SSEの51%)。
  **52井 public LB(full56=9.313 と同一井)はサンプル小×テール支配**ゆえ、数井の破滅でRMSEが 9.3→11.7 に跳ねる。
  = exp004(spatial CV12.29→LB14.419)/exp005 の**「空間特徴はローカルCVが~2pt楽観」**と同じ機序。

### なぜ提出前スクリーンが見抜けなかったか（教訓）
- README下部の **diffuse vs thin-tail スクリーン(worst-K井除外で利得生存)は不十分**。これは「両モデル共通の
  worst井」を抜くので、**full64がfull56比で*新たに*生む破滅井**を検知できない。
- 正しいスクリーン＝**(a)同一分割での full64−full56 の井別 dsse テール**(=「単純モデルより大きく悪化する井」を数える)＋
  **(b)空間ホールドアウトCV**(exp005型: 近傍を削った test的幾何で利得が残るか)。クロスウェル/空間特徴は
  leave-one-well-out CV が原理的に楽観(train井は772井の密な雲の中、test井は train限定の疎な近傍)。
- 図: [exp144_lb_gap_diagnosis.png](exp144_lb_gap_diagnosis.png)（A:井別RMSE散布で赤=破滅井 / B:OOFは全帯で利得=希釈 /
  C:損失のテール支配 / D:破滅井 5f4d2a52 の dip外挿 +113ft）。

### 採否・次手
- **full64 は REVERT。U2Net の standalone arm は exp137 refined31(LB9.158) / full56(LB9.313) を使う**(これは転移する)。
- 本命は依然 **blend(LB8.64) / U2Net+proj_aug blend arm(honest8.03)**。U2Net単体を kitchen-sink で押し上げる路線は
  **クロスウェル特徴のテール非転移で打ち止め**。
- もし UK/dip の利得を取りに行くなら: ① dip項に **eval長依存の shrink / cap**(UKの drift cap相当)を入れる
  ② 近傍距離が大きい点で UK/dip を **down-weight** ③ standalone でなく **blend arm** に留める。ただし exp104/105 的に
  期待値は限定的。**提出前に必ず空間ホールドアウト or dsseテールで転移判定する**こと。

---

## 施策（ユーザ依頼）

exp137 の SCA-U2Net（56特徴, 再学習 honest CV 9.47 / refined31 9.30）に対し、**これまで使い切れて
いなかった強特徴を出し惜しみせず全部足して**、U2Net 単体で完結するレベルの単一モデルを作る。

ユーザ指定の追加ソース:
- **exp117/exp029 の offset-UK**（地層面クリギング予測, standalone ~10.64）
- **exp116 の近似式 fit**（TVT=EGFDL−Z+C → 構造 dip 項, leak-free)
- **PF 系の使い切れてない部分**（exp125 のアンサンブルPF診断: disagree/width/neff/loglik + 較正 confidence C）

= 56 + 8 = **64 channels**。学習ハーネスは exp137/retrain.py と同一（window512/stride256/bs32/ep50/pat7,
MPS, GroupKFold(5) を**自分で握る**→各 val 井は未学習モデルで予測＝リークフリー honest CV, fold 復元不要）。
井順が exp137 cache と同一なので **fold は exp137 retrain と完全に同じ**＝full64 vs exp137 full56(9.4695)
は**同一分割の A/B**で +8特徴の純効果を分離（[[exp141]] の「CV比較は同一分割で」）。

## 追加した 8 channel（すべて leak-free・eval点 md_since 整合）

| # | 名前 | 由来 | 定義（delta空間） | corr_target | leak-free 機序 |
|---|---|---|---|---|---|
| 57 | `uk_dist_d` | exp029/exp117 | offset-UK K=4 予測 − last_tvt | **+0.746** | `predict_well` が対象井を近傍から除外, anchor=PS既知TVTのみ。`EXP/exp119/uk_aug_aligned.npz` を流用（exp034順, 位置整合を target+len で検証=0/0） |
| 58 | `tvt116_dip_d` | exp116 | `b_nb·dN − dZ`（構造 dip 予測） | **+0.647** | `b_nb`=近傍井の `b_am1` を方位投影（自井除外, neighbor_ab_final）。pre-PS幾何のみ |
| 59 | `exp116_bnb` | exp116 | `b_nb`（近傍推定 dip rate, 井定数 broadcast） | −0.040 | 同上 |
| 60 | `pf_disagree` | exp125 | 16-seed PFアンサンブル予測の重み付きstd（=発散主信号 exp096） | +0.057 | PF内部のみ（TVT不使用） |
| 61 | `pf_width` | exp125 | 事後信念のTVT雲幅（U字, exp125） | +0.037 | 同上 |
| 62 | `pf_neff` | exp125 | 実効粒子数 | −0.003 | 同上 |
| 63 | `pf_loglik` | exp125 | GR適合 log尤度 | −0.005 | 同上 |
| 64 | `pf_conf_C` | exp125 | 較正 confidence `C=P_hit3−P_big10`（AUC~0.75） | −0.052 | well-grouped GroupKFold(5) OOF で較正（各井のCは未学習モデル産）。`ae` は較正target のみ・特徴化しない |

- **構造2特徴（UK・dip）が強い予測子**（corr 0.746 / 0.647, likpf 0.748 と同格）。**PF診断は直接corrは弱い**
  （confidence/gate 信号で点予測ではない＝[[exp143]]「強corr≠RMSE改善」の逆向き: 弱corrでも条件付きで効きうる）。
- PF診断は exp125 が **stride-4 + 整数well_id + md_since無**で保存していたため流用不可 →
  `build_pf_diag.py` で **full解像度に再生成**（run_ensemble は ~0.4s/井, 8並列で全773井 72s）, md_since付与。

## 再現パイプライン

```bash
PY=EXP/exp008/.venv/bin/python
$PY EXP/exp144/build_pf_diag.py      # PF診断 full解像度 + C較正 → pf_diag.pkl (773井, 3.78M点, ~80s)
$PY EXP/exp144/build_exp116_dip.py   # leak-free 構造dip項 → exp116_dip.pkl (~2s)
$PY EXP/exp144/build_aug_cache.py    # 56cache に8ch追加 + 整合検証 → features_cache_aug.pkl (64feat)
$PY EXP/exp144/retrain.py full64 strong58   # 5fold再学習・clean honest CV (MPS, ~33min/variant)
$PY EXP/exp144/analyze.py            # between/within 分解 + diffuse vs thin-tail + 図
```

### サニティ（集計・整合の健全性）
- `build_exp116_dip`: persistence delta-pooled = **15.9099**（exp001一致）, dip×0.5 = 12.21（exp116 honest ~12.15一致）。
- `build_aug_cache`: persistence pooled = **15.9099**（eval点集合・集計は公式773ハーネスと同一, alignment bug無）。
- 3ソースとも **3,783,989点**（exp137/exp140 eval と一致）, md_since 全773井で atol1e-2 一致。

## 結果（honest CV, pooled TVT RMSE）★全特徴で 9.30 → 8.60（−0.70ft）

| 系統 | #feat | honest CV(TVT) | between | within | 備考 |
|---|---|---|---|---|---|
| 参考: 単一HGB(exp075) | — | 10.4709 | — | — | |
| 参考: HGB+likpf(exp143) | — | 9.5355 | 7.279 | 6.160 | |
| exp137 full56（同一分割 baseline） | 56 | 9.4695 | 7.096 | 6.271 | |
| exp137 refined31（旧最良単一） | 31 | 9.3045 | 6.974 | 6.160 | |
| exp144 strong58（UK+dip のみ） | 58 | **8.7318** | 6.551 | 5.773 | 構造2特徴のみ |
| **exp144 full64**（kitchen-sink） | 64 | **8.6005** | **6.395** | **5.751** | UK+dip+PF診断 全部 |
| 参考: blend(exp094 clean) | — | ~8.06–8.26 | — | — | LB 8.64 |

- **単一モデルで 8.60**＝refined31(9.30) から **−0.70ft**, full56(9.47) から **−0.87ft**。blend(8.06–8.26)/LB8.64 に肉薄。
- **寄与の切り分け（同一分割A/B）**: UK+dip の2構造特徴で **9.47→8.73（−0.74ft）**＝大半を稼ぐ。**PF診断5列を足すと更に 8.73→8.60（−0.13ft）**＝直接corrは弱い(±0.05)が**gate/confidence信号として実際に効く**（"出し惜しみしない"が正しかった）。PF診断の利得は主に between（6.55→6.40）。
- per-fold(delta): full64 `[8.107, 9.36, 8.24, 7.984, 9.222]` vs full56 `[9.06, 9.15, 9.39, 8.86, 10.78]`（fold4 が大幅改善）。
- **between(−0.71) と within(−0.52) 両方が改善**（純レベル救済でなく井内shapeも改善＝健全）。UK が強い cross-well 予測子（corr0.746）。

### diffuse vs thin-tail（LB転移スクリーン）→ **diffuse 判定**

`analyze.py`（gain +0.8690ft over full56, 456改善/317悪化）:
- **median per-well RMSE Δ = +0.4119ft**（中央井が0.41ft改善）＝**広く効く決定的サイン**。thin-tail救済は中央を動かさない([[exp124]]/[[exp132]]/[[exp133]])。
- **worst-K井除外でも利得生存**（exp137型）: 壊滅5井除外 +0.710 / 20井 +0.411 / 50井 +0.070＝**5井除外で利得の82%生存**（exp137 diffuse blend は79%生存と同等）。
- 最厳格（most-rescued井除外）: K5 +0.479 / K20 +0.123 / K50 −0.305（pooled はテール支配[[exp135]]ゆえ「勝ったテールを抜く」と当然減る）。
- 総合: **広い diffuse 改善＋テール救済の上乗せ**。既知の thin-tail 非転移（excl-divで消滅）とは質的に異なり、**LB転移見込みは良好**（但し CV≠LB は要実測）。

## 留保（LB 転移）

- honest CV 改善 ≠ LB 改善は本プロジェクトの再三の教訓（[[exp124-blend-search-joint-hgb-gate]]/
  [[exp132-pf-combined-reference-thin-tail]]/[[exp133-ramp-on-selector-pf]]）。**利得が diffuse か thin-tail か**を
  `analyze.py` の「worst-K井除外後の利得生存」で判定してから提出判断する（exp137 §blend と同型のスクリーン）。
- UK は exp034順 `uk_dist_recon`（distance K=4, augment差は19井のみ）。test 時は exp117 の保守設計（typewell照合で
  group確定, 未照合は exp029 と bit一致）で deploy 可。
## 提出用 notebook（full64_lr5e3 standalone, honest CV 8.5790）

[submission_exp144_full64_lr5e3_nb.ipynb](submission_exp144_full64_lr5e3_nb.ipynb) … **lr=5e-3 版(8.5790)** の推論のみ standalone NB（全コード内蔵・ネット不要）。

- **構成**: cell0=添付必須表 / cell1=SCA-U2Net core(exp137 NB cell1 を verbatim再利用) / cell2=[augment_feats.py](augment_feats.py)(8ch の test時計算) / cell3=driver(56→64→5foldアンサンブル→`submission.csv`)。
- **deploy feature parity 検証済**([parity_test.py](parity_test.py)): train12井で訓練cache(features_cache_aug.pkl[:,56:64])を再現 → **決定論7ch max|Δ|≈0**(uk/pf診断は bit-exact, dip≈0.007/corr1.0)・**pf_conf_C corr 0.9995**(deploy=全train logistic vs 訓練=GroupKFold OOF)。
- **deploy 設計(全 leak-free, bundle最小)**: UK=exp029 K4 を train CSVから再計算(VGM埋込, 対象井除外; test井は train非含で自然除外)。exp116=`b_nb`を train近傍の `b_am1`+方位投影で再計算(azimuth-U=heel→toe first→last CSV方向, cos1.000検証で bundle不要)。PF=`pf_run_ensemble`(16seed×200, pf_core定数埋込)。C=`C_deploy_models.pkl`(全train較正 logistic)を適用。
- **ローカル実機 e2e 検証済**([run_nb_local.py](run_nb_local.py)): sample test 3井で NB 3セルを実行→`submission.csv` **14151行=sample_submission一致 / NaN0 / TVT ~11596-12238ft / persistence fallback 0**。
- **★4視点の敵対的レビュー(leak/parity/kaggle/robust)で監査→指摘を全対応**: ①NaN(eval Z / anchor / GR)で apply_C・KDTree がクラッシュ→nan_to_num/finiteガードで全 finite 返却(NaN注入smoke PASS) ②井単位 try/except→persistence fallback(1井失敗で全提出を落とさない) ③**visible井**(test wid が train にも在る; private は disjoint で発火せず=LB無影響だが対応)=driver で build_test_features の TVT_input パッチを再現(md_since 整合)+`exclude_self=wid`(自己リーク/自己近傍除外)。runtime=base 56特徴ビルド律速(~数s/井、imputer 1回~30s)で test 数百井でも 9h 内。
- **添付**: コンペデータ + 自作 [sca-u2net-full64-lr5e3.zip](sca-u2net-full64-lr5e3.zip)(7.8MB = `retrain/full64_lr5e3/{fold0..4.pt,norm.pkl}` + `C_deploy_models.pkl`、推奨 slug `sca-u2net-full64-lr5e3`)。Accelerator GPU 推奨/CPU可。
- 手順: ①zip を Dataset 化 → ②コンペ + 当 dataset を attach → ③Run → `submission.csv`。**LB 提出で 8.579 の転移を実測**（diffuse性ゆえ見込み良好, [[exp124]] 型 thin-tail とは別）。

## 留保（LB 転移）

- honest CV 改善 ≠ LB 改善は本プロジェクトの再三の教訓（[[exp124-blend-search-joint-hgb-gate]]/
  [[exp132-pf-combined-reference-thin-tail]]/[[exp133-ramp-on-selector-pf]]）。但し本件は **diffuse 判定**(median井+0.41ft/worst5除外で82%生存)＝見込みは良好（最終確定は LB 提出のみ）。
- UK は exp029 distance K=4（augment不使用＝`uk_dist_recon`に一致, NB の uk_predict_abs が bit再現）。

## 成果物
- `build_pf_diag.py` / `build_exp116_dip.py` / `build_aug_cache.py` … 特徴生成（leak-free, md_since整合）。
- `pf_diag.pkl` / `exp116_dip.pkl` / `features_cache_aug.pkl` / `feature_names_aug.json` … 中間生成物。
- `retrain.py`（full64/strong58）/ `retrain_lr5e3.py`（lr=5e-3版, honest CV 8.5790）… 64特徴 5fold再学習・clean honest CV。
- `analyze.py` / `exp144_analyze.png` / `analyze_summary.json` … between/within + diffuse診断。
- **提出**: `make_submission_nb.py`→`submission_exp144_full64_lr5e3_nb.ipynb` / `augment_feats.py`(8ch deploy計算) / `parity_test.py`(parity検証) / `run_nb_local.py`(e2e検証) / `sca-u2net-full64-lr5e3.zip`(添付model) / `C_deploy_models.pkl`(C較正)。
