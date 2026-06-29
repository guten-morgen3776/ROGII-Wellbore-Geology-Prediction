# exp147 — 最深pool 1段削除（6段→5段）で再学習し honest CV / 過学習を測る

## 施策（ユーザ依頼）

[exp146](../EXP/exp146/README.md) で「U2Netの理論RF512ftは過剰、~130ftの到達はconv深さ由来、最深pool段(e6)が
アイドルな外側RFを作る」と判明。ユーザの目的＝**不要なパラメータを減らして過学習を抑える**。[exp146の議論](../EXP/exp146/README.md)で
「窓256＝paramsゼロ削減、pool削除＝実params削減」と整理し、**pool削除（B）**を選択。

最深pool段を削った **5段版 SCA-U2Net** を実装し、**exp144 full64(8.6005)と完全同一分割・同一ハーネスで再学習**して
honest CV を比較。目的が過学習なので **train-val ギャップ（過学習の実量）も6段 vs 5段でA/B**。設計→実装→敵対的検証を多agent化。

## アーキ手術（`model5.py` SCA_U2Net_Reg_5）— 変更はこれだけ

| | 6段(exp137/exp144) | 5段(exp147) |
|---|---|---|
| エンコーダ | e1-e4(USAE) + **e5,e6(UCAE)** | e1-e4(USAE) + **e5(UCAE, bottom=True)** ＝ e6削除 |
| デコーダ | **d5(RSU4F)** + d4-d1 | d4-d1（**d5削除**） |
| bottleneck長 | 16（512/32） | **32（512/16）** ＝ 2×ダウンサンプル1回減 |
| side出力 | 6本 + outconv(6→1) | **5本 + outconv(5→1)** |
| params | 399,477 | **331,311（−17.1%）** |

building block(RSU/RSU4F/USAE/UCAE/SAM/CAM)は u2net_core から無改変import、デコーダd4-d1・エンコーダe1-e4・
deep-supervision loss・学習ループは完全同一。学習は `U.SCA_U2Net_Reg` を monkeypatch して `U.train_one_fold` を
そのまま呼ぶ（AdamW lr1e-3/wd1e-4/Cosine/window512/bs32/ep50/patience7/seed49・同GroupKFold5＝同一分割）。

## 結果 ★pool削除は「無料」だが過学習は減らない

### 1. honest CV：悪化せず（＝改善ではない、統計的にゼロ差）

- **5段 honest CV = 8.5021 vs 6段 8.6005（Δ−0.098ft）**、persistence 15.9099 完全一致（集計健全）。
- **だがΔ−0.098は統計的にゼロ**（`sig_test.py`）: sign test **390/773井=50%が改善（p=0.83）**、
  **bootstrap 95%CI=[−0.31,+0.11]（0をまたぐ）**、P(5段が悪い)=0.18、exp140のrun噂±0.5ft帯の内側。
- **しかもテール駆動**: 上位5井がdSSEの94%（符号混在）、worst-5%除外すると**bulk95%では5段が+0.13ft悪い**、
  fold1単独の寄与（fold1除くと平均val差は+0.045＝5段が悪い）。→[[exp135-simple-pf-per-well-distribution]]/[[exp124-blend-search-joint-hgb-gate]]の
  thin-tailシグネチャ＝LB非転移型。
- **唯一の手堅い主張＝「17%パラメータ削減でCVは悪化しなかった（free）」**。「改善した」とは言えない。

### 2. 過学習ギャップ：不変（hard null）＝ユーザ目的は達成されず

| | train | val | **gap=val−train** |
|---|---|---|---|
| 6段 | 5.515 | 8.583 | **+3.068** |
| 5段 | 5.448 | 8.496 | **+3.049** |

- **gap変化 −0.019ft＝ほぼ完全なゼロ**（`overfit_gap.py`）。paired t **p=0.973**/Wilcoxon p=1.000、
  fold別gap変化 std=1.19ft（平均の63倍）、**5 foldのうち3 foldでgapは増加**。
- train fitも悪化せず（5.515→5.448）＝**アイドルなparamsは train も助けていなかった**（exp146「外側RFはアイドル」と整合）。
- **結論=容量削減は過学習のレバーではない**。

### 3. なぜ減らないか — 本実験データで機序確認（offset支配）

val誤差を between(井ごとレベルoffset) / within(井内) に分解（√(b²+w²)=pooled完全一致で検算）:

| | between(offset) | within |
|---|---|---|
| 6段 | **6.395** | 5.751 |
| 5段 | **6.327** | 5.679 |

- **between(offset)が支配**（6.4 > 5.75, 分散の~55%）。pruningは両成分とも~0.07ftしか動かさず**どちらも閉じない**。
- ~3ftのギャップの正体は**井ごとレベルoffsetの汎化**（[[exp106-geology-surface-estimation-error]]/[[exp141-u2net-beats-hgb-real-not-cv-artifact]]の
  irreducibleなクロスウェルoffset）＝**容量過剰でなく汎化問題**。容量を削っても梃子が効かない。これは*この実験自身が測った*確認。

## 結論・採否

🔬→🟢(engineering) **「pool削除はengineering的にfree（−17%params/~30%高速/I/O不変/CV悪化せず/gap不変/train fit不変）だが、
過学習対策としては不発（ユーザ目的は達成されず）」**。理由＝過学習の正体が容量過剰でなく**offset汎化**だから。

- **推奨アクション=5段を既定アーキに採用**（精度勝ちでなく**コスト/速度/単純化**の理由で）。その上で exp144 同様に
  **blend armとして提出しLBを読む**のが本当の価値検証（pruningは"やる費用"を下げるだけでLB期待値は変えない）。
- **外挿禁止（別のretrain-and-measure案件）**: (a)**4段（pool2段削除）はexp146の実効到達120-165ftを切り込むリスク** (b)
  **channel幅削減はwithin成分を攻めるがoffset支配に無効**。どちらもこの"free"結果から外挿してはいけない。
- **ギャップを本当に動かすなら offset/between チャンネルを攻める**: held-out井**自身のpre-PS persistenceアンカー**、
  likpf系の between-well 特徴（[[exp143-likpf-is-the-strong-feature]]はbetween gapの79%・−0.88ft回収）。容量では届かない。

## 留保
- **各アーキ1 run・n=5 foldのみ**＝CV差もgap差も0と区別不能。exp146の過剰RF仮説はCVでは**この解像度では検証不能**
  （free主張はparams/速度削減＋分解フラットに依拠、CV差には依拠しない）。
- **LBは未着手**（CV専用結果・唯一の正シグナルはthin-tailで非転移見込み）。本当の試験=5段arm提出→LB。

## 提出NB（5段arm）★作成・ローカルE2E検証済

ユーザ依頼で 5段arm を提出NB化。exp144 の提出インフラ（`EXP/exp144/make_submission_nb.py` / `augment_feats.py` /
`C_deploy_models.pkl`）を**忠実に流用**し、変更は設計どおり3点のみ:
1. cell1（u2net_core移植）末尾に `SCA_U2Net_Reg_5` を追記（`model5.py`を単一ソースとして読込・building blockはcell1既定義を流用）。
2. driver が `SCA_U2Net_Reg_5` を5-foldロード（6段の `SCA_U2Net_Reg` から差替）。
3. `MODELS_DIR` を exp147 `pool5_full64` 重みへ。**64特徴のtest時計算（UK/exp116/PF診断/較正C）と confidence C は exp144 と完全同一**
   （アーキだけ5段）→ feature parity は exp144 の parity_test を継承。

- **ローカルE2E実行合格**（`run_nb_local.py`, input/test サンプル3井）: 5段5fold(331,311 params)ロード→56特徴ビルド→64拡張→
  予測（persistence fallback 0）→`submission.csv` 14,151行=sample一致・**NaN 0・id完全一致**・tvt範囲11597-12237ft（妥当）。
- **Kaggle dataset zip**: `sca-u2net-exp147-pool5-full64.zip`（`retrain/pool5_full64/{fold0..4.pt,norm.pkl}`＋`C_deploy_models.pkl`、
  oof.csv等は除外、7ファイル7.6MB）。推奨 slug `sca-u2net-exp147-pool5-full64`。**cell0にアタッチ必須表**（コンペ＋本zip）記載済。
- norm.pkl に `keep_idx=0..63`/`feat_names` を補完（driverの `norm["keep_idx"]` 互換・mean/std厳密保持）。
- **次手＝KaggleでこのzipをattachしてRun→submission.csv→LB読み**。CV 8.50≈8.60ゆえ**LBは exp144 full64 とほぼ同等の見込み**
  （差はthin-tail非転移型）。価値＝同等LBを**−17%params/~30%高速**で得る＝blend/ensembleの安価arm化。

## 成果物
- `model5.py`(5段アーキ, params検証) / `retrain5.py`(同一分割再学習) / `overfit_gap.py`(過学習gap A/B) /
  `sig_test.py`(CV差の有意性=非有意) / `make_fig.py` / `exp147_compare.png`(CV・fold・params・gap)。
- `make_submission_nb.py`(NB生成器) / `submission_exp147_pool5_full64_nb.ipynb`(提出NB, 4セル, 推論のみ) /
  `run_nb_local.py`(ローカルE2E検証) / `sca-u2net-exp147-pool5-full64.zip` / `C_deploy_models.pkl`(exp144流用)。
- `retrain/pool5_full64/{fold0-4.pt, norm.pkl, oof.csv, summary.json}` / `gap_numbers.json` / `sig.json`。
- サニティ: persist=15.9099完全一致・同一分割（GroupKFold5再現一致）・5段params=331,311・bottleneck=32検証済・NB E2E OK。
