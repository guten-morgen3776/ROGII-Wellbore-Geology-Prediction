# exp059 — ridge-sp45 の sub_1(DWT-GBDTスタック)を exp041 に **出力線形結合**で取り込む価値の検証

## 施策(ユーザー提案)

公開NB `rogii-dual-pipeline-self-verifying` の分析(→ [docs](../../docs/) / メモリ)で、
Pipeline A "ridge-sp45" の **sub_1**(`build_well` の195特徴 → LGB×3+CB×2 GroupKFold OOF →
Ridge(positive) メタ → apply_pp + SavGol)は exp041 と**別手法**(GBDT で多数の弱予測子を束ねる)と判明。
ユーザー方針:

> sub_1 は取り入れる価値がある。proj 後処理は無意味なので入れない。
> 現実的な組み込み案 = **exp041 の出力とこの GBDT アンサンブルを線形結合(exp041 強め)**。

= `blend(w) = w·exp041_out + (1−w)·sub1_out`、w 大(exp041 寄り)。固定2スカラ路線
([[rogii-exp019-stack]]/[[rogii-exp034-refined-stack]] = 最堅牢)に沿う低リスク案。

## 実装(全て 773井 leak-free / 3,783,989 評価点・typewell 5-fold)

- **データ源** = 公開NB の artifacts `data/train.csv`(7.4GB, 195特徴 + target=ΔTVT + well/id)を
  float32 parquet 化(`convert_features.py`)。★**この点集合は exp034 の npz(sel/uk/target)と
  完全同一点順・target max|Δ|=0.0000** で揃う(同じ eval 点列挙)→ per-point ブレンドが厳密に妥当。
- **exp041_out**(per-point OOF): `combiner.eval_combiner(tw, λ=0.5)` の per-well gated (a,b) →
  `d41 = a_w·sel + b_w·uk`。pooled = **8.349**(combiner 現行 gated tw-OOF と厳密一致, [[rogii-exp041-gated-combiner]])。
- **sub1_out**(per-point OOF): 195特徴で LGB×3(+CB×2)を **typewell-fold(combiner と同一 protocol)**で OOF 学習
  → Ridge(positive, α1.66) メタ → `apply_pp(α1/τ85/w_pf.09)`(cell25 と同一・SavGol は test時のみなので headline 無し、別途併記)。
  早期停止は train 内 10% well-holdout で leak-free 化。
- **評価** = pooled 773 RMSE の w スイープ + typewell-group bootstrap で `P(blend < exp041)` と Δpooled CI95。

## 結果

ベースライン: **exp041 単体(per-point gated tw-OOF) = 8.349**(combiner 現行値、memory 8.396 と微差だが内部整合は厳密)。

| sub_1 構成 | fold | sub_1 単体 | best blend | Δ vs exp041 | P(gain) 固定w |
|---|---|---|---|---|---|
| LGB×3+CB×2+Ridge(artifacts 同梱学習済OOF) | well-fold(楽観) | 10.346 | 8.265 @w=0.85 | −0.084 | w.85=0.91 / w.90=0.97 |
| 単一LGB(num_leaves255)自前 | tw-fold(honest) | 11.021 | 8.332 @w=0.95 | −0.017 | w.95=0.84 / w.85=0.48 |
| **★LGB×3+CB×2+Ridge 自前(確定)** | **tw-fold(honest)** | **10.633** | **8.305 @w=0.90** | **−0.044** | **w.90=0.91** / w.85=0.78 |

ridge メタ重み(tw-fold): lgb1 0.097 / lgb2 0.124 / lgb3 0.465 / cb1 0.000 / cb2 0.414。SavGol 有無は差 <0.001(無視可)。

★**ユーザー直感「exp041 強めの線形結合」は定量的に正しい**: 確定最適は **w(exp041)=0.90**(= sub_1 をわずか **10%** 混ぜる)。
固定2スカラ路線([[rogii-exp034-refined-stack]])に沿う。w=0.85〜0.92 はほぼフラット(8.305〜8.311)で頑健。

★**fold 楽観の実測**: 確定 honest(tw-fold)sub_1 = **10.633** vs well-fold(pretrained)10.346 = **+0.29 楽観**。
→ pretrained OOF をそのまま信じると blend gain を **−0.084→実−0.044 と倍近く過大評価**(重複型井 + early-stop leak)。
**典型的な「well-fold は楽観」事例**で、我々の typewell-fold 鉄則の正しさを再確認。

★honest 確定 bootstrap(w=0.90): blend **8.305**, **P(blend<exp041)=0.91**, Δpooled CI95 **[−0.110, +0.023]**(ほぼ全負・ゼロを僅かに跨ぐ)。
→ 事前登録ゲート(tw が >0.02 改善 AND P(gain)>0.80)を **辛うじて PASS**。

## ★LB 実測(2026-06-14) = 🟢 GO に格上げ

- **exp059 = public LB 8.729**(exp041 8.907 を **−0.178 更新 = 我々の honest stack で LB 最良**)。
- honest CV −0.044(8.349→8.305)が **LB −0.178 へ ~4倍 over-transfer** = モデルクラス多様性が素直に転移(LB−CV +0.42 で exp041 +0.51〜0.56 よりギャップ縮小)。
  → 「小さいが正」の暫定評価より**良い結果**。第2提出(多様性ヘッジ)として価値確定。
- 参考: **元の公開NB dual-pipeline = LB 7.620**(我々を 1.1ft 超)。これは **重複井オーバーライド(真TVTリーク)が public で発火**(過去分析「無発火寄り」を更新)+ 0.7 selector favorable-draw。
  **両者とも private 非転移リスク大**(override=hidden で no-op / selector=148井で honest 回帰)→ public 7.620 は最終選択基準にしない。

## 結論 = 🟢 GO(honest かつ public LB 最良更新、第2提出ヘッジ確定)

- **honest CV −0.044(8.349→8.305)@ w(exp041)=0.90, P(gain)0.91**。事前 linear-proxy 3rd-arm 推定(−0.062)と同オーダー、
  **出力ブレンド(固定 global w)はやや小さい**(3rd-arm は per-fold 再fitで richのため)。exp041 が直交性天井近い([[rogii-exp041-gated-combiner]])と整合。
- **LB 転移**: ~半分目安で **−0.02〜−0.03 = 52井ノイズ ±1.6 内** → 単独で public LB を明確に動かす施策ではない。
- **だが価値あり**: sub_1 は **GBDT回帰**で exp041 の **gated 物理ブレンド**と**モデルクラスが異なる**。
  within-class チューニングより転移しやすい前例([[rogii-exp019-stack]] PF×KNN blend で CV≈LB, gap+0.05)
  → **private ロバスト性を上げる第2提出(多様性ヘッジ)候補**として筋が良い。
- **proj は不採用**(ユーザー判断どおり・検証もせず)。
- **デプロイ**: `pred = 0.90·exp041 + 0.10·sub_1`。sub_1 の test 予測は artifacts 同梱の学習済モデル(LGB×3+CB×2)で生成可
  → Kaggle 上で exp041(predict_gated)と ridge-sp45 sub_1 を走らせ 0.9/0.1 ブレンドする提出 NB を組めば実装可能。

## 提出用 NB(`submission_blend_nb.ipynb`)

`build_submission_nb.py` が生成。**検証済みコードを verbatim 再利用**:
- Part1 = 公開NB `dual-pipeline` の Pipeline A cells 3–28(sub_1, fast-load=artifacts同梱学習済 LGB×3/CB×2 を読込・再学習なし)
- Part2 = `EXP/exp041/predict_gated.py`(`__main__` 除去 + `__file__` シム)→ `exp041_df`
- Part3 = `submission = 0.9·exp041 + 0.1·sub_1`(sample_submission 順で完全性保証)

**アタッチするデータセット(パスは後で修正)**: コンペデータ / ridge-sp45 artifacts(`data/train.csv`+`models/`)/
koolbox wheel(Trainer unpickle 用)/ exp041 artifact(`exp041_train_table.csv`)。fast-load なら **CPU で可**。
⚠test 物理が Part1(特徴 build)と Part2(selector-PF+UK)で2回計算されるが ≤9h 内想定。
exp041 側の可視井物理(`tvt_from_contacts`, force_hidden=False)は exp041 既存挙動のまま(隠しtestでは不発火)。
※dual-pipeline NB の**ガード付き重複オーバーライド**は別施策なので未同梱(必要なら Part3 後に追加可)。

## ファイル
- `convert_features.py` — artifacts CSV(7.4GB) → parquet
- `exp059_run.py` — exp041 OOF 復元 + sub_1 tw-fold OOF 学習 + ブレンドスイープ + bootstrap(`--models lgb1|all`)
- `pretrained_blend.py` — artifacts 同梱学習済 OOF(well-fold)で忠実 sub_1 を即再現するブレンド
- `plot.py` — w スイープ可視化 / `exp059_blend_{all,pretrained,lgb1}.png`
- `build_submission_nb.py` → `submission_blend_nb.ipynb` — **提出用ブレンドNB**

## ファイル
- `convert_features.py` — artifacts CSV(7.4GB) → parquet
- `exp059_run.py` — exp041 OOF 復元 + sub_1 OOF 学習 + ブレンドスイープ + bootstrap(`--models lgb1|all`)
- `plot.py` — w スイープ可視化
