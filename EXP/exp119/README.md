# exp119 — exp94(現状CVベスト)の offset-UK 片腕を exp117 augment-UK に差し替えてブレンド

## 施策(ユーザー依頼)

> 現状 CV ベスト **exp94**(`0.85·exp041(gated) + 0.15·sub_1(HGB)` + projection 後処理)の
> **UK の予測を exp117 改良版 UK(augment_k4_a1)に差し替えたブレンド**を行い、提出用 `.ipynb` を作成しつつ honest CV を計測する。

UK は exp94 の中で **exp041 gated combiner の片腕(b腕 = offset-UK-k4)**。`pred = last + a_w·(selPF−last) + b_w·(UK−last)`。
これを exp117 の **augment**(距離 K=4 近傍 + 同 typewell-group 最近傍を 1 本『追加』、standalone 10.6414→10.6217)へ替える。
変化するのは **同group最近傍が距離top4外になる境界井 19/773 のみ**(exp115 逸脱井)。

## ★最重要: 「gate を再学習すべきか」の決着(ユーザ指摘で訂正)

gate(HGB)は**重みを保存せず提出NB内でその場学習**する(`train_gbdt()` が `*_train_table.csv` の事前計算
[per-well 整合性特徴 + oracle a*,b*]を読んで HGB を fit)。保存物はモデルでなく**テーブル**。
∴「UK が変わったなら oracle/特徴をテーブルごと augment UK で再計算して再学習する」のが**内部整合的で妥当**(ユーザ指摘は正しい)。

そこで **2 通り**を用意し、両方を honest 773 CV で測った:

| 版 | gate テーブル | **提出 gate(CONSIST-only 12特徴)honest CV** | (参考)解析系 full-FEATS honest CV |
|---|---|---|---|
| exp94(baseline) | exp041(旧UK) | **8.2360** | 8.1824 |
| **exp119 re-fit**(gate も augment UK で再学習) | **exp119(augment)** | **8.2290(−0.0070)** | 8.1512(−0.0312) |
| exp119 faithful(gate 不変, 19井のみ更新) | exp041(旧UK) | ≈ −0.009 規模 | 8.1731(−0.0093) |

⚠**ラベル注意(ユーザ指摘で訂正)**: **exp94 の公表 honest CV は 8.1824 で不変**(= full-FEATS gate=bundle d41。
no-swap で厳密再現)。上表の **8.2360 は「exp94 と同一パイプラインを CONSIST-only gate で測り直した値」**であって
exp94 の CV ではない。両者は no-swap・同一 fold/protocol で**特徴集合だけ**が違う 2 つの gate(full-FEATS 64 = CONSIST12+WF48+E28_4 vs CONSIST 12)。
**= exp93/exp94 の既存の gate 不一致を exp119 で発見**: 公表 8.1824 は exp041 が phantom として deprecate した
surface/geometry 特徴を含む full-FEATS gate で測られ、**実際に提出する gate(CONSIST-only)の no-swap CV は 8.2360**
(公表より ~0.05 悲観=full-FEATS の phantom 利得ぶん)。これは exp94 側の課題で別途要確認。

★**鍵: 提出が実際に使う gate は CONSIST-only(12特徴)**(`train_gbdt` は `tbl[CONSIST]` のみ使用)。
**その提出 gate で測ると full re-fit の利得は −0.0070** = faithful とほぼ同等で、**どちらを出してもほぼ同じ**。
**−0.0312 は解析系の full-FEATS gate(CONSIST + WF/E28 = 64特徴, exp93 が bundle d41 を作るのに使った gate)でのみ出る数字**で、
提出には乗らない。その full-FEATS の余分 spillover(−0.0247)は churn(下記)だが、**提出 gate にそもそも存在しない**ので実害なし。

→ **採用 = re-fit 版**(`submission_blend_proj_augUK_refit_nb.ipynb`)。UK を替えたら gate も再学習する内部整合版。
faithful 版(`submission_blend_proj_augUK_nb.ipynb`)も最小差分(754井 exp94 byte一致)の保守代替として残す。**提出 gate では両者ほぼ同値**。

## full-FEATS gate でのみ出た −0.0312 が churn だった件(参考・解析系の話)

bundle d41(exp93/exp94/exp119 の解析基盤)は full-FEATS gate で作られている。そこで full re-fit すると −0.0312 だが:
- **分解**: direct(19井 UK改善)−0.0065 + spillover(**UK不変の754井**への gate 再学習波及)−0.0247。利得の8割が UK 無関係。
- **頑健性**: fold を振ると符号反転。well-fold seed の **2/3 でプラス(=改悪)** + tw-fold で負。
  ※当初「frac_neg 0.75」と書いたが、HGB は `random_state` がサブサンプル無効時に効かず **tw の 5 seed は完全同一**。
    真に独立な config では **frac_neg = 0.50**(検証で訂正)。
- **placebo(公平版, per-well matched-energy)**: ランダム19井を実 augment と同じエネルギー分布で摂動し再学習すると null 平均 −0.0225。
  real(−0.0312)は公平 null の **28 パーセンタイル(z=−0.45)= churn と区別不能**。
  ※当初 placebo は中央値一様 std で過小パワー化し z=−0.98 と「特別」に見えていた(検証指摘で per-well matched-energy に修正)。

= full-FEATS gate の余分利得は CLAUDE.md 鉄則の脆い少数井 CV([[exp012]]/[[exp024]])に該当する churn。
**だが提出 gate(CONSIST-only)にはこの余分が無く、re-fit=−0.0070≈faithful なので、提出判断には影響しない。**

## 本物の利得 = 19 境界井律速の ~−0.007〜−0.009

提出 gate で re-fit −0.0070 / faithful ~−0.009、いずれも 19 境界井で UK 近傍選択が良くなる分。exp117 standalone −0.0196 と整合
([[exp117-group-aware-neighbor-selection-nogo]])。pooled では noise 規模(faithful full-FEATS P(gain)=0.668 / CI[−0.042,+0.012])。
19井 proj 9.288→8.939 だが **2井(91db7070 −4.27 / 4a8ecc0b −1.35)が牽引**で thin。

## 実装(全て honest 773 / 3,783,989点 / typewell 5-fold, leak-free, 再学習なしで既存OOF再利用)

- `verify_baseline.py` — bundle d41 を exp93 recipe(full-FEATS)で再構成し bundle と max\|Δ\|=0、blend 8.2582 / proj 8.1824 を完全再現。
- `recompute_uk_aug.py` — exp117 group_uk harness で全773井 augment-UK eval偏差を bundle 点順に整列。dist-k4↔bundle uk max\|Δ\|=3.8e-6、standalone 10.6218、変化19井(exp117 一致)。
- `rebuild_gated.py` — full-FEATS gate を augment UK で再構成(8.1512)。control(旧UK)で 8.2582/8.1824 再現を assert。
- `analysis_robust.py` — full-FEATS の分解 / fold頑健性 / placebo(旧版)。`placebo_fair.py` — 公平 per-well matched-energy placebo(28パーセンタイル)。
- `compute_final.py` — faithful 版(gate 旧UK・19井のみ更新, 754井 byte一致を assert)→ full-FEATS 8.1731。
- `build_refit_table.py` — **`exp119_train_table.csv`(augment UK)を生成**。旧UK再計算が exp041_train_table を max\|Δ\|<1e-4 で再現、
  UK独立列(sel_*/seedstd_*)は全773で一致、UK依存列(uk_*/oracle)は 19井のみ変化を assert。**CONSIST-only honest CV** baseline 8.2360 / re-fit 8.2290 を算出。

## 提出 NB(2 版, どちらも exp94 NB の gate セルを書換 + projection は不変)

`build_submission_nb.py` が exp94 NB(`submission_blend_proj_nb.ipynb`)の gate セルを 8 箇所アサーション付き書換:
- `predict_uk` → `predict_uk_augment`(近傍選択のみ augment 化)。
- test typewell を train group 統合プロファイルへ **GR best-lag 照合**(overlap≥200ft, RMSE<2.0 で group 確定)。
- **未照合(grp=−1)は同group井を追加しない = exp029(距離K4)と完全一致**(ユーザ要件の保守設計, exp117 と同型)。

1. **`submission_blend_proj_augUK_refit_nb.ipynb`(★採用・推奨)** — gate も augment UK で再学習(`exp119_train_table.csv` を読む)。
   `build_refit_nb.py` が table 参照を exp041→exp119 に差替。内部整合(UK と gate が同じ UK 由来)。提出 gate honest CV 8.2290(−0.0070)。
   **アタッチ**: ①コンペデータ ②`exp075_train_top50.parquet` ③**`exp119_train_table.csv`**(exp041 でなく)。
2. **`submission_blend_proj_augUK_nb.ipynb`(保守代替)** — gate は exp94 のまま(`exp041_train_table.csv`)。754井 exp94 byte一致、19井のみ更新。

### ローカル検証(全 pass)
- `smoke_augUK.py`: サンプル group 照合 **19/2/19**(RMSE 0.0)。**未照合 tg=−1 → augment==distance==exp029**(40井 max\|Δ\|=0)。境界井で augment が NB-偏差=honest uk_aug を ~2e-6 再現。
- `smoke_endtoend.py`(`run_predictions(force_hidden=True)`): group照合→augment→selector-PF→gated→出力 完走、submission.csv 14,151行=sample・全有限・tvt∈[11601,12235]。
- re-fit NB: gate セルが `exp119_train_table.csv` を読み `train_gbdt` が CONSIST-only でその場学習することを確認。

### 独立4レンズ敵対検証(ワークフロー, 25 findings)
ブロッカー0 / REFUTED0 / UNCERTAIN0。leak-free(全項目)・headline 数値の独立再現・提出NB正しさ全 CONFIRMED。
churn レンズが本 README の robustness/placebo 統計の過大評価を 2 件指摘 → 上記の通り訂正済(訂正後も churn 結論は不変、むしろ強化)。

## LB 実測(2026-06-24 提出)= public LB **8.399**(★我々の honest stack で LB 最良更新, exp94 8.545 → −0.146)

⚠ **honest 773 CV は −0.0070(noise規模)なのに LB は −0.146 = ~20倍 over-transfer** → **favorable public draw の公算大**:
augment が大きく直す境界井(例 91db7070 per-well RMSE 26.6→22.3, 4a8ecc0b 3.13→1.95)が public 52井に入った可能性。
検算: 1井 5000点を 26→22ft で直すだけで 52井 pooled RMSE は 8.545→~8.33 動く=−0.146 は境界井 1-2 本で説明可。
**±1.5 の 52井ノイズ band 内**でもある(事前見込み「LB は exp94 と実質同値」も棄却されてはいない)。
**ただし downside 無し**: exp119 は exp94 と **19境界井のみ差**(754井は exp94 と同等、19井は augment が改善/中立)→
private 148井でも境界井は同様に改善するが **margin は full-773 の −0.007 へ回帰見込み**。
**public 8.399 を最終選択の絶対指標にしない**(重テール/少数井 favorable-draw の罠, docs/cv_lb_scores.md 冒頭ルール)。
[docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) に追記済。

## ファイル
- `submission_blend_proj_augUK_refit_nb.ipynb`(★採用, gate再学習) / `submission_blend_proj_augUK_nb.ipynb`(保守代替, gate不変)
- `exp119_train_table.csv`(augment UK gate テーブル) / `build_refit_table.py` / `build_refit_nb.py` / `build_submission_nb.py`
- `verify_baseline.py` / `recompute_uk_aug.py` / `rebuild_gated.py` / `analysis_robust.py` / `placebo_fair.py` / `compute_final.py`
- `smoke_augUK.py` / `smoke_endtoend.py` / `plot.py`→`fig_exp119.png` / `results.json` / `changed_wells.csv` / `uk_aug_aligned.npz` / `exp119_final.npz` / `exp119_oof.npz`

### honest 性・健全性
- flat=15.9099(集計バグ無)、control(旧UK)で 8.2582/8.1824(full-FEATS)再現。
- **leak なし**: group は typewell GR マッチ(input)由来で TVT 不参照、UK は leave-one-well-out、gate は整合性特徴、projection は幾何のみ。
- re-fit テーブルは UK 依存列だけが19井で変化(局所性を assert で実証)。
