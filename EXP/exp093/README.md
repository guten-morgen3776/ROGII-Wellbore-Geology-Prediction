# exp093 — exp059 の GBDT スタックを **exp075 combined_top50 特徴**に差し替えて再学習 + 最適ブレンド比率探索

## 施策(ユーザー依頼)

> exp059 が現在の最高精度。exp075 はそのうち **GBDT スタッキング部分の特徴量を少量にし洗練**したもの。
> よって **exp059 の特徴を exp075 の top50 に差し替えて再学習**し、その上で **最適なアンサンブル比率を探索**せよ。

= exp059 の sub_1 スタック(**LGB×3 + CB×2 → Ridge(positive) メタ → apply_pp**)の **アーキテクチャは verbatim 維持**し、
入力特徴だけを exp059 の **195特徴 → exp075 combined_top50**(parquet 37 + exp070 近傍幾何 e70_* 13本)に差し替えて
honest 773井フル再学習 → `blend(w)=w·exp041 + (1−w)·sub_1` の最適 w を探索する。

**=2因子の切り分け**: exp059→exp093 は「特徴のみ」入替(モデル固定)、exp075→exp093 は「モデルのみ」入替(同じ50特徴)。

## 実装(773井フル honest tw-fold OOF / 3,783,989点 / typewell 5-fold)

- **アーキテクチャ** = `EXP/exp093/exp093_run.py`。`LGB_PARAMS×3`・`CB_PARAMS×2`・`Ridge(α1.66,positive)`・`apply_pp(α1/τ85/w_pf.09)`
  はすべて **exp059_run.py から verbatim コピー**(`--models all`)。train内10% well-holdout で leak-free 早停止。
- **特徴差し替え** = `load_combined()`。`EXP/exp075/feature_sets.json:combined_top50`(50本)を
  - parquet(`EXP/exp059/sub1_features.parquet`)から **必要37列のみ** + `md_since`/`pf_ancc_delta`/`last_known_tvt`(後処理用)を読込、
  - `EXP/exp075/exp070_feats.npz` から e70_* 13本を npz点順で結合(**exp075 と同一ファイル md5 f2d7aa60**)。
- **整合性(検算)**: exp041 per-point OOF = **8.3492**(combiner gated tw-OOF と厳密一致)、flat persistence pooled = **15.9099**
  (exp001 公式773 CV と一致 → ハーネス集計 = 公式メトリック)。parquet 点列は npz と well 配列完全一致・target max|Δ|=0.0000。
- **評価** = pooled 773 RMSE の w スイープ(0.01刻み + argmin 近傍 0.01 fine)+ typewell-group bootstrap で P(gain)/CI95。

## 結果

### sub_1(base learner)= 差し替えは sub_1 レベルで明確に効いた

| sub_1 構成 | n特徴 | honest sub_1(apply_pp) | Δ |
|---|---|---|---|
| exp059: 195特徴 × LGB×3+CB×2+Ridge | 195 | 10.6326 | — |
| exp075: combined_top50 × **単一HGB** | 50 | 10.4059 | −0.227(モデル弱・特徴良) |
| **exp093: combined_top50 × LGB×3+CB×2+Ridge** | **50** | **10.1985** | **−0.434 vs exp059 / −0.207 vs exp075** |

★**exp093 sub_1 = 10.1985 = これまでで最良の base learner**。**特徴刈込(195→50, exp070幾何13本込)とスタック(5モデル)の両方が寄与**:
exp075→exp093(同じ50特徴・モデルのみ強化)で −0.207、exp059→exp093(同じスタック・特徴のみ改善)で −0.434。
- raw booster: lgb1 10.552 / lgb2 10.354 / lgb3 10.360 / cb1 10.471 / cb2 10.524(boosters 相互corr 0.95–0.99)。
- ridge メタ重み: **lgb1 .148 / lgb2 .404 / lgb3 .339 / cb1 .146 / cb2 .080**(LGB系が支配、CB軽い)。

### exp041 とのブレンド最適比率(= 依頼の直接の答え)

| w(exp041) | 0.75 | 0.80 | **0.83** | 0.85 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| blend pooled | 8.2770 | 8.2600 | **8.2574** | 8.2588 | 8.2733 | 8.3492 |

★**最適アンサンブル比率 = w(exp041) ≈ 0.83〜0.85**(= sub_1 を **15〜17%** 混ぜる)。0.01刻み argmin = **8.2574 @ w=0.83**、
0.85 でも 8.2588 とほぼフラット。**exp059 の 0.90 から 0.83 へシフト**= sub_1 が強くなり混ぜる比率が上がった。
- bootstrap(typewell-group): w0.83 **P(blend<exp041)=0.95** CI95[−0.210,+0.021] / w0.85 **P=0.97** [−0.194,+0.008] / w0.90 **P=0.99** [−0.143,**−0.012**](CI完全に負)。
- vs exp059 best blend **8.3049** → **−0.047**(明確改善)。vs exp075 best blend **8.2582** → **−0.0008(実質タイ)**。

### ★直交性天井(本実験の最重要知見)= sub_1 を 0.21ft 良くしても blend は動かない

exp093 sub_1 は standalone で exp075 より **0.21ft 良い**のに、exp041 とブレンドすると **両者ほぼ同点**(8.257)。理由は **直交性であって精度ではない**:

| 指標 | exp059 sub_1 | exp075 sub_1 | exp093 sub_1 |
|---|---|---|---|
| standalone RMSE | 10.633 | 10.406 | **10.199** |
| corr(誤差, exp041誤差) | 0.712 | **0.695** | 0.714 |
| 偏相関(sub vs target \| d41) | 0.135 | **0.182** | 0.179 |
| 2変数LS floor `target~a·d41+b·sub` | 8.2608 | **8.1978** | 8.2032 |

★**exp093 の追加精度は exp041 が既にカバー済みの誤差部分空間に入っている**: 誤差が exp041 と **より相関**し(0.714>0.695)、
exp041 を制御した後の **新規(直交)信号はむしろ僅かに小さい**(偏相関 0.179<0.182)。2変数LS floor でも sub75=8.1978 が sub93=8.2032 を
わずかに下回る(同オーダーの差 0.005ft)。**= blend に効くのは standalone RMSE でなく exp041 に直交する成分**。
typewell-group別でも 29井群 help / 25井群 hurt の相殺(net −0.0002)。`fig_orthogonality.png`。

### ★3-arm ブレンドが天井をわずかに破る(exp075 単一HGBを第3アームに)

直交性が壁なら、**exp041 にも exp093 にも直交する別アーム**を足せば動く。exp075 の単一HGB(sub75)を3本目に入れると:

| ブレンド | honest pooled | 算定 |
|---|---|---|
| 2-arm 1パラメータ掃引(d41+sub93) | 8.2573 | w=0.829 |
| 2-arm per-fold-refit NNLS(d41+sub93) | 8.2534 | honest |
| **3-arm per-fold-refit(d41+sub93+sub75)** | **8.2520** | **honest(per-fold再fit→hold予測)** |
| 3-arm 固定重み 0.842/0.092/0.148 を全体評価 | 8.1968 | ⚠in-sample楽観(重みが全点を見ている) |

★**3-arm = 0.842·exp041 + 0.092·exp093_sub1 + 0.148·exp075_sub1 → honest 8.2520**(2-arm honest 8.2534 / 掃引 8.2573 を上回る)。
- **unlock**: exp075 単一HGB は standalone は弱い(10.41)のに **blend 重みは sub93(0.092)より大きい 0.148** を獲得 = exp093 スタックが捉えない信号を持つ(独立アーム)。
- ⚠**8.1968 は in-sample 楽観**(3パラメータを全点で最適化)。デプロイの honest 推定 = **8.2520**。per-fold係数は安定(d41 std0.023 / 両booster腕 std0.045)なので固定重みで一般化可。
- raw 5 boosters を per-fold meta に直接入れるのは過学習(8.283)→ **積み上げ済 sub93 を中間アームに**するのが正(確認: 最良単一booster lgb2+d41=8.2542 > 3-arm 8.2520)。

## 多エージェント敵対検証(verify→diagnose→explore workflow, agent 5)

- **A1 独立再計算**: 全数値を bundle から独立再計算 → **±0.0001ft 一致**(sub93 10.1985 / blend 8.2574@0.83 / exp041 8.3492)。flat=15.9099=公式CVで集計健全性確証。
- **A2 リーク監査(敵対的)**: **leak なし(severity none)確定**。e70 `_o` 特徴は近傍井の formation tops + 自井既知軌道幾何のみ使用し **eval-zone TVT(target)は不使用**(builder は fold非依存)。exp093 は exp075 と **同一 npz(md5 f2d7aa60)**=新規リーク導入ゼロ。**決定的反証**= exp075 が同 `_o` 特徴で **LB 9.971 < CV 10.44**(リークなら LB≫CV になるはずで逆)。10.41→10.20 の改善は LGB≥HGB(~0.06)+5モデルstack(~0.15)で説明可、不審でない。
- **A3 比較公平性(confirmed_with_caveats)**: sub59/sub75/sub93 は同一点集合・同fold・同PP・同exp041基準で apples-to-apples。⚠ただし exp059→exp093=特徴のみ / exp075→exp093=モデルのみの swap であり、exp075→exp059 は **モデル+特徴の2因子**(clean な model-only swap は exp093 vs exp075 のみ)。

## 結論 = 🟢 honest CV この sub_1×exp041 系統で最良(2-arm 8.2574 / 3-arm 8.2520)

- **依頼への直接回答**: 特徴を exp075 top50 に差し替えて再学習した sub_1 = **10.1985(最良 base learner)**、**最適アンサンブル比率 = w(exp041) ≈ 0.83〜0.85**(15–17% sub_1)。**exp059(8.305)比 −0.047、P(gain) 0.95–0.97**。
- **ただし exp075 の blend(8.258)とは実質タイ**: sub_1 を 0.21ft 良くしても **直交性天井**で blend は動かない(追加精度が exp041 既存部分空間内)。→ **「base learner の standalone 精度向上は exp041 とのブレンド価値に直結しない」**を定量実証。
- **天井を僅かに破るのは 3-arm**(exp041+exp093+exp075=honest **8.2520**): exp075 単一HGB が両者に直交する独立アームとして機能。gain は −0.001〜−0.005 と小さいが「exp075 を捨てず活かす」価値あり。
- **LB 転移の見立て**: CV −0.047(2-arm)は exp059 の CV→LB ~4倍over転移に倣えば LB を僅か動かしうるが、**52井 public ノイズ ±1.6ft 内**の可能性が高い(単独で LB を明確に動かす施策ではない)。価値は **model-class 多様性 + 第2提出(private ロバスト)ヘッジ**。
- ⚠ `_o`(optimistic 近傍)の **新フィールド崩落リスク**は exp075 caveat を継承(隠し test に同フィールド train 近傍が無いと劣化しうる。`_c` cons版も併用が保険)。LB は exp075 で −0.47 over(public favorable の可能性)。

## デプロイ推奨

- **最大 honest CV を取るなら 3-arm 固定重み**: `pred = 0.842·exp041 + 0.092·exp093_sub1 + 0.148·exp075_sub1`(honest 8.252)。
  実装は exp059/exp075 の提出NB部品(exp041 predict_gated + 各 sub_1 学習済推論)を 3本ブレンドするだけ。
- **シンプル堅牢なら 2-arm**: `pred = 0.85·exp041 + 0.15·exp093_sub1`(8.2588、w 0.80–0.85 でフラット・P 0.97)。
- どちらも exp059(8.305→LB8.729)より honest CV 上。第2提出(多様性ヘッジ)として更新候補。

## ファイル
- `exp093_run.py` — exp059 スタックを combined_top50 で再学習 + ブレンド掃引 + bootstrap(`--models all|lgb1`, `--featset`)
- `plot.py` → `exp093_blend.png` — w 掃引比較(exp093 vs exp059 vs exp075 vs exp041)
- `analysis_bundle.npz` — 全 OOF(target/well/sel/uk/d41/fold/group/sub93/oof93×5/sub75/sub59)= 検証・診断用バンドル
- `sub1_oof_combined_top50_all.npz` — exp093 sub_1 OOF キャッシュ(d_sub1/d_sub1_sg/raw oof×5)
- `blend_sweep_combined_top50_all.npz` — w 掃引結果 / `run_all.log` — 学習ログ
- `fig_orthogonality.png` — 直交性天井の診断図 / `_wf/` — 検証ワークフローの解析スクリプト(diag/explore/fig)
