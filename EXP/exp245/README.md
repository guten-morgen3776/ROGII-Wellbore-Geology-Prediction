# exp245 — 公開NB「nb4: gated engine」ローカル移植・honest CV 検証

## 目的

`pub_nb/rogii-nb2-cv-harness-baselines.ipynb`（中身は **nb4: gated engine v1.0**、
ファイル名とタイトルが食い違っている公開NB）を、**アルゴリズムはそのまま**にローカルで
773井 honest CV を回せる `.py` へ移植し、主張どおりのスコアが出るかを実測する。

### nb4 の主張（何を検証するか）
- 前作 nb3 は「CV 良・LB 悪(~25 vs B0 15.741)」= cross-well transfer failure。
- nb4 の答え = **per-well self-validation gating**。隠し井でエンジン(FILTER)を信じる前に、
  その井の既知 prefix の末尾40%(`PS_FRAC=0.6`)を隠して予測し、**hold-last(B0)を実測で
  上回った井だけエンジンを展開**する。最悪 B0 床(~15.7)、勝てる井だけ上積みの非対称賭け。
- prior は mixture(B4空間面 + B0持続パス)で悪い空間priorを多数決で否決。
- 検証の生命線 = `gate_validity_corr` = corr(log(pseudo FILTER/B0比), log(real 比))。
  これが高くないとゲートは空回り。

## 実装（このフォルダ）

- [exp245_gated_engine.py](exp245_gated_engine.py) … NB の全アルゴリズム関数を**逐語移植**
  （build_s_kernel / compute_emission / fwd_bwd_joint(HMM前向き後向き) / run_filter /
  predict_candidates / pseudo_eval / gate_pick / spatial_for など）。
  - **ローカル適応（アルゴリズム不変・結果不変の実行差のみ）**:
    1. パス: Kaggle `/kaggle/input/...` → ローカル `input/train`・`input/test`。
    2. 並列: Cell6 の井単位ループを `ProcessPoolExecutor`(fork + BLAS/OMP スレッド=1)で
       多コア化（exp009 実績パターン）。各井の FILTER/pseudo/gating は井独立なので**決定論**、
       直列と bit 一致。CLAUDE.md「773フルは多コア並列で」に準拠。
    3. 提出セル(Cell8): ローカル test は3井(フォーマットサンプル)のみで無意味なため
       既定 off。`--submit` で有効化可（`submission.csv` は3井サンプル上に生成されるだけ）。
  - CLI: `--limit N`(先頭N井のスモーク) / `--workers K`(既定6) / `--submit`。
  - 出力: `artifacts/report.json`（NBの REPORT 相当）、CV表・best rule・engine展開率・
    gate validity相関・worst12井を print、`artifacts/*.png` グラフ3枚。

## 実行方法

```bash
# スモーク（動作確認・数分）
EXP/exp008/.venv/bin/python EXP/exp245/exp245_gated_engine.py --limit 16 --workers 6

# honest CV 本番（773フル。採否はこちらの値で判断）
EXP/exp008/.venv/bin/python EXP/exp245/exp245_gated_engine.py --workers 6 \
    2>&1 | tee EXP/exp245/artifacts/cv_run.log
```

★ローカルCVの鉄則（CLAUDE.md）: **採否・優劣の判断は必ず 773フルの値で**。小標本は方向確認のみ。
検算: flat B0(hold-last) の pooled が exp001 の **15.9099** に一致すればハーネスの集計は公式773CVと同一。

## 結果（773フル honest CV, 2026-07-16, ローカル M5 6コア 122秒）

`artifacts/cv_run.log` / `artifacts/report.json`。tuning best = temp=4, sigp=25。

| 手法 | honest CV (ft) | メモ |
|---|---|---|
| **B0 (hold-last)** | **15.9099** | ★exp001 と**完全一致** → 集計は公式773CVと同一・移植は忠実 |
| **FILTER (エンジン単体)** | **13.9034** | B0 を −2.01。GRレジ天井族(既知 honest ~12.8-13) |
| GATED_soft (best rule) | 14.1107 | **★raw FILTER より悪い(+0.21)** |
| GATED_0.9 | 14.8654 | |
| GATED_0.75 | 15.0248 | |
| GATED_1.0 | 15.3571 | |
| FILTERxB4 | 18.5603 | 空間B4に引きずられ悪化 |
| B4 (空間prior単体) | 28.7154 | 破滅的。ANCC-IDW面は評価ゾーンで大外し |

- **gate_validity_corr = 0.137**（corr(log pseudo比, log real比)）。ほぼ無相関。
- engine deployed on **100%** of wells（soft は常にエンジン寄り重み）。

### ゲート破綻の機序（worst井が露骨）
リハーサル(prefix末尾40%)で FILTER を最も自信を持って推す井が、実 eval-zone では
FILTER が破滅する井と一致する = **pseudo-eval が本番を予言していない**。
- `896d15b9`: ps_flt=0.58 ≪ ps_b0=5.09（FILTER 9倍良いと判定）→ 実 filter=93.62 ≫ b0=29.78
- `33c40295`: ps_flt=0.27（絶好調と判定）→ 実 filter=42.07 で破滅
- `efe96181`: ps_b0=92.04（B0最悪と判定)→ FILTER採用 → 実 45.66 で破滅

原因 = **prefix(ビルド〜浅い横引き) と 評価ゾーン(深い水平) で誤差構造が違う**（既知の
ビルド汚染 [[exp182]] / 井固有 nugget [[exp029]]）。リハーサルで測れるのは prefix の
GRトラッキングだけで、評価ゾーンの発散(井固有 level offset)は予言できない。

## 結論

- **移植は忠実**（B0=15.9099=exp001 で検算済）。ローカルで 773フル 122秒。
- **nb4 の中心命題「per-well self-validation gating」は honest CV で REFUTED**:
  ゲート版(14.11)は raw FILTER(13.90)より悪く、B0床の保護にもならない。
  `gate_validity_corr=0.137` が示すとおり prefix リハーサルは eval-zone を予言できない。
- エンジン FILTER 単体は honest 13.90 で B0 を −2.0 上回るが、これは **GRレジ登録天井族**
  ([[gr-registration-standalone-ceiling]] honest ~12.8-13)であり、team 本命の 8ft台アーム
  ([[exp226-hmm-into-exp222-constrained-add]] 等)とは別次元。LB 転移も期待薄。
- **採否: NO-GO**（ゲートは net 負、エンジンは天井族）。学びは「prefix 自己検証は
  評価ゾーンの井固有 offset を測れない=ゲートの前提が崩れる」こと。

