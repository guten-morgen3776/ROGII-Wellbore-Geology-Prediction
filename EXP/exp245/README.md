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

## 結果

（実行後に追記）

## 結論

（実行後に追記）
