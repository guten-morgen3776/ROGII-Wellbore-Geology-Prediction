# exp235 — HMM ハイパラの honest-CV sweep(Kaggle T4)+ 🔴batched初期rate事前バグの発見・修正

## 目的

[[exp224]] の改善カタログ **Tier1-①**(推論時間を増やさない案, ユーザ選択)を実行する。
HMM([[exp223]] 厳密FB smoother, 本線 [[exp226]] で α0.16 の脱相関アーム → public LB 6.897)の
**deploy config は公開NB設定の丸写しで、773 honest CV では一度もチューニングされていない**。
[[exp224]] の GPU 化(**32分/773井**)で sweep が初めて現実的になった。

**狙い(exp224 診断が示す照準)**: HMM は easy/mid 井で**過平滑に負け**、hard 井で大勝している。

| 帯(PF の per-well RMSE で層別) | 井数 | HMM | PF |  |
|---|---|---|---|---|
| easy (PF<5) | 335 | **5.35** | 3.36 | HMM 過平滑で負け |
| mid (5–15) | 342 | **11.43** | 8.55 | 同上 |
| hard (PF>15) | 96 | **20.27** | 25.02 | ★HMM 大勝(= blend 価値の源泉) |

→ **hard の救済を壊さずに easy/mid を締める** config を探す。

---

## 🔴 副産物(だが本命より重要かもしれない): batched 実装の初期rate事前バグ

sweep は rate 格子に触るノブ(`rate_span`/`n_rates`/`r0_sig`)を含むため、先に batched エンジンを点検して**実バグを発見**した。

**バグ**: [hmm2_cuda.py](../exp224/hmm2_cuda.py) `_batch_arrays` と [hmm2_gpu.py](../exp224/hmm2_gpu.py) `_fb_torch_batch` が、
初期 dip 事前 `A0[p,r] = N(pos; start_p, start_sig) · N(rates[r]; r0, r0_sig)` の **rates を `S_list[0]["rates"]`
(バッチ先頭井の rate 格子)で作り、全井に流用**していた。しかし `_prep` の
`rates = linspace(-span, span, n_rates)`, `span = max(rate_span, |ir|+0.04)` は **`ir`(pre-PS 末尾30点の dip)依存 = 井ごと**。
→ **773 中 27 井が span 0.11/0.12**(他は 0.10)。混在バッチではこの27井の**初期dipが誤った rate セルに載る**。

**実証** ([verify_rates_bug.py](../exp224/verify_rates_bug.py), torch-CPU vs numba-CPU 参照):

| | max\|Δ vs CPU参照\| | per-well RMSE |
|---|---|---|
| B=1(自分が先頭) | 0.0069 ft(=f32ドリフトのみ) | 0.0019 |
| **B=2 混在(先頭 span0.10, 対象 span0.12)** | **1.045 ft** 🔴 | **0.471** |
| 修正後 B=2 | 0.0069 ft(B=1 と一致) ✅ | 0.0019 |

CUDA 側 `_batch_arrays` の A0 も自井 rates 参照と **max\|Δ\|=0** で一致確認。**両パス修正済**。

**なぜ sweep の前提条件か**: 未修正のまま `rate_span` を上げると **全井の span が揃ってバグが消える** →
その config だけ不当に有利になり、**config 比較そのものが壊れる**。

**影響範囲**:
- **honest CV への影響は小**(27/773井, exp224 の GPU-CPU 差 +0.0059 の一部を説明)。exp223/exp226 の
  **blend 重み最適化は CPU 版 OOF で行っており汚染なし**。
- ⚠ **deploy 側は汚染あり**: [[exp226]] 提出NB(LB 6.897 の balanced 等)の Part1 HMM は**旧 buggy `_batch_arrays` を inline**
  している。test ~200 井のうち **|ir|>0.065 の井(~3.5% ≈ 7井)** で初期dipが誤る。
  → **再生成すればわずかに正しくなる**(期待効果は微小だが符号は改善方向)。**ユーザ判断待ち**(提出物の再生成は勝手にやらない)。

---

## 成果物

- ★**[sweep_exp235_hmm_nb.ipynb](sweep_exp235_hmm_nb.ipynb)** — Kaggle T4 sweep NB(自己完結)。
  [build_sweep_nb.py](build_sweep_nb.py) で生成(**修正済 hmm2_gpu / hmm2_cuda を inline**、bug 再混入を build 時 assert で防止)。
- [verify_nb_local.py](verify_nb_local.py) — NB をローカル実データで **end-to-end 実行**して検証(下記)。

### NB の設計(bench NB からの差分)

| 項目 | 内容 |
|---|---|
| アタッチ | **コンペデータのみ**(HMM は各井自己完結)。Accelerator=**GPU(T4)必須**。 |
| パス | 冒頭「🗂️ 設定」1セルに集約(CLAUDE.md 準拠。build 時に「他コードセルに `/kaggle/` が無い」を assert) |
| ★**メモリ** | bench は 773井の prep を全保持 = **em だけで 20.7GB**(実測 26.8MB/井)= RAM 綱渡り。本NBは **DataFrame のみキャッシュ(0.56GB)し、prep はバケット毎に作って捨てる**(17ms/井 = 13s/config)。 |
| 出力 | `sweep_meta.npz`(wid/n/true/persistence)+ `sweep_<tag>.npz`(**OOF pred + std + per-well RMSE**)+ `sweep_summary.csv`(**config 完了ごとに追記**=途中終了でも結果が残る) |
| 時間ガード | `TIME_BUDGET_H=8.0`。完了 config の平均から**次を開始すると超過する場合は開始しない**(graceful stop, 残 config を表示)。セッション分割は `CONFIG_SLICE` |
| RESUME | 既存 `sweep_<tag>.npz` はスキップ |
| ゲート | `persistence=15.9099`(集計健全)/ `base` config が **CPU 11.0444 と \|Δ\|≤0.02**(エンジン健全)。※exp224 の初回 11.0503 は**上記バグ込み**の値ゆえ、本NBは CPU により近づくのが期待 |

### sweep グリッド(14 config, 優先度順 — 時間切れは後ろから落ちる)

base = `step0.20 / band_pad150 / n_rates41 / rate_span0.10 / sig_r0.002 / sig_p0.02 / mom0.998 / lam1.0 / start_sig0.75 / r0_sig0.01`

`base` → `lam1.5` → `sr0.001` → **`lam1.5_sr0.001`(★本命: 締める×硬く)** → `lam2.0` → `sr0.004` →
`lam0.6` → `lam0.6_sr0.004` → `sr0.003` → `lam1.5_sr0.004` → `r0sig0.02` → `mom0.99` → `mom0.9995` → `r0sig0.005`

**ノブの意味と、コードから読み取った注意点**:
- `lam` … emission(GR尤度)の重み。**lam↑ = GRを信じて事後を締める = 過平滑の是正方向**(easy/mid 狙い)。
- `sig_r` … rate 拡散。PF の stiffness 対応(exp201/203 で PF 唯一の実レバー)。
  ⚠ **OU 3-tap の飽和**: `v_r=(sig_r√dm/sr)²`, `sr=2·span/40≈0.005`, `dm≈1` → **sig_r≳0.0047 で `tot>0.9` クリップが常時発火**
  してカーネルが歪むだけ。ゆえに **sig_r は 0.004 まで**に留めた。
- `mom` … rate の OU persistence(flat-TVT アンカーの強さ)。
- `r0_sig` … 初期 dip 事前の幅。既定 0.01 は sr の **2セル分しかない=かなりタイト**(pre-PS 末尾30点 median の `ir` に強く commit)。
  上のバグがまさにここに巣食っていた事実も踏まえ、緩める/締める両方を入れた。
- ★**`sig_p` は不活性**: `spe = max(sig_p, 0.35·step) = 0.07 ft` がグリッド床で、`sig_p=0.02` は**効かない**(振っても無駄)。
  位置ノイズを本当に絞るには `step` を縮めるしかない(格子分解能系は飽和公算 [[exp181]] → wave-2 送り)。

見積: 14 × 32分 ≈ **7.5h**(8h ガード内)。**まず `N_WELLS=20` で smoke → `0` で本番**。

### ローカル検証(GPU 無しで駆動部を実データ実行)

[verify_nb_local.py](verify_nb_local.py) は NB のコードセルを順に exec し、**CUDA エンジン `run_batch_cuda` だけを
torch-CPU 版(CV等価が exp224 で実証済)に差し替えて**、実データ(input/train 5井)で end-to-end に回す。**全ゲート通過**:

| ゲート | 結果 |
|---|---|
| G1 base config vs **numba CPU 参照**(hmm2_cpu.run_hmm2) | max\|Δ\| **0.0055 ft** ✅(= f32 ドリフトのみ) |
| G2 cfg がエンジンまで届く(lam1.5 で予測が変わる) | max\|Δ\| 4.78 ft ✅ |
| G3 RESUME が既存 npz をスキップ | 再計算ゼロ ✅ |
| pooled 再計算一致 / NaN 無し / 形・整列 / summary.csv | すべて一致 ✅ |

### 敵対検証WF(5レンズ × 各指摘を独立skeptic が反証, 32エージェント)

**34指摘 → 13 CONFIRMED / 21 棄却**。CONFIRMED は全て修正済み(修正後に NB 再生成 + 全ゲート再通過):

| # | 重大度 | 指摘 | 対処 |
|---|---|---|---|
| 1 | 🔴**critical** | **RESUME が tag だけで skip** → NB が指示する「N_WELLS=20 で smoke → 0 で本番」を**同一セッションで**踏むと、**20井で書いた npz を773井の結果として skip**。sweep 表が静かに汚染され、**base ゲートも飛ぶ** | skip 前に **npz の井数と cfg を検証**(不一致なら再計算)。`SKIP(既存 N井・同一cfg)` と表示 |
| 2 | 🔴**major** | **ホスト側で ALPHA[(T+1),B,P,R] を確保してから丸ごと H2D** → 未初期化 ~8GB を毎バケット転送(773井1configで ~940GB の PCIe + ホスト RSS 8GB スパイク) | **device 上で確保し A0 スライスのみ転送**(数値は完全同一: t≥1 は必ずカーネルが上書き)。fallback 付き |
| 3 | minor | smoke(N_WELLS=20)でも base ゲートが「✅ CV等価」と表示され得る | **全773時のみゲート判定**、smoke では「判定なし」と明示 |
| 4 | minor | `_prep` は `sigma_mode` を受け取るが **"std" 決め打ちで無視**("mad" を渡しても黙って std で走る=wave-2 で「振ったつもりで振れてない」事故) | `sigma_mode != "std"` で **NotImplementedError**(fail loudly) |
| 5 | minor | ローカル検証の井が全て span=0.10 → **G1 が rates バグの回帰を検出できない** | テスト井を **span 混在(0.10/0.12, 764072a5含む)の1バケット**に固定(G0 で担保) |
| 6 | info | 「37井」は誤り(|ir|=0.06 ちょうどの井は span=0.10 で無影響) | **27井**に訂正 |
| 7 | minor | 「11.0503 は rates バグ込み」は**帰属が過大**(Δ+0.0059 の主因は f32 丸め、バグ寄与は一部) | 文言訂正(ゲート ±0.02 は据置) |

主な**棄却**(=問題なし): バケットが SWEEP[0] の step/band_pad 由来で全config共用(→現グリッドは step/band_pad 不変ゆえ健全)/ torch の A0 が f32(→CPU参照と 0.007ft 一致で実害なし)/ `sig_p` 不活性コメントの正しさ(→コードで確認, 正)/ 時間ガード 8h(→Kaggle 9h に対する headroom として正しい)。

## 判断軸(★sweep の結果だけでは採否を決めない)

HMM の価値は **blend の脱相関アーム**なので、**3点セット**で判断する:
1. **standalone honest 773 CV**(この NB が出す)
2. **[[exp226]] 制約付き枠**(base 重み固定・α のみ 1DOF 再fit)での **blend proj + nested/bootstrap**
3. **ρ(HMM′, PF/WARP) の維持**

⚠ [[exp216]]/[[exp229-idea1]] の教訓: **standalone を改善しても corr_PF が上がれば本線 net 負**。
sharpening 方向(lam↑)は PF に近づく方向なので特に (3) を監視する。

## 次手

1. ユーザが Kaggle で NB を Run(smoke → 本番)→ `sweep_summary.csv` + `sweep_*.npz` を共有。
2. こちらで 3点セット評価([[exp226]] `optimize226.py` / `nested_alpha.py` 流用 + 帯別 RMSE(easy/mid/hard) を config 毎に)。
3. 勝ち config の上に **Tier1-③ 断層ジャンプ混合** を wave-2 で(rank-1 混合ゆえ banded 構造を壊さない)。
   readout sharpening(Tier1-②)と HMM内部アンサンブル(Tier1-④)も wave-2 で(前者は FB 共通ゆえ 1 実行で全変種取得可)。
4. exp226 提出NB の HMM を**修正版で再生成するか**(上記バグ)= **ユーザ判断**。
