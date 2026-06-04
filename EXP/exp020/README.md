# exp020 — 微分可能パーティクルフィルタ (DPF): PFのNN残差パラメトライズ 実装計画

公開NBの隠し井エンジン（PFアンサンブル, [`EXP/exp011/predict_min.py`](../exp011/predict_min.py)）の
一部を NN でパラメトライズし、状態空間モデルとして勾配学習する施策の **実装計画**。

ユーザによる定式化（状態空間モデル / residual+heteroscedastic 遷移 / 観測残差NN /
soft resampling / FIVO+supervised 損失 / JAXスケルトン）を Rung 2「本命」に対応させ、
その手前に **安く上限を測る de-risk ラダー（Rung 0/1）** を置く構成。

---

## 0. 前提 — 越えるべきハードル（必読）

確定済の honest CV（すべて 773フル, exp012 / CLAUDE.md ★必読）:

| 指標 | 773フル honest CV | 出所 |
|---|---|---|
| flat persistence（アンカー / 集計検算用） | **15.9099** | exp001 |
| 生PF 128-seed（= **置換対象**） | **11.08** | exp012 |
| gated global 縮小 PF | 10.57 | exp012 |
| DWT スタック | 10.40 | exp006 |
| cloud-plane（本線） | 9.98 → 9.50 | exp007 / exp019 |

学習済PFが満たすべき水準:

- **最低ライン（必達）**: 773フル GroupKFold OOF で **11.08 を有意に下回る**（well-bootstrap CI 非重複, 目安 >0.3ft）。
- **本番価値ライン**: スタック（9.50, [`EXP/exp019/predict_stack.py`](../exp019/predict_stack.py)）の
  **アンサンブル材料**として 9.50 をさらに押す。exp012 結論「PFの価値はアンサンブル多様性のみ」を活かす現実的勝ち筋。
- **単体で本線（9.50）超えは狙わない** — PF単体ではほぼ非現実的。

**評価規律（CLAUDE.md / dedup メモリ）**:
- スコアは **必ず 773フル**。部分集合は方向確認のみ可、採否判断は不可（exp012 で 160井 9.45 → 773 11.08 の −1.6ft 楽観の実害）。
- 集計の検算 = flat persistence pooled が **15.9099** 一致（一致しなければ集計バグ）。
- **CV主軸 = typewell-GroupKFold**（本施策の決定）。NN は ψ encoder で typewell シグネチャを記憶しうるため、
  well-OOF だけでは dedup リーク（+0.29ft, [`EDA/typewell_groups.csv`](../../EDA/typewell_groups.csv)）に
  加え NN の記憶リークが乗る。**学習foldとval foldが typewell_group を共有しない** GroupKFold を主軸とし、well-OOF は併記監視。

---

## 1. de-risk ラダー（3段・各段にゲート）

```
Rung 0  numpy PF 全域ハイパラ探索 (JAX不要・数時間)
        目的: グローバル調整だけで 11.08 がどこまで下がるか＝「globalの天井」を測る
        Gate A: 天井が 11.08 を有意に割らない → Rung2 は per-state上乗せに全賭け
                → 期待値を下方修正して続行/撤退を判断

Rung 1  JAX 微分可能PF・グローバルスカラのみ学習 (substrate検証・1〜2日)
        §2-5 を実装。NN=ゼロ初期化で numpy PF を再現（恒等検証, float64）
        学習対象は MOM/VN/PN/gs等のスカラだけ（ψ・per-state NN なし）
        Gate B: (i) 恒等検証が float64 で numpy と一致
                (ii) 勾配学習が Rung0 の最良と同水準に到達（substrate/勾配経路の正しさ証明）

Rung 2  本命DPF (§2-6フル・GPU学習・数日)  ← ユーザ定式化そのもの
        f_θ 残差遷移 + heteroscedastic σ + g_φ/δ_φ 観測残差 + ψ encoder
        soft resampling(§5) + FIVO + supervised 損失(§6)
        Gate C: typewell-GroupKFold 773フル pooled OOF < 11.08（必達）
                → スタックのPF特徴(w_pf=0.07)を学習済PF列に差替/追加し 9.50 を押すか実測
```

**この順序の根拠**: exp012 の最重要教訓 = 「per-well ゲート（状態依存補正）は global 一律縮小への上乗せがほぼゼロ」。
DPF の本質的追加価値は per-state の `Δr/Δp` と **heteroscedastic σ**（断層付近で σ を膨らませ motion-lock を緩める）であり
global 調整では届かない部分。よって **Rung 0/1 で global の天井を確定**させ、Rung 2 ではそこへの **per-state 上乗せ幅だけ** を見るのが
最も誠実かつ安い。Rung 0 で global が 10.5 付近で飽和し Rung 2 が上乗せできなければ exp012 の再演 → 早期撤退できる。

---

## 2. Rung 0 — numpy PF 全域ハイパラ探索（JAX不要）★実装済 `rung0_global_tune.py`

実装は **Sobol/座標スイープ + キャッシュ行列 + GroupKFold-OOF**（当初の CMA-ES から変更。理由:
逐次評価が重く、行列アーキは完全並列で honest OOF が候補行列上で安価に得られる）。

- **パラメトライズ**: 元PF([`predict_min.py`](../exp011/predict_min.py))の 12 スカラ
  `MOM/VN/PN/RP/RR/RESAMP/gs_scale/init_spread/rate_init_noise/robust_thresh/clip_margin/ens_scale`。
  デフォルトは元定数と厳密一致 → **`--selftest` で exp009 本物PFと bit恒等**（maxabs=0, dll=0）を確認済。
- **キャッシュ**: 773井の leak-free 配列を1度だけ pickle 化（CSV再パース除去, truth は別管理）。
  `--build-cache` 済（773井/3,783,989点/54 typewellグループ）。集計検算 = persistence pooled **15.9099** 一致。
- **候補設計** `--design`: `coord`(各軸を default 周りで4段=48点, 単軸感度) / `local`(default近傍タイト箱 Sobol) /
  `coord+local`(両方=113点) / `wide`(全域 Sobol, 診断用)。ランダム全域は破滅領域(pooled 35〜58)に落ちやすく非効率と実測 → 局所探索主体。
- **評価**: 候補×773井の SSE 行列を `EXP/exp008/.venv`(9並列)で計算。探索忠実度 16×300（baseline=11.31,
  忠実度ペナルティ +0.23 vs 公式11.08）。9候補1波 ≈ 29分 → coord+local 113点 ≈ 6時間。
- **selection** `--select`: typewell-GroupKFold で学習foldの最良候補を held-out に適用 → honest OOF。
  **Gate A は忠実度整合**: 11.08 直接比較ではなく **同一忠実度 baseline(M[0]) への相対改善Δ**（paired well-bootstrap）で判定。
- **verify** `--verify`: 上位候補+baseline を **128×500 フル忠実度**で再測。**full-fidelity OOF が拘束力を持つ Gate A 確定**
  （baseline≈11.08 を確認した上で OOF vs 11.08）。
- **敵対的レビュー(6次元)済**: leak規律/Sobol箱/集計/spawn決定性/非デフォルトPF忠実度は全てクリーン。
  唯一の指摘=Gate A の忠実度不整合 → 上記の同一忠実度Δ + verify確定で修正済。
- **Gate A**: full-fidelity OOF が 11.08 を有意に下回るか。

### Rung 0 結果（2026-06-04, coord+local 113候補 @16×300 search fidelity）

| 指標 | 値 |
|---|---|
| persistence pooled（集計検算） | 15.9099 ✅ 公式一致 |
| baseline（defaults, search忠実度） | 11.3077（公式 128×500 は 11.08, ペナルティ +0.23） |
| best-in-sample | 10.3246（cand#56） |
| **honest GroupKFold-OOF** | **10.5535** [95% well-boot 9.51, 11.70] |
| **同一忠実度Δ = baseline − OOF** | **+0.754ft** [95% CI **+0.310**, +1.196] → 下限正=有意 |
| 投影フル天井 ≈ 11.08 − Δ | ≈ **10.33**（拘束力なし; verify待ち） |

- OOF(10.55) と in-sample(10.32) が僅差 → **typewell群を跨いで汎化**(過学習小)。fold winners=[56,96,56,56,56]（#56が4/5）。
- 勝因の方向（cand#56）: VN 0.002→0.0012 / PN 0.005→0.003（動きを締める）, MOM 0.998→0.9996, RESAMP 0.5→0.60（頻繁リサンプル）,
  **robust_thresh 600→348（重テール尤度=GR外れ値に強い）**, gs_scale 1→1.17。「緩める」でなく「滑らかに締める+ロバスト尤度」。

#### verify 結果（32×500 ≈ デプロイ忠実度, 転送確認）

| | 16×300(探索) | 32×500(verify) |
|---|---|---|
| baseline(cand#0) | 11.31 | **11.01**（公式11.08とほぼ一致✓ 集計整合） |
| honest OOF | 10.55 | **10.53** |
| 同一忠実度Δ | +0.754 | **+0.483** [95% +0.025, +0.966] |
| | | **転送比 0.64** |

- baseline は 16×300→32×500 で 0.30 改善（seed/粒子増の分散低減）、#56 はほぼ不動 → **#56 の優位の一部は seed平均と重複**し高忠実度で目減り。
  **Δは +0.75→+0.48 に縮小、辛うじて有意**（CI下限+0.025）。転送リスクが顕在化 = verify の価値。
- **per-well 機構（16×300）**: #56 の SSE削減は **重テール井に集中**——最悪40井(5%)で **73%**、Q4寄与+133.7%/勝率76%、
  逆に易しい井 Q1/Q2 は寄与マイナス（#56は易井をむしろ悪化）。= global `robust_thresh` は「重テール救済↔易井のシャープさ」の
  **一律トレードオフ壁**を踏んでいる。

#### Rung 0 結論

- **global調整だけで PF天井 11.08 → ~10.5（実在するが ~0.5ft・辛うじて有意）**。レバー = ロバスト尤度+滑らかな締め。
- だが ~10.5 は本線（cloud-plane 9.98 / stack 9.50）に依然 ~1ft 及ばず。PFの価値は**アンサンブル材料**のまま（exp012 と整合）。
- **DPFへの含意（重要）**: global の利得が「重テール集中・易井犠牲」= **状態依存ロバストネスの壁**。これは exp012 の
  「per-state shrink ≈ 一律shrink」とは異なり、**DPF の heteroscedastic per-state σ が核心的に除去できる壁**
  （断層付近σ↑/GR良好域σ↓で易井を犠牲にせず重テール利得を取る）。→ 転送目減りの数字単独より、**機構はRung2に追い風**。
- Gate A: 技術的には 10.5<11.08 で通過するが**改善は modest**。Rung1/2 着手は「per-state σ が ~10.5 をどれだけ割れるか」次第。

### Rung 0.5 — 状態依存ロバストネス probe（2026-06-04, `rung0_5_adaptive.py`）★否定

DPF の核心(heteroscedastic per-state σ)を JAX前に numpy で安く検証。元PFに**状態依存の観測ノイズ s_t**
(GR と filter推定GR の食い違い EMA `mm` が大きい所で `s_t=gs·(1+inflation)` → GR を局所的に信頼しない)を実装
(`adapt_alpha=0` で bit恒等維持)。#56 base に適応4パラメータ(alpha/ema/thresh/cap)を Sobol 32点 + default 8点、16×300。

| | 値 |
|---|---|
| control#56(適応OFF=倒すべき) | 10.3246（Rung0 best-in-sample と一致✓） |
| 適応#56 honest GroupKFold-OOF | **10.7275**（control より悪い） |
| best-in-sample 適応#56(真値cheat) | 10.2362（control比 −0.09 のみ） |
| **同一忠実度Δ = control − 適応OOF** | **−0.403ft** [95% paired −0.828, −0.055] |
| 適応-default best | 11.21（global調整#56 に完敗） |

- **適応版は過学習**: 各foldで train勝ち→選択→held-outで汎化せず(5/5 fold適応選択でOOF 10.73 < control 10.32)。honest では有害。
- 真値cheatでも control を −0.09 しか超えず = この信号の天井が極薄。適応-default 11.21 で「状態依存 > global調整」も不成立。
- **結論**: GR食い違い信号では **per-state σ に realizable 伸びしろほぼ無し**。= exp012「per-state shrink ≈ 一律shrink」の再現。
  PF の改善可能構造は大半が global、per-state 適応は過学習する。**留保**: 信号は1系統のみ(観測σ側)。process側(状態依存の動き自由度=
  motion-lock直撃)は未検証 → 完全 no-go には process側 probe があと1本欲しい。

### exp020 中間総括（Rung 0/0.5 後）

- **realizable な実利得 = global ハイパラ調整のみ(11.08→~10.5)**。レバー=ロバスト尤度。per-state σ(観測側)は honest では無効。
- ~10.5 は本線(stack 9.50 / cloud-plane 9.98, kriging材料 [[rogii-exp021-kriging]])に依然 ~1ft 及ばず → PF はアンサンブル材料のまま。
- **DPF(Rung1/2, JAX数日)の期待値は低下**: distinctive な per-state σ がcheap probeで不発 + exp012再現 → 実DPF天井 ≈ global-tuned ~10.5 の公算。
- **cheap win の取り込み候補**: global-tuned #56 を stack(exp019, w_pf)の改良PF材料として投入(11.08→~10.5 のPFを ML無しで)。

## 3. Rung 1 — JAX 微分可能PF（substrate 検証）

§2-5 を実装し、**NN ゼロ初期化で numpy PF を再現**することを最初の検証点に（ユーザ定式化「Δ=0, σ固定で厳密一致」）。

- **環境**: ローカル Mac = **CPU JAX + float64**（`jax.config.update("jax_enable_x64", True)`）。
  jax-metal は勾配不安定なので開発・恒等検証では不使用。重い学習（Rung 2）は Kaggle GPU（float32）。
  float64↔float32 差は「学習は GPU float32、最終 CV は CPU float64 で再測」と分離（exp008 のローカル↔Kaggle delta一致運用に倣う）。
  venv（現 `EXP/exp008/.venv` は jax 無しを確認済）に `jax jaxlib optax` を追加。
- **式 → コード対応**（ユーザ §8 スケルトン準拠, 形状 S=seeds, N=particles）:

  | 定式化 | 実装 | 形状/注意 |
  |---|---|---|
  | 遷移 `rate=MOM·rate+Δr+σ^r·ε`（§2） | `pf_jax.py::step` | `pos,rate,w` 各 `(S,N)`。ε は `jax.random` reparam |
  | soft clip（§2） | `tanh` 系 soft clamp | `np.clip` を微分可能化 |
  | 観測 `ê=interp(tvt)+g_φ`, `log p`（§3） | `jnp.interp`（区分線形・微分可） | `g_φ=0` で baseline |
  | 重み更新 + 周辺尤度（§4） | `log_w=log(w)+logp; ll+=logsumexp` | `ll` が FIVO 項 |
  | soft resampling α（§5） | `soft_resample` | α=1+conditional で baseline / α=0.5 always で学習 |
  | seed 集約 | `softmax(ll_s/scale)` | `run_pf_lik_ensemble` と同一 |

- **恒等検証** `verify_identity.py`: α=1・conditional resample・NNゼロ初期化で、**同一ノイズ列を numpy 側へも外部注入**して
  per-step 一致を確認（RNG が違うと統計一致しか言えない → 決定的検証用にノイズ共有注入経路を一本作る）。exp014 の「bit一致(float64必須)」規律を踏襲。
- **学習対象**: Rung 0 と同じ global スカラのみを `optax` で。**Gate B**: (i)恒等検証パス (ii)Rung0 同水準到達。

## 4. Rung 2 — 本命 DPF（ユーザ定式化 §2-6 フル）

Rung 1 の substrate に per-state NN・heteroscedastic σ・ψ encoder・supervised/FIVO 損失を載せる。

**モデル**（小さく保つ＝過学習耐性。dedup で実質 54-57 typewell しか無く、大きいネットは即過学習）:
- `f_θ`: 2層 MLP。入力 `c_t=[Z_t, dm_step, rate, tvt_p, 直近GR窓(k=5-8), typewell格子端までの距離]`
  （全て leak-free＝観測GRと既知量のみ）→ 出力 `[Δr, Δp, logσ^r, logσ^p]`。
  **最終層 weight=0 / bias: logσ heads=log(VN),log(PN), Δ heads=0** → 恒等初期化。
- `g_φ, δ_φ`: 入力 `[tvt_p, ψ]` → 観測補正/σ補正スカラ。最終層ゼロ初期化。
- `ψ`: typewell 系列 `(tw_tvt, tw_gr)` を 1D-CNN か GRU で符号化（§3）。井ごと1回計算しブロードキャスト。

**損失**（§6）:
```
L = L_sup + λ·L_nll + β·||Δθ,δφ||²
  L_sup = Σ_well Σ_{t∈eval} ( Σ_s a_s·res_s[t] − TVT*_t )²   # a_s=softmax(ll_s/scale)
  L_nll = −Σ_well Σ_s logsumexp(...)                          # FIVO: 周辺尤度の下界最大化
  β項   = 物理項からの逸脱(Δ,δ)への L2（物理への引き戻し）
```
- **リーク規律（最重要）**: 真 TVT は **L_sup の教師としてのみ** 使用。前向き入力は
  [`pf_only_cv.py`](../exp009/pf_only_cv.py) が許す集合（既知TVT_input・Z・MD・観測GR・typewell）に厳密限定。
  可視井は `force_hidden` 相当で PF に通す（[`predict_min.py:165`](../exp011/predict_min.py#L165) の既存フラグ再利用）。
- **FIVO の勾配**: soft resample の index は `stop_gradient`（score-function/REINFORCE 項を捨てる biased gradient＝標準, ユーザ§7）。
  `w_new = w[a]/q[a]` は w,q 微分可能のまま gather（`a`=`systematic_sample(stop_gradient(q))`, `q=α·w+(1-α)/N`）。

**最大の工学リスク = BPTT メモリ**（eval行 T が数百〜数千 × S×N の scan を reverse-mode 微分）:
- 学習時は **粒子削減 N=100-200** + **seed削減 S=8-16**（推論は 500×128）。
- **`jax.checkpoint`(remat)** を per-step に適用。
- **Truncated BPTT**: scan をチャンク分割し境界で carry を `stop_gradient`。
- L_sup の eval 行を確率的サブサンプル。well は可変長 T をパディング+マスク or 1井/step SGD。

**評価** `eval_cv.py`: [`pf_only_cv.py`](../exp009/pf_only_cv.py) と **同一 pooled 集計** で、学習済PFを numpy推論経路(float64)に焼き直し 773フル。
**typewell_group GroupKFold OOF** が主軸（学習foldとval foldが group を共有しない）。well-OOF 併記。

**Gate C**: OOF pooled < 11.08 必達 → スタックの弱PF特徴(w_pf=0.07)を学習済PF列に差替/追加し 9.50 を押せるか実測。

---

## 5. ファイル構成（予定）

```
EXP/exp020/
├── README.md              本計画
├── rung0_global_tune.py   numpy PF 全域探索（exp009ハーネス流用, JAX不要）
└── dpf/
    ├── pf_jax.py          微分可能PF: step/scan/soft_resample（§2-5）
    ├── models.py          f_θ / g_φ / δ_φ / ψ encoder（ゼロ恒等初期化）
    ├── features.py        context c_t と typewell前処理（leak-free, pandas）
    ├── data.py            773井ロード + typewell_group merge + GroupKFold
    ├── train.py           optax学習: TBPTT/remat, seed/particle削減, λ/β
    ├── verify_identity.py NNゼロ+α=1で numpy PF 再現（float64, 共有ノイズ注入）
    ├── eval_cv.py         exp009互換 pooled RMSE（grouped OOF 主軸, float64再測）
    └── weights/           学習済params（Kaggle dataset化→提出NBでロード）
```

## 6. 提出への組み込み（Kaggle 制約）

- Code Comp はネット無効 / ≤9h / 出力 `submission.csv`。**学習は別NB(GPU) → params を Kaggle Dataset 化 →
  提出NBでロードして numpy 推論**（exp008/exp011 のローカル↔Kaggle 運用と整合, ローカル↔Kaggle delta一致確認済）。
- 提出NBでは [`predict_min.py:148`](../exp011/predict_min.py#L148) `run_pf_lik_ensemble` を学習済PFへ差替、
  または本線 [`predict_stack.py`](../exp019/predict_stack.py) のPF特徴列を差替。

## 7. 時間・コスト目安

| Rung | 内容 | 目安 |
|---|---|---|
| 0 | global 探索 | 数時間〜1日（CMA-ES 評価回数次第, 1評価70-80分） |
| 1 | JAX substrate + 恒等検証 + global学習 | 1〜2日 |
| 2 | 本命DPF 実装 + GPU学習 + grouped CV | 数日 |

## 8. 参照

- 置換対象 PF: [`EXP/exp011/predict_min.py`](../exp011/predict_min.py)（`run_particle_filter` L68 / `run_pf_lik_ensemble` L148）
- honest CV ハーネス: [`EXP/exp009/pf_only_cv.py`](../exp009/pf_only_cv.py)（pooled, leak-free, 並列）
- 並列 venv: `EXP/exp008/.venv`（arm64 py3.11, 要 jax/jaxlib/optax 追加）
- typewell group: [`EDA/typewell_groups.csv`](../../EDA/typewell_groups.csv)（実質54-57ユニーク井）
- 本線スタック: [`EXP/exp019/predict_stack.py`](../exp019/predict_stack.py)（CV 9.50, 弱PF特徴 w_pf=0.07）
- メモリ: rogii-exp012-pf-gate-blend（11.08の根拠と per-state上乗せゼロの教訓）/ rogii-typewell-dedup（GroupKFold必須）/
  rogii-exp009-pf-only-strong / rogii-exp019-stack
