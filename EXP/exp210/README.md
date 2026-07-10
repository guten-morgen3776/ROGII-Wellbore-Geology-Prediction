# exp210 — exp176(refined31 / 5段 / exp160-likpf)に EMA を導入して損失を安定化

## 施策（ユーザ依頼 2026-07-09）
exp176 の学習ログを見ると **val が epoch ごとに割と不安定**。exp207 で純GR WARP に EMA を入れた
結果 undertraining に気付けた経験を踏まえ、**exp176 にも EMA(重み指数移動平均)を導入して損失を
安定化**させて学習する。

- ★**モデル構造・特徴量は exp176 から完全不変**。追加するのは EMA のみ。
  - 土台 = **exp176 deployed = `r31_pf160`**（5段 [[exp147]] `model5` / refined31 31ch / exp160正準likpf、
    honest CV **9.2589** / **LB 9.107** = U2Net standalone 最良）。特徴キャッシュ `EXP/exp176/features_cache_r31_pf160.pkl` を
    そのまま使用（bit 不変）。
  - GroupKFold(5)-by-wid / seed=49 / AdamW lr1e-3 wd1e-4 / CosineAnnealing / `deep_supervision_rmse`
    損失 / window512 stride256 — すべて exp176(=exp137/exp147)と同一。

## EMA 実装（exp207 と同クラス）
- `EMA` クラス: `shadow = decay·shadow + (1-decay)·param` を **各 optimizer step 後**に更新
  （float は EMA、`num_batches_tracked` 等の非 float は copy）。eval 時に `swap_in/swap_out` で
  model へ載せ替え。decay 既定 **0.999**（exp207 と同値）。
- ★EMA 更新は `@torch.no_grad()` で shadow のみ操作＝**学習軌道に一切干渉しない**。よって
  **raw arm は exp176 r31_pf160 を（MPS run-noise 内で）再現**する（クリーン A/B の土台）。

## クリーン A/B（単一 run から raw / ema 両取り）
1 回の学習で各 epoch: **val_raw**（生重み）と **val_ema**（EMA 重み）を両方測り、
`best_raw`（min val_raw）と `best_ema`（min val_ema）の checkpoint を同一 run から抽出。
- **raw** = 同一 run の生重み OOF、**ema** = 同一 run の EMA 重み OOF。
- ★**主比較 = 同一 run 内の ema vs raw**（両者とも「best-over-50ep on val」で選択＝**選択規則が対称なクリーンな対**。
  EMA が有利になる非対称は無い。むしろ raw の方が val 曲線がノイジーで best-epoch 選択の楽観を多く拾うため、
  Δ(ema-raw) は EMA に**やや不利**寄りに出る）。
- ★**parity 注記**: exp176 の 9.2589 は **early stop(patience7)** で選んだ値。exp210 raw は **early-stop OFF の
  best-over-50** なので、raw の絶対値は 9.2589 と厳密一致ではなく **≤9.2589 になり得る**（後半に良い epoch があれば）。
  よって「raw≈9.2589」は **副次的な健全性チェック**であり、EMA の効果判定はあくまで**同一 run の ema vs raw**で見る。
- 判断軸: **honest CV(773 フル, flat persistence=15.9099 整合で集計検算)**・well-bootstrap 95%CI・
  per-well 符号検定（binomtest）。（[[base-is-exp117-not-dist-top4]] と同じ 773 フル鉄則）。

## 診断意図（epoch 不安定 / undertraining の確認）
ユーザ観察「val が epoch ごとに不安定」に答えるため、**early stop を切って full epochs（既定 50）を
回し、val_raw vs val_ema の収束曲線を fold 別に .png 出力**（[[exp207-ema-nonlever-and-undertraining]] で
undertraining を発見した手法の踏襲）。
- exp176 の epochs=50 を踏襲。**epochs=50 の時点で val が明確にまだ降下中なら undertraining の可能性**を
  ユーザに報告し、延長可否を仰ぐ（勝手に epoch 数は増やさない）。
- ★留意（exp207 の教訓）: **EMA は収束後は非レバー**（誤差は減らない）だった。EMA の実利は
  「val 平滑化による checkpoint 選択の再現性」＝安定化であって、CV 改善は別途 bootstrap で判定する。

## ファイル
- `train_ema_r31.py` … exp176 学習を EMA 付きで再現（raw/ema 両 OOF・両 checkpoint・per-epoch 履歴を出力）。
- `analyze.py` … raw vs ema の A/B(pooled/per-well sign/bootstrap) + 収束図 `fig_exp210_convergence.png`。
- `make_submission_ema_nb.py` / `submission_exp210_r31_ema_nb.ipynb` … 提出 NB（EMA 重み版, exp176 NB を土台）。

## 結果（honest CV 773 フル, decay=0.999 / 50ep / early-stop OFF, seed49, MPS）

| 版 | 選択 | honest CV(TVT) | fold RMSE |
|---|---|---|---|
| 参照 exp176 r31_pf160 | early-stop(patience7) | 9.2589 (LB9.107) | — |
| **raw**（同一 run, best-over-50） | full50 no-earlystop | **9.1905** | [9.078, 8.921, 9.050, 8.316, 10.470] |
| **ema**（decay0.999） | full50 no-earlystop | **9.2567** | [9.190, 8.891, 9.130, 8.427, 10.531] |

- ★**Δ(ema-raw) = +0.0662 ft（EMA が僅かに悪）**。well-bootstrap **95%CI=[−0.091,+0.242]（0 をまたぐ）**、
  P(ema良)=0.220、per-well ema良化 **379/773(49.0%)・sign-p=0.615**（コイン投げ）。
  → **EMA は CV に対して統計的に中立〜僅か悪＝非レバー**。[[exp207-ema-nonlever-and-undertraining]] の
  「EMA は収束後 非レバー(むしろ僅か悪 +0.15)」を **U2Net でも符号一致で再現**。
- ★**EMA は val 曲線を確かに安定化した**（`fig_exp210_convergence.png`: 赤 val_raw は ±0.5〜1.2ft で
  激振、青 val_ema は warm-up 後は単調・平滑）。**ユーザの狙い「損失の安定化」は達成**。ただし
  **安定化 ≠ 誤差減**。EMA の実利は checkpoint 選択の再現性であって CV 改善ではない（exp207 と同結論）。
- ★**undertraining は無い**: best_ema@ep=[12,19,19,21,15]、末尾5ep の val_ema 傾き≈0（±0.006ft/ep）＝
  **全 fold ep15〜21 で収束・以降プラトー**。exp204(40ep=深刻な undertraining, 100ep で −1.84) と異なり、
  **exp176 の 50ep budget は十分**。→ exp207 型「EMA が undertraining を炙り出す」は**今回は起きなかった**
  （モデルが既に十分学習済のため）。fold4 は ep15 以降むしろ過学習で上昇（唯一の難 fold, 10.47/10.53）。
- ★★**副次発見（EMA より重要かも）: raw(full50, early-stop OFF) 9.1905 < exp176(patience7) 9.2589 を −0.068 は
  run-noise でなく再現性ある実効果**。exp210 raw の val 曲線上で exp176 の patience=7 早期終了をシミュレートすると
  fold RMSE=**[9.078, 9.036, 9.050, 8.564, 10.470]** ＝ **exp176 の実 folds とほぼ bit 一致**（＝exp210 raw の学習軌道は
  exp176 と実質同一, EMA が軌道を変えない事の裏付けにも）。差の正体は **checkpoint 選択規則のみ**:
  - fold1: best_raw@**ep29**(8.921) だが patience7 は **ep15 で停止** → ep8(9.036)を選び **−0.115 損**。
  - fold3: best_raw@**ep31**(8.316) だが patience7 は **ep11 で停止** → ep4(8.564)を選び **−0.248 損**。
  - fold0/2/4 は best が早い(ep4/8/5)ので早期終了と一致(差ゼロ)。
  → **exp176 の patience=7 早期終了は、fold1/3 で「val が早く下がり→7ep 以上プラトー→もっと後で新たな最小」を
  取りこぼしていた**。best-over-50(early-stop OFF)で honest CV −0.068 回収。
  - ★★**だが LB で REFUTED(2026-07-10 実測)**: raw(best-over-50) **LB=9.285**（honest CV 最良 9.1905 なのに
    **LB は最悪**、exp176 9.107 を **+0.178 悪**、ema 9.139 より +0.146 悪）。**LB−CV=+0.094** は3版で唯一の
    unfavorable（exp176 −0.152 / ema −0.118 と真逆）。**CV 順位(raw最良)と LB 順位(raw最悪)が完全反転**。
  - → **−0.068 CV 利得は再現性はあるが「val fold への選択過学習」で public に anti-transfer**。fold1@ep29/
    fold3@ep31 の遅い val 最小は val fold に overfit しただけ。**exp176 の patience=7 早期終了は「取りこぼし」でなく
    良い正則化**で、「free lever」仮説は **LB で反証**。★教訓: **checkpoint 選択の −0.05〜0.07 honest CV 改善は
    val 選択楽観で LB に転移しない（むしろ悪化）＝honest CV は checkpoint 選択規則の ranker として不適**
    （[[exp145]] の checkpoint 版）。提出して確かめた判断は正しかった（CV だけなら raw 採用の誤りに陥っていた）。

### 提出物（deployable）
どちらも exp176 NB と **重みパス以外 bit 同一**（PFエンジン/5段モデル/refined31 keep_idx 不変, 検証済:
5fold strict-load OK・r31_pf160 参照残無し・bare fold{f}.pt 無し）。生成器 `make_submission_ema_nb.py`（`EXP210_ARM=raw|ema`）。
| ARM | NB | 重み dataset(zip) | honest CV | 実測 LB |
|---|---|---|---|---|
| raw（full50 best-over-50） | `submission_exp210_r31_raw_nb.ipynb` | `sca-u2net-r31-raw.zip`（`r31_ema0.999/fold*_raw.pt` + `norm.pkl`） | **9.1905**(CV最良) | **9.285**(LB最悪) |
| ema（decay0.999） | `submission_exp210_r31_ema_nb.ipynb` | `sca-u2net-r31-ema.zip`（`fold*_ema.pt` + `norm.pkl`） | 9.2567 | 9.139 |

- 両版とも提出済（2026-07-09 ema / 2026-07-10 raw）。★**どちらも exp176(LB9.107)を更新できず**。raw は honest CV 最良
  なのに LB 最悪(9.285)＝**val 選択過学習が anti-transfer**（上記「副次発見」参照）。→ **standalone 土台は exp176 のまま確定**。
- ★**提出推奨度**: EMA は中立(9.2567≈exp176 9.2589)ゆえ **LB 改善は期待薄**（提出は EMA が LB でも
  raw に負ける exp207 の再確認になる程度）。**submission は任意**。

### ★実提出 LB（2026-07-09）
- **EMA 版 LB = 9.139**（honest CV 9.2567, LB−CV=**−0.118**）。**exp176(raw) LB 9.107 を +0.032 悪化**。
  → **CV の順序(ema 9.2567 > raw 9.1905)が LB でも保存**（ema 9.139 > exp176 raw 9.107）= **EMA は汎化でも
  逆転せず非レバー確定**。[[exp207-ema-nonlever-and-undertraining]] の純GR WARP EMA(ema9.658>raw9.422)を
  **U2Net でも符号一致で再現**。LB−CV=−0.118 は U2Net standard favorable draw(exp176 −0.152 と同系)。
  → **standalone 土台は exp176(raw系, LB9.107)のまま**が確定。

## 結論
- **EMA の導入自体は成功（val 損失は明確に安定化）**が、**honest CV は改善しない（Δ+0.066, 95%CI 0またぎ＝中立〜僅か悪）**。
  = **ユーザの「損失を安定させて学習」は達成、ただし精度レバーにはならない**（[[exp207-ema-nonlever-and-undertraining]] 再現）。
- **exp176 の 50ep は undertraining ではない**（ep15〜21 収束）。よって exp207 のような「EMA→epoch 数が真レバー」の
  発見は今回は無い。
- ★★**副次発見と、その LB 反証（最重要教訓）**: 「exp176 の patience=7 早期終了が −0.068 取りこぼし＝best-over-50 で
  回収する free lever」は honest CV では再現性ある実効果だったが、**LB で REFUTED**（raw LB 9.285 = CV 最良なのに
  LB 最悪, LB−CV=+0.094 unfavorable）。**checkpoint 選択の小さな honest CV 改善(−0.05〜0.07)は val fold への選択
  過学習で LB に anti-transfer する**。→ honest CV は arm/特徴の比較には有効だが **checkpoint 選択規則の ranker と
  しては不適**。early-stopping(patience7)は「取りこぼし」でなく良い正則化だった。
- **採否**: standalone 土台は **exp176(=raw 系, LB9.107)のまま**。EMA は deploy 価値なし（中立）。EMA アセットは
  `submission_exp210_r31_ema_nb.ipynb` に保全（LB 確認したくなった時用）。
