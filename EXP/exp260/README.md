# exp260: 2層 bidirectional GRU アーム(競合 writeup 移植) — 脱相関 blend 要員の探索

## 動機

`writeups/control_first_geosteering.md`(radiant-allomancer, 2026-07-14公開)の §3.3 に
記述された GRU アームを移植する。彼らの実測は PF 単体 10.325 → GRU 8.404 →
prefix-cut aug 8.159 → 3本+quadratic fusion 7.943 → 6本 7.762。

**狙いは彼らのスコア再現ではなく、我々の既存アーム(full249 / HMM / WARP / CB / PF)に対する
脱相関**。[[blend-gains-come-from-decorrelation-not-arm-polish]] の通り、blend 利得は
脱相関追加からしか来ない(exp257: 脱相関追加 91% 転移 vs 既存アーム改良 3.3%)。
writeup 自身も同じ結論に独立に到達している — standalone 13.420 の trellis が
誤差相関 0.488 ゆえに blend を 7.762→7.699 に改善した、という構図。

## 設計(v1 = 最小構成)

| 要素 | 内容 |
|---|---|
| モデル | 2層 bidirectional GRU (hidden 128, dropout 0.1) — [gru_model.py](gru_model.py) |
| 系列間隔 | 4-ft (MD 1ft を stride-4 間引き)。予測は 1ft へ線形補間して採点 |
| ターゲット | `TVT − anchor`(隠れ尾全体)。anchor = 最終既知 TVT |
| head 初期化 | 小初期化(出力≈0 = flat persistence から開始) |
| 特徴 | 23ch = GR 4 / 幾何+look-ahead 8 / PF 事後 8 / HMM 事後 3 |
| **prefix-cut aug** | **769/773 井を lateral 内で1回打ち切り、train にのみ追加** |
| fold | exp140 `recovered_fold.npy`(WARP 系列 family) |
| 主指標 | 終盤20epoch の平均(best-over-epochs は選択バイアス) + epoch間 sd |

### 既存アームに無い要素(=脱相関の源)

1. **prefix-cut augmentation** — 我々の系列アーム(WARP/U2Net)は一切持たない。
   exp174 が GBDT 表向けに実装したのが唯一で、系列モデル用は新規。
   ※exp202/218/234 の `aug_top50` の "aug" は**特徴プール拡張**であって prefix-cut ではない(語の衝突)。
2. **双方向 + 合法 look-ahead** — 隠れゾーンでも `X/Y/Z/GR` は既知。PF は逐次フィルタなので
   構造上前向きにしか使えないが、biGRU は未来の Z 軌道/GR を参照できる。PF 出力の
   再配分では得られない正味の新情報。
3. **PF と HMM を同一系列モデルに同時投入** — 我々の CB は両方を平坦な行特徴として食うが、
   系列文脈で混ぜたことはない。

## 特徴一覧(23ch)

| # | 名前 | 系統 | 備考 |
|---|---|---|---|
| 1-4 | gr_raw, gr_smooth, gr_gap, gr_localstd | (A) GR | 欠損は線形補間 + gap フラグ |
| 5-12 | z_rel, dzdmd, md_since, la_z_100, la_z_400, la_gr_100, la_grstd_100, dist_to_end | (B) 幾何+look-ahead | ★dzdmd は savgol(X/Y/Z は 0.01ft 量子化) |
| 13-20 | pf_d_s1, pf_d_s5, pf_d_s20, pf_spread, pf_dip, pf_grmis_{m10,0,p10} | (C) PF 事後 | 温度3種 + seed spread + 固定TVTオフセットGRミスマッチ |
| 21-23 | hmm_d, hmm_std, hmm_pf_diff | (D) HMM 事後 | ★アーム不一致は崩壊予測(exp168: AUC0.98) |

## 実行環境の確定事項(★調査で4件の前提が反証された)

| 事前の想定 | 実際 | 根拠 |
|---|---|---|
| exp219/gpu PF を使うので Kaggle GPU 必須 | **ローカルCVは不要**。exp160 `pf_numba.py` が CPU 等価版で 21分/773井 | exp219 自身が numba CPU fallback を同梱、bit一致(exp219/README:129) |
| HMM も CUDA 必須 | **不要**。exp224 `hmm2_gpu.py` は PyTorch で `device="mps"` 既定、exp223 は純CPU | hmm2_gpu.py:13-14, 192 |
| 正準 fold map が1つある | **無い。3系統が相互一致率 ~0.24(偶然水準)** | (a)行GroupKFold (b)exp140 recovered (c)井GroupKFold |
| GRU は MPS で学習不能(exp205 README) | **反証**。exp205 の run_all.log 自体が MPS で 342-470s/epoch で45epoch完走を記録 | exp205/run_all.log:93-110 |

→ **Kaggle GPU が本当に必要なのは deploy(提出NB)だけ**。そこでは exp219 GPU PF(T4で17分) +
exp224 hmm2_cuda が 9h 制約に必須(exp254 で CPU 経路は既に 7.5-8h)。

## ★方針転換: 特徴生成は GPU に一本化した(2026-07-19)

当初はローカル CPU で特徴を作る計画だったが、**CPU 版 PF と GPU 版 PF は等価でない**ことが
判明したため、**学習用特徴も推論用特徴も Kaggle GPU で生成する**方針に変更した。

### CPU↔GPU の系統差(カーネル行単位の突き合わせ結果)

| 軸 | CPU (exp160 pf_numba) | GPU (exp219 pf_gpu_engine) | 実測影響 |
|---|---|---|---|
| **粒子数** | 500 | **512** | 未測定。TPB=CUDA block size ゆえ GPU は 500 を表現**できない**(構造的) |
| **尤度 cap** | 600 (24.5σ) | **120** (10.95σ, f32) | 重み関数そのものが違う。cap は生きたレバー(exp186: 120→60 で −0.062) |
| 精度 | f64 全域 | 混合 f32 (rate/w/reduction/preds) | −0.0061 |
| リサンプリング | f64 cumsum + 線形走査 | f32 Hillis-Steele scan + 二分探索 | 未測定 |
| **seed 脱相関機構** | MT/SeedSequence を **(井,seed)ごと** | xoroshiro128p を **粒子ごと** | **未測定** |

★最後の軸が効く: **`pf_spread` は seed 間分散そのものを測る特徴**なので、脱相関の作り方が
違えば実現差でなく**スケールがずれうる**。リポジトリで一度も測られていない。

★exp186 の「+0.09 は RNG 差」という結論も**消去法による帰属**であり、統制 A/B
(f64・cap600・grid 揃え)後も +0.0812 が残る。その残差は粒子数 500 vs 512 と
scan 順序を**分離せずに吸収している**。

★決定的な先例: **exp231 は GPU-PF を GBDT 特徴にして CV 差 +0.0156 に対し public LB +0.185 悪化**。
  exp230 は train-CPU/serve-GPU を「再学習なしでは整合しない」と明示的に却下している。
  → 予測なら blend で平均化されるが、**特徴は学習時に見たものと推論時に見るものが変わる**。

**HMM は別**: RNG を一切使わない厳密 forward-backward なので、CPU/GPU で実現差は生じない
(`grep` で両実装に random/seed が無いことを確認済み)。GPU 化は純粋に速度目的。

## パイプライン(現行)

```
[Kaggle GPU T4, ~25分]  gpu/exp260_gpu_features.ipynb
 ├ prefix-cut を決定的に再生成(cut_info.npz と照合)      ← 577MB をアップロードしない
 ├ GPU PF   (exp219 派生 + with_spread) orig / cut       → cache_pf_{tag}.npz
 ├ GPU HMM  (exp224 hmm2_cuda)          orig / cut       → cache_hmm_{tag}.npz
 └ provenance.json (PF_TPB / PF_MAX_BUF_GB / seed / variant)
        ↓ ダウンロード
[ローカル]
 build_feats.py --stage asm --tag {orig,cut}   # 4ft 系列化 → feats_{tag}.pkl
 train_5fold.py                                # 学習 + OOF
 correlate260.py --oof oof_v1.npz              # 既存アームとの ρ_level / blend 利得
```

### GPU 側の成果物 (`gpu/`)

| ファイル | 役割 |
|---|---|
| [exp260_gpu_features.ipynb](gpu/exp260_gpu_features.ipynb) | 特徴生成 NB(7セル) |
| [build_feature_nb.py](gpu/build_feature_nb.py) | NB ビルダ(再生成可能) |
| [build_pf_features_engine.py](gpu/build_pf_features_engine.py) | exp219 エンジンから `with_spread` 版を**一意置換で派生** |
| [pf_gpu_features.py](gpu/pf_gpu_features.py) | 自動生成。**CUDA カーネル無改変** |
| [pack_src.py](gpu/pack_src.py) → `kaggle_src.zip` | アップロード用(**30KB**) |
| [verify_nb_local.py](gpu/verify_nb_local.py) | GPU 不要部分のローカル検証 |

**アタッチ**: コンペデータ + `rogii-exp260-src`(この zip)の2つだけ。Accelerator = **GPU T4 必須**。

### エンジン派生の安全性

exp219 のエンジンは bit-parity 検証済みの提出成果物なので**直接編集しない**。
[[exp255]]/[[exp258]] のカーネルビルダと同じ**一意文字列置換**方式で派生させ、自動ゲートを3つ置いた:

- 置換ヒット数が期待値でなければ停止(実際に作動 — `run_batched` が momentum と cseg の両方に存在することを検出)
- **コード本体の差分 17 行が全て `run_batched` の host 側**であることを diff で実証
- 差分行に `cuda.jit` / `cuda.shared` / `xoroshiro` / `MOM` / `CAP` / `TPB` 等が1行でも現れたら停止

### NB 実行時に自動で走るゲート

| ゲート | 内容 |
|---|---|
| PF 健全性 | GPU base pooled CV が **10.8123 ± 0.15**(exp180/181/186 で3回再現されたアンカー) |
| 集計正しさ | flat persistence == **15.9099** |
| cut 照合 | 再生成した打ち切り位置が `cut_info.npz` と1井でも違えば停止 |
| TPB 設定順 | `EXP180_TPB` が engine import 前に効いているか |
| provenance | `PF_TPB`/`PF_MAX_BUF_GB`/seed/variant を記録(**chunk 構成が substream を決める**ため) |

### ローカルで通した検証(GPU 不要部分)

| ゲート | 結果 |
|---|---|
| **NB のメモリ上 truncate == ローカル CSV 材料化** | 60井で**完全一致** ← 577MB 回避の正しさの実証 |
| cut 位置の再生成 == `cut_info.npz` | 60井で不一致 0 |
| NB 内 `prep_from_frames` == `pf_common.prep_well` | 60井で全フィールド一致 |
| 全セル構文 / 規約(glob 無し・パス集約・`cache=True` 無し) | OK |

### 廃止した経路

`run_build.sh` と `build_feats.py --stage {pf,hmm}` の**ローカル CPU 生成は使わない**
(2026-07-19 ユーザ判断で停止)。`--stage asm` は GPU 生成の npz を読む形で引き続き使う。
`pf_store.py` は exp160 との回帰ゲート(bit 一致確認)としてのみ残す。

## 検算ゲート(通過済み)

| ゲート | 結果 |
|---|---|
| PF ラッパ `run_ens_store`+`combine` == exp160 `run_ens` | **max\|Δ\| = 0.0** (bit一致) |
| prefix-cut の合成ターゲット分布 | 合成 12.29ft vs 実eval 9.23ft = **比1.33**(同レジーム) |
| 〃 素朴カット(exp174 実測の破滅ケース) | 546.7ft = 50倍の分布外。lateral 限定で回避済 |
| augment できた井 | **769 / 773**(skip 4 = lateral cal < 40行) |
| 打ち切り井の列不変性 | MD/X/Y/Z/GR/TVT は完全一致、TVT_input のみ NaN 化 |
| flat persistence(773フル) | asm 段で 15.9099 を assert |

## 結果

### 特徴生成 (Kaggle T4, 2026-07-19 実行) — 全ゲート通過

| ゲート | 実測 | 期待 | 判定 |
|---|---|---|---|
| **GPU base PF pooled CV** | **10.812337806** | 10.8123 (exp180/181/186 アンカー) | ✅ **有効数字9桁一致** |
| flat persistence | 15.90985287 | 15.9099 | ✅ |
| 井数 | orig **773** / cut **769** | 773 / 769 | ✅ |
| PF キー | s1, s5, s20, spread | 4種 | ✅ |
| HMM キー | mean, std | 2種 | ✅ |
| 組み立て後 | 23ch, **NaN 0**, flat 15.9099 | — | ✅ |

★**PF の CV が exp186 記録の f32/cap120 = 10.812338 と9桁一致**した。
  = 派生させた `with_spread` 版が exp219 オリジナルと**数値的に完全等価**であることの実証。
  カーネル無改変を保証した diff ゲートが正しく機能していた。

provenance: `pf_tpb=512 / pf_seeds=128 / pf_max_buf_gb=2.0 / pf_variant=base / prec=f32 /
rng_seed=12345 / hmm_tpb=128 / GPU=Tesla T4`。★再生成時はこの値を必ず揃えること。

**実行中に踏んだ罠2件**(いずれも修正済み・再発防止機構つき):
1. `hmm2_cuda.py` が `hmm2_gpu.py` を import するのを梱包し忘れ → `ModuleNotFoundError`。
   → `pack_src.py` に **AST による依存閉包チェック**を追加(外すと発火することを回帰テスト済み)。
2. `hmm2_cuda.run_batch()` に 773 井を一括で渡して **CUDA OOM**。
   `run_batch_cuda` は `d_alpha=(T+1,B,P,R)` を一括確保し、**バケット分割はドライバ側にあるのが仕様**
   (exp224/run773_cuda.py:26 `make_buckets`)。→ 移植 + OOM 時の自動再分割フォールバックを追加。
   目安: P≈1502, R=41 で 1井1ステップ ≈ 246KB → 予算6GB なら (T+1)*B ≲ 24,000(T=4000 で B≈6)。

### 学習速度(実規模 fold0, 773+769 井)

| device | 秒/epoch | 40ep×5fold 換算 |
|---|---|---|
| MPS | 299 s | ~16 時間 |
| **CPU (OMP=8)** | **94 s** | **~5.2 時間** |

★**CPU が MPS の 3.2倍速**。[[exp205]] README の「GRU は CPU 推奨」は**速度に関しては正しかった**
(ただし同 README の「MPS では7時間で1epochも完了せず」は依然として誤り — 実測 299s/epoch で完走する)。

序盤の手応え: fold0 の ep001 で raw **9.9287**(flat 14.2705 から −4.34)、ep002 で **9.1857**。

### fold0 学習(40ep, CPU) — 明確な過学習

| epoch | train loss | raw | ema |
|---|---|---|---|
| 005 | 94.6 | 8.8426 | 12.8293 |
| **020** | 36.7 | 9.2175 | **8.9225** ← EMA 最良 |
| 025 | 28.7 | 9.3777 | 8.9805 |
| 040 | 20.5 | 9.2123 | 9.1665 |

**終盤20ep平均 ema_tail = 9.0593**。train loss が 4.5倍改善する間 val は ep020 を底に単調悪化。
**40ep は明確に過剰**(20-25ep で頭打ち)。flat 14.2705 / PF単体 10.81 / HMM単体 11.04 は上回るが、
writeup の 8.404 には未達。

## 🔴 判定: NO-GO(v1 構成) — 冗長先は WARP でなく **full249**

### ρ_level (fold0 の 169 井、全アームを同じ井に絞って測定)

| 相手 | ρ_level(exp260, ·) | 参照: そのアームの ρ vs blend残差 |
|---|---|---|
| **3-arm blend 残差** | **+0.761** ←★本命 | — |
| **full249** (w=0.66) | **+0.698** | exp259 基準 **≤0.47** に対し大幅超過 |
| hmm (w=0.19) | +0.565 | 0.603(blend内) |
| **warp** (w=0.15) | **+0.245** | 0.468(blend内) |
| 参考 cb / cnn / pf (blend外) | — | 0.805 / 0.823 / 0.793 |

### blend 利得(4重み SLSQP 同時最適化)

| 構成 | CV(169井) | w |
|---|---|---|
| full249+warp+hmm | 7.1259 | 0.473 / 0.344 / 0.183 |
| **+exp260** | **7.1199** | 0.441 / 0.339 / 0.166 / **0.054** |

**Δ = −0.0060 / well-bootstrap P(4arm良) = 0.591**
→ exp249 の HMM 追加(Δ−0.223 / P=0.989 = GO)とは桁が2つ違い、
  **exp259 の cseg(Δ−0.0028 / P=0.603 = NO-GO)とほぼ同位置**。

### ★機序: 事前予測は外れた。冗長先は WARP でなく full249

- 事前に警戒したのは **WARP との冗長**(exp204 系の特徴土台・anchor 相対・系列モデルを共有)。
  → **実測 ρ=0.245 で、むしろ最も脱相関している**。予測は外れた。
- 実際に冗長なのは **full249(ρ=0.698)**。これは exp259 が却下した cseg の 0.690 とほぼ同値。
- ★注目すべきは **ρ(exp260, full249)=0.698 > ρ(exp260, pf)=0.631 > ρ(exp260, hmm)=0.565**、
  つまり **exp260 は自分の入力(PF/HMM)より full249 に似ている**。
  特徴の流用ではなく、**同じ証拠基盤の上で2つの強学習器が同じ答えに収束している**ということ。
  exp260 の 23ch のうち 11ch(PF 8 + HMM 3)が full249 の食っている証拠と重なる。

### 🔴 併せて訂正: 「双方向 look-ahead が新規」は誤りだった

当初「PF は逐次ゆえ使えない未来 Z/GR を biGRU は参照できる = 正味の新情報」と書いたが、
これは **PF に対してのみ正しく、WARP に対しては誤り**。WARP のバックボーン U2Net は
`nn.Conv1d(kernel_size=3, padding=dilation)` の **same padding = 非因果**
([exp137/u2net_core.py:151](../exp137/u2net_core.py))で、既に全系列(過去+未来)を見ている。

→ **既存アームに対して真に新規なのは prefix-cut augmentation ただ1つ**だった。
  そして PF/HMM 特徴を積むと full249 に、外すと WARP に収束する構造的な板挟みがある。

### 次手の候補(投下前に要判断)

1. ★**prefix-cut aug を既存 WARP に直接適用**する — exp260 で唯一新規だった要素を
   単独で検証する最短経路。exp260 を作り直すより遥かに安い。
2. exp260 から PF/HMM 特徴を抜いた版(= WARP + prefix-cut に近い)で ρ を測り直す。
3. 過学習の手当て(cut を1井1本→2-3本、dropout/wd)。ただし [[exp241]]「情報律速であって
   容量律速でない」を踏まえると、正則化よりデータ側が筋。

### ⚠ 副次観察(要フル773検証、本 exp の結論ではない)

同じ 169 井で `full249+warp+hmm+geoM2` が **6.8264**(3-arm 7.1259 から **−0.30**、w_geo=0.274)。
ただし (a) 169 井の部分集合であり 773 フルの値ではない (b) 幾何族は public 定数罰 +1.0〜1.1
([[exp233]]/[[exp250]]) (c) [[exp234]] で CB 経由の併用が既に入っている可能性がある。
→ **この数字を根拠に何かを決めてはいけない**。別途 773 フルで測るべき観察としてのみ記録。

## 判断軸

1. **ρ_level を「blend に実際いる同僚」に対して測る**(差替対象と比べない — [[feedback-subset-comparison-needs-independent-axis]])
2. standalone RMSE が悪くても ρ が低ければ GO。逆に ρ > ~0.75 なら早期打ち切り
3. CV 比較は**同一 fold family 内でのみ**有効。full249(7.8770)とは fold 系統が違うので直接比較不可
