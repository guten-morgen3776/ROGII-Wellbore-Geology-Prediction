# exp177 — LSTM 多様性アーム（refined31 系列コンバイナ / U2Net との直交アーム）【設計・実験計画】

## 施策（ユーザ指示 2026-07-02）
exp176（U2Net）と **同じ特徴量（refined31）** を、**別の系列モデル = LSTM** で使うことで、
**予測の多様性（decorrelation）** を作り、ブレンドアームを1本足す。ユーザ意図＝「同じ特徴量でも
使い方（アーキ）が違えば多様性が出るはず」。

- **本ドキュメントは設計・実験計画のみ**（実装は本 exp177 で別途）。
- **順番はまずアーキ選定**（§2）→ パターン列挙（§3）→ 実験計画（§4）。特徴量は一旦 exp176 と同一に固定（refined31, 31ch）。
- 設計は **11エージェントの judge-panel ワークフロー**（4案独立設計→敵対critic→統合）＋ 実コード検証で確定。

---

## 0. 前提とグラウンドトゥルース（★実コードで検証済）

### タスク
- 水平坑井の評価ゾーン（`TVT_input` が NaN の全点, 全て水平ラテラル内）で 1ft ごとの TVT を予測。指標＝全点プール RMSE。
- **target = delta = `TVT − last_tvt`**（last_tvt = PS点の最後の既知 TVT_input）。＝persistence（flat）に対する残差回帰。
- 評価ゾーンの TVT は地層追従でほぼ一定 → delta は小さい：主成分は **井別レベルoffset**＋緩いwander。flat persistence pooled RMSE ≈ **15.9099**。

### 系列構造（train 773井で実測 / [../../input/train](../../input/train)）
| 量 | median | p90 | p99 | max | 備考 |
|---|---|---|---|---|---|
| n_eval（評価ゾーン長） | ~4,850 | ~6,470 | ~8,560 | ~9,965 | **長い系列**（数千step） |
| n_known（pre-PS長） | ~1,690 | ~1,960 | ~2,220 | ~2,390 | ビルド曲線＋ラテラル序盤を含む |
| MD 刻み | **1.0ft 一様**（min=p50=max=1.0）| | | | 不等間隔処理は不要 |

### 特徴量 = refined31（exp176 と同一・本 exp では固定）
31ch。大半が「delta空間の物理事前予測」（各prior の TVT推定 − last_tvt）。
`gr, gr_env, dz_dmd, dx_dmd, beam_cons_d, beam_sm5_d, pf_ancc_d, pf_ens_d, pf_std, dtw_stoch_mean_d, dtw_r50_d, dtw_slope_mean,
form_mean_d, tvtF_ANCC_d, tvtF_BUDA_d, tvt_dense_d, tvt_densew_d, likpf_s3_d, likpf_s5_d, likpf_s8_d, likpf_s12_d, tdbc_n5, tdpf_n5,
tddtw_n5, tddtw_0, dtw_vs_beam, dtw_vs_pf, sig_std, dtw_stoch_cv, md_since, frac`
- ★**最強特徴＝likpf_s{3,5,8,12}_d**（128-seed lik-PF, corr_target ~0.75-0.76, [[exp143]]）。beam/dtw/formation-plane/dense-ANCC は他prior。
  `md_since`（PSからのft）・`frac`（0..1位置）は位置特徴。
- → 系列モデルの仕事は **強い物理事前を MD方向に統合すること** であって、**GR→TVT をゼロから学ぶことではない**（これが過去NO-GOとの決定的違い, §1）。

### ブレンド相手・多様化元 = SCA-U2Net（[[exp137]]/[[exp176]]）
- 同特徴・同 delta target・同 GroupKFold(5)-by-wid・グローバル z-norm。
- アーキ＝1D-conv U2Net（nested residual U-block＋spatial/channel attention）＋deep supervision（6 side＋fuse）、masked RMSE、AdamW lr1e-3/wd1e-4、cosine、50ep patience7、bs32。
- **窓化 = window512 / stride256 / pad512+mask、推論はスライディング窓の重複平均。→ U2Net は本質的に LOCAL：実効受容野 ~120-165ft（[[exp146]]）。5000点の全ゾーンを一度に見ることはない。**
- honest CV（leak-free, 773フル）：U2Net refined31 = **9.27**（LB 9.158）。単一HGB（同特徴）≈10.41。

### ★harness契約の訂正（設計時に2案が誤り→実コードで確定, 死活的）
| 契約 | 実コードの真実（[../exp176/retrain_r31.py](../exp176/retrain_r31.py)） | 誤解の芽 |
|---|---|---|
| **fold map** | `GroupKFold(5).split(np.arange(n), groups=wids)` を **`features_cache_r31_pf160.pkl` の井順** に適用（L44-45）。**`recovered_fold.npy`/`my_fold.npy` は使わない**（あれは配布公開重みの除外fold復元用の**別分割**でリーク8.32基準の物）。 | これらを load すると OOF が非互換＝ブレンド不可（[[exp141]] 同一分割則違反）。 |
| **normalization** | `cat = concat(全井 features); mean=cat.mean(0); std=cat.std(0)`（L42）＝**全井連結のグローバル**。fold内statではない。 | 「train-fold only」は誤り。 |
| **OOF schema** | `oof.csv` 列＝`wid,idx,true_tvt,pred_tvt,last_tvt`。`pred_tvt = delta_hat + last_tvt`, `true_tvt = target + last_tvt`。行順＝cache井反復順×井内点順。 | — |
| **集計サニティ** | flat-persistence pooled RMSE == **15.9099**（773フル）を必ず再現してから数値を信じる。 | 集計バグ検出（CLAUDE.md 鉄則）。 |

---

## 1. なぜ LSTM か／過去の系列NO-GOとの違い

### 過去の系列アプローチ（要引用）
- [[exp035]] bi-GRU kill-test（前処理のみ・CV未産出）／[[exp036]] **raw-GR 系列学習を NO-GO と診断**（GR→TVT は井別コイントス＝aliasing, 床~8.49）／[[exp089]]/[[exp123]] 1D-CNN seq2seq NO-GO／[[exp129]] 公開TCN honest化。

### ★決定的な違い：exp177 は「raw GR学習器」ではなく「強prior系列コンバイナ」
- exp036 の壁は **raw GR** を入力に TVT の向きを学ぶ話。exp177 の入力は **refined31（答えを likpf/prior が既に符号化）**。
  これは **U2Net が同特徴で 9.27 に到達している**事実そのものが証明＝系列コンバイナとしては成立する。**exp036 の aliasing 壁は exp177 に直接は効かない**。
- **真のリスクは別**：LSTM が U2Net と同じ likpf 信号を **再抽出するだけ→相関アーム→ブレンド価値ゼロ**（[[exp143]]）。§5 で対処。

### 直交レバー＝「情報集合の違い」
- U2Net は各点で **対称±150ft 窓**（[[exp146]]）を見る。**因果 LSTM は PS→t の過去のみ** を見る（＋不定長メモリ）。
  → **各モデルが見るデータそのものが違う**。差は **断層step（24%の井, [[data-tvt-contains-fault-steps]]）で最大**（過去と未来が食い違う点）。
- 問題の本質＝「PSアンカーからの経路積分外挿」（[[exp154]]）。因果 LSTM の前進統合はこの物理と一致。
- ★注意（leak）：因果でも双方向でも **推論時は全 refined31 が全点で利用可能・TVT は入力しない** ので、下流文脈を読んでもリークではない。

---

## 2. アーキテクチャ選定（★本タスクの主眼）

### 4案の比較（judge-panel）
| 案 | 方向性 | コア | 標準単体CV(予想) | ブレンド直交性(予想) | critic 判定 |
|---|---|---|---|---|---|
| **A** BiLSTM-GLR | 双方向 | 2層BiLSTM h256＋Global-Level/Residual 2ヘッド | ~9.4-9.6 | **低**（双方向＝未来文脈を再取込＝U2Net情報集合に寄る） | KEEP-VARIANT（GLRヘッド/hard warm-start は棄却） |
| **B** CADI-LSTM | 因果 | 単方向 h256＋likpf-skipヘッド, TBPTT stateful | ~9.6-9.9 | 中（likpf-skip が出力を likpf に固定→逆に相関↑）／TBPTT が K≤768step しか学べず自論と矛盾 | KEEP-VARIANT（skip は floor 用途に限定） |
| **C** CausalAnchorLSTM | 因果 | 小型(~340k) 2層 h128＋anchor-MLP warm-start＋D=4 downsample | ~9.5-10.0 | **中-高だが軸が正しい**（過去のみ情報集合が唯一の防御可能レバー） | KEEP-VARIANT（3つの罠を除去すれば PRIMARY 候補） |
| **D** CNN-BiLSTM-Coarse | 混合 | dilated-conv frontend×8ダウンサンプル＋BiLSTM | ~9.6 | **最悪**（conv frontend＝U2Net写像を再導出, ρ≈0.85-0.92 > 分岐点0.83） | **KILL** |

**標準単体CVは全案 ~9.5-9.9（U2Net 9.27 より劣る）＝ 単体CVは判断軸ではない。** 判断軸は
**「SSEが実在する成分（＝井別レベルoffset）で U2Net と誤差が直交するか」＋その LB転移**。

### ★PRIMARY（最初に作る）＝ `LC-LSTM`（Lean Causal LSTM）
> **案C の小型因果バックボーンを採り、3つの罠を外科的に除去し、C/D の粗グリッド full-BPTT を採用したもの。**

**選定ランキングと理由**
1. **C（因果）＝ PRIMARY（罠除去後）**：4案を通じて **唯一の新規かつ防御可能なレバー＝厳密因果（過去のみ情報集合）**。U2Net の対称窓に対し「見るデータが違う」唯一の本物の差で、断層stepで最大。C はそれを最小(~340k)・最安で表現。
2. **B（因果 stateful）→ C に統合**：同じ因果論だが TBPTT-detach で勾配が K=768step しか流れず「不定長ドリフト積分」という自論を自ら損なう。C の D=4 downsample（≈1200step）なら **truncation 無しの full-BPTT** が成立し B を厳密に上回る。B の likpf-skip ヘッドは**変種**として保持。
3. **A（双方向）→ fallback 変種に降格**：双方向は未来文脈を再取込＝**U2Net の情報集合に collapse＝より相関アーム**（目的の逆）。看板の「Global-Level ヘッドが窓では表せない井別levelを捉える」は [[exp143]]/[[exp146]]（U2Net は likpf から level を点ごとに既読・井間offsetは pooling ヘッドでも学べぬ純空間nugget）で反証。hard pre-PS warm-start は最良の**直交**レバーだが **「同特徴」前提を破る**（pre-PS で refined31 再構築が必要）＋[[exp174]]汚染リスク → **別exp（§3 V6）**。
4. **D（CNN-BiLSTM）＝ 作らない**：conv frontend＋双方向で **最も相関するアーム**。GRU 兄弟も冗長。skip。

### ★案C から外す 3つの罠（非交渉）
- **anchor-stats MLP から PS の X/Y（と「coarse spatial hash」）を除く。** refined31 は意図的に**局所幾何微分のみ**（dz_dmd/dx_dmd）で絶対座標を持たない。絶対 X/Y 注入は **CV8.60→LB11.673(+3.1) にした exp144 kitchen-sink**（少数の遠方/長井での空間外挿, [[exp144]]）そのもの。diffuse スクリーンで検知不可。**hard no**。
- **likpf channel-dropout「多様性正則化」を削除。** 最強特徴を劣化させて不一致を捏造する行為。**追加誤差の不一致はブレンドしない**（[[exp108]] 不一致98%は共有nugget／[[exp121]] bimodal-average NO-GO）。さらに **corr ゲートを偽GO に膨らませる**。
- **まず zero-state で始め、light anchor-MLP は測って効く時だけ足す。** refined31 は既にアンカー済（各特徴＝`prior−last_tvt`, md_since/frac が PS境界を運ぶ）なので warm-start はほぼ no-op（C 自身が認める）。Phase2 で OOF が動くまで払わない。

### LC-LSTM 仕様（Phase1 で凍結）
- **バックボーン**：入力MLP `Linear(31→96)→GELU→Linear(96→128)→LayerNorm`（点ごとの prior 事前mix）→ `nn.LSTM(128, 128, num_layers=2, bidirectional=False, dropout=0.2, batch_first=True)` → highway skip（入力MLP出力を LSTM出力へ加算）。
- **ヘッド（点ごと）**：`concat[lstm_out(128), frac, log1p-znorm(md_since)] → LayerNorm → Linear(130→64) → GELU → Dropout(0.1) → Linear(64→1)`。**最終Linearは zero-init**（未学習時 delta≈0＝flat persistence＝PS境界条件を厳密に満たす）。
- **解像度/BPTT**：**D=4 アンチエイリアス平均pool**（有用スケール~150ft ≫ 4ft, SG平滑≈0.01ft で信号ロス無, [[exp137]]）→ 粗系列 ~1200step で **truncation 無し full-BPTT**。length-bucket バッチ16-32、`pack_padded_sequence`、masked loss、grad-clip 1.0。4ft で予測 → **delta を線形補間** で 1ft に戻す（TVT でも hidden state でもなく **delta を補間**）→ `+last_tvt`。
- **損失**：masked **MSE（素L2）**。Huber/Student-t は不採用（[[exp159]] 頑健損失はthin-tail限定・非転移）。deep supervision 無し。
- **norm/reg**：exp176 `norm.pkl` の**グローバル** z-norm（全井連結）、AdamW lr1e-3/wd1e-4、cosine T_max=50、patience7 — **U2Net と同一 schedule**（CV差がアーキ由来と言えるように）。
- **params**：~330k。cuDNN LSTM は Kaggle GPU で 1fold 数分。CPU推論（4core/9h/net-off 提出）も自明。

---

## 3. LSTM パターンの列挙（variant ladder / 上から実行・kill 即停止）

全変種は §5 の fold/norm/OOF 契約を共有。

| # | 変種 | 何が違う | 多様性が出うる理由 | 工数 | kill 基準 |
|---|---|---|---|---|---|
| **V1** | **LC-LSTM（PRIMARY）** | 厳密因果, D=4, 素L2, zero-state, 空間特徴なし | 過去のみ情報集合 ≠ U2Net の対称窓（断層stepで最大） | 1日 | **井間(between)level残差 corr vs U2Net > ~0.9**、または seed平均単体 > 10.4（likpf を使えていない） |
| **V2** | **＋likpf-skip ヘッド**（B案） | ヘッドが `likpf_s{3,5,8,12}`＋`md_since/frac` へ直結、LSTM は残差長距離補正を担当 | 単体floor保護＋LSTM を点読みでなく積分ドリフトに専念 | 0.5日 | V1 より単体改善せず & OOF corr 上昇（skip が出力を likpf に固定→相関↑）→revert |
| **V3** | **＋light anchor-MLP warm-start**（C案・空間除去版：`last_tvt`, 直近 `dz_dmd/dx_dmd`, pre-PS GR mean/std, `log n_eval` のみ。**X/Y なし**） | 評価ゾーンに level/dip アンカー済で突入 | 遠方帯（SSEの81%, [[exp154]]）のアンカー保持を U2Net の md_since スカラーより濃く | 0.5日 | V2 比 OOF 不変（予想どおり no-op）→ 落として zero-state 維持 |
| **V4** | **BiLSTM fallback**（A案コア・GLRヘッド無・hard warm-start 無） | 双方向読み出し | 因果が壊滅的(>10.4)なら単体は良い(~9.3) | 0.5日 | 単体改善が corr>0.92 を伴う（U2Netへ collapse）→ 因果が正解だったと確認し破棄 |
| **V5** | **D=2 解像度** | 細かい粗グリッド(~2400step) | D=4 の blur が likpf/dtw 細構造を潰していた場合 | 0.5日 | D=4 比 CV 不変 → 安い D=4 を維持 |
| **V6（将来・別exp）** | **hard pre-PS ラテラル spin-up**（A/B/C の descope レバー） | pre-PS **ラテラル部のみ**（ビルド曲線除去, [[exp174]]）で refined31 再構築し LSTM を前走 | **真に直交**（U2Net の窓は PS を跨がない＝この情報を構造的に持たない） | 3-5日（特徴pipeline改修） | V1-V3 で eval-zone 因果レバーが弱すぎ（corr 高いまま）の時のみ着手。多様性は「追加情報」由来でありアーキ由来でない点を明記 |

**cut（作らない）**：GRU 兄弟、A の Global-Level/Residual 2ヘッド、D の conv frontend、頑健損失 — いずれも相関を上げるか thin-tail を追う。

---

## 4. 段階的実験計画（phase＋go/no-go ゲート）

主要成功指標は一貫して **「U2Net(+HGB/PF)ブレンドに上積みするか」**（単体CVではない）。honest 773フルで、**フルコミット前に安い早期スクリーン** を置く。

### Phase 0 — harness parity（半日・モデルなし）
- `features_cache_r31_pf160.pkl` を load。`GroupKFold(5).split(np.arange(n), groups=wids)` を cache 井順で**厳密再現**（= retrain_r31.py L45）。exp176 `norm.pkl`（グローバル）を再利用。
- **flat-persistence pooled RMSE == 15.9099 を assert**（集計 parity, CLAUDE.md）。
- exp176 U2Net の OOF 行順を再現し、exp177 OOF が `retrain/.../oof.csv` と**点ごとに整列**することを確認。
- **GATE 0**：15.9099 が再現しない or 分割が retrain_r31 と不一致 → **停止して修正**。以降の OOF は信用不可。

### Phase 1 — 安い直交性プローブ（1日）：**fold0 のみ・1 seed**
- V1 を **fold0 のみ**学習。fold0 の井の OOF を出力。
- U2Net の fold0 OOF に対し **分解相関** を計算：
  - **`ρ_between`** ＝ 井別 *mean* delta の corr（**SSE支配軸**）、**`ρ_within`** ＝ 井内残差の corr、overall `ρ`。
- **GATE 1（本命ゲート）**：`ρ_between < ~0.9` の時のみ 773フルへ。**`ρ_between ≈ 1`（両者とも likpf の井別 level 由来, [[exp143]] 予測）なら KILL**。overall `ρ` が井内blur で <0.9 に見えるのは蜃気楼で、40%のSSEが乗る between 軸で両アームは一致を強いられる。**~1 GPU日で off-ramp を事前登録。**

### Phase 2 — 773フル・seed平均（2-3日）：GATE 1 通過時のみ
- 5-fold フル、**seed平均 3-5 run**（cuDNN LSTM は非決定的。単一seed CV差は U2Net の ±0.5ft seed draw に対し分解不能, [[exp145]]）。
- V2/V3 の梯子を回し、**`ρ_between` を下げつつ単体を崩さない** ものを採用。
- 報告：単体 honest-773 CV、`ρ_between`/`ρ_within`、**3-armブレンドを2通り**：
  1. **U2Net ⊕ stack ⊕ LC-LSTM vs 出荷済 2-arm 基準**（exp152 U2Net⊕stack, **LB 8.160**）＝ *3本目が 8.160 に上積みするか*。
  2. **LC-LSTM を U2Net と入替**た blend。
  - **CV最適化 blend に素朴に4本目を積むな** ＝ [[exp124]] 4-arm 罠（CV8.06→LB+0.43）そのもの。
- **凸重みのみ**（downside-safe: 凸誤差 ≤ max-of-arms, 破滅井新生なし, [[exp152]]）。最適重みは小さい見込み（[[exp099]] ~0.2）。
- **GATE 2（転移可否）**：8.160基準への 3-arm honest-CV 上積みが **≥ ~0.05ft**、かつ改善が **dSSE の CORE**（worst-5%尾だけでない）にあり、**空間holdout** を生き延び、**bootstrap P(gain) ≥ 0.9** の時のみ LB へ。尾だけ/diffuse だけの利得は thin-tail 非転移（[[exp124]]/[[exp133]]/[[exp159]])→出荷しない。

### Phase 3 — LB 確認（1提出）：GATE 2 通過時のみ
- 勝った凸ブレンドを1回 LB 提出。CV↔LB を [docs/cv_lb_scores.md](../../docs/cv_lb_scores.md) に追記。凸ブレンドは回帰し得ないので、GATE2 通過に対し LB フラットでも **neutral として許容**。KILL なら多様性が結局 thin-tail だった、というだけ。

**GATE 1/2 でのクリーンな KILL は完全に許容できる安価な結末。** 記録上は「複製される」が期待値なので、本プローブの価値は GO を無理に出すことでなく **経験的に決着させる** こと。

---

## 5. 共有 harness 契約（exp177 実装が満たすべき・逐語コピー）
OOF を U2Net アームとブレンド可能にするため：
1. **target = delta**（`TVT − last_tvt`）。`pred_tvt = delta_hat + last_tvt`, `true_tvt = target + last_tvt`。
2. **fold parity**：`GroupKFold(5).split(np.arange(n), groups=wids)` を **`features_cache_r31_pf160.pkl` 井順** で（= retrain_r31.py L45）。**`recovered_fold.npy`/`my_fold.npy` は使わない**。
3. **normalization**：全井連結の**グローバル** per-feature mean/std（exp176 `norm.pkl` 再利用）。fold内ではない。`md_since` は z-norm 前に `log1p` 圧縮。
4. **OOF format**：CSV `wid,idx,true_tvt,pred_tvt,last_tvt`、**行順＝cache井反復順×井内点順**、**1ft 着地**（D=4 から delta を補間）。exp176 `oof.csv` と点ごと整列。
5. **集計**：プール点レベル RMSE（井平均でない）。数値を信じる前に **flat-persistence pooled == 15.9099 を assert**。
6. **seed protocol**：cuDNN LSTM 非決定的 → seed平均 ≥3、mean±std を報告（単一seed点推定は禁止）。
7. **親への納品物**：単体 honest-773 CV／共有分割上の OOF csv／`ρ_between`・`ρ_within`・overall vs U2Net／dSSE core-vs-tail 分解＋空間holdout付き 3-arm 凸ブレンド sweep。

プロジェクト規約：全て `EXP/exp177/` 配下、README.md を先に、[docs/all_exps.md](../../docs/all_exps.md) に1行追記、honest-CV＋OOF-corr 図を japanize-matplotlib で `.png` 出力。device picker `cuda>mps>cpu`、`torch.backends.mps.is_available()` 確認＋CPU-vs-MPS parity(<1e-4)（MPS LSTM は歴史的にquirky）、**正規5-foldは Kaggle cuDNN GPU** を正、CPUフォールバック保持。

---

## 6. リスクと de-risk
| リスク | 機序／根拠 | de-risk |
|---|---|---|
| **U2Net との冗長（第1リスク）** | 両者 likpf 支配（[[exp143]] likpf_s12 corr0.748）。井間offset＝40%のSSE＝純空間nugget（[[exp029]]/[[exp105]]/[[exp141]]）を**両アームが同じ likpf から読む→そこで同じ誤差**。overall ρ<0.9 は井内blurの蜃気楼。 | GATE 1 で **`ρ_between` を特に** fold0・~1GPU日で検定、≈1 なら KILL。因果情報集合＋likpf非固定ヘッドのみ残す。 |
| **thin-tail 非転移** | 前例 [[exp124]](CV8.06→LB+0.43)/[[exp133]](honest−0.32→LB flat)/[[exp159]](deployed-null)。public は favorable draw。 | GATE 2 は **dSSE-core** 利得＋**空間holdout**＋**bootstrap P≥0.9** を要求。凸重みで LB downside-safe。 |
| **空間外挿の暴発** | PS X/Y 注入＝[[exp144]](CV8.60→LB11.673)。diffuse で検知不可。 | anchor stats から **除去**。warm-start は局所幾何のみ。 |
| **偽の直交** | likpf channel-dropout は **誤差追加で ρ を下げる**（信号でない, [[exp108]]/[[exp121]]）→ 偽GO。 | **削除**。 |
| **単体 underfit(>10.4)** | 因果ハンデ＋粗グリッドで単一HGB(10.41)を割ると blend重みが潰れる。 | V2 likpf-skip を floor保護に、V4 BiLSTM は壊滅時のみ。~9.5-9.9 を設計目標として受容。 |
| **long-BPTT/MPS/非決定** | 5k-10k step、MPS LSTM 不安定、cuDNN backward 非決定。 | D=4→~1200step(full-BPTT, 無truncation)、grad-clip1.0、Kaggle GPU 正、CPU parity 確認、seed平均。 |
| **fold/norm parity 破れ** | OOF 非ブレンド化（[[exp141]]）。設計2案が誤っていた。 | Phase0 で retrain_r31 の GroupKFold＋グローバル norm を厳密再現し 15.9099 を assert。 |

---

## 7. 実装方針（次アクション = exp177 実装）
- **土台**：exp176 の `features_cache_r31_pf160.pkl`（refined31/exp160-likpf, treat_r31=honest9.2589 のアーム）を特徴source、`norm.pkl` を norm、`oof.csv`（U2Net アーム）を直交性比較対象に再利用。stack アームは [[exp119]] proj（LB8.399）。
- **予定ファイル**：`lstm_core.py`（LC-LSTM＋datamodule＋masked-MSE＋D=4 pool/interp）、`train_lstm.py`（Phase0 parity assert→5-fold＋seed平均、resume可）、`probe_fold0.py`（GATE1 の ρ_between/within）、`blend_eval.py`（3-arm 凸sweep＋dSSE core/tail＋空間holdout＋bootstrap）、`submission_exp177_lstm_nb.ipynb`（net-off 推論, cell0 にアタッチ必須表）。図：`fig_exp177_honestcv.png` / `fig_exp177_oofcorr.png`（japanize）。
- **最初の一歩**：Phase 0（parity）→ Phase 1（fold0 の `ρ_between` プローブ）。ここが GO/KILL の分岐。

## 結論（設計）
- **PRIMARY = LC-LSTM**（lean・厳密因果・D=4・空間特徴なし・偽直交ノブなし・双方向でない）。唯一の防御可能な多様性レバー＝**過去のみ情報集合**。
- **単体CVで判定しない**。判定は **`ρ_between`（GATE1, fold0・安い）→ 出荷済 exp152 2-arm(LB8.160)への core・空間頑健・bootstrap有意な上積み（GATE2）**。
- 真に高EVな直交レバー（pre-PS ラテラル spin-up, V6）は実在するが「同特徴」前提を破るので**別exp**。eval-zone 因果レバーが弱すぎと判明した時のみ着手。
