# exp049 — コントラスティブ埋め込みコストボリューム + 構造化デコード（実装計画）

`idea.md` の構想を **実データ・既存ハーネス・既知の壁**に紐付けた具体的実装計画。
状態: 🔴 **v1b で汎化壁に当たり GR-bi-encoder MAP は NO-GO**（§12 参照）。v1a(train fit)は健全だが
held-out 型井群へ転移せず。構想の本旨（GR は壁を越えない・空間が本体）を実証した形。詳細は §12。

---

## 0. 一行要旨と「exp045 との本質的差分」（最重要）

CNN-SDF（exp042〜046）は 2D パネルから **SDF 場を画像回帰**し、列ごと `argmin_i|SDF|` で層位を選ぶ。
exp045 は既に「影の回帰でなく列の競争を採点せよ」を **列方向 CE**（`softmax(−|SDF|/τ)` → matched 行への CE）として実装済み。

**だから「列 CE を足す」だけでは exp045 の再走に過ぎない。** idea.md の生きた新規性は損失形でなく **モデルの分解（factorization）**:

| | exp045 列CE | exp049 本構想 |
|---|---|---|
| ロジット源 | `−|SDF[i,j]|`、**SDF は 2D U-Net が (i,j) 同時文脈から出力** | `⟨f(i), g(j)⟩`、**f は型井側のみ・g は水平側のみの分解埋め込み** |
| エイリアス挙動 | 2D 場は joint context で **decoy 谷を能動抑制できる**（CE 勾配 `p−q` が decoy を埋める＝**commit を強制**） | f は重み共有 1D エンコーダ。GR 近傍がそっくりな `i*` と `i'` は **同じ関数の同じ入力 → f(i*)≈f(i') が構造的に必然**。`⟨f(i*),g⟩≈⟨f(i'),g⟩` が**結ばれていて CE では引き剥がせない** ＝ **エイリアスが保存** |
| 谷の数 | 1 本に尖鋭化 | 似た層は自動温存（負例にしようがない） |

**結論**: 本構想の核は「contrastive loss」という名前ではなく **bi-encoder（型井枝 f と水平枝 g の分離）**。
2D SDF U-Net は (i,j) の非対称を彫って tie を割れるが、分解エンコーダは割れない。**これがエイリアス保存の唯一の機構**であり、実装の中心。

---

## 1. データとの紐付け（再利用マップ）

| 構想の要素 | 実データ / 既存コード | 状態 |
|---|---|---|
| ΔGR 2D 盤面 (T×H) | `input/train/{id}__{horizontal_well,typewell}.csv`。盤面構築は [exp042/cnn_sdf_core.py](../exp042/cnn_sdf_core.py) `load_one_sample` / [exp045 dataset.py](../exp045/_build/dataset.py) | ✅ 既存。T=256（型井 0.5ft×±64ft）, H=768 列（水平 12ft/列, 履歴 H_H=64 + 評価 H_F=704） |
| 真軌跡の教師 `i*(j)` | exp045 dataset が `matched_idx`(int64,(H,)) と `matched_mask`(float,(H,)) を **既に batch export 済**（[dataset.py:338-342](../exp045/_build/dataset.py)）。`matched=argmin_i|t_tvt[i]−h_tvt[j]|`、`mask=(min<1ft)&有効列` | ✅ そのまま正例に使える。SDF 教師と同格・リーク無し（exp045 で検証済） |
| 型井グループ（実体54群） | `EDA/typewell_groups.csv`（case→typewell_group, 54群）。整列レシピ=NCC ラグ脱シフト（`docs/typewell_duplication.md` / [exp008](../exp008/)） | ✅ CV 分離は既存。**i-軸のグループ共有整列は新規（v3）** |
| Viterbi/CRF デコード | 既存は列独立 `argmin`（[cnn_sdf_cv.py:347-366](../exp042/cnn_sdf_cv.py)）。連続性デコードは**新規** | 🆕 |
| 空間事前（kriged 面） | [exp029_offset_uk_k4.py](../exp029/exp029_offset_uk_k4.py)（offset-UK, K=4, 単体 CV 10.641 / LB 12.005）。**OOF parquet は未保存→再生成要** | 🟠 スクリプトはあるが OOF 出力を足す必要 |
| honest 773-CV ハーネス | [cnn_sdf_cv.py](../exp042/cnn_sdf_cv.py)（typewell-group GroupKFold, per-1ft pooled RMSE, OOF parquet） | ✅ デコード部だけ差し替えれば流用可 |
| スタック直交性の判定材料 | [exp019/oof_stack_final.csv](../exp019/oof_stack_final.csv)（lin2/gated の OOF）、PF 残差 = `EXP/exp031/well_hardness.csv` ほか | ✅ |

**型井 Geology**（`ANCC/ASTNU/.../BUDA` の地層トップ, 997/1296 行が非null）は型井枝 f の**任意追加チャンネル**として使える（v2 アブレーション）。v1 は GR のみ。

---

## 2. パイプライン実装（6 段、各段を具体化）

### Step 1–2: 入力盤面 + グループ脱シフト整列
- **v1**: [exp045 dataset.py](../exp045/_build/dataset.py) の盤面構築をそのまま使う（型井 0.5ft リサンプル / 水平 12ft ブロック平均 / PS 中心 crop / history は `col≥H_H` を 0 でリークフリー）。**i-軸のグループ共有はまだしない**（重み共有エンコーダが井間汎化を既に担う）。
- **v3（後述）**: 同一 typewell_group 内を NCC ラグで共通 TVT データムに整列し、型井軸 `i` をグループ共有（最大71本の水平が共通型井1本を参照）。

### Step 3: bi-encoder + コントラスティブ損失（★本体）
```
型井枝 f: 1D-CNN/小Transformer( t_gr[0..T) [+ Geology one-hot] )  -> f ∈ (T, D)   # 重み共有・水平を一切見ない
水平枝 g: 1D-CNN/小Transformer( h_gr[0..H) [+ history ch]      )  -> g ∈ (H, D)   # 重み共有・型井を一切見ない
正規化:   f, g を L2 正規化（cosine 類似）
コスト:   C(i,j) = ⟨f(i), g(j)⟩ / τ          # (T, H)  ＝ 谷が複数立つ場
```
- **分解が必須**（§0）。SegFormer 2D バックボーンは使わない（tie を割ってしまう）。代わりに軽量 1D エンコーダ2本＝学習も速い。
- **損失 = 列ごと InfoNCE**: 列 `j`（有効 future 列, `matched_mask[j]=1`）について `logits = C(:,j)`、target = `matched_idx[j]`。`L = −Σ_j log softmax_i(C(:,j))[matched_idx[j]]`。
  - 量子化頑健化に exp045 と同じ **σ=2 行の狭ガウス soft ラベル**（±1ft）を採用可。
  - padded 行 / 無効列は `−1e4` マスク（exp045 の数値安全策を流用）。
- **エイリアス保存の検証**: 既知の等深 decoy 列で `softmax` が `i*` と `i'` に**質量を二分**することを assert（exp045 の「等深 decoy CE≈ln2」テストの bi-encoder 版）。**ここが SDF 版と分かれる核心テスト**。

### Step 4: 出力 = 複数谷のコストボリューム
- 学習が触るのは `C` の形だけ。選択はしない。`C` をそのまま下流へ。

### Step 5: 推論時 Viterbi/chain-CRF（**損失には一切使わない**）
状態 = 型井行 `i∈[0,T)`、鎖 = 水平列 `j`（MD 単調）。`i` は非単調なので DTW でなく chain-CRF。
```
観測コスト:  φ(i,j) = −log softmax_i(C(:,j))[i]            # 列内 NLL（保存済みの谷をそのまま）
遷移コスト:  ψ(i', i) = λ · ρ( |tvt[i] − tvt[i']| )         # TVT 連続性（0.5ft/行を物理単位で）
            ρ = Huber/上限付き二次（断層・急ステア用に外れを許容）
DP:         V[j,i] = φ(i,j) + min_{i'}( V[j−1,i'] + ψ(i',i) )   # O(H·T²)=768·256²≈50M/井, 余裕
```
- **MAP 経路** = 1 本の予測軌跡 → `tvt[i_j]` → 1ft 補間（既存 [cnn_sdf_cv.py:360-366](../exp042/cnn_sdf_cv.py) の写像を流用）。
- **k-best**（list Viterbi）= 多仮説（休眠していた `mtp` の正体）。
- **forward-backward**（sum-product）= 列ごと事後 `p(i|j)` ＝ **較正された不確実性**（PF の seed_std に相当する、しかし full posterior）。
- λ/ρ は固定（v1）。連続性で解ける曖昧性はここで解け、残りは `C` に保存されたまま Step 6 へ。

> **cheap v0**: 既存 SDF（`φ=|SDF|`）に**この Viterbi をそのまま被せる**だけで「連続性デコード単独の利得」が測れる。bi-encoder 学習前に 1 時間で回せる de-risk（既存 OOF パイプにデコードだけ差し替え）。

### Step 6: 空間事前（offset-UK 面）で最終選択
**⚠ ここは既知の地雷**: 「空間 prior を GR 尤度に乗せる」は **exp039 Stage-0 で 🔴NO-GO**（[[rogii-exp023-...]]）。
機構は壊滅尾を救う（TAIL −9.16）が**毎ステップ prior を再帰フィルタに掛けると body が複利ドリフトして +3.1 害**し net 悪化。

本構想はこの罠を**構造的に回避**する設計（「保存して最後に1回だけ選ぶ」）。だが body 害リスクは残るので**必ずゲート計測**:
- **(B) k-best 再ランク（推奨・第一候補）**: Step 5 の k-best 各仮説の TVT 軌跡を UK 予測と照合し、最も整合する仮説を選ぶ。**GR が確信的な列では MAP が既に UK と一致 → 動かさない**（body 不変）。複数仮説が立つ列でだけ UK が効く＝exp039 の複利ドリフトが原理的に起きない。idea.md §6 に最も忠実。
- **(A) 単一 Viterbi に加法 prior**: `φ'(i,j) = φ(i,j) + γ·(tvt[i]−uk_j)²/(2σ²)`。1 パスで再帰でないので drift は γ で有界。だが body 害が出やすい → γ を 0 から振って **body/tail を分けて監視**（exp039 の net_ΔSSE 全σ正の轍を踏まないこと）。
- 入力 = [exp029_offset_uk_k4.py](../exp029/exp029_offset_uk_k4.py) に OOF parquet 出力を追加（`well,row_idx,uk_pred`）。**外部知識が入るのはこの最終段だけ**。

---

## 3. 学習構造（重み共有 vs 座標共有）

- **重み共有 = 全 54 型井**: f/g エンコーダは全井共有（層シグネチャ読取能力・規模非依存・シングルトンも底上げ）。**v1 で実装**。
- **座標共有 = グループ内のみ**: 共通 TVT データムに整列した型井軸 `i` をグループ内で共有（71本グループで谷が鋭く・シングルトンでゼロ）。**v3 に保留**（NCC 整列＋per-group 埋め込みバンクが要るため）。
- 谷の鋭さがグループ規模で不均一になるのは**欠陥でなくデータ量の正直な反映**。下流 CRF 遷移 λ の規模適応は v3 の論点。

---

## 4. CV と判定軸（★raw CV で決めない）

- **CV 枠**: [cnn_sdf_cv.py](../exp042/cnn_sdf_cv.py) の **typewell-group GroupKFold（54群）+ per-1ft pooled RMSE** をそのまま使う。デコードだけ Viterbi に差し替え。集計検算 = persistence pooled が 15.9099 に一致するか（ハーネス整合）。
- **判定軸 = raw CV でなく honest 773-CV OOF の対既存スタック残差直交性**（[[rogii-exp034-refined-stack]]/[[rogii-exp041-gated-combiner]] の結合器不変性, [[rogii-exp045-...]]）:
  1. GR-only Viterbi MAP の OOF を作る → pooled CV と、**PF 残差**（GR アーム同士なので相関しやすい＝要確認）・**lin2/gated OOF**（[exp019/oof_stack_final.csv](../exp019/oof_stack_final.csv)）との残差相関を測る。
  2. **go = 脱相関アームで、スタックに足すと（lin2→lin3 再fit）pooled が下がる**。結合器不変性ゆえ「既存アームのリスケール」では寄与 0。
  3. 単体で空間系(8.6 ティア)を超える公算は低い（aliasing 壁, idea.md §位置づけ）。**価値は (a) 較正不確実性=p(i|j)、(b) k-best、(c) GR 尤度場という再利用可能な中間表現**＝空間系と誤差独立なら多様性アーム。
  4. MAP が PF と冗長でも、**列ごと事後 `p(i|j)` の不確実性**を exp041 gated combiner の特徴に入れる道が別に残る（PF seed_std より豊富な posterior）。

---

## 5. 既知の壁とリスク（memory 由来）

| リスク | 根拠 | 対処 |
|---|---|---|
| **GR エイリアス壁**（GR 単体で TVT 一意化不能） | [[rogii-exp031-pf-hardness]]/exp036/037 | idea.md も「壁は越えない」と認める。単体で空間超えは狙わない＝多様性アーム狙い |
| **汎化壁**（overfit は 0.66ft 床まで通る＝formulation 健全, 落ちるのは val 限定） | [[rogii-exp046-overfit-test]] | bi-encoder でも overfit サニティ（exp046 の 4井1バッチ）を最初に通す。落ちるなら配管バグ |
| **空間 prior の body ドリフト** | exp039 Stage-0 🔴NO-GO（[[rogii-exp023-...]]） | §6 を「保存→最後に1回選択」(B案) で回避。body/tail 分離監視必須 |
| **型井リーク**（型井 GR を直接入力＝group 跨ぎで激リーク） | [[rogii-typewell-dedup]] | typewell-group GroupKFold 厳守（cnn_sdf_cv が既対応） |
| **CV-LB 非転移** | exp024/027 de-damp 非転移 | public LB で採否決めない。honest OOF 直交性で判定 |

---

## 6. フェーズ分割と go/no-go ゲート

| フェーズ | 内容 | 工数 | go/no-go |
|---|---|---|---|
| **v0** | 既存 SDF コストに **Viterbi 連続性デコード**だけ被せる（学習不要・デコード差し替え） | ~1h | 既存 argmin CV 15.0 から下がるか＝連続性単独の価値測定。下がらなくても本体には影響しない de-risk |
| **v1a** | bi-encoder + 列 InfoNCE を **4井1バッチで overfit**（exp046 ハーネス） | ~半日 | SDF-loss でなく **1ft 復元 RMSE がオラクル床 0.66ft 付近**へ。届かねば配管/分解バグ |
| **v1b** | v1a を 54-group GroupKFold で **honest 773-CV OOF**（GR-only MAP）。エイリアス保存 assert 同梱 | ~1日(Kaggle GPU) | OOF を作り **PF/lin2 との残差相関**を測る。これが本命の判定 |
| **v2** | Step 6 空間融合（k-best 再ランク (B)）+ 型井 Geology チャンネル。offset-UK OOF 再生成 | ~1日 | body 不変かつ tail 改善か。lin3 再fit で pooled 改善か |
| **v3** | グループ内 NCC 整列で型井軸共有（座標共有）+ CRF λ 規模適応 | 後日 | 71本グループで鋭さ↑が CV/直交性に効くか |

**最初に着手すべきは v0 → v1a**（学習前のデコード価値測定と、formulation 健全性の overfit 確認）。両方クリアして初めて v1b（本命 OOF）に GPU 予算を投じる。

---

## 7. ファイル構成（予定）

```
EXP/exp049/
├── README.md                 # 本書（計画）
├── idea.md                   # 構想（既存）
├── biencoder.py              # f/g エンコーダ + InfoNCE 損失（★本体）
├── decode_viterbi.py         # chain-CRF Viterbi / k-best / forward-backward
├── spatial_fuse.py           # Step6 k-best 再ランク（offset-UK OOF を読む）
├── overfit_sanity.py         # v1a（exp046 ハーネスの bi-encoder 版）
├── exp049_cv.py              # v1b（cnn_sdf_cv のデコードを Viterbi に差し替えた honest CV）
├── orthogonality.py          # OOF を PF/lin2 と残差相関 → go/no-go
└── *.png                     # エイリアス保存・posterior・CV のグラフ（japanize-matplotlib）
```

完了したら [docs/all_exps.md](../../docs/all_exps.md) に 1 行追記。

---

## 8. 未確定論点（idea.md §未確定 への回答方針）

- **不均一の扱い**: v1 は一様モデル+創発で通す（一貫性優先）。v3 で規模適応 λ を測って初めて切替判断。
- **共通 TVT データム**: v3 で NCC ラグ整列（`docs/typewell_duplication.md` のレシピ＝RES=0.5 絶対位相グリッド + FFT 正規化相互相関）。v1 は per-well crop の `last_idx` 中心で代用。
- **CRF 遷移**: v1 固定 λ・Huber。v2 で k-best 本数 k と λ を CV でなく直交性で選ぶ。
```

---

## 9. 実証プローブ結果 — 設計フォークの決着（773井, 2026-06-12）

**問い（ユーザー）**: joint context を捨てたコストボリュームを、(1) Viterbi 連続性だけでノイズ偽谷から守れるか（守れれば分業完成）、(2) 守れないなら g(j) に最小限の within-branch 平滑性を持たせる折衷が要るか。

**実験**: factorized（joint 結合なし）コストボリュームを2種 — pointwise `C=(t_gr[i]−h_gr[j])²`(RF=1 最悪) と windowed(within-branch 4特徴 z化 Euclidean = 折衷の代理) — を **全773井**で構築し、{argmin, Viterbi λ-sweep} でデコード、復元 RMSE と偽谷の列相関を計測。集計は persistence=**15.9099**（公式枠と完全一致＝集計健全）でピン留め。スクリプト [probe_valley_viterbi.py](probe_valley_viterbi.py) / [crosscheck_corr.py](crosscheck_corr.py)、図 [fig1](fig1_costvolume_aliased.png)/[fig2](fig2_rmse_bars.png)/[fig3](fig3_runlength_autocorr.png)。

**結果（per-1ft pooled RMSE, ft）**:

| | argmin | Viterbi-best | best λ |
|---|---|---|---|
| persistence | 15.91 | — | — |
| pointwise | **30.87** | **26.76** | 1.0(境界) |
| windowed | 35.52 | 30.60 | 1.0(境界) |

**決着 = 二択のどちらでもない（第3の答え）。** ユーザーの二択は「偽谷＝ノイズ」を前提にするが、偽谷は **2集団**に分かれる:
1. **type-B 単列ノイズ ≈ 85%**（cross-check: nugget 比 0.847・shuffle-z 1.76 で確定。元プローブの「runs≥3 に誤差95%」は偽陽率88%の機械的産物で相関を過大評価していた、と独立3手法で訂正）。→ **Viterbi が捕捉する**（pointwise で −4.11ft 改善）。ユーザーの「守れる」はこの部分では**真**。
2. **type-C 列相関した構造的エイリアス ≈ 15%**（GR ドリフト/並行層）。連続リボンなので detour 罰 2ψ を**1回だけ払えば走り続け**、Viterbi では**原理的に潰せない**。これは exp031/036/037 のエイリアス壁そのもの。

**だが復元は依然失敗**（Viterbi 最良 26.76 ＝ persistence より +10.85ft 悪い）。型-B を消しても型-C が残るうえ、**折衷(2)は実測で死んでいる**: windowed は pointwise より**一様に悪化**（35.52/30.60）、列ヒット率も不変(3.0%→3.3%)。**理由は factorization 定理**（§0・Frame エージェントが厳密化）: type-C は型井 GR が i* と i' で本当に似ている（exp036 ACF ~55ft ≫ 数ft の識別スケール）＝重み共有 1D f は両者を**構造的に同一埋め込みへ写す**。within-branch 文脈は「型井側ギャップ」を作れないので、どんな g(j)/f(i) 平滑化でもエイリアスを割れない。

**含意（idea.md の本旨を*否定でなく実証*）**:
- ❌ Viterbi 単独で分業完成 → **NO**（type-C 残差 + persistence への +10.85 ギャップ）。
- ❌ g(j) within-branch 平滑の折衷 → **NO**（実測で悪化・構造的に無効）。**この折衷案は追わない**。
- ✅ **正しい解像 = 「ノイズ偽谷」という呼称が2集団を混同**していた。約85%は本当のノイズ（Viterbi の仕事＝処理済）、約15%は構造的エイリアス（**ノイズでなく、保存して Step6 へ渡すべき曖昧さ**＝bi-encoder が設計通り保存している）。
- ⇒ **Step6 空間事前は「最終研磨」でなく「主たる曖昧性解消器＝価値の本体」に格上げ**。構想の利得は全て Step6 を通る。**exp039 NO-GO の轍（body 複利ドリフト）を避ける k-best 再ランク(B案)が中核工学リスク**。

**敵対検証（3クレーム全 refuted だが収束）**: 「type-B 優位→Viterbi 復元→分業完成」は誤り（分散が単列ノイズ優位 ≠ 軌跡復元、26.76 が反証）/「学習で直る」は型-C には誤り（factorization は tie に対し学習不変、proxy は忠実）/「型-C は Viterbi 不能のみ」は型-C 優位を誇張（Viterbi は型-B を確かに消す、necessary-not-sufficient）。

**残る本当の賭け（v1a の判定軸を鋭利化）**: 学習は型-C を割らないが、型-B を尖鋭化し絶対精度を最悪値27-31 から PF/SDF 級(~12-15)へ引き上げる。**問い = 「joint結合を捨てて保存したエイリアス + Step6 空間選択」が、捨てた点精度より多く回収するか**。支持材料 = exp046 で 2D SDF の commit は val で汎化せず persistence 床（＝捨てる commit は元々汎化してない）。⇒ v1a ゲート: 学習 bi-encoder が **SDF 自身の~15 を絶対値で下回るか**（下回らねば factorization コスト＞便益）＋列ヒット率が3%から大きく上昇するか。

⚠ **caveat**: 絶対 RMSE(27-31)は learning なし最悪ケース。学習 bi-encoder は遥かに良くなる。**堅牢なのは「type-C は GR-only で不可約・空間事前が必須」という構造的結論**であって絶対 ft ではない。

---

## 10. v1a 実走 — bi-encoder + InfoNCE overfit サニティ（鋭利化ゲート, 2026-06-13）

**実装** [biencoder_overfit.py](biencoder_overfit.py): factorized bi-encoder（型井枝 f / 水平枝 g = 各々 1D dilated-conv RF~31・D64・cos類似/τ0.1, 0.18M params）+ 列 InfoNCE（σ=2 ガウス soft ラベル, matched_idx 教師）。**デコード・floor・per-1ft 写像は exp046 のハーネスを完全流用**（`viterbi_decode_future` アンカー付き leak-free + true-SDF oracle floor + persistence）⇒ CNN-SDF overfit と**直接比較可能**。モデルと損失だけ差し替え。

**結果 = 決定的に PASS（branch 1）。** 4井 overfit:

| | ep1 | 収束 |
|---|---|---|
| train-RMSE(1ft Viterbi) | 25.20 | **0.16 ft**(oracle 0.66 を下回る) |
| 列 hit@2(評価ゾーン) | 6.3% | **100%**(probe 生 ~3% から学習で完全化) |
| InfoNCE | 5.54 | **2.124**（= σ=2 soft ラベルの微分エントロピー H(q)=2.112 とほぼ一致＝**達成可能な床に到達、stuck でない**） |

→ **factorized formulation は健全**。2D joint 結合を捨てても train の fit 能力は失われない。学習は probe の最悪ケース(27-31ft/3%)を oracle 床(0.16ft/100%)まで詰める＝synthesis の「学習は type-B を尖鋭化し絶対精度を引き上げる」を実証。曲線 [out_v1a/biencoder_overfit_curve.png](out_v1a/biencoder_overfit_curve.png): RMSE が損失に完全追従し ~ep110 で両者プラトー。

**★スケール検証（井数を増やすと train にエイリアス足跡が出るか）**:

| n井 | InfoNCE 床 | −H(q) | train-RMSE | hit@2 |
|---|---|---|---|---|
| 4 | 2.124 | **+0.012** | 0.16 | 100% |
| 16 | 2.190 | **+0.078** | 0.26 | 100% |
| 32 | 2.353 | **+0.241** | 0.53 | 98.5% |

**InfoNCE 床が井数とともに H(q) を超えて上昇** = **train 側のエイリアス足跡**が顕在化（井が増える→「同 GR・異 row」衝突が増える→factorized f は構造的に分離不能 [f(i*)≈f(i')] →確率質量が i' に残り CE 床上昇）。**だが RMSE は persistence(~12-15) を遥か下回り hit@2 ~98-100% 維持** = i* が周辺で僅かに argmax のまま + Viterbi 連続性で正リボンを辿り train 復元は成功。**＝idea.md 本旨(エイリアスを保存しつつデコードで解く)を train 上でミニ実証**。エイリアス足跡は `InfoNCE床 − H(q)` で**定量化可能**(+0.012→+0.078→+0.241)。

**含意 / 次手**: v1a ゲート(train/capacity 側)を通過。val 壁(type-C が「i* 僅か優勢」を汎化しない所)は **v1b honest 773-CV** で初めて出る(necessary-not-sufficient, exp046 と同じ)。**判定軸は raw CV でなく lin2(8.618)/gated(8.396) との OOF 残差直交性**。v1b は重い多 fold 学習ゆえ Kaggle GPU 推奨(CLAUDE.md 方針)。leak 監査: デコードは model(t_gr,h_gr のみ)→cost→anchor Viterbi→history[:H_H] のみ使用、future TVT 不介入(memorization は意図通り)。

---

## 11. v1b — honest 773-CV Kaggle Notebook(2026-06-13, 実行待ち)

**📖 モデル構造・入力特徴の図解 → [MODEL_EXPLAINER.md](MODEL_EXPLAINER.md)**(パイプライン/bi-encoder/入力/損失デコードの4図)。

**実装** [exp049_v1b_cv.py](exp049_v1b_cv.py)(self-contained Kaggle 用)+ [exp049_v1b_cv.ipynb](exp049_v1b_cv.ipynb)(NB ラッパ・GPU・使い方 md 同梱)。exp042 [cnn_sdf_cv.py](../exp042/cnn_sdf_cv.py) の **proven honest harness**(typewell-group GroupKFold 54群 / per-1ft pooled / persistence==15.9099 sanity / leak-free history)を土台に、**モデルと損失とデコードだけ** bi-encoder + 列 InfoNCE + anchored Viterbi(idea.md Step5)に差し替え。OOF = **GR-only Viterbi MAP**(空間事前はまだ無し=v2)。

**配管検証済(ローカル dry-run [_dryrun_v1b.py](_dryrun_v1b.py), 60井1fold)**: dataset→model→InfoNCE→backward→anchored Viterbi→OOF parquet が end-to-end 動作・InfoNCE 降下・OOF 出力・persistence 算出を確認。path 自動探索(`resolve_paths`)で Kaggle マウント差を吸収。各 fold で **val tp-sweep**(decode の transition_penalty 感度)を表示し、saved OOF は tp=0.10 固定(honest, val非調整)。

**実行手順**: Kaggle で GPU ON → コンペデータ + `typewell_groups.csv`(EDA/ を dataset 化)を Add → Run All。`oof_fold{k}.parquet`(well,row_idx,true_tvt,pred_tvt,persist_tvt,typewell_group)→ 全fold で `oof_all.parquet` + honest CV 表示。9h 超なら `FOLDS_TO_RUN` 分割。

**判定計画(post-run)**: ⚠ **raw CV で採否しない**…(orthogonality は MAP が persistence を割る前提だったが §12 で前提崩壊→未実施)。

---

## 12. v1b 実走の結果 — 🔴 GR-bi-encoder MAP は汎化壁で NO-GO（2026-06-13）

Kaggle fold0(618train/155val)で **InfoNCE は降下(5.34→4.75)するのに val_per1ft が persistence(14.2)より ~10ft 悪い 24-28 で頭打ち・振動**。バグか壁かを**ローカルで分解診断**([diag_v1b.py](diag_v1b.py), 160train/40val 別typewell群)+ **コード監査**(並列エージェント)で確定。

**① バグでない**: 監査で train/val 不整合の全クラス(z正規化/anchor/per-1ft写像/cost符号スケール/教師vs採点単位/eval-dropout)を ABSENT 確認。教師==採点で完璧デコードは~0。

**② コストボリュームが held-out 型井群へ全く汎化しない（=壁）**:

| 指標(val) | 値 | 読み |
|---|---|---|
| persistence | 11.49 | ベースライン |
| argmin_val(decode無) | **27-30** | コスト自体が壊滅(Viterbi/tpのせいでない) |
| Viterbi tp=3.0(最強平滑) | 14-18 | tp上げても **persistence割れない**(極限=flat) |
| **hit@2 train→val** | 18% → **7%** | ★学習はするが held-out へ転移せず(≈chance 2%) |

**③ 真の谷の保存も弱い(v2 前提も崩壊気味)** — top-k valley hit@2(真行が上位k谷に保存されてるか):

| | top1 | top3 | top5 | top10 |
|---|---|---|---|---|
| TRAIN | 18% | 34% | 43% | 59% |
| **VAL** | **7%** | **17%** | **27%** | **45%** |

val は chance(top1~2%)よりは上＝**転移信号はゼロでないが弱い**。真行が top5 に入るのは 27% のみ→**v2(空間事前で谷から選ぶ)の天井も per-column 27-45% に縛られ persistence を安定して割れない**。train→val ギャップ(top5 43%→27%)=**小データ壁**(ユニーク型井~54・hold-out~11群の GR 性格が未学習, [[rogii-exp046-overfit-test]]/Tucker「合成井プリトレ」)。

**機序2層**: (1)GR エイリアス壁(層を一意決定不能, exp031/036/037) + (2)小データ壁(典型~54型井)。bi-encoder は history チャンネル無しで flat 退路が無く、間違ったGRマッチへ commit するため CNN-SDF(val≈persistence)より悪化(val>>persistence)。

**🔴 判定: GR-bi-encoder MAP は raw 改善・クリーン多様性アーム共に NO-GO**(val>>persistence の予測子は残差もノイズ支配でスタック寄与見込めず→orthogonality 不要)。**構想は破綻でなく「GR は壁を越えない・空間が本体」を実証**(probe §9 と完全整合・v1a の train fit も健全)。**唯一の理論的伸びしろ=合成井プリトレで小データ壁を叩く**(高工数・aliasing 壁で天井あり・repo の本命=オフセット井空間とは別筋)。**推奨: GR-bi-encoder は畳む**(Kaggle fold 残りは止めてよい)、投資するなら synthetic-pretrain 一点。本命は依然オフセット井空間([[rogii-key-lever-offset-well]])。
