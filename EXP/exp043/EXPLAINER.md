# CNN-SDF「学習版」ノートブック 解説資料 (exp043)

対象: [`pub_nb/lb-15-481-cnn-sdf-train.ipynb`](../../pub_nb/lb-15-481-cnn-sdf-train.ipynb)
（idea: Kaggle discussion 699853 / coding = gemini, claude + 投稿者）
自己申告スコア **CV = 15.20 / LB = 15.585**（ファイル名は `lb-15-481` = 別バージョンの LB 15.481 と思われる）。

> **本資料の位置づけ**: このノートブックは [exp042](../exp042/EXPLAINER.md) で解析した
> 「2D 画像 SDF 回帰でジオステアリングを解く」アプローチの **洗練・自力学習版**。
> exp042 が題材にした hengck23 の `cnn-sdf-example.ipynb`(SegFormer + GR のみ・配布済み
> チェックポイント前提)に対し、本 NB は **ライセンスクリーンな自作 CNN をゼロから学習でき**、
> 入力特徴・損失・デコードを大きく強化している。本資料はコードを精読して処理内容を解説し、
> exp042 との差分と、このコンペ文脈での位置づけ（＝ exp042 の天井仮説の答え合わせ）をまとめる。
>
> ※ 本 exp はスコア改善実験ではなく **公開 NB の精読・解説**。学習・推論の再実行はしていない。
> 数値はノートブック自己申告値を、リポジトリの honest 773-CV ベースラインと並べて文脈づけする。

---

## 0. 一言でいうと

exp042 と同じ発想:

> **型井 GR(縦軸 T)× 水平坑井 GR(横軸 H)の 2D 相関パネル**を画像化し、
> **SDF(符号付き距離関数)場** `(h_tvt − t_tvt)/40` を CNN で回帰、
> その**ゼロ等高線**としてトラジェクトリ(層位 TVT)を復元する。

地質家が「型井ログと水平ログを並べて、波形が揃う構造曲線を目でトレースする」作業の深層学習化。
本 NB の新しさは **「画像化のアイデアはそのままに、賞金対象で使える形に作り直し、入力・損失・
デコードを全部強くした」** 点に尽きる。

---

## 1. ノートブックの構成（5 ファイル + 実行セル）

`%%writefile` で 4 つの .py を吐き、それを実行する構成。

| セル | 中身 |
|------|------|
| cell-1 | `config.py` — 全ハイパラ（寸法・学習設定）|
| cell-2 | `dataset.py` — 1D ログ → 2D 画像テンソル化（`WellboreSDFDataset`）|
| cell-3 | `model.py` — `GeoSteerNet`（**自作 UNet-ResNet-SE + ASPP**）+ ハイブリッド損失 |
| cell-4 | `train.py` — GroupKFold 学習ループ + **Viterbi デコード**評価 |
| cell-5 | `!python train.py` 実行（`fold_{k}_best.pth` を保存）|
| cell-6 | `infer.py` — fold アンサンブル推論 → `submission.csv` |

---

## 2. 寸法とリサンプル（`config.py` / `dataset.py`）

```
NN_SCALE = 4
T_H = 128, T_F = 128            → 型井画像の縦軸 T = 256（0.5ft 刻み）
H_S = 64 // NN_SCALE = 16       → 水平 1 列 = 元の 16 行(≈16ft)を平均
H_H = 16 * NN_SCALE = 64        → PS 手前 history 列数
H_F = 768 - H_H = 704           → PS 先 future 列数 → 横軸 H = 768
```

- **型井**（`resample_typewell_by_step`）: TVT/GR を 0.5ft 刻みに正規化（細→平均、粗→補間）。
  GR から `roll10 / roll50 / dGR`（勾配）の派生特徴も作る → **K_T = 4 特徴**。
  PS 時点の既知 TVT に最も近い型井深度を中心に ±(128,128) を切り出し（足りなければ edge パディング）。
- **水平**（`resample_horizontal_by_step`）: GR を `savgol_filter(window=50)` で平滑化後、PS の前後で分け、
  各 `H_S=16` 点ずつ平均ダウンサンプル。**K_H = 12 特徴**（後述）を作る。

> 型井クロップ中心 `last_tvt = h_tvt0[-1]` は **PS より手前の既知 TVT** から決まる（評価ゾーンの真値は不使用）。
> これは exp042 の漏洩検証（`_verify_hgr_tgr_leak.py`）で「クロップ中心は既知のみ」と確認済みの設計と同じ。

---

## 3. ★ 入力 21 チャンネルの中身（exp042 の 3ch からの最大の差分）

exp042 が解析した元 NB は **3ch（型井GR・水平GR・history曲線）の GR のみ**だった。
本 NB は `GeoSteerNet.forward` 内で **21 チャンネル**を組み立てる。これが一番の洗練点。

```
continuous_feats（17ch, InstanceNorm2d で正規化）:
  1  t_gr_img    型井GR を横に複製 (T,1)→(T,H)      … 横縞（相関パネルの縦軸）
  1  h_gr_img    水平GR を縦に複製 (1,H)→(T,H)      … 縦縞（相関パネルの横軸）
  1  gr_diff     t_gr_img − h_gr_img               … GR 差ヒートマップ（明示的に渡す）
  3  t_extra     型井 [roll10, roll50, dGR] を横展開
 11  h_extra     水平 [dZ, dMD, dZ/dMD, dX, dY, azimuth,
                       GR_roll10, GR_roll50, dGR, relative_md, C_est] を縦展開
─────────────────────────────────────────────
+ history_img    (t_tvt − h_tvt)/40 を **history 列のみ**に残した連続 SDF（1ch）
+ hist_mask_img  history 列を 1、それ以外 0 のマスク（1ch）
+ t_coords       縦軸 −1..1 の座標（CoordConv, 1ch）
+ h_coords       横軸 −1..1 の座標（1ch）
─────────────────────────────────────────────
= 21ch → backbone(in_c=21)
```

**exp042 比で増えたもの・読みどころ:**

1. **GR 差 `gr_diff` を明示チャンネル化**: 元 NB は CNN に t_gr/h_gr を渡して差は内部学習任せ。
   本 NB は相関パネル `t_gr − h_gr` を直接 1ch で渡す（帰納バイアスを強める）。
2. **GR の多スケール特徴**（roll10/roll50/dGR）を型井・水平の両方に追加 → 平滑〜微分の文脈を同時に持つ。
3. **ジオメトリ派生特徴**（`dZ, dMD, dZ/dMD, dX, dY, azimuth`）: 水平坑井の進行方向・傾斜・方位。
   ただし **井内の相対量（勾配）であって、オフセット井の絶対 X,Y 空間構造ではない**。
   exp042 が繰り返し指摘した「主役の空間信号（offset-well X,Y）は未使用」という制約は**ここでも変わらない**。
4. **`C_est = TVT_input + Z`**（標準化）: 既知ゾーンの構造曲線（地表からの幾何的縦位置）の代理。
   評価ゾーンでは `interpolate(both)/ffill/bfill` で外挿された値なので**真値リークではない**（弱い文脈特徴）。
5. **history は連続 SDF + マスクの 2ch**: 元 NB は `cv2.line` で描いた 2 値曲線。本 NB は
   既知部の `(t_tvt−h_tvt)/40` をそのまま入力 SDF として渡し（マスクで PS 先を 0 化）、
   ターゲット SDF と同じスケールに合わせている（`forward` の `tvt_diff/40` の "FIXED" コメント）。
6. **CoordConv（座標 2ch）**: 畳み込みに絶対位置を与え、PS 境界（H_H 列）や型井クロップ端の扱いを学習しやすくする。

> **漏洩制御**: `history_img` は `hist_mask_img`（= `batch["history_mask"]`, PS 手前のみ 1）で
> 評価列を 0 にしている。つまり **評価ゾーンの真 TVT は入力に入らない**。これは exp042 の honest-CV
> harness（`cnn_sdf_cv.py`）が封じた漏洩 (2)「history の評価点リーク」と同じ思想。
> なお dataset は `cv2.line` で描いた 2D `history`/`label` も返すが、**本モデルの forward はそれらを使わず**、
> 連続 history_img を自前で組む（元 NB の名残で未使用）。学習ターゲットは密 SDF 一本。

---

## 4. ターゲット SDF（exp042 と同一定義）

```
sdf[i, j] = ( h_seg_tvt[j] − t_seg_tvt[i] ) / 40 ,  clip(−3, +3)
```

- `sdf[i,j]` = 「水平位置 j の TVT」と「型井深度 i の TVT」が縦方向に何 ft 離れているか（40 で正規化）。
- **ゼロ等高線** `h_tvt[j] = t_tvt[i]` = 求めたいトラジェクトリそのもの。
- 細い曲線（2 値セグメンテーション）でなく密な SDF を回帰するのは、全画素に滑らかな勾配があり
  学習が安定するから（exp042 §3 と同じ理由）。

ターゲット構築の `tvt_vals` は学習時は真 TVT（評価ゾーン含む）を使うが、それは **SDF 場（教師）を作るため**で、
入力側 history は §3 の通りマスクされる。学習可能なのは `col >= H_H` の評価列を含む全有効画素。

---

## 5. ★ モデル: 自作 UNet-ResNet-SE + ASPP（SegFormer 置き換え）

exp042 の元 NB は **SegFormer(MiT-B0)** = HuggingFace の事前学習・**賞金対象では使えないライセンス**
（exp042 EXPLAINER §4 で「本番では差し替え前提」と注記されていた最大の弱点）。
本 NB はそこを **完全自作・スクラッチ学習可能・ライセンスクリーン**な構成に置換した。これが本 NB の核心の洗練。

```
image (B, 21, 256, 768)
  │
  ├ UNetResNet エンコーダ（ResBlockWithSE = 3x3conv×2 + SE-attention + 残差）
  │    stem(21→32) → layer1(32→64,/2) → layer2(64→128,/2)
  │                 → layer3(128→256,/2) → layer4(256→512,/2)
  │    （= ResNet18 風 + Squeeze-Excitation。各段 stride2 でダウンサンプル）
  │
  ├ ASPP(512→256)  … dilation [1,4,8,12] + global pool の並列畳み込み
  │                   = マルチスケール受容野（相関パネルの広域文脈を一発で見る）
  │
  ├ UNet デコーダ（skip 結合つき UpBlock ×4）
  │    up3(+f3) → up2(+f2) → up1(+f1) → up0(+f0) → 32ch, フル解像度
  │
  ├ head 入力に history_img + hist_mask_img を再連結（34ch）→ 3x3conv → 1ch
  └ tanh × 3   （出力 SDF を ±3 にクリップ）
```

**読みどころ:**
- **SE ブロック**（Squeeze-Excitation）: チャネル方向の self-attention。21ch の特徴の重みを動的に調整。
- **ASPP**（Atrous Spatial Pyramid Pooling, DeepLab 由来）: 異なる dilation で広範囲の文脈を集約。
  相関パネルは「遠くの縞」との整合が効くので、広い受容野は理にかなう。
- **UNet skip + デコーダ**: フル解像度で SDF を出すための古典的構成。SegFormer のような事前学習依存がない。
- **head での history 再注入**: 既知軌跡の手がかりをデコーダ最終段にもう一度効かせる。
- `self.D = nn.Parameter(...)`: デバイス取得用のダミー（exp042 と同じトリック）。

---

## 6. ★ 損失: ハイブリッド + ゼロ交差重み付け（MSE → MSE+L1+weight）

exp042 の元 NB は単純な **マスク付き MSE**。本 NB は強化版:

```python
base_loss   = MSE + 0.5 * L1                       # L1 でテール外れ値に頑健化
target_weight = 1.0 + 2.0 * exp(-target**2)        # target≈0（ゼロ等高線）に最大重み
loss = Σ(base_loss · target_weight · mask) / Σ(mask · target_weight)
```

- `mask` = 型井/水平のパディング部を除外（`t_mask ⊗ h_mask`）。
- **`target_weight`** が肝: SDF ターゲットが 0 に近い画素（＝**求めたいトラジェクトリそのもの**）の
  誤差を最大 3 倍重く罰する。SDF 全体を一様に合わせるのではなく、**復元に直結するゼロ交差帯を優先**して学習。
- **L1 項**: 重テール（exp028/exp031 で繰り返し効く「壊滅井」）への頑健性を足す狙い。

---

## 7. ★ 推論デコード: 列独立 argmin → アンカー固定 Viterbi（連続性制約）

exp042 の元 NB は各列独立に `y_pred[j] = argmin_i |sdf[i,j]|` → **列ごとに型井深度が飛び跳ねうる**
（GR エイリアスで複数の谷があると隣接列で別の谷に飛ぶ）。本 NB は **動的計画法（Viterbi）**で連続な経路を選ぶ:

```python
viterbi_decode_future(cost = |sdf|, anchor_t_idx = T_H-1, H_H, transition_penalty=0.10):
    dp[anchor_t_idx, H_H-1] = cost[anchor_t_idx, H_H-1]      # PS 既知層位に強制開始
    for h in range(H_H, H):                                  # 評価ゾーンだけ前進
        trans = dp[:, h-1] + 0.10 * |i − j|                  # 縦移動にペナルティ
        dp[:, h] = cost[:, h] + min_j trans
    # 後ろ向きにポインタを辿って最適経路 path[H] を復元
```

- **アンカー固定**: 経路を必ず「PS 時点の既知層位（型井行 `T_H-1`、水平列 `H_H-1`）」から始める
  → 既知の出口とつながった連続トラジェクトリだけを許す（persistence 事前分布の埋め込み）。
- **遷移ペナルティ `0.10·|i−j|`**: 隣接列で型井深度が大きく飛ぶのを罰する → 地質的に滑らかな経路。
  TVT は地層に沿うのでほぼ一定（CLAUDE.md の persistence 性質）という事前知識と整合。
- 評価後は `pred_tvt_H[:H_H] = 既知の真 history` で上書きし、**評価列（col ≥ H_H+1）だけ**を採点。

これは「PF の前進コミット誤分岐を 2D 大域文脈で見直せる」という exp042 が挙げた画像化の利得を、
**デコード側で連続性制約として実装したもの**。argmin より格段に頑健。

---

## 8. 元 1ft グリッドへの逆写像（`map_h_to_original`）

ダウンサンプルされた H 列（各 16ft）の予測を、元の 1ft 行へ正確に戻す:

```
history 列 k → 元index center = h_ps − k·H_S − (H_S−1)/2
future  列 k → 元index center = h_ps + 1 + k·H_S + (H_S−1)/2
→ np.interp で全 1ft index に内挿
```

ビン中心を厳密に計算して座標ズレを防ぐ。これは exp042 の honest-CV harness が封じた漏洩 (3)
「per-1ft 競技準拠メトリック」と同じ配慮（列単位 RMSE はブロック内分散が消え楽観的になる）。

---

## 9. 学習・CV・推論（`train.py` / `infer.py`）

- **GroupKFold（4 fold）by 型井 GR ハッシュ**: `get_typewell_hash` で `round(GR,2)` の md5 を取り、
  同一型井を同 fold に固める。これは **typewell 偽装重複リーク**（[ROGII typewell dedup] のメモリ／
  exp042 の漏洩 (1)）対策。
  - ⚠️ ただしハッシュは **GR が完全一致する複製のみ**を束ねる。exp042 の `typewell_groups.csv`（54 群）は
    「深度窓 + データムシフトで GR が**ずれた**偽装重複」まで束ねていた。本 NB のハッシュ法はそこまで
    保守的でないため、**CV がやや楽観化する余地**がある（CV 15.20 → LB 15.585 の +0.4 ギャップと整合的）。
- **学習設定**: AdamW(lr 1e-3, wd 1e-4) + CosineAnnealing, AMP 混合精度, grad-clip 1.0, **4 epoch**,
  batch 4。fold ごとに val per-1ft RMSE 最小を `fold_{k}_best.pth` 保存。
- **データ拡張**: 水平フリップ（学習時 50%）— H 軸の全テンソルを反転（exp042 にはなかった追加）。
- **推論**: 4 fold の SDF を平均（ネイティブ・アンサンブル）→ Viterbi → 1ft 逆写像 →
  評価ゾーン（`TVT_input` が NaN の行）だけ `submission.csv` に出力。

---

## 10. 結果の読み解き — exp042 の天井仮説の「答え合わせ」

ノートブック自己申告: **CV 15.20 / LB 15.585**（ファイル名 lb-15-481 は別版）。
リポジトリの **honest 773-CV ベースライン**と並べる:

| 手法 | honest 773-CV (ft) | 出典 |
|------|--------:|------|
| flat persistence | 15.910 | exp001 |
| **CNN-SDF train（本 NB, 自己申告）** | **≈15.2 / LB 15.585** | 本 NB |
| PF single | 11.080 | exp033 |
| cloud-plane | 12.290 | exp033 |
| offset-UK K=4 | 10.640 | exp029 |
| stack lin2 | 8.618 | exp034 |

- **本 NB は persistence をわずかに上回るだけ**で、PF(11.08) にも届かない。
  全部の洗練（自作 CNN・21ch・ハイブリッド損失・Viterbi）を入れても、桁感は **persistence 床近傍**。
- これは exp042 の予測どおり。CNN-SDF は **「GR 相関ファミリー」**で、二つの根本制約を抱える:
  1. **GR→TVT のエイリアス壁**（GR だけでは層位が一意に決まらない。exp011 PF / exp031 / exp036 / exp037 と同じ壁）。
  2. **主役の空間信号（offset-well X,Y 構造）を未使用**（井内ジオメトリ勾配は足したが、近傍井クリギングの
     空間構造は入っていない）。
- Viterbi の連続性制約は経路を滑らかにする＝**persistence に寄せる**方向に働くので、
  「persistence をわずかに改善」という結果は機構的にも筋が通る。
- **本 NB の本当の価値 = exp042 が残した宿題（「ライセンスクリーンに自力学習できる CNN-SDF」）を実装し、
  その天井が実測 ≈persistence だと確定させた**こと。エイリアス壁 + 空間未使用は洗練では破れない、を再確認。

---

## 11. exp042 ↔ 本 NB（exp043）差分まとめ

| 観点 | exp042 が解析した元 NB (hengck23) | 本 NB (lb-15-481-cnn-sdf-train) |
|------|------|------|
| 目的 | 配布 ckpt で**推論**・解説 | **ゼロから学習** + 提出生成 |
| バックボーン | SegFormer MiT-B0（**賞金不可**・要 DL） | **自作 UNet-ResNet-SE + ASPP**（ライセンスクリーン・スクラッチ） |
| 入力 | **3ch**（t_gr, h_gr, history曲線） | **21ch**（GR多スケール + ジオメトリ勾配 + C_est + 連続history + マスク + 座標） |
| 損失 | マスク付き MSE | **MSE + 0.5·L1 + ゼロ交差重み**（target≈0 を最大3倍） |
| デコード | 列独立 `argmin_i |sdf|` | **アンカー固定 Viterbi**（遷移ペナルティで連続化） |
| 1ft 写像 | （honest-CV harness 側で実装） | `map_h_to_original`（ビン中心厳密内挿） |
| 拡張 | なし | **水平フリップ 50%** |
| CV 分割 | typewell_groups.csv（54 群, 保守的） | **型井 GR ハッシュ**（完全一致複製のみ → やや楽観） |
| 空間 X,Y | 未使用 | 井内勾配は使うが**オフセット井 X,Y 構造は依然未使用** |
| スコア | デモ推論 ≈14ft(参考値) | CV 15.20 / LB 15.585（≈persistence） |

---

## 12. 所感・次の一手

- **単体採用は見送り**で確定: GR 相関ファミリーの天井 ≈ persistence/PF で、空間系スタック(8.6ft)には遠い。
  exp042 §7・[exp011]/[exp037] と同じ aliasing 壁の結論を、**学習版でも実証**した。
- **唯一の検証価値はスタック多様性アーム**: 空間系(UK)・尤度系(PF)と**誤差構造が独立**なら、
  15ft 台でもスタックに微小寄与しうる。ただし exp034/exp041 の結合器分析（lin2 の 2 スカラは
  大域リスケール不変・単体改善が stack 寄与 0 になりがち）を踏まえると、**persistence 同等の予測が
  既存アームと独立な誤差を持つか**を honest 773-CV の OOF 相関で測るのが前提。相関が高ければ寄与ゼロ。
- 仮に多様性検証するなら exp042 の `cnn_sdf_cv.py`（漏洩 3 点を封じた honest harness）を土台に、
  本 NB の 21ch + Viterbi を移植して **honest 773-CV OOF** を作り、既存スタックとの残差直交性を見るのが筋。
  （= スコア改善ではなく「独立性の測定」が目的）

---

## 付録: ファイル対応（再掲）

| 本 NB のセル | exp042 の対応物 |
|------|------|
| `model.py` GeoSteerNet | exp042 `cnn_sdf_core.py` GeoSteerNet（SegFormer 版） |
| `dataset.py` WellboreSDFDataset | exp042 `cnn_sdf_core.py` load_one_sample / resample_* + `cnn_sdf_cv.py` SDFDataset |
| `train.py` Viterbi/CV | exp042 にはなし（元 NB は argmin・harness 側で leak 制御） |
| `infer.py` | exp042 `run_inference.py`（推論 + 可視化） |

関連メモリ: `[[rogii-exp031-pf-hardness]]`（GR エイリアス壁）/ `[[rogii-typewell-dedup]]`（型井偽装重複）/
`[[rogii-key-lever-offset-well]]`（主役は空間構造）/ `[[rogii-exp034-refined-stack]]`（結合器不変性）。
