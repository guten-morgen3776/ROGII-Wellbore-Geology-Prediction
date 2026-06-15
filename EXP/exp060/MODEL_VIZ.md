# exp060 GeoSteerNet — モデル構造と入力特徴の投入（可視化解説）

CNN-SDF コストボリューム版（[COST_VOLUME_PROPOSAL.md](COST_VOLUME_PROPOSAL.md) / [README.md](README.md)）の
**モデル構造と、各特徴をどう投入しているか**を図で解説する。図の生成 = [`visualize_model.py`](visualize_model.py)
（実データ例 = well `b37fd114`）。スコア資料ではなく**仕組みの理解**用。

- 図1 [`out/fig_architecture.png`](out/fig_architecture.png) … 全体パイプライン
- 図2 [`out/fig_input_channels.png`](out/fig_input_channels.png) … 25ch 入力の内訳
- 図3 [`out/fig_costvolume_example.png`](out/fig_costvolume_example.png) … コストボリューム（明示マッチ）の実例

---

## 0. 大枠（1分で）

このタスクは「水平坑井に沿って 1ft ごとの **TVT**（地層の縦位置）を当てる」。GeoSteerNet はそれを
**2D 画像問題**に変換して解く:

> **型井GR（縦軸 T = 地層深度, 256行 / 0.5ft）× 水平坑井GR（横軸 W = 測長MD, 768列 / ~16ft）** の
> 相関パネルを作り、**SDF（符号付き距離）場** `sdf[i,j]=(h_tvt[j]−t_tvt[i])/40` を CNN で回帰。
> その **ゼロ等高線**（=「水平位置 j の TVT が型井深度 i に一致する場所」）が求める軌跡。

セル `(i,j)` の意味＝「**型井深度 i と水平位置 j が GR として合うか**」。図3の赤線（真の軌跡）が
GR の合う帯を縫って通っているのが、このパネル表現の核心。

![architecture](out/fig_architecture.png)

---

## 1. 入力特徴の投入 — 25ch をどう積むか（図2）

モデルは `forward` 内で 1D ログから **(25, 256, 768) のテンソル**を組み立てて backbone に渡す。
内訳（exp043/044 の **21ch baseline** + exp060 の **+4ch**）:

![input channels](out/fig_input_channels.png)

| # | チャンネル | ch数 | 作り方 / 意味 |
|---|---|---:|---|
| 1 | 型井GR（横複製） | 1 | `t_gr (T,1)→(T,W)`。相関パネルの**縦縞**（各行 i 一定） |
| 2 | 水平GR（縦複製） | 1 | `h_gr (1,W)→(T,W)`。相関パネルの**横縞**（各列 j 一定） |
| 3 | gr_diff | 1 | `t_gr − h_gr`。GR一致ヒートマップ（明示的に渡す帰納バイアス） |
| 4 | 型井 多スケール | 3 | roll10 / roll50 / dGR（平滑〜微分の文脈） |
| 5 | 水平 ジオメトリ+多スケール | 11 | dZ,dMD,dZ/dMD,dX,dY,azimuth, roll10,roll50,dGR, relative_md, **C_est=TVT+Z** |
| 6 | history SDF | 1 | 既知部の `(t_tvt−h_tvt)/40` を **history列のみ**残す（評価ゾーンは 0=マスク → **リーク無し**） |
| 7 | history mask | 1 | 既知列=1 |
| 8–9 | CoordConv | 2 | 縦/横の正規化座標（PS境界やクロップ端を学習しやすく） |
| **10** | **★ cost volume** | **3** | **3スケールのコサイン相関**（exp060 の核心。下記§2） |
| **11** | **★ dead-reckoning prior** | **1** | **dip継続の prior SDF**（PF骨格。下記§3） |

- 1〜5 の連続17chは `InstanceNorm2d(17)` で正規化してから、6〜11 を連結 → **backbone(in_c=25)**。
- ★4ch は **`STAGE` で増減**: `"baseline"`→21ch / `0`(MVP)→22ch（cost 1スケールのみ）/ `1`→25ch。
- 重要: ジオメトリ(dZ,dX,dY,…)は **井内の相対量**で、**オフセット井の X,Y 空間構造は依然未使用**
  （これは PF と共有する制約。本線の空間スタックとは別ファミリー）。

---

## 2. ★コストボリューム前段 — 「GRマッチを学習でなく *計算* する」（図3）

exp060 の中心アイデア。**素の UNet は「54井からGRマッチの仕方」と「軌跡整形」の2役を背負って
held-out で平坦(=persistence)に崩れる**。そこで、PF が学習ゼロで持つ「GR尤度=明示マッチ」を CNN にも移植する:

```
型井GR ─┐                       ┌─ cosine 相関 ─→ cost volume [3スケール, T, W]  → concat(ch10)
        ├ 共有(Siamese) GR記述子 ┤
水平GR ─┘   (重み共有が肝)        └─ match_head(1x1) ─→ match_logits [T,W]  → 補助損失(§5)
```

- **Siamese = 型井GRと水平GRに同じ重みの1Dエンコーダ**を当て、L2正規化記述子の**コサイン相関**で
  `cost[s,i,j]=cos(記述子_型井(i), 記述子_水平(j))`。学習されるのは「**GR窓どうしの類似**」という
  **井に依存しない**写像 → **転移する**。UNet には残差（連続性・層順・平滑性=脱多義化）だけを学ばせる。
- **マルチスケール (3,9,27)**: 細かい wiggle〜粗い envelope のどの幅で合うかをネットに選ばせる。
- **§7.1 fine GR**: 記述子に渡す水平GRは**生 ~1ft**（パネルの16ftブロック平均では識別 wiggle が潰れるため）。
  pool はエンコーダ後段で W に整列（列センターは panel と厳密一致）。

図3 左下が、学習前の素描として **生GRの窓内コサイン相関**（=コストボリュームの帰納バイアス）。
**明るい尾根（高コサイン）に真の軌跡（赤）が沿う**＝「どの型井深度と合うか」を*計算*できている。
同時に尾根が複数走る＝**GRエイリアス**（どの峰が真かはGR単独では曖昧）も見て取れる。これが
「マッチは計算で与え、どの峰を選ぶ脱多義化はUNet+Viterbiに任せる」という役割分担の根拠。

---

## 3. ★dead-reckoning prior — PF の骨格を1chで渡す（図3 中下）

GRが曖昧なとき、Viterbi の遷移ペナルティは**平坦(flat)**に寄せる。だが地層は dip して動く井がある。
そこで **直近30列の dip-rate を慣性外挿**した未来TVT `h_tvt_pred`（**既知履歴のみ＝リークフリー**）から
prior SDF `(h_tvt_pred[j]−t_tvt[i])/40` を1ch追加。**落ちどころを「平坦」から「dip継続」へ**変える
（= PF の momentum dead-reckoning を CNN に注入）。**wanderHI 井で選択的に効く見込み**。

---

## 4. バックボーン → SDF（図1 右）

```
25ch (256,768)
  → UNet-ResNet-SE   stem 25→32, layer1..4 (各 stride2 で /2) → 512ch    [SE=チャネル注意]
  → ASPP(512→256)    dilation 1/4/8/12 + global pool          [広域文脈を一発で]
  → UNet デコーダ     up3..up0（skip結合）→ フル解像度 32ch
  → head             history+mask を再連結(34ch) → 3x3conv → 1x1conv → 1ch
  → tanh × 3         SDF ∈ [−3,3]
```

---

## 5. 出力デコード + 損失

- **デコード（推論）**: SDF の `|sdf|` をコストに **アンカー固定 Viterbi**（PS既知層位から開始・遷移ペナルティ
  0.10·|i−j| で連続化）→ 各列の型井行 → TVT → **1ft 逆写像**で評価ゾーンの予測。
- **損失（学習）**:
  ```
  loss = do_masked_hybrid_loss(SDF, 真SDF)          # MSE + 0.5·L1 + ゼロ交差(谷)重み
       + CV_AUX_W · column_match_ce(match_logits)    # ★コストボリューム=明示マッチの列内競争を直接採点
  ```
  ★`column_match_ce` は **場(SDF出力=影)でなく相関面(実体)**を採点するのが exp045 ランキング損失との
  決定的な違い（順位づける明示マッチがそこに在る）。`CV_AUX_W=0` で従来どおり SDF 損失のみ。

---

## 6. baseline(21ch) との差分まとめ

| | exp043/044 baseline | **exp060 Stage 1** |
|---|---|---|
| 入力 | 21ch（GR相関 + 井内ジオメトリ + history + 座標） | **+cost volume 3ch + dead-reckoning prior 1ch = 25ch** |
| GRマッチ | UNet が暗黙に**学習**（転移せず→平坦化） | **Siamese記述子+コサインで計算**（転移する明示マッチ） |
| 曖昧時の既定 | Viterbi が flat に寄せる | **dip継続 prior**で「動き」を既定に |
| 損失 | SDF回帰のみ | + **相関面の列内競争 CE** |
| パリティ | — | `STAGE="baseline"` で 21ch=完全一致（監査確認済） |

> ねらい＝**「CNN の PF 化」**: PF がタダで持つ (a)GRマッチ→cost volume / (b)dip動力学→prior を
> 計算で渡し、ネットには残差(脱多義化)だけを学ばせる。天井(GRエイリアス壁)自体は破れないので、
> 採否は raw CV でなく **honest OOF の対 lin2(8.57) 直交性**（[`oof_orthogonality.py`](oof_orthogonality.py)）で測る。

## 生成・関連
図の再生成: `../exp042/.venv/bin/python visualize_model.py [well_id]`。
コード: [`_build/model.py`](_build/model.py)（GeoSteerNet）/ [`_build/cost_volume_sdf.py`](_build/cost_volume_sdf.py)（前段）/
[`_build/dataset.py`](_build/dataset.py)（特徴組立・h_gr_fine・h_tvt_pred）。
設計＝[COST_VOLUME_PROPOSAL.md](COST_VOLUME_PROPOSAL.md) / PF差分＝[WHY_WORSE_THAN_PF_context.md](WHY_WORSE_THAN_PF_context.md)。
