# exp044 実装計画 — CNN-SDF 学習側リファインメント(損失重み付け & データ拡張)

## 1. 結論(TL;DR)

- **ユーザー案(1)「ガウシアン重み付けで曲線近傍を重視」= 既に実装済み。** `model.py:254` で `target_weight = 1.0 + 2.0*exp(-target^2)`。`target` は **真の SDF**(= 真の軌道までの縦方向オフセット)で、SDF=0(軌道上)でピーク重み 3.0、|SDF|=0.5(=20ft)で 2.56、|SDF|=1(=40ft)で 1.74、半値超過半径 ≈33ft の「物理 ft 単位の幅広いガウス谷」。よって案(1)は **新規ではなく「σ・振幅のチューニング」**。現実的天井は **−0.0〜−0.3ft 程度**(後述)。
- **★最重要の訂正:「GR ヒートマップの谷 = SDF ゼロ」は誤り(エイリアスの壁)。** `gr_diff~0` の谷は多数あり、そのうち真の軌道は1つだけ(exp031/036/037)。**損失を `gr_diff` 近接で重み付けするのは有害**。現状コードは正しく真 SDF をキーにしており(`gr_diff` は入力ch3=`model.py:189` のみで損失には一切触れない)、この罠を回避済み。**「GR 谷重み」を新たに足してはならない。**
- **ユーザー案(2)「水平シフト/GR ノイズ拡張」= 実装可能だが要注意。** 素朴なピクセル平行移動は **危険**(PS アンカーと history/eval 境界が desync)。安全形は既存 `offset` パラメータの **per-sample ランダム化(train-only・負方向のみ)**。GR ノイズは **savgol 前の RAW GR** に相対 σ で注入。期待効果は小(−0.1〜−0.3ft)、**真価は CV ではなく OOF 残差の脱相関(アンサンブル多様性)**。
- **正直な天井:** 損失・拡張は **underfit/正則化の調整であり情報注入ではない**。GR エイリアスの壁 + オフセット井 X,Y 空間信号の不在(`model.py:187-209` の 21ch に近傍井 X,Y なし)により、**realistic な到達点は ~13ft 止まり**。**目標 11ft には別途空間特徴が必要**(別 exp)。本 exp の唯一の存在意義は **脱相関したアンサンブルアーム**としての価値。

---

## 2. 現状実装の棚卸し

### 損失重み(既存・正しい実装)

`model.py:249-257` `do_masked_hybrid_loss(predict, target, mask)`:
```
base_loss = MSE + 0.5*L1                          # model.py:250-252
target_weight = 1.0 + 2.0*exp(-target^2)          # model.py:254
loss = ((base_loss*target_weight)*mask).sum() / ((mask*target_weight).sum()+1e-8)  # model.py:256(既に重み正規化済み)
```
- `target = batch["sdf"]`(`model.py:238`)= `(h_seg_tvt - t_seg_tvt)/40` clip[-3,3](`dataset.py:266-267`)。**/40-ft 無次元 SDF**。
- 重みプロファイル(物理 ft): SDF=0→**3.0** / 20ft→2.56 / 40ft→1.74 / 80ft→1.04。e^-1 点 = 40ft、実効 σ_g = 40/√2 ≈ **28.3ft**。
- **`gr_diff`(`model.py:189`)は損失に一切現れない**(`model.py:249-257` に gr_diff 不在)。→ ユーザー案(1)は実装済み、案の追加ではなく σ/振幅の調整。
- Viterbi デコードのコスト = `|sdf|`(`train.py:127`)で、**off-curve の |sdf| 平滑性が経路品質を支配**(過度な先鋭化は経路コスト面を痩せさせるリスク)。
- 未使用の `label` 帯(`dataset.py:275-279`, cv2.line 太さ6)は argmin 曲線で、forward では未消費。argmin 自体がエイリアスしうるので「より安全な重みターゲット」ではない。

### 拡張(既存=flip のみ / offset は死にコード)

- **水平 FLIP**: `dataset.py:286-298`、`is_train & rand<0.5`。H 軸の全テンソル(sdf/mask/feat/label/matched)を一括反転 → **幾何的に自己整合・正しい**。ただし `h_ps`/`anchor_t_idx` は更新せず(無害: flip は train 限定で val デコードに到達しない、`anchor_t_idx=T_H-1` は T 軸定数 `dataset.py:313`)。**反射対称性のみ付与、GR パターン多様性は増えない**。
- **`offset` パラメータ**: `__init__`(`dataset.py:199`, default 0)→ `resample_horizontal_by_step`(`dataset.py:109`)と `__getitem__` の `h_ps`(`dataset.py:308`)の **両方**で `h_ps` を再導出。`train.py:191` が `is_train=True` を offset 指定なし(=0)で生成 → **完全な死にコード**。これを per-sample ランダム化するのが「安全な水平シフト」。
- **GR ノイズ**: どのファイルにも未実装。

### CV 規律(現状の問題)

- `train.py:161-171` `get_typewell_hash = md5(round(GR,2))`。54 typewell-group より **緩く CV が楽観的**(+0.4ft CV→LB gap と整合)。
- `config.py:13` EPOCHS=20(exp043 で 4→20 に増、「4 では underfit」)。**underfit 解消分が施策効果と交絡**するので注意。
- 評価は `map_h_to_original` で per-1ft 補間(`train.py:56-83,143-155`)= 競技忠実。早期停止は val_rmse のみ監視(`train.py:213-214`)だが、exp043 で val_rmse は ~1.6ft 振れる一方 val_sdf_loss は ~0.02 しか動かない(**hard-Viterbi argmin の脆さ**)。

---

## 3. 施策ごとの評価表

### 損失系

| 施策 | 既存? | 容易度 | 期待効果(ft, 確信度) | リスク | 推奨 |
|---|---|---|---|---|---|
| σ を先鋭化(`exp(-k·target^2)`, k∈{2,4}) | 形は既存 | trivial(`model.py:254` 1行) | −0.0〜−0.2(低) | off-curve |sdf| 平滑性↓→Viterbi 経路劣化。エイリアス天井 | maybe |
| 振幅↑(`1+A·exp(-target^2)`, A∈{3,4}) | 形は既存 | trivial(`model.py:254`) | −0.0〜−0.15(低) | 細い zero-band 過強調で文脈情報を枯渇 | maybe |
| 正規化ガウシアン(加法→正規化形) | 既存と等価 | trivial | ~0(化粧直し) | 機能変化なし(`model.py:256` で既に分母正規化済) | skip |
| focal(`|pred-target|^γ` で easy 減衰) | なし | easy(`model.py:252`) | −0.0〜−0.2(低) | **hard 画素=エイリアスの confident-but-wrong 尾**を増幅、学習不安定化(exp031 尾) | skip |
| 曲線 band 距離重み(未使用 `label` 帯) | label は既存 | easy(plumbing) | −0.0〜−0.2(低) | argmin 曲線がエイリアスしうる(`dataset.py:270`)+ 現 SDF ガウスとほぼ冗長 | skip |
| **eval-zone 列重み**(`eval_mask` を損失へ) | なし | easy(plumbing) | **−0.1〜−0.3(中)** | 競技指標(eval ゾーンのみ採点)に最も整合。history 列を 0 にせず軽い regularization 維持が必要 | **do** |

### 拡張系

| 施策 | 既存? | 容易度 | 期待効果(ft, 確信度) | リスク | 推奨 |
|---|---|---|---|---|---|
| 水平 FLIP | 既存 | — | ~0〜−0.1(既存) | なし(正しい)。GR 多様性は増えない=不十分 | keep |
| 素朴ピクセル平行移動(ユーザー文字通り) | なし | easy | **+(悪化)** | **危険**: anchor(H_H-1)と history/eval 境界 desync、`map_h_to_original` が崩壊 | **skip** |
| **水平シフト=offset jitter(安全形)** | offset 配線済 | easy | −0.1〜−0.3(低〜中)+脱相関 | offset>0 は eval TVT をリーク → **負方向のみ**、train-only | **do-first** |
| GR ノイズ(RAW GR・相対 σ・savgol 前) | なし | moderate | −0.1〜−0.4(低)+脱相関 | savgol(50,2)+bin16 で白色ノイズ ~0.05x に減衰(無音 no-op)。過大は gr_diff/roll/dGR を歪め UK 同型化(exp038)。**唯一 GR 多様性を足す軸** | do |
| GR affine gain/bias(`a·GR+b`, RAW で注入) | なし | moderate | −0.2〜−0.5(低〜中)+脱相関 | InstanceNorm(`model.py:211`)が pure gain を一部吸収 → 効果は dGR/roll/gr_diff 形状経由 | do |
| T 軸 flip / mixup / cutmix | なし | trivial | 有害/無意味 | **危険**: sdf 反対称性破壊・anchor 破壊、軌道平均=不可能な SDF 場 | **skip** |
| TVT-stretch(T 軸圧縮 U(0.95,1.05)) | なし | moderate | −0.1〜−0.3(低) | t_tvt と sdf の整合維持+anchor 行固定が必要 | maybe(後回し) |

---

## 4. 実装計画(具体コード変更)

### 4.1 config.py — 新フラグ追加

`config.py:31`(H_GR_FILTER の後)に追加:
```python
    # --- exp044 levers (all train-only; defaults reproduce current behavior) ---
    LOSS_MODE = "current"     # {"current","sharpen","evalzone"} 切替
    LOSS_SHARP_K = 1.0        # exp(-K*target^2) の K(=current 1.0)
    LOSS_SHARP_A = 2.0        # 1+A*exp(...) の A(=current 2.0)
    LOSS_EVAL_BETA = 0.0      # eval 列の追加重み(0 で無効)

    AUG_OFFSET_MAX_BINS = 0   # offset jitter 最大ビン数(負方向のみ)。0 で無効
    AUG_GR_NOISE_SIGMA = 0.0  # h-RAW GR 注入 σ(per-well GR std に対する割合)。0 で無効
    AUG_GR_NOISE_SIGMA_T = 0.0# typewell-RAW GR 注入 σ(savgol 無し→小さく)
    AUG_GR_AFFINE = 0.0       # gain ジッタ振幅(a~U(1-d,1+d) の d)。0 で無効

    # --- 正直CV / ablation discipline ---
    USE_TYPEWELL_GROUPS_CSV = None  # 54-group CSV パス(None=現 md5 hash)
    ABLATION_FIXED_EPOCHS = None    # 値があれば EARLY_STOP 無効・固定 epoch
    SEED = 0
```

### 4.2 model.py — `do_masked_hybrid_loss` をモード切替に改修

`model.py:239-241`(呼び出し側)で `eval_mask` を渡す:
```python
            mask   = t_mask[:, None, :, None] * h_mask[:, None, None, :]
            eval_mask = batch["eval_mask"].to(device)  # (B,H)  dataset.py:327
            sdf_loss = do_masked_hybrid_loss(sdf, target, mask, eval_mask)
```
`model.py:249-257` を置換(複数モード):
```python
def do_masked_hybrid_loss(predict, target, mask, eval_mask=None):
    mse = F.mse_loss(predict, target, reduction="none")
    l1  = F.l1_loss(predict, target, reduction="none")
    base_loss = mse + 0.5 * l1

    # ガウシアン谷重みは必ず SDF target をキーに(gr_diff 禁止: エイリアスの壁)
    A = Config.LOSS_SHARP_A; K = Config.LOSS_SHARP_K
    target_weight = 1.0 + A * torch.exp(-K * torch.square(target))

    # eval-zone 列重み(LOSS_MODE=="evalzone"): 採点される未来列を加重
    if Config.LOSS_MODE == "evalzone" and eval_mask is not None and Config.LOSS_EVAL_BETA > 0:
        col_w = 1.0 + Config.LOSS_EVAL_BETA * eval_mask[:, None, None, :]  # (B,1,1,H)
        target_weight = target_weight * col_w

    loss = ((base_loss * target_weight) * mask).sum() / ((mask * target_weight).sum() + 1e-8)
    return loss
```
- `LOSS_MODE="sharpen"` は K/A をスイープ(K∈{2,4}, A∈{3,4})。`LOSS_MODE="current"` は K=1,A=2,β=0 で **現状再現**。
- **gr_diff キー化を恒久禁止**するコメントを必ず残す。
- フルフィールド SDF loss を別途ログし、過先鋭化(off-curve 痩せ)を可視化。

### 4.3 dataset.py — offset jitter(安全形)+ GR ノイズ

**(a) `resample_horizontal_by_step` に `is_train` 引数を追加し、RAW GR ノイズを savgol 前に注入**

`dataset.py:51` 署名:
```python
def resample_horizontal_by_step(h, target_step=32, offset=0, is_train=False):
```
`dataset.py:54-56` の savgol **直前**に:
```python
    h_gr_raw = h["GR"].astype(float).interpolate().bfill().ffill().fillna(85.0).values
    if is_train and Config.AUG_GR_NOISE_SIGMA > 0:
        # 相対 σ。savgol(50,2)+bin16 が白色ノイズを ~0.05x に減衰するので
        # 滑らかチャネルに効かせるには低周波(平滑化)ノイズを使う
        gr_std = np.nanstd(h_gr_raw) + 1e-6
        raw = np.random.randn(len(h_gr_raw))
        raw = savgol_filter(raw, Config.H_GR_FILTER, 2) if len(raw) > Config.H_GR_FILTER else raw
        h_gr_raw = h_gr_raw + Config.AUG_GR_NOISE_SIGMA * gr_std * raw
    if is_train and Config.AUG_GR_AFFINE > 0:
        a = 1.0 + np.random.uniform(-Config.AUG_GR_AFFINE, Config.AUG_GR_AFFINE)
        h_gr_raw = a * h_gr_raw                        # bias は InstanceNorm で消えるので gain のみ
    if len(h_gr_raw) > Config.H_GR_FILTER:
        h_gr_smooth = savgol_filter(h_gr_raw, Config.H_GR_FILTER, 2)
    else:
        h_gr_smooth = h_gr_raw.copy()
```
→ roll10/roll50/dGR(`dataset.py:60-63`)と gr_diff(`model.py:189`)が **自動的に整合**(全て h_gr_smooth 由来)。

**(b) typewell 側 GR ノイズ(savgol 無し→ ~5x 小さい σ)**

`resample_typewell_by_step`(`dataset.py:11`)署名に `is_train=False` を足し、`dataset.py:13` 直後:
```python
    t_gr = t["GR"].values.astype(np.float64)
    if is_train and Config.AUG_GR_NOISE_SIGMA_T > 0:
        t_gr = t_gr + Config.AUG_GR_NOISE_SIGMA_T * (np.nanstd(t_gr)+1e-6) * np.random.randn(len(t_gr))
```
roll10/roll50/dgr(`dataset.py:16-19`)は t_gr 由来なので整合。

**(c) offset jitter(per-sample・負方向のみ・train-only)**

`dataset.py:214-216` の呼び出しを:
```python
        if self.is_train and Config.AUG_OFFSET_MAX_BINS > 0:
            off = -int(np.random.randint(0, Config.AUG_OFFSET_MAX_BINS + 1)) * self.H_S
        else:
            off = self.offset
        t_tvt, t_feat = resample_typewell_by_step(t, target_step=0.5, is_train=self.is_train)
        h_tvt0, h_tvt1, h_feat0, h_feat1 = resample_horizontal_by_step(
            h, target_step=self.H_S, offset=off, is_train=self.is_train)
```
そして `dataset.py:307-308` の `h_ps` 再導出を **同じ `off`** で:
```python
        if "TVT_input" in h.columns and h["TVT_input"].notna().sum() > 0:
            h_ps = int(np.flatnonzero(h["TVT_input"].notna().values)[-1]) + off
        else:
            h_ps = len(h) // 2
```
- **負方向のみ**: offset>0 は h_ps を真 PS より先(test では TVT_input=NaN 領域)へ動かし eval 真値をリーク。負(=PS を既知側へ引く)のみ leak-safe。
- 振幅: `AUG_OFFSET_MAX_BINS ∈ {1,2,3}`(= −16〜−48 raw ft)。H_H=64 history 列内で before_tvt が空にならない範囲。
- **val/test は `is_train=False` → off=self.offset=0** で固定(`train.py:192`)。`anchor_t_idx=T_H-1` は不変(`dataset.py:313`)。

### 4.4 train.py — 54-group CV・固定 epoch ablation・seed

- `train.py:180` を 54-group CSV join に差替(GATE-0):
```python
    if Config.USE_TYPEWELL_GROUPS_CSV:
        gmap = pd.read_csv(Config.USE_TYPEWELL_GROUPS_CSV).set_index("well")["group"].to_dict()
        typewell_groups = [gmap[f.name.split("__")[0]] for f in well_files]
    else:
        typewell_groups = [get_typewell_hash(f, train_dir) for f in well_files]
```
- ablation 時: `Config.ABLATION_FIXED_EPOCHS` があれば `EARLY_STOP=False` + 固定 epoch、`CosineAnnealingLR(T_max=固定値)`、seed 固定(`torch.manual_seed/np.random.seed/DataLoader generator`)。

---

## 5. 実験計画

### Ablation matrix(全 train-only, 固定 12 epoch, early-stop 無効)

| cell | 内容 |
|---|---|
| A | baseline(現損失・FLIP のみ・offset=0)= EPOCHS=12 でのクリーン基準(**underfit gain を施策に誤帰属しないため必須**) |
| A' | A の再シード(seed_std= keep 閾値) |
| B | 損失: eval-zone 列重み(β スイープ {2,4})+ σ 先鋭化(K∈{2,4} は別 cell) |
| C | 拡張: offset jitter(MAX_BINS=2)+ GR ノイズ(σ_h スイープ) |
| D | B+C 併用 |

- **2 fold {0(easy),2(hard)} でスクリーニング** → seed_std を超えた survivor のみ 4 fold × 3 seed に昇格。
- 損失 cell は K/A/β を 2-3 点だけ(`model.py:254`/`config` 1 行)。GR-affine(C2)は survivor 次第。

### 追跡指標(brittle 対策)

- **PRIMARY = val_sdf_loss(平滑)**: exp043 で RMSE が ~1.6ft 振れる一方 SDF loss は ~0.02。施策の真の信号はこちら(`train.py:229` で既出力)。
- **SECONDARY = val_rmse(競技指標)**: hard-Viterbi(`train.py:127-135`)由来で脆い → **best-epoch を採らず、固定 12 epoch 最終値 or 末尾3 epoch tail-mean** を cell スコアに(epoch-oracle bias 回避)。
- **追加(low cost):** soft-decode RMSE = `softmax(-|sdf|/τ)`(τ~0.3)で期待 zero-crossing を取る平滑 tracker を `evaluate_model` に併設(submit は hard のまま、tracking 専用)。

### seeds / folds / 予算

- 1 epoch ≈ 65s(exp043)。スクリーニング 2fold×12ep×3seed ≈ 78min/cell → 全 cell ~6.5h。survivor の 4fold×12ep ≈ 52min/run。**9h 予算内に収まる**(Kaggle GPU)。

### 判定ゲート(keep の ft 閾値)

KEEP 条件(全て満たす):
1. mean(val_sdf_loss, 固定 epoch, 3 seed)が **A' の 2×seed_std を超えて改善**。
2. val_rmse(tail-mean)が **+0.2ft 超の悪化をしない**。
3. **OOF 残差相関が既存アーム(PF/UK/cloud-plane)に対し増えない**(§6, combiner invariance)。
- sub-noise の standalone gain はアンサンブル目的では無価値として **棄却して良い**。

---

## 6. ガードレール / 正直 CV

- **GATE-0(do-first): 54 typewell-group 化。** `train.py:161-171` の md5(round(GR,2)) を 54-group CSV join に置換(§4.4)。現 hash は緩く CV 楽観。全施策 delta はこの保守 split で測る。
- **GATE-1(do-first): persistence=15.9099 検算。** flat-persistence(anchor TVT 横引き)を `map_h_to_original`+同 pooling(`train.py:154-158`)に通し **15.9099 一致**を assert。ずれれば集計バグ → 全 delta 無効。
- **per-1ft pooled** = 競技忠実(`train.py:143-155` の既存経路)。well 単位でなく全点プールの total_se/total_points。
- **GATE-5: epoch 交絡の分離。** クリーン EPOCHS=12 baseline(A)を先に確立し、全 delta を A 比で報告(15.05 は 4-epoch underfit 値なので基準にしない)。
- **★GATE-4(最重要・アンサンブル目的): OOF 残差相関測定。** 各 cell の eval-zone OOF pred(`pred_resampled[ps+1:]`)を `{well}_{rowidx}` キーで CSV dump → キャッシュ済 **PF / offset-UK-K4 / cloud-plane / persistence** OOF と join し per-1ft 残差 Pearson r を算出。**r vs PF/persistence が高い(>~0.8)なら stack 寄与 ~0**(exp034/exp041 combiner invariance)。さらに **add-one-arm テスト**: この列を lin2 stack(現 8.62)に足して動くか = 真の指標。
- **taming↔diversity(exp038):** σ 先鋭化・GR ノイズは standalone CV を下げつつ UK/PF と同型化し diversity を殺しうる。GR ノイズは「唯一の識別チャネルを噪す」ので **persistence 退行リスク最大** → r が悪化したら即 drop。
- **★現実的天井の明記:** loss-only / aug-only は **underfit-closer + regularizer** であり、realistic に **15.05 → ~13(PF/persistence 帯)** まで。**11ft には到達不能**。理由 = (i) GR→TVT エイリアスの壁(exp031/036/037: GR 谷≠SDF ゼロ、GR-system realizable headroom は stack +0.06ft, exp033)、(ii) 21ch 入力に **オフセット井 X,Y 空間信号が無い**(`model.py:187-209`)。**11 への gap は本 exp の射程外=近傍井 X,Y を入れる別 exp が必要**。本 exp の価値は **脱相関アームとしての存在**に限る。

---

## 7. 推奨実行順序(コスト最小・情報最大)

1. **GATE-0 + GATE-1 + GATE-5(コードのみ, run 前)**: 54-group 化、persistence=15.9099 検算、固定 12-epoch クリーン baseline(A)を確立。これ無しの delta は信用不可。
2. **soft-decode RMSE + tail-mean ログ追加**(`evaluate_model`): brittle な val_rmse をスクリーニングで使える指標に。
3. **C: offset jitter(MAX_BINS=2, 負方向のみ)を最優先で run。** 配線済みで実装リスク最小、ユーザー案(2)の安全形。2fold スクリーニング。
4. **B: eval-zone 列重み(β スイープ)** = 損失系で最も指標整合・期待効果最大。2fold スクリーニング。
5. survivor を **4fold × 3seed** に昇格し GATE-4(OOF 残差相関 + add-one-arm)で go/no-go。
6. 余力で **GR ノイズ(C2)/ GR-affine** を追加(diversity 狙い)。σ 先鋭化(K/A)と TVT-stretch は最後。**focal / 曲線 band / T 軸 flip / 素朴平行移動は実装しない**。

**最終判断軸は CV ではなく「OOF 残差が既存アームと脱相関しているか」**。standalone は ~13ft 天井で全既存アームに劣るため、stack 寄与が無ければ本 exp は採用しない。