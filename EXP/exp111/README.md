# exp111 — Neural Kriging + Gaussian Fourier Features（spectral bias 緩和の測定）

> 依頼: exp110 の Neural Kriging（NK, offset-UK の `form_f(X,Y)` 推定 ML 置換）に
> **Gaussian Fourier Features（Tancik 2020, NeurIPS）** を前置し、浅い MLP の spectral bias を緩和して
> 距離構造／高周波関係を陽な RBF カーネル特徴として学習させる。exp110 の最良構成を base に固定して
> FF を足し、**全773 honest CV（flat=15.9099 検算）で測定**。本線採用 gate は無く、数値で結着する測定実験。

## 位置づけ（exp110 からの差分）

- **exp110 の到達点**: 最良 NK ≈ **13.64**（local IDW trend + γon λ=0.3 + shared MLP + k_feat=8, 12ep）。
  UK-on-5fold（公平 baseline）= **11.16**、LOO-UK = 10.6414、flat = **15.9099**。
  NK は UK に ~2.5ft 届かず。診断: ネットは局所残差分散の **~11% しか再構成できない**
  （L1 27.6→24.6ft）。capacity 増（per_form + k_feat16 + 25ep）でも 13.69 で頭打ち。
- **仮説（本 exp）**: 頭打ちの一因が「浅い ReLU-MLP の spectral bias（低周波しか学べない）」なら、
  座標を Gaussian FF で高周波基底に持ち上げれば、距離構造（近傍幾何）をより細かく拾えて
  残差再構成率が上がる可能性がある。**Tancik 2020 が示した「FF が座標 MLP の周波数表現を改善」**を本タスクで測る。
- **重要な前提**: exp106/107/108/109 は「面側 floor=irreducible cross-well nugget」を確立済。
  FF が効くのは **capacity（表現力）が律速だった場合**のみ。律速が irreducibility なら FF は無効のはず
  —— その**どちらかを数値で切り分ける**のが本 exp の主目的。

## 実装変更点（exp110 ハーネスを再利用、nk_data は UNCHANGED）

| ファイル | 変更 |
|---|---|
| `nk_model.py` | **`FourierFeature`（Gaussian B, γ(v)=[cos2πBv, sin2πBv]）/ `FFEncoder` を追加**。`NKModel` に `ff_scope/n_freq/sigma/learnable` を追加。 |
| `nk_train.py` | CLI に `--ff_scope {raw,coords,all}` `--n_freq` `--sigma` `--learnable` を追加し、`train_full_nk`→`NKModel` / `run_cv` / `run_submit` に thread。**既定 trend=local, epochs=12（exp110 最良）**。 |
| `nk_data.py` | **変更なし**（feats=(B,k_feat*3) のレイアウトはそのまま。FF は model 内で展開）。 |
| `nk_common/nk_loss/nk_variogram/nk_predict` | exp110 から verbatim コピー（変更なし）。 |

**FF の適用範囲（`ff_scope`, E3 ablation の核）**:
入力 feats は近傍ごとに `[Δx̃, Δỹ, r̃]` を距離昇順に連結（`(B, k_feat*3)`）。
- `raw`（=E0, FF 無し）: exp110 と同一。enc_out_dim = `k_feat*3` = 24。**13.64 を再現する。**
- `coords`（**正しい使い方**）: 各近傍の **座標 2ch `(Δx̃,Δỹ)` だけ**に FF を掛け、
  **`r̃`（値/ラベルチャネル）はそのまま線形で通す**。enc_out_dim = `k_feat*(2*n_freq + 1)`
  （n_freq=8 → 8*17 = 136）。FF は「空間位置」を高周波基底へ持ち上げ、値は線形のまま。
- `all`（**wrong 対照**）: `(Δx̃,Δỹ,r̃)` 3ch 全部に FF。**`r̃`（値）まで周期化＝情報破壊**の負の対照。

> 設計根拠: FF は「入力の **座標** を高周波カーネルに写す」手法（Tancik）。`r̃` は地層残差の**値**で
> あって座標ではないため、`r̃` を cos/sin に通すのは意味を壊す。`coords` が理論的に正しく、`all` は
> 「naive に全部 FF」した時にどれだけ悪化するかを測る対照。実装で `coords` の r̃ passthrough は smoke で検証済
> （r̃=7 を入れると各 neighbor block の末尾が 7.0 のまま）。

CLI 例:
```
# E0 baseline（FF 無し, exp110 の 13.64 を再現）
python nk_train.py --mode cv --trend local --net shared --lam 0.3 --k_feat 8 --epochs 12 \
  --ff_scope raw --device mps
# E1 FF coords, σ=2, n_freq=8
python nk_train.py --mode cv --trend local --net shared --lam 0.3 --k_feat 8 --epochs 12 \
  --ff_scope coords --n_freq 8 --sigma 2.0 --device mps
```
interpreter = `EXP/exp008/.venv/bin/python`（arm64, torch 2.12 + MPS）。1 run ≈ **12分（700s）/全773 CV**（exp110 実測）。

## 実験計画（全 full-773 honest CV, flat=15.9099 検算, vs UK-on-5fold 11.16）

base 固定 = **local IDW trend / γon(λ=0.3) / shared / k_feat=8 / 12ep / seed=0**（exp110 最良）。

| ID | 内容 | 構成 | runs | 目的 |
|---|---|---|---|---|
| **E0** | baseline 再現 | `ff_scope=raw` | 1 | 13.64 を再現（ハーネス同一性の確認） |
| **E1** | **σ-sweep** | `ff_scope=coords, n_freq=8, σ∈{0.5,1,2,4,8}` | 5 | FF の主ハイパラ σ の感度。最良 σ\* を決める |
| **E2** | n_freq-sweep | `ff_scope=coords, σ=σ\*, n_freq∈{4,8,16}` | 3（8 は E1 と共有→実質+2） | 周波数本数の感度 |
| **E3** | scope ablation | `coords`(σ\*,nf\*) vs `all`(同) vs `raw`(=E0) | +1（all） | FF を値ch まで掛ける誤用の害を定量化 |
| **E4** | capacity 併用（条件付） | best FF + {k_feat=16, per_form, epochs=25} | 0〜3 | **E1 が signal を出した時のみ**。capacity と相補かを見る |
| **E5** | learnable-B | best FF + `--learnable` | 1 | 固定 B（Tancik 流）vs 学習 B の差 |

- **総 run 数**: E0(1)+E1(5)+E2(+2)+E3(+1)+E5(1) = **10 runs ≈ 2.0h**（E4 条件付で +0〜0.6h）。
  → **完全にローカル MPS で賄える**。Kaggle へ上げるのは「ある構成が baseline を seed ノイズ超で
  下回りかつ UK へ近づいた」場合のみ（下記 go 基準）。
- **seed ノイズの規模**: exp110 は seed=1 本で測定。FF の差を判定するには **同一 fold 分割での 1-seed 比較**で
  まず傾向を見て、**signal 候補が出たら seed∈{0,1,2} の 3-seed 平均**で seed ノイズ（経験上 ±0.1〜0.2ft 規模）と
  分離する（E0 と best-FF を 3-seed で再測）。

## 進め方（測定→結着、blocking gate 無し）

1. **E0 を流して 13.64±ノイズ を再現**（FF を切ると exp110 と完全一致するはずの sanity）。flat=15.9099 を毎回確認。
2. **E1 σ-sweep を流す**（coords, n_freq=8）。σ vs pooled RMSE の曲線を描く（σ-sensitivity png）。
3. E1 に **signal（E0 比で明確改善）があるか**で分岐:
   - **signal あり** → E2/E3/E4/E5 で最良を詰め、best-FF と E0 を **3-seed 平均**で確定。go 基準を満たせば Kaggle へ。
   - **signal なし（13.6 前後で頭打ち）** → E2/E3 を最小限（傾向確認）回して**「capacity でなく irreducibility が律速」を確証**し、
     E4/E5 はスキップして結着（exp106/109 系の面側 floor を NK 内部でも再確認）。
4. 学習曲線（L1/L2 の推移）を E0 vs best-FF で比較し、**FF が L1 をどこまで下げたか**（=残差再構成率）を測る。
   exp110 の決定的診断「L1 27.6→24.6（~11%）」が FF でどう動くかが本質。

## go/採否基準（数値で結着、ブロッキングなし）

- **Kaggle へ上げる価値あり** ⇔ いずれかの FF 構成が
  **(a) baseline 13.64 を seed ノイズ（±0.2ft 規模）を明確に超えるマージンで下回り**、かつ
  **(b) UK-on-5fold 11.16 方向へ動く（13.6 → ~12 台以下へ近づく）**。
- 上記を満たさなければ **🔴 本線非採用**（FF は spectral bias を緩和しても、律速は exp106 の
  irreducible cross-well 面ズレであり capacity ではなかった、と結論）。
- 単に 13.5 前後の誤差規模の改善は **採用しない**（seed ノイズと区別不能・LB 非転移リスク=過去 exp の罠）。

## 成果物

- `EXP/exp111/README.md`（本ファイル）+ `docs/all_exps.md` に1行要約。
- `nk_model.py`（FourierFeature/FFEncoder 追加）/ `nk_train.py`（FF フラグ）。
- **png（japanize-matplotlib）**:
  - `ff_sigma_sensitivity.png` … σ-sweep（E1）+ n_freq-sweep（E2）の pooled RMSE 曲線（E0/UK11.16/flat 基準線つき）。
  - `learning_curves.png` … E0 vs best-FF の L1/L2 epoch 推移（残差再構成率の比較）。
  - `viz_predictions.png` / `viz_scatter.png` … best-FF 構成で exp110 `viz_predictions.py` 流儀を再利用（勝った構成のみ）。
- 実行ログ `*.log`（各 run の pooled RMSE と flat checksum）。

## 結果（2026-06-23, 全773 honest CV, MPS, 各 run flat=15.9099 一致）

| ID | 構成 | pooled RMSE | vs E0 |
|---|---|---|---|
| **E0** | raw（FF無し＝exp110最良） | **13.6434** | — （exp110 13.6427 を再現 ✓）|
| E1 | coords nf8 σ=0.5 | 14.1409 | +0.50 |
| E1 | coords nf8 **σ=1**（σ最良） | 14.0862 | +0.44 |
| E1 | coords nf8 σ=2 | 14.1603 | +0.52 |
| E1 | coords nf8 σ=4 | 14.2263 | +0.58 |
| E1 | coords nf8 σ=8 | 14.5982 | +0.95 |
| E2 | coords nf4 σ1 | 14.2664 | +0.62 |
| E2 | coords **nf16 σ1**（best-FF） | **14.0187** | +0.38 |
| E5 | coords nf16 σ1 **learnable-B** | 14.0171 | +0.37 |
| E3 | **all**（=提案 in_dim=3, 誤用対照） nf16 σ1 | 14.5770 | +0.93 |

ベースライン: UK-on-5fold **11.16** / LOO-UK 10.6414 / flat 15.9099。図 → [ff_sigma_sensitivity.png](ff_sigma_sensitivity.png)。

## 結論（🔴 NO-GO — FF は spectral bias を緩和しても効かない・むしろ悪化）

- **E0 raw = 13.6434 が exp110 を完全再現**（FF off でハーネス同一性を確認）。
- **FF はどの σ/n_freq/fixed-learnable でも raw(13.64) を超えられず、一律に悪化**（best-FF 14.02 = +0.38）。
  - **σ が大きい（高周波）ほど単調悪化**（σ8 で +0.95）。
  - **`all`（提案の literal `in_dim=3`, r̃ も周期符号化）が最悪（14.58）** = 値チャネルを FF に通すのは
    監査の予測どおり有害。`coords`（座標のみ FF）の方が一貫してマシだがそれでも raw 未満。
  - learnable-B も改善なし（14.02）。
- **go 基準（baseline を seed ノイズ超で下回り UK へ近づく）を満たさず → 本線非採用。**

**機序（本 exp の主目的＝切り分けの結着）**: FF は **高周波関数の学習**を助ける手法だが、本タスクの
予測可能な残差は exp106 のとおり **along-well 99.7% 平滑（低周波）**。座標を高周波基底に持ち上げると、
raw座標が持っていた「近いほど重い」滑らかな単調プライアが壊れ、平滑ターゲットの学習をむしろ阻害する
（σ↑で悪化が単調なのが決定的証拠）。→ **頭打ちの律速は『浅い MLP の spectral bias（表現力）』ではなく
『irreducible cross-well 面ズレ（情報）』**であることが確定。exp106/107/108/109 の面側 floor を NK 内部でも再確認。

副産物の確認: 監査が指摘した「提案の in_dim=3 は値チャネル r̃ を周期化して有害」を実測で裏付け（all=14.58 最悪）。
