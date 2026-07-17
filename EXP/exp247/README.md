# exp247 — yiyu の full249 + UPF-level (259特徴) をローカル移植 → CV → 推定LB

> ユーザ依頼: `yiyu_/full249_upflevel`(= full249 の 249特徴 + 10個の UPF-level サイドカー特徴 =
> 259特徴 LightGBM 5fold)を **ローカルで動かせるように移植** → **CV** と **推定LB** を出す。
> full249_upflevel は yiyu §2.4/§2.6 の `full249 + UPF-level features`(CV 7.574874, +10 PF-level特徴)。

## 対象アセット(共有物 `yiyu_/full249_upflevel/`)

- `models/fold{1..5}.txt` … 259特徴で学習済みの LightGBM booster(drift回帰, `TVT=last_tvt+mean(5fold drift)`)
- `cache/upf_level_cached_gap6_features.parquet` … **10個の UPF-level サイドカー特徴**(3,783,989行)
- `code/train_full249_upf_level5fold_save.py` … 学習再現ラッパ(参考)
- `feature_columns.json`(259) / `base_feature_columns.json`(249) / `upf_features.json`(10) / `oof.npy`(共有OOF)
- `summary_5fold.csv`(OOF CV **7.574492**) / `manifest.json`

## 移植の要点 — **base249 は exp242 の再現行列を再利用**

full249_upflevel = **full249(249特徴) + UPF-level(10特徴)** の単純連結。
[exp242](../exp242/README.md) で full249 の 249特徴を **bit-faithful に移植済**(OOF 7.876978, Δ−0.000004)。
その `EXP/exp242/artifacts/full/Xy.parquet` を base として再利用し、共有された UPF サイドカーキャッシュを
連結するだけで足りる。**新規に重いPF/特徴生成をやり直す必要なし**(UPFサイドカーは実測値がキャッシュ済)。

学習スクリプト `train_full249_upf_level5fold_save.py` は sidecar を
`pd.concat([df.reset_index(drop=True), side.reset_index(drop=True)], axis=1)` で **行順そのまま位置連結**する。
base249(exp242 Xy)と sidecar は共に yiyu の `full_train19_cache` と同一 build 順(sorted glob)なので
位置連結が正しい。UPFサイドカーは10列すべて float32、行数 3,783,989 = base 完全一致。

`feature_columns.json`(259) = `base_feature_columns.json`(249) + `upf_features.json`(10) を検証済。
出荷 booster の `feature_name()` も 259 = feature_columns.json と **EXACT 一致**。

## 手順

```bash
VENV=EXP/exp008/.venv/bin/python   # arm64 py3.11, lgb 4.6.0
$VENV EXP/exp247/run_cv.py     # base249(exp242)+UPF10 連結 → 同一GroupKFold(5) OOF 再現
$VENV EXP/exp247/plot247.py    # CV分解 + full249比較 + 推定LB図
```

## 結果 — ★CV 完全再現(bit-faithful)

同一 GroupKFold(5) + 出荷5モデルで OOF を再現:

| fold | rmse(実測) | 参照 summary_5fold.csv | level | swing |
|---:|---:|---:|---:|---:|
| 1 | 6.943736 | 6.943730 | 4.9117 | 4.9082 |
| 2 | 7.817381 | 7.817381 | 5.7234 | 5.3249 |
| 3 | 6.975357 | 6.975357 | 4.9387 | 4.9260 |
| 4 | 7.946997 | 7.946942 | 5.4569 | 5.7773 |
| 5 | 8.107891 | 8.107890 | 6.2702 | 5.1403 |
| **OOF** | **7.574503** | **7.574492** | **5.4837** | **5.2251** |

- **Δrmse(vs summary) = +0.000011**。per-fold も 4-5桁一致。
- **共有 oof.npy との行単位照合**: mean|Δ|=5.9e-5, rmse(vs ref oof)=0.0032(max|Δ|=0.89 は
  少数行で exp242 base の float32 演算差が LGB リーフ分岐を跨いだもの。exp242 の Δtarget max0.00059ft と同源、
  pooled への寄与は無視可能)。
- → **移植は正しい**。full249_upflevel(259特徴)をローカルで bit-faithful に扱える。

### UPF-level 追加の効果(vs full249)

| | RMSE | level | swing |
|---|---:|---:|---:|
| full249 (exp242) | 7.877 | 5.834 | 5.293 |
| **full249+UPF (exp247)** | **7.5745** | **5.484** | **5.225** |
| Δ | **−0.302** | **−0.350** | **−0.068** |

★ **UPF-level +10特徴で −0.302ft**。改善はほぼ全て **level**(−0.350)。UPFサイドカーは
複数PFシード経路を level/衝突エビデンス(mode spread/entropy/near-tie)に圧縮したもので、
形状(swing)でなく **井別 level offset を削る**方向に効く(yiyu §「UPF/PF-Level のテーブルサイドカー化」と一致)。

## 推定 public LB ≈ **6.8–6.9**(中心 ~6.85) — 🔴後述の通り実測 7.474 で外れ(下の「★追記」参照)

full249_upflevel 単体は我々未提出。full249系の**実測LBアンカー**(yiyu §2.4/§2.5/§2.8)から3法で推定:

| アンカー(CV → 実測LB) | | |
|---|---|---|
| full249 raw drift 7.877 → **7.093** / full249+Udeg4 7.808 → 7.044 / baseline_d_v1 7.911 → 7.011 | | |
| scheme2(UPF-level gate)7.571 → **6.858** / full249_into6903 7.497 → 6.860 | | |

| 推定法 | 推定LB |
|---|---:|
| 線形fit(上記5点, CV→LB) | **6.89** |
| 加法(full249 favorable gap −0.784) | 6.79 |
| 乗法(full249 LB 7.093 × CV比 7.574/7.877) | 6.82 |
| **最良アナログ**: scheme2(CV 7.571≒本アーム, かつ UPF-level を土台) → 実測 **6.858** | ≈6.86 |

→ **推定 public LB ≈ 6.8–6.9、中心 ~6.85**。CVがほぼ同じで UPF-level を直接使う scheme2 が実測 6.858 なので
**≈6.86 が最も確度が高い**。図 [exp247_cv_lb.png](exp247_cv_lb.png)。

⚠ **留意**: これは推定であり実測LBではない。(1)LB−CV の favorable gap(−0.78)は full249 系が
public 52井(exp236)で level 有利なため。(2)exp242 §4 の通り surface/dense imputer が全井を使う軽微リークで
CV 7.574 は真 private よりやや楽観の恐れ。**private 期待は CV 7.5745**(full249 単体 7.877 より −0.30 強い)。

## 結論

1. **移植は完全成功** — OOF 7.574503(Δ+0.000011)で bit-faithful 再現。exp242 の base249 Xy を再利用し
   UPFサイドカーを位置連結するだけ。`oof_full249_upflevel.npz` で以降ローカルで自由に扱える。
2. **full249_upflevel は full249 の上位互換単体** — CV 7.5745(full249 7.877 より −0.30)。改善は level 主体。
   我々の最良単体 cb(exp218 8.255)/ full249(7.877)より強い単一テーブルモデル。
3. **推定 public LB ≈ 6.85**(6.8–6.9)。full249系の LB アンカーと整合。ただし単体では未提出。
4. **次手(推奨・別exp)**: full249_upflevel を [exp243](../exp243/README.md)/exp234 の Gram blend に
   **full249 の差替 or 6番目アーム**として投入し、honest CV / 推定LB の上積みを測る。UPF は level を削るので
   level 律速の blend に効きうるが、full249 と ρ0.976(§2.9)なので脱相関度は低い点に注意
   (=大幅な blend uplift は期待薄、level アンカーの微改善が本命)。

## ★追記(2026-07-16): LB 非転移が判明 → 機序を解剖

**実測 public LB = 7.474**(推定 6.85 を大きく外し、full249 raw の LB 7.093 より **+0.38 悪化**)。
CV は −0.30 改善したのに LB は悪化 = **UPF-level は転移しない**。ユーザ仮説「一部の井を大きく改善するが
それ以外で悪化するシグナルがあるはず」を [investigate_transfer.py](investigate_transfer.py) で検証 → **完全に的中**。

### 解剖1: UPF の level 補正は「重テール井だけに効き、良い井では害」

full249 の井別 level 誤差の**四分位別**に UPF の効果を測ると、単調に符号が変わる:

| full249 level | 井数 | full249中央\|lvl\| | full249 | → upf | Δ | 悪化井% |
|---|---:|---:|---:|---:|---:|---:|
| **Q1(良)** | 194 | 0.56ft | 3.706 | **3.843** | **+0.137** | 49% |
| Q2 | 193 | 1.86ft | 4.448 | 4.535 | +0.087 | 35% |
| Q3 | 193 | 3.72ft | 6.153 | 6.185 | +0.032 | 36% |
| **Q4(悪)** | 193 | 7.76ft | 13.282 | **12.472** | **−0.810** | 36% |

★ **CV の −0.30 改善は Q4(level が壊滅的にズレた重テール井)だけから来る**。改善 top10 は
4c2208f5(level−22.8ft, RMSE 24.7→12.9)のような巨大 level 誤差井。**level が既に良い Q1-Q3 では UPF は
純粋に害**(level良75%井のみで full249 4.882 → upf 4.961, **Δ+0.078**)。

### 解剖2: UPF の level 移動は分散追加のギャンブル(期待値は正だが当たり外れ大)

- `corr(upf_move, needed) = 0.369`(needed = target−full249 の必要補正)。UPF は必要補正と弱くしか整合しない。
- UPF move の大きさ |mean| **1.19ft** ≪ needed |mean| **3.95ft** = 大きく**undershoot**。
- move が needed と**同符号の井は 63%**(=37% は逆方向に動かす)。
- → UPF は「巨大 level 誤差井では部分的にでも正しく動けば大勝ち、良い井では小さな誤爆で確実に負け」。
  これは **[[feedback-thin-tail-is-variance-not-zero-expectation]]** そのもの: CV(773平均)では勝つが、
  分散を増やすので favorable な部分集合では負ける。

### ⚠ 解剖1/3 への訂正(exp248 で判明, 2026-07-16)

**下記「解剖1/解剖3」の代理(full249 自身の level 誤差で easy 井を定義)は選択バイアスを持つ**
([exp248 fair_difficulty.py](../exp248/fair_difficulty.py))。full249 がたまたま当てた井を選ぶので
full249 が最強に見えるのは半ばトートロジー(full249-best52 での full249 level 誤差 = **0.163ft** = 再現不能)。
**fair な難易度(独立arm consensus / モデルフリー |真drift|)で測り直すと UPF は易井で full249 と概ね互角**
(easy52: −0.14 / +0.13)であり、「UPF は良い井を壊す」は**過大主張**だった。
**実測 LB 7.474(非転移)は事実だが、その機序の説明は要修正**。正しくは
[[exp236-public-lb-is-predictable-fixed-52-wells]] の **arm 別 favorable gap**(public 52 は特定性格の固定集合で、
PF族 −1.2〜−2.4 有利 / UK・geo 族 +1.0 不利)で見るべき。以下は当時の記述として残す。

### 解剖3: ★public 52井は full249-favorable = UPF が害する側 → LB 悪化を定量再現

public LB は固定52井([[exp236-public-lb-is-predictable-fixed-52-wells]])。full249 は **LB 7.093 ≪ CV 7.877
(favorable gap −0.78)** = **public 52 は full249 の level が既に良い井**。その代理として **full249-best-level 52井**
での UPF 効果を測ると:

| public 52 代理 | full249 | → upf | Δ |
|---|---:|---:|---:|
| **best-level 52井** | 2.985 | **3.309** | **+0.324** |
| best-level 100井 | 3.480 | 3.669 | +0.189 |
| best-level 200井 | 3.688 | 3.863 | +0.175 |

★ **best-level 52井の代理 Δ+0.324 が、実測 LB 悪化 +0.381(7.093→7.474)とほぼ一致**(符号・桁とも)。
逆に worst-level 52井(private 重テール)では UPF は **−1.58** 改善。**UPF-level は private の重テールを削り、
public(=full249-good)を悪化させる**という機序が定量的に確定した。

図 [exp247_transfer.png](exp247_transfer.png)(井別Δ分布 / move vs needed / 四分位効果 / LB代理)。

### 追記結論

1. **UPF-level は LB 非転移(実測 7.474, full249 raw 7.093 より +0.38 悪化)**。CV −0.30 は Q4 重テール井由来の
   **level 分散追加ギャンブル**で、favorable な public 52井(=full249-good-level)では純害。
2. **私の当初の推定 LB 6.85 は誤り**。full249系アンカー転移で外した理由 = full249_upflevel は full249 と
   ρ0.976 で「予測は近い」が、**近い中の差分(level move)がちょうど public 井を悪化させる方向**だった。
   CV→LB 転移は「予測相関が高い」だけでは担保されず、**差分の符号が favorable 部分集合でどちらに効くか**が律速。
3. **blend への含意**: UPF-level を [[exp243-full249-into-exp234-blend]] に足すのは危険。level 分散を増やすので
   public を悪化させうる。**full249(UPF無し)の方が blend アンカーとして安全**。level を攻めるなら
   「全井一様に効く」補正が要る(UPF のような重テール特化は private CV だけ良く見える罠)。
   [[exp144-kitchen-sink-u2net-860]](CV8.60→LB11.67 破滅井)と同型の教訓。

## 生成物

| ファイル | 内容 |
|---|---|
| `run_cv.py` | base249(exp242)+UPF10 位置連結 → 同一分割 OOF 再現 + 2系統検算 |
| `plot247.py` | CV分解 + full249比較 + 推定LB図(当初) |
| `investigate_transfer.py` | ★LB非転移の per-well 解剖(四分位効果 / move vs needed / LB代理) |
| `artifacts/oof_full249_upflevel.npz` | full249_upflevel OOF(well/id/target/oof) |
| `artifacts/cv_summary.csv` | per-fold + OOF の rmse/level/swing |
| `artifacts/transfer_perwell.csv` | 井別 rmse/level/swing + UPF特徴集計 + Δ |
| `exp247_cv_lb.png` | fold別RMSE / UPF効果 / 推定LBアンカー(当初) |
| `exp247_transfer.png` | ★LB非転移の機序 4図 |
