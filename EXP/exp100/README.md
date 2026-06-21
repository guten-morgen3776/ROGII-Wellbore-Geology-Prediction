# exp100 — dipをMLで補正する逐次PF(ユーザ指定)

## 指示(ユーザ)
> PFは毎stepで粒子を撒き、その尤度からtypewellに揃うようにdipを補正している。
> そこに、**近傍井幾何などの特徴量＋粒子を撒いた時の分布／確率分布／生の尤度**を特徴量として、
> **dipを補正するML**を作る。

= GRの尤度による dip補正 を、**ML(HGB)による dip補正** に置き換える(MLはループ内・逐次)。
exp099(readout=非再帰, Stage B=固定測定)の不完全さを解消した、**本来の意図そのもの**の実装。

## 設計
各 eval step i(再帰):
1. 運動モデルで粒子を撒く(dip外挿): `rate = MOM·rate + noise`、暫定伝播 `pos_t = pos + rate·dm`。
2. 暫定位置で **生の尤度** `lk_j = exp(-0.5((GR−g(tvt_t_j))/gs)²)` を計算。
3. 特徴を作る:
   - **近傍幾何**: exp075 の50特徴(`e70_geom_drift/nbr/dense/slp/beam/tda...`)
   - **粒子分布**: `rate_mean/rate_std`(dip分布), `drift`, `particle_std`, `seed_spread`
   - **確率分布(重み)**: `neff`(ESS), `w_entropy`
   - **生の尤度**: `loglik`, `lk_max`, `gr_shift`(尤度がdipを動かしたい量), `gr_resid`, `gr_sens`
4. **ML が dip補正 Δdip を出力** → `rate ← rate + Δdip` → 補正dipで再伝播。
5. (任意で)GR再重み+resampleで粒子群を絞る → pred = 重み付き平均TVT。逐次。

**教師**: `target_dip = 真の局所dip − rate_mean`(真局所dip = Δtrue_pos/Δmd, pos=TVT+Z)。
= 「いまの暫定dipを、真のdipにするための補正量」。因果的に分かる特徴のみ使用。

**学習(circularity対策)**: Round0 = GR-PF軌道(Δdip=0)に沿って(特徴,target_dip)を記録→HGBをwell単位
GroupKFoldで学習(OOF)。GR再重みを保つ版は軌道がGR-PFに近く露出バイアス小。GRオフ版はDAgger追加余地。
実行時は各井で**その井を除いたfoldモデル**を使い honest standalone RMSE を測る。

## 構成
- `pf_lib.py` … 特徴計算＋再帰フィルタ(学習/実行で完全一致)。`run_filter(corrector=None)`=Round0記録 / `=fn`=実行。
- `extract_round0.py` … GR-PF軌道で (live特徴+target_dip) を773井記録 → `round0_feats.parquet`。
- `train_and_run.py` … exp075幾何と結合→HGB GroupKFold→学習済dip補正器でフィルタ実行(GRオン/オフ)→standalone RMSE+図。

実行: `pyenv 3.13.0`。比較基準: flat 15.91 / 正準GR-PF 11.31 / exp075 HGB 10.41。
決定的問い: **MLでdip補正したPFは standalone で GR-PF(11.31)や exp075(10.41)を超えるか**。

## 結果(773 honest, 打ち切り)

### ★決定的: dip補正は「弱くしか予測できない」(実装に依らない)
GR-PF軌道で抽出した特徴(近傍幾何50＋粒子分布/確率分布/生尤度12)→ `target_dip` を HGB well-GroupKFold:
```
[dip補正OOF] R²(target_dip) = 0.0927,  corr = 0.306   (全773 honest)
target_dip: std=0.038 ft/ft, |>0.05|=2.4%  (補正すべきdipは微小・ほぼ0中心)
```
= geometry＋粒子分布/尤度から **dip補正の約9%しか説明できず、91%はノイズ**。ユーザ仮説「粒子分布/尤度で
dip補正を賢くする」は**ゼロではないが信号が極めて薄い**(exp097のdip残差≈ノイズ, exp099のGR尤度診断null と整合)。

### 再帰適用は発散(15本スモーク)
学習済みdip補正器をループ内で逐次適用: **GRオン 453.3 / GRオフ 453.9 ft**(flat12.7/GR-PF10.7に対し大破綻)。
原因: (a)dipは積分される量で微小誤差が累積、(b)運動慣性 **MOM=0.998** のため毎step足す補正が
**定常で 1/(1−MOM)=500倍に増幅**(系統誤差−0.002→rate−1.0ft/ft暴走)。α(補正強度)スイープで緩和を試みたが—

### 全773 再帰αスイープは計算非現実的で打ち切り
in-loop MLは**再帰ゆえバッチ不可**で `model.predict` を**全step×全設定=約2270万回**単一行呼び出し→
8コア全開でも**1掃引2.5時間で未完**。exp075(表モデル)が同特徴を**1回バッチ**で済むのと対照的。
ユーザ承認のもと打ち切り(`learned_dip_well.csv`は15本スモーク残骸)。

## 結論(exp100=PF/dip補正路線の結着)
1. **dip補正は学習可能だが信号9%・ノイズ91%**(R²0.093)。これ単独で「賢い補正」の見込みを否定。
2. **再帰適用は構造的に発散**(微分の積分＋慣性500倍増幅)。in-loop MLは**計算的にも非現実的**(2.5h未完)。
3. ★**概念的決定打**: exp075は**同じ幾何特徴**を安定・バッチで使い既に**10.41**を出す。dip(微分)を弱信号で
   再帰補正する版が、その安定・直接版を超えることは構造上ない([[exp098-hgb-motion-pf-gr-hurts-good-prior]]
   のHGB-as-motion 10.4天井・再帰/GRは害、と整合)。
4. → **PF/dip補正/in-loop ML は全て打ち切り**。本命はHGB系: exp094 projection **8.18** / exp093 blend **8.26**。

## ファイル
`pf_lib.py`(特徴+再帰フィルタ核)/`extract_round0.py`/`train_and_run.py`(αスイープ, 打切り)/`make_fig.py`、
`round0_feats.parquet`、`fig_dip_ml.png`。
[[exp099-pf-gr-correction-to-ml-no-standalone-gain]]/[[exp098-hgb-motion-pf-gr-hurts-good-prior]]/
[[exp097-pf-divergence-is-wide-prior-not-gr-multimodality]] の結着。
