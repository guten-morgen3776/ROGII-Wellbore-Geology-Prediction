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

## 結果
(実行後に追記)
