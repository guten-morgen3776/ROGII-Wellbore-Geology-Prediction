# exp014 — pf_ancc を exp011 の PF アンサンブルに差し替え＋per-point seed_std を信頼度特徴に追加

> ベース: [exp013](../exp013/)(exp007 特徴量・**学習は CatBoost 1 本**)。
> 特徴量の **PF 部分だけ**を exp011 の PF に差し替え、信頼度特徴 `pf_seed_std` を1列追加した。
> 学習(cb×1)・後処理・推論・その他特徴は exp013 のまま。

## 動機(なぜ差し替えるか)
exp013(=exp007)の `pf_ancc` 特徴は**内蔵 numba の単発 PF**(`run_pf_ancc`/`_pf_ancc`, N=600・単一シード)で
作っていた。これは [exp011/predict_min.py](../exp011/predict_min.py) の PF と**同じアルゴリズム族**だが、exp011 の方が
3点で洗練されている(精読結果):
1. **128シードの尤度加重アンサンブル**(分散低減＋GR適合seedの選別) ← 内蔵は単発
2. **初期分散 2.0**(PS での急 TVT シフトに強い) ← 内蔵は 0.3
3. **GR欠損を補間して毎ステップ尤度適用** ← 内蔵は NaN ステップをスキップ

→ より上質な点推定に置き換え、かつ**128シード時にしか得られない per-point seed_std(シード間不一致)**を
新規の信頼度特徴として CatBoost に渡す。

## 何を変えたか([build_nb.py](build_nb.py) が exp013 NB に機械適用)
| 箇所 | exp013 | exp014 |
|---|---|---|
| 定数(§cell4) | — | `PF_ENS_N=500, PF_ENS_SEEDS=64, PF_ENS_SCALE=5.0, PF_ENS_IS=2.0` を追加 |
| PF 関数 | `run_pf_ancc`(内蔵単発) | `run_pf_ancc_ens`(exp011移植・尤度加重アンサンブル)を追加。`_pf_sim`=exp011の1シード分 |
| `build_well` の PF 呼び出し | `pf_a,std_a = run_pf_ancc(hw, tw_tvt, tw_gr)` | `pf_a,std_a,seed_std_a = run_pf_ancc_ens(hw, tw['TVT'].to_numpy(f8), tw['GR'].to_numpy(f8))` |
| `pf_use` / `std_use` | 単発PFの平均/事後std | **アンサンブル**の尤度加重平均/事後std |
| feats 辞書 | — | `'pf_seed_std': seed_std_use` を**1列追加**(per-point seed_std) |
| `run_pf_z` / その他特徴 | — | **不変**(pf_z は exp011 に対応物が無いので維持) |
| CFG.artifacts_path | exp013 | exp014(どちらも存在しないパス=強制 retrain) |

- `pf_seed_std` は `features = [c for c in cols if c not in {well,id,target}]` により自動で CB 入力に入る。
- `run_pf_ancc`/`_pf_ancc`(内蔵単発)の定義は残してあるが**未使用**(無害)。`pf_z` 系は据え置き。
- float64 typewell を渡すのが要点(下記§忠実性)。

## 実装の忠実性(ローカル検証済, exp008 venv)
新 PF は exp011 の `run_particle_filter`/`run_pf_lik_ensemble` を**忠実移植**(不変量を1回だけ算出する
リファクタ＋per-point事後std・seed_std の算出を追加)。コア動力学・尤度・リサンプルのパラメータは
**完全一致**(`MOM=0.998, VN=0.002, PN=0.005, RP=0.1, RR=0.001, RESAMP=0.5, clip ±100`)。

- **exp011 とビット一致**: 同じ seeds/scale で `run_pf_ancc_ens` の平均は exp011 `run_pf_lik_ensemble` と
  **max|Δ|=4.9e-4(=float32出力丸め)** で一致(4井で確認)。RNG は `np.random.default_rng(seed)` で**決定的・スレッド安全・再現可能**。
- **float64 typewell が必須**: `build_well` の `tw_tvt/tw_gr` は float32。これを渡すと、リサンプル発火閾値
  `n_eff<0.5N` がわずかな丸めで反転し、混沌的な井で **max|Δ|=35ft** までズレた。`tw['...'].to_numpy(np.float64)` を
  渡して exp011 と一致させた。
- **smoke/integration**: 1井で shape/有限性/`seed_std≥0`/決定性/型井レンジ内/PS起点で persistence 近傍 を確認
  ([pf_ens.py](pf_ens.py) の `__main__`)。cell4 の全 numba 定義と共存して `run_pf_ancc_ens` が動くことも確認。
  参考 RMSE(1井, s8): pf_ens 3.98 vs persistence 7.45。seed_std は井ごとに変動(例 0.25 vs 2.15)=信頼度信号として機能。

## 実行時間(ローカル実測, 単一コア; Kaggleはthread並列でさらに短縮)
- s32 ≈ 3.2s/井 → 773井で **~42分**。s64 ≈ **~84分**。s128 ≈ **~167分**。いずれも Kaggle 9h 制限内。
- 既定は **s64**(点推定は exp011 とほぼ同等、seed_std を64標本で安定推定、時間も余裕)。
  **`PF_ENS_SEEDS` 1箇所**で調整: 32=高速スクリーニング / 64=均衡(既定) / 128=exp011完全一致。
- 点推定はシード数にほぼ非依存(既知: 160井で s32=9.51 vs s128=9.45)。seed_std の質はシード数が多いほど良い。

## 使い方 / 見るべき CV
1. exp007 と同じ Kaggle コンペデータを入力に設定し、ノートを上から Run。
2. §cell4 で各井 `run_pf_ancc_ens`(s64)→ pf_ancc/pf_seed_std を含む特徴を構築 → cb×1 学習 → 後処理 → `submission.csv`。
3. ログ共有 → **フル773 honest CV** を読む。自己検査: flat persistence pooled が **15.9099**([exp001](../exp001/))に一致するか。

## 期待と注意([[rogii-exp012-pf-gate-blend]] の知見)
- **判断はフル773で**。PF系は部分集合(160)で **−1.6ft 楽観化**する(9.45→11.08)。採否は773のみ。
- 正しい A/B 基準は **exp013 単一cb(PF=内蔵単発)** との差。cloud-plane 9.98(6モデル+blend)と直接比べない
  (PF特徴効果と失ったアンサンブル多様性を混同するため)。
- 期待値は控えめ: PF は exp007 で既に約20列の特徴＋後処理ブレンドとして消費済み。今回の上積みは
  「単発→アンサンブルの質向上」＋「seed_std という**新情報**」。後者(per-point信頼度)が効くかは**未測定の本命**。
  exp012 では per-well seed_std ゲートは上乗せ≈0 だったが、**per-point を CB 特徴として渡すのは別物で未検証**。
- 型井リーク(773→型井グループCVで +0.29ft)に注意。well-OOF が改善しても型井グループOOFで符号反転しないかを併監視推奨。

## ファイル
| file | 役割 |
|---|---|
| [9-251-...-pf-ens.ipynb](9-251-rogii-wellbore-geology-prediction-pf-ens.ipynb) | 本番。exp013 から PF 差し替え＋pf_seed_std 追加 |
| [pf_ens.py](pf_ens.py) | 移植 PF(`_pf_sim`/`run_pf_ancc_ens`)＋smoke test。NB に埋め込む実体 |
| [build_nb.py](build_nb.py) | exp013 NB に4編集を機械適用して本番 NB を生成(`python3 build_nb.py` で再生成) |
