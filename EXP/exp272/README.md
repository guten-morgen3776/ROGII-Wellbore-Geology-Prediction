# exp272 — 公開 NB(LB 6.49)の「PF seed-branch 二峰ヘッジ」を **GPU PF** に移植して 773 井 honest CV を測る

## 施策(ユーザ依頼)

公開 NB `top-pf-config-branch-conservative-visuals.ipynb`(LB **6.49**)を、直前世代の同一エンジン NB
`rogii-dual-track-prefix-calibrated-geosteering.ipynb`(LB **~7.0**)と関数レベルで突合した結果、
**エンジンは 139/139 関数同一**で、6.49 への差分は「① PF seed-branch 二峰ヘッジ(新規テール層)/②大域 bias −0.5 撤去/
③ `lik_pf` の GR 尤度 ×1.3/④ `_gold_alpha` ×1.30/⑤ w_s 0.55→0.60/⑥射影次数 4→3」だった(②〜⑥は public 特化スカラー)。
唯一の**新機構が ①**。これを **GPU PF**(exp180/219 カーネル継承 = exp231 vendor)に移植し、**773 井 honest CV** で効くか測る。

> ユーザ: 「GPU 版の PF に適用して Kaggle 上で動かして CV を見る。GPU 版ならすぐ終わるので色々実験できるはず。実装は exp272 に。」

## 機構(公開 NB の忠実移植)

公開 NB の `run_pf_lik_ensemble_scales` 内 `branch_stats` + CELL 61(`_BH_*`)を再現:

1. 128 seed の PF について、各 seed の **評価ゾーン中央値 `level`**(=その seed が言う datum)を取る。
   → `prep_well` の `md_v/true` は eval ゾーンのみなので、`nanmedian(pk, axis=1)` が公開 NB の
     `nanmedian(pred_arr[:, eval_mask], axis=1)` に一致(別途 eval_mask 不要)。
2. seed 尤度の softmax(温度 `T=5`)で重み付け、**重み付き 1 次元 2-クラスタ最小 SSE 分割**
   (cumsum で全カット走査 = 大域最適)→ `center_low/high`, `mass_low/high`, `weighted_center`。
3. 2 中心が `sep∈[4,40]ft` かつ少数側質量 `≥0.25` のとき(=真の二峰=datum 分岐)、
   その井の評価行を **中点方向へ `shift = clip(0.60·(mid − weighted), ±2ft)`** だけ一律に寄せる。

**狙い**: 多数派 branch が誤る worst-tail 井(seed 発散 = datum 分岐 [[exp096]]/[[exp135]]/[[exp171]])の RMSE を、
cap 付きで**安く保険**する。cap で下振れ(≤2ft の二乗)を抑え、二乗損失の非対称で **多数派が >~5% 誤れば +EV**。

## 実装

| ファイル | 役割 |
|---|---|
| `pf_gpu_engine272.py` | exp231 の GPU PF エンジンを **verbatim copy** + `with_branch=True`(per-seed `seed_level`/`liks` を返す)だけ追加。カーネル本体は無改変(bit 一致性維持)。diff は 2 箇所のみ |
| `build_cv_nb.py` | Kaggle ノート生成器(exp231 build_cv_nb と同型)。pf_common(exp160)を COMP_DIR に集約して埋込 |
| `exp272_gpu_pf_hedge_cv.ipynb` | ★提出ではなく **CV 計測**ノート。GPU PF を 1 回だけ回し、ヘッジは pure-numpy で掃引 |

### 設計の勘所
- **GPU は 1 回だけ**(base 4-scale + combined)。ヘッジの 2-クラスタ分割・shift・掃引は **全部 pure-numpy** なので
  GPU 再実行なしで strength/cap/min_mass/温度を掃引できる → 「色々実験」が即座。
- 適用対象は 2 本: **base scale 8**(公開 NB の `tvt_pf` 相当)と **combined scale 5**(配備される強 PF `pf_combined_d`)。
  branch は各アーム自身の seed から計算。
- **ハーネス健全性**: flat persistence の pooled が **15.9099**(exp001 公式)と一致するかを assert(CLAUDE.md 鉄則)。
  一致 = 集計が公式 773 CV と同一の確証。
- **on-target 指標**: worst-tail 狙いなので 773 全体では薄まる。`applied` 井だけに絞った pooled RMSE も併記し、
  「機構が効く所で効いているか」を分離して見る。

## 実行方法(Kaggle)

- **アタッチ**: コンペデータ `/kaggle/input/competitions/rogii-wellbore-geology-prediction` **のみ**(外部モデル/行列不要)。
- **Accelerator = GPU**(T4/P100)。GPU 無しなら [1] で即停止。
- 出力(`/kaggle/working`): `exp272_hedge_results.csv` / `exp272_sweep.csv` / `exp272_perwell_hedge.csv` / `fig_exp272_hedge_cv.png`。
- **掃引をいじるとき**: 冒頭「パス設定」セルの `SWEEP_*` を変えて最終セルだけ再実行(GPU 部は不要)。

## 判定軸

- **pooled RMSE Δ が有意に負** → 二峰ヘッジは GPU PF でも効く(公開 NB 6.49 の一因を裏取り)。→ 次は exp265 4arm blend への統合。
- **wash/悪化** → 6.49 は他ノブ(②〜⑥)由来。ただし **on-target Δ<0 なら機構自体は機能** = 適用条件(sep/mass/cap)の
  調整余地あり。全体で効かないのは「発火する井が少ない or プールで希釈」。
- 参考: 二峰"平均"の**全振り**は [[exp121]] で NO-GO 済。本 NB は cap 付き**部分**ヘッジなので別物として再検証。

## 結果(Kaggle 実行後に記入)

> ⏳ 実行待ち。以下を埋める:
>
> | アーム | base RMSE | headline RMSE(既定値) | Δ(773) | applied 井 | on-target Δ |
> |---|---|---|---|---|---|
> | PF base s8 | | | | | |
> | PF combined s5 | | | | | |
>
> - persistence 検算: `____` (期待 15.9099)
> - strength×cap ヒートマップの最良セル: `____`
> - 結論・採否: `____`

## 注意

- これは **PF standalone の CV**。公開 NB では branch を base PF seed から計算し**最終 blend**に適用していた。
  standalone で効いても blend 段でどこに噛ませるか(PF/selector アーム直後 vs 最終 blend 後)は別途要検討。
- 773 フルで測る(部分集合は失敗テールを取りこぼし楽観化する [[feedback-subset-comparison-needs-independent-axis]])。本 NB は 773 フル固定。
