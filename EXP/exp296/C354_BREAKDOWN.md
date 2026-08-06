# C354(`FG2_NUPF_A2_M2`)の内訳 — 354特徴の完全分解

> 出所: `yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/`
> 特徴リストは全て同梱 json から復元(`full249_source/feature_columns.json` 249 /
> `upf_fg2_deploy/{fg2,upf}_features.json` 26+10 / `a2_deploy/a2_features.json` 49 /
> `d_deploy/m2_features.json` 20)。**249+26+10+49+20 = 354 を検算済み**。
> 解析: [analyze_c354.py](analyze_c354.py)

**単体 773CV 6.9715**(fold別 7.28 / 6.62 / 6.25 / 7.18 / 7.46)。
学習は素の LightGBM 1本 — `lr 0.02 / num_leaves 127 / min_child_samples 80 / subsample .8 /
colsample_bytree .6 / reg_alpha 1.0 / reg_lambda 10.0 / max_bin 256 / seed 43+fold /
n_estimators 8000 + early_stopping 200`。**anchor ブレンドを持たない直接回帰**(他アームの経路は特徴として入る)。

---

## 1. 5ブロック構成 と 我々の ModelB441 との重複

| # | ブロック | 列数 | 由来 | **ModelB441 に同名列** |
|---|---|---:|---|---:|
| 1 | **full249** | 249 | 彼らの正準特徴セット | **249 / 249 = 100%** ✅ |
| 2 | **FG2** | 26 | 層序マーカー整合(typewell TopMarker × 地層面) | **0 / 26 = 0%** ❌ |
| 3 | **UPF10** | 10 | 4ファミリ構造ハイブリッド PF | **10 / 10 = 100%** ✅([exp289](../exp289/README.md) で移植) |
| 4 | **A2** | 49 | 4経路(full249/warp/hmm/**stride**)の nested path 合意 | **0 / 49 = 0%** ❌ |
| 5 | **M2** | 20 | 彼らの M2 アーム由来 path/cross | **0 / 20 = 0%** ❌(※後述) |
| | **合計** | **354** | | **259 / 354 = 73%** |

★**差分は 95列**(FG2 26 + A2 49 + M2 20 = 95)。C354 の **73%(259列)は我々が既に持っている**列で、
**新規性は残り 27%(95列)に集中している**。

★★**そして C354 は CNN-SDF / GSN 由来の列を 1列も持たない**。
我々の ModelB441 は `sdf_*` 39列 + `sg_*` 118列を含む。これが
ρ(C354, CNN-SDF アーム) = **0.552** と ρ(ModelB, CNN-SDF) ≈ 0.74 の差を生み、
[exp296/exp297](README.md) で **ModelB の重みが C354 に置き換わる**機序になっている。

---

## 2. ブロック1 — full249(249列)の中身

| グループ | 列数 | 代表列 |
|---|---:|---|
| `td*` テンプレ距離プロファイル | **62** | `tdpf-30…tdpf30`(17) / `tdbc-40…`(bc系) — PF/beam の事後分布を距離オフセット別に切った断面 |
| `mk3_*` 3候補マーカー合意 | **52** | `mk3_{0,1,2}_{d,w}` / `mk3_gap{01,02,12}` / `mk3_mean_vs_{pmf,pfancc,pfz,beammean,calproj,nocproj}` — 3候補の位置・重み・相互ギャップ・他手法との距離 |
| `tvtF/frm/form` 地層面 | **27** | `tvtF_{ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA}_d`(+`Fw`/`F50` 版で18) / `frm_rmse_*`(6) / `form_{mean,std,rng}_d` |
| `srf_*` 面(自井/近傍) | 14 | `srf_self_d` / `srf_nbr_d` / `srf_nbrcal_d` / `srf_slope_{x,y}` / `srf_bias` |
| `m_*` 坑跡幾何 | 13 | `m_incl` / `m_az_{s20,c20,dev}` / `m_tort100` / `m_updip_proj` / `m_md_total` |
| `sc*` 自己整合 | 12 | `sc_cons_d` / `sc_ens_d` / `sc_trust` / `sc{8,15,25}_{d,sc}` |
| `beam` ビーム探索 | 11 | `beam_{cons,loose,vcons,vloose,mid,sm5}_d` |
| `dip*` 層傾斜 | 9 | `dipint_d` / `dipcal_d` / `dip_{along,mag,align,drift}` |
| 既知区間・幾何 | 9 | `last_tvt` / `known_len` / `eval_len` / `ktvt_range` / `md_since` / `dz` / `dxy` / `frac` / `tw_range` |
| `pf_*` 粒子フィルタ | 8 | `pf_ancc_d` / `pf_ancc_std` / `pf_z_d` / `pf_vs_beam` |
| `dense/spatial` 空間近傍 | 8 | `spatial_knn_dist` / `dense_{std,dist,rmse,bias}` / `tvt_dense_d` |
| `ext/slp` 外挿・傾き | 7 | `slp_{all,200,50,z}` / `ext_{all,200,50}` |
| `cal_/noc_/cn_` 較正経路 | 6 | `cal_proj_d` / `noc_proj_d` / `cal_raw_d` / `cn_proj` |
| PF 診断ほか | 6 | `seed_std` / `eff` / `loglik` / `rough` / `hyb_d` / `pmf_fwd_d` |
| **GR** | **5** | `gr` / `gr_m21` / `gr_vs_tw_last` / `gr_na_frac` / `tw_gr_mean` |

★ 特徴的なのは **GR が 249列中たった5列**であること。full249 は「GR マッチング」でなく
**経路候補の合意度(td/mk3/beam/PF)と地層面幾何**でできている。我々の
[[gr-registration-standalone-ceiling]](GR レジストレーション単体天井 12.8)と整合する設計。

---

## 3. ブロック2 — ★FG2(26列): **我々が 0列しか持たない情報軸**

```
MARKER_FEATURES (11)
  tm_tau_{ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA}_d      … 型井 TopMarker の層序座標 τ
  tm_thick_{ANCC_ASTNU, ASTNU_ASTNL, ASTNL_EGFDU,
            EGFDU_EGFDL, EGFDL_BUDA}                … 隣接層の層厚

CONSISTENCY_FEATURES (15)
  tm_surface_gap_{6層}                              … ★型井マーカー深度 と 地層面推定 のズレ
  tm_surface_gap_{mean,std,range,maxabs}            … その統計
  tm_surface_thick_resid_{5境界}                    … 層厚の面推定に対する残差
```

生成物: `marker_models/marker_fold{k}.txt`(LGBM)+ `median_tau_fold{k}.npy` +
`surface_models/surface_fold{k}.npz`(train fold のみで張った地層面)。
コードは `code/cv/formcoord_standalone_geo5.py` + `full249_fg234_fold0.py` に同梱。

★ これは **経路(path)由来でない唯一の軸**で、「この井の型井マーカーは、周辺から張った
地層面とどれだけ整合しているか」を測る。我々の 441列は全て経路/アーム由来なので**完全な欠落**。
⚠ ただし本パッケージに **FG2 単独の ablation は無く、正味寄与は未測定**
(測定済みなのは M2 ブロックの gain share 25.05% のみ)。

---

## 4. ブロック3 — UPF10(10列): 移植済み

```
upf_path_d, upf_level_d, upf_level_vs_full249_base, upf_level_vs_pf_ancc,
upf_mode_std, upf_mode_range, upf_entropy, upf_top_prob, upf_top2_gap_ft, upf_neartie_10_25
```
[exp289](../exp289/README.md) で我々の ModelB に移植済み(**ΔCV −0.082、効果の 100% が UPF10 由来**、
経路1列 −0.033 / 確信度9列 −0.018 / 両方 −0.082 = **交互作用が効果の 38%**)。
★**学習済み重みを持たない**(PF をその場で回す)ので、我々も Kaggle T4 で 59分/5outer で再現できた。

---

## 5. ブロック4 — ★A2(49列): 4経路の nested 合意

```
経路そのもの(4)      path_{full249,warp,hmm,stride}_d
経路差(6)           path_{warp,hmm,stride}_minus_full249  + その abs
合意統計(15)        cons_whs_{mean,median,std,range} / cons_all_{...}
                    cons_{warp_minus_hmm, warp_minus_stride, hmm_minus_stride}
                    cons_sign_{positive_count, agree}
物理レート(12)      phys_{full249,warp,hmm,stride}_{rate, u_rate, u_rough}
窓統計(12)          win_disagree_{mean,max}{101,301,801}
                    win_whs_minus_full249_{mean,std}{101,301,801}
```

★ 我々の sidecar(`*_sg_path_features.parquet` 17列)と**発想は近いが別物**:
- 我々は **stride 経路を持たない**
- `phys_*`(レート・粗さ)と `win_*`(3スケール窓の不一致)を持たない
- ★★**nested = outer5 × inner4 の二重 held で学習した経路**(リークを避けるため WARP を20回学習している)

---

## 6. ブロック5 — M2(20列)

```
m2_path_d
m2_minus_{full249,warp,hmm,stride,upf_path,cons_whs_mean,cons_all_mean} + 各 abs   (14)
blend035_full249_m2, blend035_minus_full249, blend035_minus_cons_whs_mean          (3)
src_stack_m2_{std,range}                                                            (2)
```
**gain share 25.05%**(単一ブロック最大)。`blend035_full249_m2` が単独 gain 1位。

※ §1 の表で「ModelB に同名 0%」としたが、これは**名前の一致がゼロ**という意味で、
我々も M2 系 18列を持っている(`m2_base_d` / `m2_minus_sg_prop` / `blend035_exp249sg_warpsg_d` …)。
違いは **cross の相手**(彼ら= full249/warp/hmm/stride/upf、我々= sg_prop/memb_best/exp249_base)と
**M2 の実体**(彼ら= `m2_nested` 単体9.8692、我々= exp233 M2 単体 **9.3354**)。

★ そして [exp296 §7](README.md) の実測どおり、**この 20列は M2 のブレンド価値を運んでいない** —
C354 の上に M2 を線形アームとして足すと**なお −0.052〜−0.071 稼ぐ**。

---

## 7. まとめ

1. C354 = **259列(73%)は我々が既に持っている**(full249 249 + UPF10 10)+ **95列(27%)が我々にゼロ**。
2. 我々に無い 95列の正体 = **FG2 26(層序マーカー整合)/ A2 49(4経路 nested 合意、stride 込み)/
   M2 20(cross の相手違い)**。
3. ★**C354 は CNN-SDF を1列も見ていない**。これが我々の ModelB との脱相関(ρ_level 0.853 止まり、
   vs CNN-SDF は 0.552)を生み、[exp296/exp297](README.md) の −0.240 / −0.080 の機序になっている。
4. full249 の中身は **GR がわずか5列**で、**経路候補の合意度(td 62 + mk3 52 = 114列)と地層面幾何**が主体。
5. ローカルで安く試せる唯一の候補は **FG2 の 26列**(他ブロックに依存せず、生データ + 同梱コードで作れる)。
   ただし正味寄与は未測定で、[[exp288]](他人の gain 43%列でも移植は全変種悪化)の前例がある。
