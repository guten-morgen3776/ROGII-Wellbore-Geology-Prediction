# exp176 — exp137 refined31(厳選版) × 最深pool削除(5段) × likpfをexp160正準PFに置換

## 施策（ユーザ指示 2026-07-02）
「exp144の最終段pooling削除アーキ(=5段) × 特徴量は **exp137**(PF系を exp160 正準PF に置換) でやり直す」。
= LB非転移の UK/cross-well 特徴を使わず、**exp137 の LB転移する standalone base** に likpf だけ exp160 化する。

### ★訂正の経緯（2回の土台ミス→確定）
1. 初版=誤って **exp144 full64**(UK系込み, standalone LB11.673失敗) を土台に → 叱責(`_full64_wrong/`)。
2. 次版=**base56＋PF診断5本(61ch)** で作り直したが、(a)診断5本は exp137 に無い exp144 追加特徴、
   (b)**exp137 の特徴厳選(refined31)を適用していなかった** → 再指摘(`_61ch_wrong/`)。
3. **確定版=exp137 refined31**(frozen-ablation で dImp≥0 の **31特徴**, honest CV 9.3045 / **LB9.158** の
   転移する standalone) を土台に、**その中の likpf_s3/5/8/12 だけ** exp160 正準PF に置換。

### 特徴量 = refined31(31ch)
- refined31 = `EXP/exp137/feat_importance.npy` の dImp≥0 の31特徴(有害25列除去, exp137/retrain.py と同一)。
- **likpf 4本は全て残存**(dImp +0.008/+0.123/+0.160/+0.222 で上位)。refined31 の他PF系は pf_ancc_d/pf_ens_d/
  pf_std/tdpf_n5/dtw_vs_pf(exp160に無い別エンジン=不変)、pf_z_d/tdpf_0/5/pf_ens_vs_single は既に除去済。
- **UK/cross-well 特徴・PF診断5本は不使用**(refined31 に含まれない)。

### 置換(likpf 4列のみ)
| 列 | 旧(control) | exp160正準(treatment) |
|---|---|---|
| likpf_s3/5/8/12_d | u2net_core `run_pf_lik_ensemble` 128seed×500粒子 **spread4.5** np.interp | **spread2.0** / O(1)grid / SeedSequence 128seed×500粒子 |

- PF物理ハイパラ(MOM0.998/VN/PN/RP/RR/RESAMP/scale5)は共通、差は **spread(4.5→2.0)・grid補間・seed供給** のみ。
- likpf は delta 空間(絶対予測 − last_tvt, u2net_core L1373 と同一)。likpf は exp160 `run_ens` と **bit一致**(parity_test.py)。

### クリーンA/B
- **control_r31** = 5段 / refined31 / 旧likpf。**treat_r31** = 5段 / refined31 / exp160-likpf。
- 非likpf 27列は control≡treatment で **bit一致**(検算 max|Δ|=0) → likpf 4列のみが差 = 純粋な likpf-swap A/B。
- アーキ=exp147 `model5`(5段) byte-identical import、学習=exp147/retrain5 と同一設定、GroupKFold(5)-by-wid。

## ファイル
- `pf_numba_diag.py` … exp160カーネル+per-step診断出力(RNG順厳守→likpf bit一致)。
- `build_pf160_feats.py` … 773井 likpf(4scale)＋診断＋C → `pf160_feats.pkl`(再利用資産,25分)。
- `build_cache_r31.py` … refined31(31ch) control/treatment 生成＋検算(★確定版)。
- `retrain_r31.py` … 5段 refined31 control/treatment 再学習(`EXP176_SEED` で multi-seed 可)。
- `analyze_r31.py` … likpf-swap A/B(pooled/bootstrap)＋`fig_exp176_r31.png`。
- `_full64_wrong/`(初版 full64), `_61ch_wrong/`(61ch版) … 誤った土台の退避。

## 結果（honest CV 773フル, 同一分割/同一seed A/B, ★確定版=refined31）
| 版 | アーキ | 特徴 | likpf | honest CV |
|---|---|---|---|---|
| 参照 exp137 refined31 | 6段 | 31ch | 旧(spread4.5) | 9.3045 (LB9.158) |
| **control_r31** | **5段** | 31ch | 旧(spread4.5) | **9.2731** |
| **treat_r31** | 5段 | 31ch | **exp160(spread2.0)** | **9.2589** |

- **★likpf-swap ΔCV = −0.0142 ft(exp160-likpf 微改善だが実質ゼロ)**。fold=[9.078,9.036,9.050,8.564,10.470] vs
  control [8.796,8.991,8.962,8.446,10.971]。
- 統計: per-well **386/773(49.9%)良化・sign-p=1.000(完全に五分)**、**well-bootstrap ΔCV 95%CI=[−0.325,+0.276]・
  P(exp160が良)=0.534**(コイン投げ)。→ **likpf置換の効果は統計的にゼロ=neutral(悪化しない)**。
- pool削除は free: control_r31(5段)=9.2731 ≈ exp137 refined31(6段)=9.3045([[exp147]] の「pool削除free」を再確認)。

### 誤った土台での参考値(退避済, 教訓)
- full64(UK込, 5段, exp160-PF)=8.4583 / exp147(full64, 旧PF)=8.5021 → Δ−0.044(`_full64_wrong/`)。
- 61ch(base56+診断5本, 5段): control 9.1761 / treatment 9.4113 → Δ**+0.235**(`_61ch_wrong/`)。
  ★この「+0.235悪化」は **診断5本(16→128seed)を含む構成 or 単発run揺らぎの産物**で、likpf置換の本質ではない
  (refined31 単離では −0.014 で消える)。CNN特徴のPF系変更は「何を一緒に変えたか」で符号が動くので単離A/B必須。

## 提出用ノートブック
- **`submission_exp176_r31_pf160_nb.ipynb`**(treatment=refined31/5段/exp160-likpf, honest CV **9.2589** を提出)。
  `make_submission_r31_nb.py` で生成。**推論のみ・ネット不要・自己完結**(コード添付不要)。
- **アタッチ必須データセット**(cell0 に明記):
  | データ | Kaggle パス | 必須 |
  |---|---|---|
  | コンペデータ | `/kaggle/input/rogii-wellbore-geology-prediction/` | 必須 |
  | exp176 重み | `/kaggle/input/sca-u2net-r31-pf160/retrain/r31_pf160/`(`sca-u2net-r31-pf160.zip` を dataset 化) | 必須 |
  - Accelerator=CPU(device自動選択)、出力=`submission.csv`。
- 構成: cell1=[[exp137]] refined31 NB の core を **verbatim**(njit cache無し)/ cell2=**exp160正準PFエンジン(numba grid,
  cache=False)＋`lik_pf` を同名override**(build_well_features が遅延束縛で新版を使う=学習と同一likpfエンジン)
  ＋5段モデル `SCA_U2Net_Reg_5` ＋refined31 keep_idx ハードコード＋5fold ensemble → submission。
- ★**検証済**(`test_submission_r31.py`): (1) **NB lik_pf は学習 pf160_feats と likpf bit一致(max|Δ|=0)**、
  (2) 5段モデル(in_ch=31, 324,975params)が重みを strict load 成功、(3) ローカル input/test で end-to-end
  submission.csv=14151行(sample完全一致/id一致/NaN0/tvt∈[11596,12240])。
- ★**実提出 LB = 9.107**(2026-07-03)。honest CV 9.2589 → **LB−CV=−0.152**(exp137 refined31 の −0.147 と一致=
  harness LB-faithful)。**U2Net standalone の LB 最良を更新**: exp137 refined31 LB9.158 → **9.107(−0.051)**、
  CV改善 −0.046 がほぼ1:1で LB に転移。likpf swap 自体は neutral ゆえ利得は主に 5段化(free)。blend本命
  (exp094 8.545 / exp169C 8.593)には及ばず=standalone 枠の改善。

## 結論
- **★正しい土台(exp137 refined31, LB転移 standalone)で likpf を exp160 正準PF に置換すると、honest CV は
  −0.014ft=統計的に neutral(sign-p=1.000, bootstrap P0.53)**。= **悪化しない(ユーザ直感どおり)・改善も有意でない**。
  likpf の質(corr +0.75→+0.76)向上どおり「無害」で、副産物として **PF計算が高速(numba grid)** かつ
  **exp011/exp160 正準と bit一致**。→ **likpf ビルダーは exp160 正準へ更新して無害**(CV据え置き・高速)。
- 前回「exp160-PFは悪化(+0.235)」は **誤った61ch土台(診断5本入り)の産物**で、refined31 単離では消滅。教訓=
  CNN特徴のPF変更効果は「同時に何を変えたか」で符号が動く→**単一特徴のクリーンA/Bで測れ**([[exp145]][[exp147]]と同系)。
- 留保: Δ−0.014 は U2Net run-noise(±0.5ft)内なので「neutral」は点推定。厳密化には multi-seed 平均だが、
  sign-p=1.000/P0.53 で既に「差なし」が明瞭ゆえ追試の価値は低い。**採否=likpf の exp160正準化は無害採用可**
  (CV中立・高速・canonical一致)、standalone base は refined31(control_r31 9.2731 ≈ LB9.158 系)。
- ★**実LBで裏付き(2026-07-03): 提出版(treatment, CV9.2589)→ LB9.107 = U2Net standalone のLB最良更新**
  (exp137 refined31 LB9.158 → −0.051)。CV−0.046がLBへほぼ1:1転移、LB−CV=−0.152 が exp137 refined31(−0.147)
  と一致=harness LB-faithful。likpf swap は neutral ゆえ LB利得の主因は 5段化(free)。**blend本命(exp094 8.545 /
  exp169C 8.593)には及ばず**=standalone U2Net 枠の小改善。詳細=`docs/cv_lb_scores.md`。
