# exp179 — 純 public-LB 特化ブレンド(private 一切不問、ユーザ指示)

> ユーザ依頼(2026-07-03): exp162 の公開NB lb7295(public LB **7.244–7.295**)を基準に、我々の優越部品で
> **LB に特化**して 7.2 級を狙う。private は気にしない。exp178 の private-caveat は本 exp では適用しない。

## 前提: 我々の部品 vs lb7295

lb7295 = `0.55·sp45 + 0.45·fleongg`(honest CV **9.136** / public LB 7.244)。**部品レベルでは我々が優越**:
我々 selector 10.168 < lb7295 sub_2 10.445 / 我々 HGB 8.428 ≪ fleongg 9.302 / 我々 stack 8.02(exp152)≪ 9.136。
**だが lb7295 の "組み上がった blend"(9.136)は我々の個々アーム(exp169C 9.77 / selector 10.17)より強い**
(sp45 自体が GBDT+PF+projection の blend)。lb7295 の低LB(7.244)は honest 9.136 からの **−1.9 favorable draw**([[exp162]])。

## anchored-correlation モデルで純 public-LB 最小化([[exp178]] calib と同型・private drop)

`LB² = Σ w_a w_b ρ_ab LB_a LB_b`(ρ=full-773 残差相関, LB_a=観測 public LB)。アーム(全て exp034 3,783,989点整列):
lb7295(7.244)/ exp169C(8.593)/ selector(8.670)/ hgb(8.853)/ base(8.929)/ cnn(9.107)/ combined(9.153)/ pers(15.883)。
`lb7295_arms.npz` = exp162 の per-point OOF(`final_blend_oof`)を repo へ退避(scratch GC 対策済, delta pooled 9.1364 で検証)。

### ★中心的発見(ユーザ仮説の再構成)

- **凸(robust)LB最小 = lb7295 単体 7.244**。我々アームは全て LB が高く、かつ **lb7295 と高相関(ρ 0.82–0.93)**
  (lb7295 が既に selector+likpf を内包)→ **凸混合では 7.244 を割れない**。「我々部品が優越 → 7.2」は部品単体では真だが、
  組上げ blend では lb7295 が我々個々アームに勝ち、相関が凸利得を封じる。
- **de-shrink(affine 負重み / lb7295 増幅)でのみ 7.2 を割れる**(下記フロンティア)。

### フロンティア(推定 public LB / exact CV)

| 方式 | 推定 public LB | CV | 備考 |
|---|---|---|---|
| lb7295 単体(凸最小) | 7.244 | 9.136 | 基準 |
| **pure lb7295 de-shrink α=1.10**(lb7295 のみ必要) | **7.04** | 9.10 | ★robust・軽い(公開NB出力を α増幅+proj)・CV も改善(α1.05で9.097=lb7295は僅か過収縮) |
| all8 affine box[-0.2,1.2] | 6.86 | **8.85** | CV最良だが負重み cross項依存 |
| all8 affine box[-0.3,1.3] | 6.82 | 8.93 | box限界=外挿 |

- **★ρ頑健性の罠**: aggressive affine は ρ を上げると est LB が **下がる**(負重み cross項が効くため)。だが exp178 検証で
  **public ρ は full-773 より低い(0.72–0.76 < 0.75–0.79)**→ 負重みの利得は public で **縮む**→ 実 public LB は 6.86 より **高い**公算
  = aggressive affine の 6.86 は **楽観・不確実**。対して **pure α de-shrink は CV backing があり mild で robust**。
- projection(exp094 deg4)は僅かに効く(all8: CV 8.852→8.825, ~1:1 転移)。

## 操作点(要ユーザ判断)

1. **light-robust(推奨)**: **pure lb7295 de-shrink α≈1.10 + projection** → 推定 LB ~7.02–7.04、CV backing。
   NB = 公開NB(no-override, 7.244)出力を α増幅+projection する後処理のみ=軽量。7.2 を mild に割る。
2. **aggressive**: all8 affine box[-0.2,1.2] → 推定 6.86(best CV 8.85)。だが負重み外挿で LB 転移不確実、
   NB は lb7295 rebuild + 我々アーム(exp169C/base/combined/selector/cnn)全走=非常に重い(~6-8h)。

## 提出NB(ユーザ選択=①②両方, 各 new-cell smoke PASS)

土台は公開NB lb7295(no-override, LB 7.244)。**アタッチは公開NB lb7295 と同一**(koolbox 等=あなたが 7.244 を出した時と同じ)+ 追加なし。

| NB | 内容 | 推定 public LB | CV | 重さ | 提出 |
|---|---|---|---|---|---|
| `submission_exp179_light_nb.ipynb`(44セル) | 公開NB + **α=1.10 de-shrink + projection(deg4/raw_w0.40)** 後処理1セル | **~7.02** | 9.06 | 公開NB+後処理のみ(秒) | ✅ 実行可(後処理はほぼ0秒) |
| `submission_exp179_aggressive_nb.ipynb`(50セル) | 公開NB + exp169 engine(selector 露出, FORCE_HIDDEN)+ `1.2·lb7295+0.13·exp169C−0.2·selector` + proj | **~6.91** | 9.00 | 公開NB + PF/UK(~30-45min) | 🔴 **TIME OVER(>9h, 2026-07-04 実測)** |

### ⚠ ② aggressive = 9h 制限超過(2026-07-04 実測)

**元の公開NB lb7295 単体が既に 9h 近く**(2-3h 見積りは過小=full hidden test での PF/GBDT/likpf は重い)。そこに exp169 の PF/UK deploy(~30-45min)を足した ② は **9h を超過して time-over で失敗**。
- code competition(test 隠し・≤9h)ゆえ **lb7295 と exp169 を同一NB内で回すしかなく**、lb7295 が上限に張り付いている以上 ② は追加計算を載せられない(test 予測の事前計算=不可)。
- ★**① light は追加が numpy/pandas 後処理のみ(~0秒)なので実行可**。② を成立させるには (a) lb7295 側を軽量化(sub_2 PF seed 128→64・GBDT booster 削減=lb7295 を劣化)か (b) exp169 arm を落とす=実質 ① に回帰。
- 元々 ② の est 6.91 は **負重み外挿+public ρ<full で楽観・不確実**だったので、**実路線は ①(~7.02, robust)**。

- **new-cell smoke(3井 sample, synthetic lb7295)= 両者 PASS**: ① 後処理 14151点 de-shrink+proj / ② exp169 deploy(FORCE_HIDDEN→selector 全井)+ affine blend, lb7295_df は exp169 上書き前に捕捉・NaN0。公開NB本体は koolbox 必要でローカル不可(=Kaggle検証済 7.244)。
- ⚠ **② の est 6.91 は楽観・不確実**(負重み外挿 + public ρ<full で de-shrink 利得が縮む)。① の ~7.02 は CV backing あり robust。**まず ① を出し、② は攻めのヘッジ**。

## ファイル
- `lb7295_arms.npz` … exp162 lb7295 per-point OOF(delta, exp034整列)を repo 退避。
- `lbspec179.py` … arm library + anchored-corr 純LB最小 + de-shrink フロンティア + ρ頑健性。
- `build_lbspec_nb.py` → `submission_exp179_{light,aggressive}_nb.ipynb`。`_smoke_lbspec.py` … new-cell smoke。

## 結論
**lb7295(7.244)を割るには de-shrink が必須**(凸では不可=我々アームは全て LB 高 & lb7295 と高相関 ρ0.82-0.93 で封じられる。我々アームのみでは LB特化しても ~7.88)。
① pure α de-shrink で robust に ~7.02、② affine で est ~6.91(不確実)。**ユーザ仮説「我々部品が優越→7.2」は部品単体では真だが、7.2 を割るには lb7295(公開NB)自体を土台に de-shrink するのが実路線**(我々アーム自身が独立に 7.2 を出すのではない)。LB は提出後 cv_lb_scores.md へ。
