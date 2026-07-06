# exp185 — 純favorable 3アーム × per-well 重み配分ブレンド 大規模探索

> ユーザ依頼(2026-07-04): 部品 = **exp169 Blend C** / **UK抜きGBDT(特徴洗練+多少チューニング)** / **CNN(exp176)**。
> blend は単純線形でなく **well ごとに重みを使い分ける**方法を模索。後処理 = **projection + apply_pp(適用要検討)**。
> 大規模探索を exp185 で。

## 背景([[exp178]]/[[exp179]] の gap 診断の帰結)

公開NB lb7295 が public LB 7.24 を出す正体 = **UK も CNN も持たない純 PF/likpf 構造 × favorable public draw(LB−CV −1.9)**。
我々の CV 優位は **uk117(UK特徴)** に依存するが、UK は [[exp175]] 軸2 = **public-unfavorable**(uk117 で GBDT の LB−CV が
−0.47→+0.43 に反転)。→ **UK を捨て、純 favorable アームだけでブレンドすれば favorable draw に乗ったまま CV を稼げる**という狙い。

**実測(gap診断)**: 我々純PF/likpf アーム平均 LB−CV **−1.20**(favorable) / hgb(uk117入)**+0.43**(unfavorable) / lb7295 **−1.89**。
相関仮説は棄却(公開2成分 ρ0.92 > 我々0.77)、後処理仮説も棄却(projection同一)。**犯人は UK**。

## 3アーム(全て favorable・UK非依存)

| arm | 取得 | CV | LB | LB−CV | 備考 |
|---|---|---|---|---|---|
| **pf = exp169 Blend C** | `EXP/exp178/arms178.npz['pf']`(再構成済) | 9.778 | 8.593 | −1.18 | selector-PF + 崩壊井UK救済(UK救済は52井のみ=favorable保持) |
| **gbdt_noUK(新規)** | 本exp で構築(exp170 pool − uk117, 特徴洗練+tune) | ~9.0-9.2? | ? | favorable見込 | PF/likpf/parquet特徴のみ(UK除外)。exp075(−0.47)より favorable 見込 |
| **cnn = exp176 refined31** | `EXP/exp178/arms178.npz['cnn']` | 9.259 | 9.107 | −0.15 | likpf-based U2Net、UK無し |

## 探索計画

1. **gbdt_noUK 構築**: exp170 特徴プール(exp075 combined_top50 + pf_combined_d/pf_seedstd)から **uk117_d を除外** →
   permutation importance で洗練 → HGB ハイパラ軽チューニング → honest tw-fold OOF。favorable(LB−CV<0)を確認。
2. **per-well 重み配分ブレンド 大規模探索**(単純線形でなく well 別):
   - leak-free per-well 特徴(arm不一致 dis、seed_std、consistency統計)= exp041/exp168/exp169 系。
   - gate family: 大域affine / exp041 diffuse GBDT gate(λ縮小)/ exp168 不一致routing / per-well oracle→回帰。
   - 目的 = honest CV(exact)+ 推定 public LB(anchored-corr, [[exp178]])+ **favorable draw 保持(blend LB−CV<0)**の確認。
   - ⚠ thin-tail 過学習([[exp124]])を避ける: diffuse gate + bootstrap/holdout screen 必須。
3. **後処理**: projection(exp094 deg4, raw_w sweep)+ apply_pp(α/τ/w_pf, on/off/順序を検討)。
4. 敵対検証(leak-free gate / favorable保持 / thin-tail無)→ 提出NB → docs。

## 結果(2026-07-04)

### UK抜きGBDT アーム
- exp170 aug_top50 − uk117_d = **49特徴(全 favorable)**。uk117 除去後の perm importance rank1 = **pf_combined_d(0.57)**
  = exp160 combined-PF(favorable)に乗る。honest tw-fold(固定300iter)**pooled CV = 9.0401**(aug49_default)。
  = UK除去の CV コストは +0.55(exp170 8.43 → 9.04)= まさに uk117 の寄与、そして **favorable draw を回復**。

### 3アーム per-well 重み配分ブレンド
全 favorable(pf −1.18 / gbdt favorable / cnn −0.15)。exp041 diffuse gate(oracle affine → leak-free 特徴 HGB回帰 → λ縮小,
**Σw=1 正規化**)を honest tw CV + 推定 public LB([[exp175]] recon)で評価。

| blend | honest CV | 推定 public LB | favLB−CV |
|---|---|---|---|
| global affine(fold-refit) | 8.755 | 7.957 | −0.80 |
| **exp041 gate(dis+seedstd, λ0.7)** | **8.656** | 7.763 | −0.89 |
| ↑ + projection(deg4/raw_w0.3) | 8.480 | 7.602 | −0.88 |
| **★ + de-shrink α1.1** | **8.429** | **7.546** | −0.88 |
| full特徴 gate λ0.7 + proj + deshr1.1 | 8.459 | **7.530** | −0.93 |

- **★per-well gate は global affine を honest に上回る**(8.656 < 8.755, bootstrap P(gain)=**0.887**, +proj で P=0.915)。
  = per-well 重み配分が効く(oracle天井6.47 の一部を leak-free 特徴で回収)。
- **projection(−0.15〜0.18)+ de-shrink α1.1(−0.05)** で **honest CV 8.43**(dis+seedstd gate)。
- **apply_pp は不採用**(blend に適用すると悪化: proj0.3+applypp 8.60 > proj0.3 8.48。gbdt は既に apply_pp 済で二重処理)。

### ★★検証による訂正(2エージェント敵対検証, verdict=FIX_FIRST/NO-GO as-framed)

**手法は健全**(leak無・Σ=1修正は per-point=Gram を 3.5e-15 で一致確認・gate は honest に global を上回る P0.887)。**だが公開LBの主張は反証された:**

- ★**推定器の誤用**: est LB 7.53 は [[exp175]] recon 由来だが、これは exp178 が **batch/neutral arm に楽観と判定・棄却済**の推定器。exp185 の cnn/gbdt はまさに batch/neutral。実測で楽観確認: **cnn(exp176)実LB9.107 に対し recon は 8.56(−0.55楽観)**、pf(exp169C)8.593→recon8.45。
- ★**validated 推定器(anchored-corr, exp152を+0.028検証)での再推定**: gate+proj+deshr1.1 の **推定 public LB = gbdt neutral 8.11 / mild-fav 7.92 / strong-fav 7.76**(gbdt_noUK は未提出でLB未知=favorable度が振れる)。
- ★**honest な結論**: 実 public LB ≈ **7.9〜8.1** = **exp178 balanced(実測8.014)と tie〜僅差**(gbdt が favorable なら僅かに上、neutral なら僅かに下)= **明確な public 勝ちではない**。
- ★**private では負ける**: exp185 honest CV **8.43**(=private代理, 全 favorable ゆえ CV≒期待)は exp178 balanced(CV8.08)/ exp152(8.07)に **+0.35 劣る**。**UK除去は private CV を favorable draw(不確実)と引き換えにした**。
- ✅ 生き残る主張: exp185 は **lb7295 を honest CV で上回る**(8.43 vs 9.14)= 公平な private代理比較では勝ち。
- **教訓**: 推定器は arm 種別で使い分けよ。favorable(PF)は recon 較正可だが batch/neutral(GBDT/CNN)は **validated anchored-corr** を使え(recon は棄却済)。「pure favorable」と思い込んだが cnn/gbdt は neutral 寄りだった。

### ⚠ バグ2件(検証で確定・修正済)
1. **Σw=1 正規化**: 初版 gate は3重み独立回帰で Σw≠1 → Gram恒等式 `wᵀGw=Σresid²` 破れ CV楽観誤測(8.557 と出たが実8.750)。Σ=1正規化で修正。
2. **stale artifact**: 報告値は `gbdt_nouk_aug49.npz`(9.0401)だが `load_arms` が `gbdt_nouk_oof.npz`(aug49_richer 9.0936)を読んでいた → aug49_default(9.0401)へ修正、README数値と一致。

## 提出NB(UK抜きGBDT standalone)

- **`submission_gbdt_nouk_nb.ipynb`(14セル)** = exp170 aug_top50 提出NB から **UK(uk117 + kriging)除去**、特徴 aug49、HGB 固定 max_iter=300(honest tw-OOF **9.0401** と一致)。
  狙い = **gbdt_noUK の実 public LB を測り LB−CV(favorable度)を確定**(exp185 の鍵の不確実性を解消)。
- **アタッチ**: コンペデータ + `exp170_train_aug50.parquet`(uk117_d 列は不使用)。**UK/torch 不要**、**Accelerator=CPU**(numba PF)。exp170 より軽い(UK kriging 無し)。
- ローカル3井 smoke PASS(72s, 14151行/NaN0, UK参照無しで完走)。生成器 `build_gbdt_submission_nb.py`。
- ★**実 public LB(2026-07-04)= 8.639**(CV 9.0401, **LB−CV = −0.40 = mildly favorable**)。
  ★★**「UKは public-unfavorable」を実LBで直接実証**: exp170(UK入り)LB8.853/CV8.4275(LB−CV +0.43)→ **UK除去で CV +0.61悪化だが LB −0.21改善(8.639)**・LB−CV も **+0.43→−0.40 に反転**。
  = gap 診断(我々のCV優位は uk117 依存、UK は [[exp175]] 軸2 で public を罰する)を実測で裏付け。
  ★**exp185 3アーム blend の確定推定**(gbdt 実LB8.639 で anchored-corr)= public **~7.94** = exp178 balanced(8.014)と僅差(明確な勝ちでない)、private は CV8.43 で exp178(8.08)に負け。**gbdt の favorable度が mild(−0.40)ゆえ純利得は薄い**、を実測で確認。

## ファイル
- `build_gbdt_nouk.py` … UK抜きGBDT(aug49, 固定iter tw-fold)→ `gbdt_nouk_oof.npz`。`gbdt_nouk_configs.csv`。
- `build_gbdt_submission_nb.py` → `submission_gbdt_nouk_nb.ipynb`(UK抜きGBDT standalone 提出)。
- `blend185.py` … 3アーム整列 + per-well leak-free 特徴 + gate(exp041 diffuse Σ=1正規化 / exp168 / 大域affine / oracle)。
- `search_blend185.py` … gate family × 特徴set × λ 大規模探索 + est LB。`search_blend185.csv`。
- `finalize185.py` … 後処理(projection/apply_pp/de-shrink)掃引。`finalize185.csv`。
