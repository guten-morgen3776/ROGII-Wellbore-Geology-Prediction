# exp286 — 「CNN-SDF 抜き ModelB」 vs yiyu の D アーム

> ユーザ依頼(2026-07-29): [ROGII_CV610 パッケージ](../../yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/)
> の D アームは **CNN-SDF を一切特徴に持たない**のに単体 6.9715 を出す。
> 「D がなぜ SDF 無しでそこそこ出せているのか」を測るため、
> **我々の ModelB(exp283 v6arm)から CNN-SDF 系特徴を抜いたもの**と D を比較する。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp286/audit_sdf_columns.py          # 列の SDF 依存を機械的に分類(数秒)
$VENV EXP/exp286/train_nosdf.py --variant naive    # 392列 (~25分)
$VENV EXP/exp286/train_nosdf.py --variant strict   # 381列 (~25分)
$VENV EXP/exp286/train_nosdf.py --variant rebuilt  # 386列 (~25分)
$VENV EXP/exp286/evaluate.py                   # 比較・ブレンド分析(数十秒)
$VENV EXP/exp286/plot_results.py
```

---

## 0. 結論

1. ★**SDF を抜くと ModelB は 6.5697 → 7.1922(+0.622)**。yiyu の **D 6.9715 より 0.221 悪い**。
   = 「D が SDF 無しで 6.97 を出せている」のは我々の土台では再現できておらず、
   **D の中間資産(FG2 / UPF / A2 の cons_* / STRIDE)に実体がある**。
2. ★★**事前登録した P4(「SDF は GBDT に食わせるより線形層に残す方が得」)は反証された**。
   パートナー4アームを完全に揃えた比較で **v6arm(SDF内蔵) 6.2340 vs C rebuilt(SDF無し) 6.2375 = +0.0035**
   = [[exp282-redundancy-pruning-is-pure-noise]] の MDE 0.0132 以下で**タイ**。
   単体では 0.62 も差があるのにブレンド後は動かない → **SDF 情報は GBDT 経由でも線形層経由でも
   同じ場所に落ちる**。「exp269 の SDF 再注入が CV-null だったのは GBDT が食っていたから」という
   仮説は成立しない。
3. ★**`--drop-cols '*sdf*'` は SDF を抜けない**。名前に `sdf` を含まない集約列 11列が
   **gain の 55.5%** を占める(`src_stack_penta_mean` 単体で 44.4%)。
   名前ベースで落とした A naive は 6.8660 で、B strict 7.1830 との **差 0.317 が漏れていた SDF の量**。
   naive の最強特徴は漏れた `src_stack_penta_mean`(gain **46.3%**)だった。
4. ★**集約列の再構築(C)は無効**。penta 族を SDF 抜きで作り直した5列は **gain を 26.8% 取ったのに
   RMSE は +0.009 = 動かず**(B strict 7.1830 → C rebuilt 7.1922)。
   [[exp283-attribute-by-control-not-gain]]「gain で価値を帰属するな」の再実証。
   理由は §7-2 のとおり、SDF を抜いた quad 族が既存 tri 族と定義一致で、B に既に等価物があったため。
5. ★**D の優位はブレンド後も 67% 残る**。単体差 0.221 → ブレンド後差 **0.148**(6.0897 vs 6.2375)。
   パートナーアーム(GSN/WARP/HMM/M2)は完全に同一なので、**この 0.148 は D という1アームだけに帰属する**。

→ **次の一手は「SDF を GBDT から抜く」ではなく「D の中間資産を移植する」**。
   前回検討した①(SDF を線形層に残す)は本 exp で閉じた。

![exp286 結果](exp286_nosdf_vs_D.png)

---

**以下 §1-§5 は実行前に書いた設計と事前登録した予測。書き換えていない。**

---

## 1. 動機(exp285 までに分かっていたこと)

[ROGII_CV609/CV610 パッケージ](../../yiyu_/) の解析([前回の対話](#))で判明した事実:

| 事実 | 根拠 |
|---|---|
| D の 354列に `sdf` / `gsn` / `cnn` を含む列は **0列** | `feature_columns.json` 等 5ファイルを全走査 |
| D 単体 CV = **6.9715**(strict版) / 6.9563(旧版) | frozen OOF から実測 |
| D + GSN の 2アームで 6.1974(**Δ−0.774 = 全利得の89%**) | 本リポジトリで実測 |
| D が既に特徴で見ている WARP/HMM/M2 を線形で足し直す分は **Δ−0.096** | 同上 |
| 我々の ModelB(v6arm 431列)は `sdf_sg_*` ほか **50列**が SDF 依存 | 本 exp §2 |

→ 仮説: **強い脱相関アーム(CNN-SDF)を GBDT に食わせると、最終線形層での価値を失う。**
yiyu は(意図的かは不明だが)SDF を GBDT に入れず線形層に残しており、それが −0.774 を生んでいる。
我々は逆に SDF を 50列食わせている([[exp269-sdf-sgpass-cv-null]]「SDF 再注入は CV-null」も
この構図なら説明がつく)。

本 exp はその前提となる **「SDF 無しの ModelB はどれだけ落ちるか」** を測る。
これは同時に「D が SDF 無しで 6.97 を出せている理由」を我々の土台で検証することになる。

## 2. SDF 依存列の分類(★ここが本 exp の肝)

`audit_sdf_columns.py` で v6arm 431列を機械的に分類した。

| 区分 | 列数 | 例 |
|---|---:|---|
| 名前に `sdf` を含む | 39 | `sdf_sg_prop_d`, `sdf_base_d`, `warp_sg_minus_sdf_sg` … |
| **名前に `sdf` を含まないが SDF 依存** | **11** | `blend_quad_sg_d`, `src_stack_quad_mean`, **`blend_penta_d`**, **`src_stack_penta_mean`** … |
| SDF 依存 合計 | **50** | |

★**`--drop-cols '*sdf*'` では不十分**。`add_cross_sdf` の quad_stack 6列と `add_cross_m2` の
penta_stack 5列は **名前に sdf を含まないのに sdf_sg / sdf_base を材料に含む**
([train_modelb.py:453](../exp283/train_modelb.py) / [:518](../exp283/train_modelb.py))。
しかも **`src_stack_penta_mean` は v6arm の最強特徴(gain 44.4%)**。
名前ベースで落とすと、最強の経路から SDF が漏れ続ける。

## 3. 変種の設計

すべて **同一 fold(exp276 `foldmap_geo.json` = geo_kmeans 5fold)/ 同一ハイパラ / seed=42**。
土台は exp283 `v6arm`(= v5na 411列 + M2 予測値 20列)。

| tag | 列数 | 内容 | 役割 |
|---|---:|---|---|
| `v6arm_s42`(既存資産) | 431 | SDF 入り | **参照**(CV 6.5697) |
| **A** `naive` | 392 | 名前に `sdf` を含む 39列だけ落とす | ★**罠の実演**。penta/quad 経由で SDF が残る |
| **B** `strict` | 381 | SDF 依存 50列すべて落とす | SDF 情報ゼロ。ただし最強集約列も消える |
| **C** `rebuilt` | 386 | B + penta 族を **SDF 抜きで作り直した 5列** | ★**本命**。D と同条件 |

### C の再構築列(5列)

`add_cross_m2` の penta 族から sdf を抜いて作り直す:

```
blend_quadm2_sg_d              = (sg_prop + warp_sg_prop + hmm_sg_prop + m2_base) / 4
blend_quadm2_minus_exp249_base = 上 − public_lgb_base_d
src_stack_quadm2_{std,range,mean} = 9ソース
     [sg_prop, warp_sg_prop, hmm_sg_prop, m2_base, memb_best, memb_mean,
      exp249_base, warp_base, hmm_base]   ← penta の 11ソースから sdf_sg / sdf_base を除去
```

★**quad 族(`blend_quad_sg_d` / `src_stack_quad_*`)の再構築は不要**だった。
sdf を抜いた quad は既存の **tri 族(`blend_tri_sg_d` / `src_stack_tri_*`)と定義が完全一致**する
([train_modelb.py:389-395](../exp283/train_modelb.py))ので、B の時点で既に非SDF版が残っている。
再構築が必要なのは M2 を含む penta 族だけ。

## 4. 比較対象と公平性

| | yiyu D | 本 exp C |
|---|---|---|
| 列数 | 354 | 386 |
| fold | geo_kmeans 5fold | **同一** |
| target | drift(最終可視 TVT_input からの差) | **同一** |
| 行順 | canonical 3,783,989 | **同一**(既に一致確認済) |
| 共通する材料 | full249 249列 / M2 / WARP経路 / HMM経路 | 同左 |
| **D にあって C に無い** | FG2 26列 / UPF 10列 / **STRIDE 経路** | — |
| **C にあって D に無い** | — | member path 29列 / sg pass 17列 / exp249 弱アンカー |
| CNN-SDF | **無し** | **無し**(C の設計) |

→ 「SDF を持たない GBDT アーム」という条件が揃うので直接比較できる。
ただし**中身の材料は別物**なので、差が出ても「どちらの設計が優れているか」までは言えない。
言えるのは **「我々の土台で SDF を外すとどこまで落ちるか」** と **「その水準は D と比べてどうか」**。

## 5. 事前登録した予測(★実行前に書いた。書き換えない)

- **P1**: A(naive)は B(strict)より **良い**。penta/quad 経由で SDF が残るため。
  差は 0.1ft 以上出る(= 名前ベース除去が leak であることの実証)。
- **P2**: C は B より **良い**(集約列の再構築が効く)。ただし差は 0.05 未満の小さいもの。
- **P3**: C の CV は **6.9〜7.3** に入り、**D(6.9715)と同程度かやや悪い**。
  理由: 我々は FG2/UPF/STRIDE を持たない代わりに member/sg pass を持ち、
  full249 と M2 という主材料は共通なので、大きくは離れないはず。
- **P4**: C + SDF の線形ブレンドは、v6arm(SDF 内蔵)+ SDF ブレンドより **良い**。
  = 「SDF は GBDT に食わせるより線形層に残す方が得」という仮説の核。
- **P5**: 単一 seed で判定する。期待効果(SDF 除去で +0.3 以上)は
  [[exp282-redundancy-pruning-is-pure-noise]] の MDE 0.0132 を大きく超えるため。

## 6. 結果

### 6-1. 単体 CV(773井 honest / geo_kmeans 5fold / seed42 / 各 ~30分)

| 変種 | 列数 | CV | level | swing | vs v6arm | vs D |
|---|---:|---:|---:|---:|---:|---:|
| v6arm(既存・SDF入り) | 431 | **6.5697** | 4.676 | 4.615 | — | −0.402 |
| **A naive** | 392 | **6.8660** | 4.944 | 4.764 | +0.296 | −0.106 |
| **B strict** | 381 | **7.1830** | 5.216 | 4.939 | +0.613 | +0.212 |
| **C rebuilt** | 386 | **7.1922** | 5.216 | 4.952 | +0.622 | +0.221 |
| 参照 yiyu **D**(strict) | 354 | 6.9715 | — | — | +0.402 | — |
| 参照 full249 | 249 | 7.9543 | — | — | +1.385 | +0.983 |

fold別(C rebuilt): 7.867 / 6.965 / 6.414 / 7.730 / 6.897

★劣化は **level(4.676→5.216 = +0.540)に集中**し swing は +0.337。
[[exp282-level-is-immovable-by-features]]「level は特徴では動かない」の裏返しで、
**SDF が供給していたのは主に level 情報**だったと読める。

### 6-2. 「SDF を GBDT に食わせる vs 線形層に残す」(★P4 の検定)

パートナー4アーム(**GSN = yiyu 版 / WARP = exp271 geo / HMM = exp223 / M2 = exp283 foldout**)を
**完全に固定**し、GBDT アームだけ差し替えた apples-to-apples。後処理は yiyu と同一
(row-wise Winsor κ=1.25 → held-fold 非負単体重み(profiled)→ held-fold 奇3次)。

| GBDT アーム | ブレンド CV | w(GBDT) | w(GSN) |
|---|---:|---:|---:|
| ★yiyu **D** | **6.0897** | 0.351 | 0.440 |
| v6arm(**SDF を GBDT に内蔵**) | **6.2340** | 0.314 | 0.358 |
| **C rebuilt**(SDF を GBDT から除去) | **6.2375** | 0.279 | 0.486 |
| B strict | 6.2580 | 0.253 | 0.484 |

★**v6arm と C rebuilt の差は +0.0035 = タイ**。SDF を GBDT から外しても、線形層の SDF 重みが
0.358 → 0.486 に増えるだけで**終点は動かない**。→ **P4 反証**。

参考(SDF アームを exp264 argmin=8.083 にした場合): v6arm 6.3614 / rebuilt 6.3680 / strict 6.3893。
やはり内蔵と除去はタイで、**SDF アーム自体の質(8.083→7.451)の方が 0.13 効く**。

### 6-3. 事前登録した予測の判定

| 予測 | 判定 | 実測 |
|---|---|---|
| **P1** A > B、差 0.1以上 | ✅ **的中** | 6.8660 vs 7.1830 = **0.317** |
| **P2** C > B(小差) | ❌ **外れ** | C が **+0.009 悪い**(タイ) |
| **P3** C は 6.9-7.3、D と同程度かやや悪い | ✅ **的中** | 7.1922(D +0.221) |
| **P4** C+SDF > v6arm+SDF | ❌ **反証** | +0.0035 = タイ |
| **P5** 単一 seed で足りる | ✅ | 主効果 0.62 は MDE 0.0132 の 47倍 |

## 7. 考察

### 7-1. 「D はなぜ SDF 無しでそこそこ出るのか」への答え

**我々の土台では出ない**、が答え。同じ「SDF を持たない GBDT アーム」という条件で
C rebuilt 7.1922 に対し D は 6.9715 で、**0.221 差がある**。
そしてこの差は**ブレンド後も 67% 残る**(0.148)。パートナーアームが完全同一なので
交絡はなく、**差は D というアームの中身だけに帰属する**。

D にあって C に無いのは [前回整理](../../yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/README.md) のとおり:

| D のブロック | 列 | D内 gain | 我々 |
|---|---:|---:|---|
| A2 `cons_*`(4経路の median/mean/std/range/符号一致) | 15 | **43.0%** | ❌(平均系のみ、median/std/range/符号一致は無い) |
| M2 `blend035_*`(0.65·full249+0.35·M2) | 3 | 22.3% | ❌(exp249sg×warpsg 版のみ) |
| UPF | 10 | 6.9% | ❌ |
| FG2 | 26 | 2.8% | ❌ |
| STRIDE 経路 | — | (A2 の1本) | ❌(exp281 の U-beam のみ) |

### 7-2. C(集約再構築)が効かなかった理由

`blend_quadm2_sg_d` / `src_stack_quadm2_mean` は **gain 26.8% を取ったのに RMSE を動かさなかった**。
機序は明快で、**SDF を抜いた quad 族は既存の tri 族(`blend_tri_sg_d` / `src_stack_tri_*`)と
定義が完全一致する**(§3)ため、B strict の時点で既に「非SDF版の集約列」が入っていた。
C が足したのは実質「tri に M2 を1本足した平均」だけで、M2 は `m2_base_d` として既に露出済み。
→ **gain は相関列間で恣意的に付け替わるだけで、正味情報は増えていなかった**
([[exp283-attribute-by-control-not-gain]])。

### 7-3. 実務上いちばん危険な発見

**列を名前で落とすアブレーションは信用できない。**
v6arm で `--drop-cols '*sdf*'` を実行すると、**gain の 55.5% を占める集約列 11列が生き残る**。
これで「SDF を抜いた」と称して A/B を取ると、0.317ft ぶんの効果を取り逃がす。
集約列(mean / median / std / stack)は**材料の名前を持たない**ので、
**必ず生成コード側から依存を辿る**必要がある([audit_sdf_columns.py](audit_sdf_columns.py) は
`train_modelb.py` の該当行を文字列一致で裏取りしてから分類している)。

### 7-4. 次にやること

- ✅ **閉じた**: 「SDF を GBDT から抜いて線形層に残す」(前回の提案①)= 利得ゼロ。
- ★**残る唯一の軸**: **A2 `cons_*` 族の移植**(D の gain 43%、コードは
  [a2_deploy.py](../../yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/code/a2_deploy/a2_deploy.py) 582行に完備)。
  我々は full249 / WARP / HMM の3経路を持っているので、**STRIDE 抜きの3経路版なら手持ちだけで作れる**。
  `median` / `std` / `range` / `sign_agree` は我々の特徴集合に**一つも無い**。
- 副次: SDF アームを exp264 argmin(8.083)から exp284 fused(7.451)に差し替えると
  ブレンドが 6.361 → 6.234 と **0.127 改善する**(§6-2 参考)。これは ModelB の再学習不要。
