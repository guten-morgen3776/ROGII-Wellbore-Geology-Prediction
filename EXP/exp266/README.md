# exp266 — full249 LGBM を「チーム共有 typewell fold」で再学習して 773 CV を測り直す

> ユーザ依頼(2026-07-22): CV の group key を [docs/typewell_cv_share/typewell_group_5fold.csv](../../docs/typewell_cv_share/typewell_group_5fold.csv)
> に統一するとチーム方針が決まった。full249 側を exp266 として実装し 773 CV を計測する。

## 0. 結論

| | pooled RMSE | level | swing | 型井リーク |
|---|---:|---:|---:|---:|
| **★本線 CV(共有 typewell fold)** | **8.3426** | 6.3309 | 5.4331 | 0.0% |
| 対照 CV(旧 `groups=well`, 同一ハーネス) | 7.8842 | 5.8422 | 5.2942 | 98.1% |
| 参照: 出荷5モデル推論(exp242) | 7.8770 | 5.8337 | 5.2929 | 98.1% |
| 参照: 同レシピ再学習(exp244 K249) | 7.9231 | 5.778 | 5.288 | 98.1% |

1. **full249 の正しい 773 CV は 8.3426**。旧 fold の 7.884 は **+0.458 ft 楽観**だった。
2. 🟢 **対照 arm が 7.8842 で再現**(出荷推論 7.8770 / exp244 再学習 7.9231 の間)= ハーネスは正しい。
   つまり +0.458 は**実装差ではなく型井リークそのもの**。
3. ★**楽観の 80% は level(井別オフセット)**。RMSE² 分解で level が 34.13→40.08(+5.95)、
   swing が 28.03→29.52(+1.49)。同じ型井群 = **同じ絶対 TVT datum を共有する油田区画**なので、
   リークが渡していたのは主に「その井の絶対レベル」だった
   ([docs/typewell_cv_share/README.md](../../docs/typewell_cv_share/README.md) の
   「within a group ... one group shares one absolute TVT datum」と機序が一致)。
4. fold2 だけ 11.76 と突出(他は 6.58〜7.92)。**同じ油田の井が train に1本も無い群**が集まった fold で、
   これが本来の外挿難易度。旧 fold ではこの困難が 5 fold に均されて見えなくなっていた。

★**新旧 CV の差を「良くなった/悪くなった」と読んではいけない**。fold を変えると分割も乱数実現も
同時に動くので、これは**測定値の移動**であって手法の優劣ではない。

![exp266 結果](exp266_refold_cv.png)

## 1. 背景 — なぜ測り直すのか

full249 系(exp242 / exp244 / exp249 / exp262 ModelB)は yiyu 公開NB由来の
`GroupKFold(5, groups=well)` を引きずっている。この分割では
**valid 井の 98.1% が「同じ型井・同じ油田の井」を train 側に持つ**(exp262 で監査)。
型井グループは地理的な油田区画でもある(群内中央距離 6,631ft vs 群間 61,205ft)ため、
これは単なる型井の重複ではなく**同一フィールドの答えを見ながら測っている**ことになる。

共有 fold では同じ指標が **0.0%**。

## 2. 🔴 途中で判明した重要な事実 — 「共有 fold」を名乗る CSV が2つある

| ファイル | 群キー | 群数 | 型井リーク(実測) |
|---|---|---:|---:|
| `docs/typewell_cv_share/typewell_group_5fold.csv` ★採用 | ラグ整合マッチ(datum ずれを戻して照合) | **54** | **0.0%** |
| `yiyu_/rogii_5fold_OOF/well_id_fold.csv` | `md5(round(typewell.GR,2).tobytes())` | 752 | **92.9〜98.7%** |

両者の一致率は **20.1%**(偶然一致=20%)。後者は README で「typewell GroupKFold」を名乗るが、
群が 752 個(>1井の群は13個・34井のみ)しか出ない。**同じ物理型井が別の深度窓・別の TVT datum で
配られている**ため、GR 配列のバイト一致では重複が取れないから。
これは [docs/typewell_cv_share/README.md](../../docs/typewell_cv_share/README.md) §2 が
「Exact GR-series match (rounded) → 752」として名指しで否定している手法そのもの。

→ **`well_id_fold.csv` は実質 `groups=well` と同じ**であり、チーム標準にしてはいけない。
CLAUDE.md「CV 分割の鉄則」にも警告として明記した。

## 3. 方法

- 入力 = [exp242 の Xy.parquet](../exp242/artifacts/full/Xy.parquet)(3,783,989行 × 249特徴 + target/well/id)。
  **特徴は fold 非依存**なので再生成不要(exp242 の生成に 153分かかっている)。
- 学習レシピ = [exp244 run_prune.py](../exp244/run_prune.py) と**完全同一**(= manifest.json の出荷 `lightgbm_params`):
  `lr0.02 / n_est8000 / leaves127 / mcs80 / ss0.8 freq1 / cs0.6 / α1.0 λ10.0 / max_bin256 / seed=42+fold / early_stopping=200`。
- **違いは fold 割当だけ**の clean A/B を**同一セッション・同一マシン**で2本走らせる:
  - `well` … 行レベル `GroupKFold(5, groups=well)` (旧・対照)
  - `csv` … 共有 typewell fold (本線)
- target は drift(`TVT − last_tvt`)。last_tvt は予測にも真値にも同じ定数として乗るので
  **drift 空間 pooled RMSE = 絶対TVT 空間 pooled RMSE** で数値同一。

```bash
VENV=EXP/exp008/.venv/bin/python
$VENV EXP/exp266/run_refold.py --arms well csv --out main     # 本番
$VENV EXP/exp266/plot_results.py --out main
```

## 4. 監査ゲート(学習前に必ず通す)

[foldmap.py](foldmap.py) の `audit()` が3点を print し、本線で1つでも落ちたら学習を中止する。

| ゲート | 期待値 | 実測(csv arm) |
|---|---|---|
| flat persistence pooled | 15.9099 | **15.909853 OK** |
| fold が 773 井を過不足なく分割 | 155/155/155/154/154 | **OK(未割当0)** |
| 行の fold 被覆 | 3,783,989 行すべて | **OK(未割当0行)** |
| typewell_group が fold をまたぐ | 0群 | **0群 / リーク 0.0%** |

対照 `well` arm は当然リーク 98.1% で、これは想定内(だから対照)。

## 5. 結果

### 5.1 pooled(773 honest OOF)

| arm | fold key | pooled RMSE | level | swing | 型井リーク | 学習時間 |
|---|---|---:|---:|---:|---:|---:|
| `well` | 行レベル `GroupKFold(5, groups=well)` | 7.8842 | 5.8422 | 5.2942 | 98.1% | 1652s |
| **`csv`** | **共有 typewell fold** | **8.3426** | **6.3309** | **5.4331** | **0.0%** | 997s |
| | | **Δ +0.4584** | +0.4887 | +0.1389 | | |

### 5.2 fold 別

| | fold0 | fold1 | fold2 | fold3 | fold4 |
|---|---:|---:|---:|---:|---:|
| `well` | 7.09 | 7.91 | 7.60 | 8.30 | 8.45 |
| `csv` | 6.58 | 7.92 | **11.76** | 7.88 | 6.67 |

`csv` の fold 分散が桁違いに大きい(6.58〜11.76 vs 7.09〜8.45)。**fold2 が本来の外挿難易度**で、
旧 fold ではこれが均されて見えていなかった。fold 別 best_iter も 1661/910/3054相当/…と大きく振れる。

### 5.3 楽観の中身 — 80% は level

RMSE² は level² + swing² に直交分解できる(実測で厳密に一致)。

| | level² | swing² | 計 = RMSE² |
|---|---:|---:|---:|
| `well` | 34.13 | 28.03 | 62.16 (=7.884²) |
| `csv` | 40.08 | 29.52 | 69.60 (=8.343²) |
| 増分 | **+5.95 (80%)** | +1.49 (20%) | +7.44 |

型井群は**同じ絶対 TVT datum を共有する油田区画**なので、リークが渡していたのは主に
「その井の絶対レベル」。形状(swing)はほとんど漏れていなかった。
これは [docs/typewell_cv_share/README.md](../../docs/typewell_cv_share/README.md) の
「within a group the bottom of the typewell slice is identical for 100% of the cases
— one group shares one absolute TVT datum」と機序が一致する。

### 5.4 ハーネス健全性

対照 arm が **7.8842** で、出荷5モデル推論 7.8770(exp242)と同レシピ再学習 7.9231(exp244)の
**間に収まった**(LightGBM のスレッド非決定性による既知の再現帯)。
→ +0.4584 は実装差ではなく**型井リークそのもの**と言える。

## 5.5 crash からの復旧について

2026-07-22 実行中に PC が落ち、`csv` arm の完了2 fold を失った。以後の対策として
fold ごとの `_ckpt_{arm}.npz` 保存と `results.json` の引き継ぎを実装済み
(再実行すると完了 fold は自動スキップされる)。

## 6. 留保

- **fold を変えると seed の意味も変わる**。seed は `42+fold` で fold 番号の関数なので、
  中身が違う fold に同じ seed が当たる = 分割差と乱数実現差が交絡する。単発 run の差を
  そのまま効果量として読まないこと([[warp-ab-variance-floor]] と同じ論法)。
- **early stopping が val fold を見ている**(出荷レシピのまま)。両 arm で同条件なので A/B は成立するが、
  絶対値はわずかに楽観。
- **249特徴のうち surface/dense imputer 系は train 全井から作られている**。特徴生成が fold 非依存なので
  この経路のリークは fold を変えても残る(exp262 LEAK_AUDIT §B の実測では検出限界以下)。
