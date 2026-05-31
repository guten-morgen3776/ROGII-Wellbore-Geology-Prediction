# ROGII - Wellbore Geology Prediction — データの関係まとめ

> 本資料は、コンペ `ROGII - Wellbore Geology Prediction` の **データ同士がどう繋がっているか**（ファイル構成・列・座標軸・予測タスクの関係）を 1 枚にまとめたもの。
> 数値はすべて `input/train/` の実データで検証済み（主に坑井 `000d7d20`、および全 773 train 坑井の集計）。
> 関連: [data.md](data.md) / [competition_summary.md](competition_summary.md) / [understanding_qa.md](understanding_qa.md) / 図解版 [data_relationships.html](data_relationships.html)

---

## 0. 30 秒サマリ

- データの単位は **「坑井（well）」**。1 坑井 = **8 文字ハッシュ**（例 `015fe0d2`）で識別され、`{hash}__horizontal_well.csv` ＋ `{hash}__typewell.csv`（train はさらに `{hash}.png`）が **1 セット**。
- **horizontal_well**（水平坑井＝本命）と **typewell**（垂直参照井＝お手本）は、**`TVT` という共通の物差し**で結びつく。これがこのコンペで一番重要な「関係」。
- 予測対象は horizontal_well の **`TVT`**。`TVT_input` が **NaN** の行（＝ PS 点より先＝評価ゾーン）を当てる。
- horizontal_well の各点の **GR 波形**を typewell の **GR–TVT バーコード**に照合して TVT を読む、というのが基本構図。

```
                    ┌──────────────────────────┐
   id = {well}_{行} │  sample_submission.csv   │  ← 予測対象の行リスト
                    └────────────┬─────────────┘
                                 │ id を行に分解
   ┌──────────────────────────┐  │  共通の物差し  ┌──────────────────────────┐
   │ {well}__horizontal_well   │  │   = TVT 軸    │ {well}__typewell.csv      │
   │ MD,X,Y,Z,GR,TVT(_input)   │◄─┴──────────────►│ TVT, GR, Geology          │
   │  水平・座標あり・GR欠損多  │   GR を TVT で照合 │ 垂直・座標なし・GR欠損なし │
   └──────────────────────────┘                  └──────────────────────────┘
```

---

## 1. ファイル構成と「セット」の関係

```
input/
├── train/   773 坑井 × 3 ファイル（horizontal_well / typewell / png）
├── test/    本番 約200 坑井 × 2 ファイル（horizontal_well / typewell、png なし）
│            ※ 公開されているのは train から数本コピーしたサンプルのみ。
│              提出を再実行すると本物の隠しテストに差し替わる。
├── sample_submission.csv
└── AI_wellbore_geology_prediction_task_en.pptx   タスク解説スライド
```

| データセット | horizontal_well | typewell | png | 坑井数（実測） |
|---|:---:|:---:|:---:|---|
| train | ✓ | ✓ | ✓ | **773** |
| test（公開サンプル） | ✓ | ✓ | ✗ | 3（= train のコピー） |
| test（本番・隠し） | ✓ | ✓ | ✗ | 約 200 |

- **同じハッシュ**を持つ 2〜3 ファイルが 1 坑井のデータ。`__horizontal_well` と `__typewell` は **常にペア**で存在する。
- `sample_submission.csv` の id 集合（公開サンプルで 14,151 行）が、そのまま予測すべき行集合。

---

## 2. エンティティ関係図（ER）

```mermaid
erDiagram
    SAMPLE_SUBMISSION ||--|{ EVAL_ROW : "id = well_行index"
    WELL ||--|| HORIZONTAL_WELL : "1坑井1ファイル"
    WELL ||--|| TYPEWELL : "1坑井1ファイル"
    WELL ||--o| PNG : "trainのみ"
    HORIZONTAL_WELL ||--|{ EVAL_ROW : "TVT_input が NaN の行"
    HORIZONTAL_WELL }o--|| TYPEWELL : "TVT 軸を共有して照合"
    TYPEWELL ||--o{ TYPEWELL : "近隣坑井が同一typewellを共有"

    HORIZONTAL_WELL {
        float MD "測定深度(ft) 行=1ft刻み"
        float X "東西座標(ft)"
        float Y "南北座標(ft)"
        float Z "実深度TVD(ft, 海面下=負)"
        float GR "ガンマ線(API) 欠損多"
        float TVT "目的変数(trainのみ)"
        float TVT_input "TVTのコピー, 評価ゾーンはNaN"
        float ANCC_BUDA "地層トップ6列(trainのみ)"
    }
    TYPEWELL {
        float TVT "深度インデックス(全区間既知)"
        float GR "縦方向GR(欠損なし)"
        string Geology "地層ラベル(test では列ごと無し)"
    }
```

---

## 3. 列の対応表（train ↔ test で何が消えるか）

### `{well}__horizontal_well.csv`

| 列 | 意味 | train | test | 役割 |
|---|---|:---:|:---:|---|
| `MD` | Measured Depth（坑井総延長, ft） | ✓ | ✓ | 行 = 1ft 刻みの進行距離 |
| `X` | Easting（東西, ft） | ✓ | ✓ | **空間位置**（オフセット井探索） |
| `Y` | Northing（南北, ft） | ✓ | ✓ | 同上。水平坑井は主に Y 方向へ進む |
| `Z` | TVD（海面下鉛直深度, ft, 負） | ✓ | ✓ | **実深度**。TVT とは別座標 |
| `GR` | Gamma Ray（API） | ✓ | ✓ | **照合のカギ**。NaN 多数（例: 43%） |
| `ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA` | 各地層トップの予測深度（Z 系） | ✓ | ✗ | train 専用の補助情報 |
| `TVT` | **目的変数**: 各 1ft の地質位置 | ✓ | ✗（隠匿） | y（教師信号） |
| `TVT_input` | TVT のコピー。**評価ゾーンは NaN** | ✓ | ✓ | 既知アンカー＋予測対象の印 |

```
TRAIN列: MD,X,Y,Z,ANCC,ASTNU,ASTNL,EGFDU,EGFDL,BUDA,TVT,GR,TVT_input
TEST 列: MD,X,Y,Z,GR,TVT_input          ← TVT も 地層トップ6列も 無い
```

### `{well}__typewell.csv`

| 列 | 意味 | train | test |
|---|---|:---:|:---:|
| `TVT` | 深度インデックス（horizontal_well の TVT と同じ物差し。**全区間既知**） | ✓ | ✓ |
| `GR` | 縦方向のガンマ線シグネチャ（**欠損なし**） | ✓ | ✓ |
| `Geology` | 地層ラベル（`ANCC`,`BUDA` など） | ✓ | **✗（列ごと無し）** |

> test の typewell は `TVT,GR` の 2 列だけ（`Geology` は与えられない）。地層ラベルが要るなら GR から自前で推定する必要がある。

---

## 4. 中核の関係：`TVT` が horizontal_well と typewell をつなぐ

このコンペの全ての鍵は **「TVT という共通座標」**。

- horizontal_well の各点は「自分が地質的に TVT のどの高さにいるか」を表す `TVT` を持つ（評価ゾーンでは未知）。
- typewell は「TVT が分かっている縦方向の GR プロファイル（お手本）」。**全 TVT で GR が既知**。
- よって **「horizontal_well の GR 波形 ＝ typewell の どの TVT 区間の GR 波形か」を照合**すれば、その点の TVT が読める。

```
水平坑井（評価ゾーン）：GR は測れるが TVT 不明
        │  GR 波形を
        ▼  typewell の GR–TVT バーコードに照合
一致した TVT が、その点の予測 TVT
```

### 実データでの検証（`000d7d20`）

| 確認した関係 | 結果 | 含意 |
|---|---|---|
| 同一 TVT での GR を両坑井で比較 | 相関 **r = 0.77**、GR 差 std 14.4 | 「同じ地層を**別の場所**で測った」ので似るが一致しない → DTW/相互相関が要る |
| typewell の TVT 範囲（`000d7d20`） | 11224〜11871 ft、**0.5ft 刻み**、1296 行 | 縦に全層を貫く |
| horizontal_well の TVT 範囲（同） | 約 11236〜11756 ft | 一部の層だけ沿う（typewell の方が広い） |

> **注**: ファイル名は 1 坑井 1 typewell だが、**近隣の複数坑井が同一 typewell を共有**することがある（地層トップ TVT が完全一致するグループが存在）。typewell は「その地域クラスタの参照井」と捉えるのが正しい。

---

## 5. `TVT` と `TVT_input` の関係（＝評価ゾーンの定義）

**中身は同じ TVT。違いは「いつ NaN になるか」と「役割」だけ。**

| | `TVT_input` | `TVT` |
|---|---|---|
| 役割 | 使ってよい**入力特徴量** | 当てたい**正解ラベル** |
| 既知区間（PS 点まで） | 値あり | 同じ値あり（コピー） |
| 評価ゾーン（PS 点以降） | **NaN**（予測対象の印） | 正解値（**train のみ**） |
| test に存在するか | ✓ | ✗（列ごと無い） |

```
行index   TVT_input      TVT
 0        11236.02       11236.02   ┐ 既知区間（PS点まで）= 1442点
1441      11747.37       11747.37   ┘ → 2列は完全に同じ値
────────────────────────────────────  ← PS点(Prediction Start)
1442      NaN            11747.38   ┐ 評価ゾーン = 3836点
5277      NaN            ...        ┘ → TVT_input は NaN, TVT に正解(train)
```

- **評価ゾーン = `TVT_input.isna()` が True の行**。`000d7d20` では 行 1442〜5277 の **3836 点**。
- なぜ 2 列に分けるか:
  1. `TVT_input` は予測に必須の**アンカー**（PS 点で地質的にどこにいたかの出発点）。test でも必ず手に入る。
  2. 答え `TVT` を別列にして評価ゾーンだけ隠すことで、**リークなく**「使ってよい既知部分」を渡せる。
- **鉄則**: 評価ゾーンの `TVT` は絶対に特徴量へ入れない（カンニング＝リーク）。

---

## 6. 提出フォーマットとの関係（id ↔ 行 ↔ 評価ゾーン）

```
sample_submission.csv
id,tvt
000d7d20_1442,0.0      ← {well} _ {0始まり行index}
000d7d20_1443,0.0
...
```

- `id = {WELLNAME}_{row_index}`。`row_index` は **horizontal_well.csv の 0 始まり行番号**で、**`TVT_input` が NaN の行に一致**する。
- 出力する `tvt` = 予測した TVT（絶対値）。全テスト坑井の評価ゾーン行をすべて出力。
- 評価指標 = 全予測点をプールした **RMSE**（`dTVT = manualTVT − predictedTVT`）。

---

## 7. 地層（formation）の関係：トップ6列 ↔ Geology ↔ TVT 軸

地層は浅い→深いの順に積み重なる **レイヤーケーキ**（断層で曲がる/割れる）。

```
浅い  ANCC    ← 最上位の地層トップ          GR 中間
      ASTNU   (U/L = Upper/Lower と推定)    GR 中間
      ASTNL                                 GR 低い(きれいな岩)
      EGFDU                                 GR 中間
      EGFDL                                 GR 高い(泥岩)
深い  BUDA    ← 最下位(Buda石灰岩)          GR すごく低い
```

| 登場場所 | 形 | 意味 |
|---|---|---|
| horizontal_well の `ANCC…BUDA` 6 列 | 各地層トップの **Z（実深度）** | train 専用。坑井に沿って Z が変動（＝地層が傾斜） |
| typewell の `Geology` | 連続した **TVT 区間**のラベル | 「TVT のどこからどこまでがどの層か」 |

- 主要 6 層 `ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA` は horizontal_well のトップ列名と一致。
- typewell の `Geology` には他に `OLMOS, MNSS, LBHL, LTHL, LTGT` などの**希少ラベル**も出る（`000d7d20` の例: ANCC 348, ASTNL 146, BUDA 96, EGFDL 121, … LBHL 74, LTGT 28 行）。
- **GR ↔ 層の関係は強いが、GR ↔ TVT 単点は多義的**（`000d7d20`: GR–TVT 相関 r=−0.51 と弱い、GR–層 η²=0.63 と強い）。単一 GR 値は複数層に出現するため、**1 点 lookup ではなく波形（窓・系列）で照合**する必要がある。

---

## 8. `Z`（実深度）と `TVT` の関係

| 軸 | 比喩 | 性質 |
|---|---|---|
| `Z`（実深度 TVD） | 束が傾き断層でズレた**現実** | 同じ地層でも坑井内で Z が大きく動く（`000d7d20` で地層トップ Z が 124.8ft 変動） |
| `TVT` | 束を**水平に積み直し**た世界での深さ | 同じ地層は同じ TVT で揃う（傾斜・断層の歪みを除去） |

- `000d7d20`: TVT ≈ 11236〜11756、Z ≈ −9756〜−9259。`TVT − |Z|` は 1977〜2102 と一定でない → TVT は Z の単純な平行移動ではない。
- TVT=0 はデータ推定で「海面より約 2000ft 上＝地表（掘削基準面）」付近。ただし **TVT は坑井（+typewell）ごとのローカル座標**で、全地域共通の絶対座標ではない（同じ ANCC トップでも坑井間で TVT が 9782〜12208ft とばらつく）。
- 実務上は **TVT=0 の物理位置を知る必要はなく、「水平坑井とその typewell が同じ物差しを共有している」点だけが効く**。

---

## 9. 空間（X, Y）と「オフセット井」の関係

- horizontal_well は `X, Y` で地表平面上の位置を持つ（typewell は座標を持たない縦ログ）。
- `X, Y` で近い坑井（**オフセット井**）は、似た地層傾斜の挙動を示す。対象井の評価ゾーンの傾向を、近傍 train 坑井の既知 TVT から借りられる。
- 近隣坑井は **同一 typewell を共有**することがある（§4 の注）。空間的近傍が typewell 共有とオフセット予測の両方の土台。

---

## 10. 評価ゾーンの統計的性質（773 坑井集計）と予測への含意

| 観測 | 数値 | 含意 |
|---|---|---|
| 評価ゾーンで層またぎ 0 回 | **87.6%**（≤1 回で 90.8%） | ほとんどの坑井は 1 層に留まる → 層分類より**層内ドリフト**が本丸 |
| PS 点からの最終ドリフト `|TVTend−TVTps|` | 中央値 11ft / 90%点 32ft / 最大 104ft | 同じ層でも TVT は数〜数十 ft ずれる |
| persistence（PS 点 TVT を横引き）RMSE | 中央値 10.7ft / 平均 12.8ft | これが削るべきベースライン |
| GR は NaN 多数（horizontal_well） | 例: 43% | 補間・欠損フラグの扱いが必要（typewell の GR はきれい） |

**結論**: 勝負どころは「flat persistence の RMSE をどれだけ削れるか」。削りしろの大半は **層内の滑らかな TVT ドリフト**（坑井軌道 vs 地層傾斜 = dip）のモデリングにあり、GR 波形照合は層境界に近い少数坑井（約 12%）で効く。

---

## 付録: データ早見表（実測値）

| 項目 | 値 |
|---|---|
| train 坑井数 | 773 本（horizontal_well / typewell / png 各 773） |
| test 坑井数（本番） | 約 200 本（公開はサンプル 3 本＝train のコピー） |
| データステップ | horizontal_well 1ft / typewell 0.5ft |
| 1 坑井の行数（例 `000d7d20`） | 5278 行（うち評価ゾーン 3836 点、既知 1442 点） |
| 主要地層 | ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA（＋希少 OLMOS/MNSS/LBHL/LTHL/LTGT） |
| 単位 | すべて feet（GR は API） |
| 目的変数 / 指標 | `TVT`（ft） / RMSE |
| 共通キー | 8 文字ハッシュ（ファイル名） / TVT 軸（horizontal_well ↔ typewell） / id=`{well}_{行}`（提出） |
