# exp011 — 物理モデルNB の「実際に使われる処理だけ」版 + 同一性検証

> 元NB: [`pub_nb/rogii-wellbore-tvt-physical-model.py`](../../pub_nb/rogii-wellbore-tvt-physical-model.py)(v12)
> 動機: 元NBには **submission に一切使われない dead code(beam)** が含まれる([docs 解説](../../docs/pub_nb_tvt_physical_model_analysis.md) §1.4)。
> 実際に提出値を作る処理だけを残した最小版を作り、**元NBと同一の予測を出すか実測検証**する。

## 提出値の作られ方(元NB main ループ)

| 井の種類 | 使う処理 | 出力 |
|---|---|---|
| 可視井(well id ∈ train) | 物理モデル `tvt_from_contacts` | `tvt_phys` |
| 隠れ井(本物のテスト) | PFアンサンブル `run_pf_lik_ensemble` | `tvt_pf` |

row 代入は **`tvt_phys` か `tvt_pf` のどちらかだけ**を読む。本物の隠しテストは全井が隠れ井なので
**本番 submission は 100% PF**(物理モデルは train限定列+id が要り発火しない。[docs](../../docs/pub_nb_tvt_physical_model_analysis.md) §2.2)。

### 削除した dead code(計算されるが submission に使われない)
- `BEAM_CONFIGS` / `beam_search` / `run_beam_ensemble` と main の `tvt_beam` 一式
  (元NB L314-321 で計算 → L323-332 の代入で**一度も読まれない**)。
- `from scipy.signal import savgol_filter`(beam 専用だった)。

予測ロジック(PF/物理の式・seed・ハイパラ)は元NBと**完全に同一**。

## ファイル

| ファイル | 役割 |
|---|---|
| [`predict_min.py`](predict_min.py) | **成果物**。使われる処理だけの最小版。Kaggle でも(`/kaggle/input`)ローカルでも(repo `input/`)動く。`run_predictions()` + `__main__` で `submission.csv` を書く |
| [`_ref_full_local.py`](_ref_full_local.py) | 検証用リファレンス。PF/物理は `predict_min` から import(byte同一)、**beam を逐語コピー**し、元NB main ループを逐語再現(`tvt_beam` を計算して捨てる、まで) |
| [`verify_identical.py`](verify_identical.py) | min と full の出力を id でマージし最大絶対差/完全一致を検査 + 真値で採点 |

## 検証方法

2モードで min(beam無)と full(beam有)の submission を比較:
- **normal**: 元NB既定。ローカル test3井は全て可視 → 物理経路。
- **hidden**: `force_hidden=True`。本物の隠しテスト(全井 hidden)を再現 → **PF経路**。

「適切なスコアリング」: ローカル test3井は train のコピーで真の TVT があるので、各モードを真値で pooled RMSE 採点。

```
../exp008/.venv/bin/python verify_identical.py 128
```

## 結果(NB忠実 128-seed, 14,151 行)

| モード | 同一性 (min vs full) | 真値 RMSE | 意味 |
|---|---|---|---|
| normal(可視→物理) | **max|Δ|=0.000e+00 / exact_equal=True** | 0.005251 | 物理モデル(可視リーク経路, 本番は不発火) |
| hidden(PF経路) | **max|Δ|=0.000e+00 / exact_equal=True** | **4.744942** | PFエンジン(本番相当) |

- **両モードとも 14,151 行が byte 単位で完全一致** → **beam 除去は予測に一切影響なし**を実証。
- hidden の PF RMSE 4.7449 は、元NB docstring の自己申告「Local avg: **4.71 ft**」とほぼ一致
  = **元NBを忠実に再現できている**裏付け(3井=`000d7d20`/`00bbac68`/`00e12e8b`、`000d7d20`はGR47%NaN)。

> 注: この local の 3井=可視サンプルなので、normal の 0.005 は物理リーク値、hidden の 4.74 はこの3井に限った PF値。
> **本番(隠し~200井)の PF honest pooled CV は別途 [exp009](../exp009/) で 9.45**(160井, リーク排除)と測定済。

## 結論

`predict_min.py` は元NBと**完全同一の予測**を出す(beam は確かに dead code だった)。これが本番で走らせるべき
正味のパイプライン = **物理(可視)+ PF(隠れ)**。次の伸びしろは [exp009](../exp009/) / [docs](../../docs/pub_nb_tvt_physical_model_analysis.md) の通り
PF を本線へ統合。
