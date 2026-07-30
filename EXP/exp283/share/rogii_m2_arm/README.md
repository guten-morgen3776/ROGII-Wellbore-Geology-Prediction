# M2 arm — 局所線形 path-integral による TVT drift 予測

ROGII コンペ用の**第5アーム候補**。純幾何(**GR を一切使わない**)path-integral で、
既存の GR 系アーム(WARP / HMM / CNN-SDF)と機序が直交します。

配布物は `m2_arm.py` **1ファイル**だけです。依存は **numpy / pandas のみ**、
学習済み重みを持ちません(提出時に train 773井から場と κ をその場でフィット、約30-40秒)。

---

## 1. これは何か

出典は公開NB `dz-dtvt-eda.ipynb` の章9-12「v2」。我々の EXP/exp233 で移植して honest 評価し、
EXP/exp283 で既存スタックに投入しました。

```
TVT(row) = TVT_input(PS) + cumsum( κ · ( −dZ + ĉ_seg ) )
  ĉ_seg = D̂(x,y) · cos(az − θ₀)         θ₀ = 118.4°(地域アップディップ方位)
  D̂     = 局所線形 ridge(最近傍50ドナー・ガウス重み h=500ft・設計[1,dx,dy]・傾きのみ α=1)を
          773訓練井の「脱投影ドリフト場」上で内挿した切片
  κ     = ドナー距離5ビン + √(ラテラル位置)減衰 + θ_loc committee の線形係数
  gate      : |cos(az−θ₀)| < 0.35 のセグメントは増分0(flat 持続)
  committee : gate 発火 かつ |θ_loc − θ₀| < 60° のセグメントだけ、地層トップ面 ANCC の
              局所平面フィットで得た方位 θ_loc で ĉ を作り直す
```

## 2. 性能(773井 honest CV, pooled RMSE, drift 空間)

| モデル | RMSE | 備考 |
|---|---:|---|
| persistence(flat) | 15.9099 | 集計の検算用 |
| M1 kernel-mean kNN | 9.7576 | 公開LB 10.793 の版 |
| **★M2 局所線形+√pos+committee** | **9.3354** | **本命** |
| M3 = M2 + dual field | 9.3580 | M2 と wash。**使わない** |
| (参考)WARP | 11.0542 | |
| (参考)HMM | 11.0444 | |
| (参考)CNN-SDF | 8.0830 | |
| (参考)full249 | 7.9543 | |

★**単体順位より脱相関が価値**です。縮み成分を除いた残差相関(vs M2):

| vs | 残差相関 |
|---|---:|
| HMM | **0.134** |
| CNN-SDF | 0.177 |
| WARP | 0.224 |
| full249 | 0.411 |

## 3. 投入した結果(EXP/exp283)

| 構成 | 773 honest CV |
|---|---:|
| 凸ブレンド 4アーム(M2 なし) | 6.8019 |
| **凸ブレンド 5アーム(+M2、凍結重み `.25/.00/.15/.40/.20`)** | **6.6530** |
| GBDT スタック 411列(M2 なし) | 6.7807 |
| **GBDT スタック 431列(+M2 予測値 + cross 19列)** | **6.5766** |

- GBDT 側の利得 −0.2041 のうち、**M2 の正味は −0.1789**(残り 12.3% は既存の壊れた列の修理。対照実験で分離)
- ⚠**public LB は 5.939 → 6.143 と悪化**しました。M2 は public-unfavorable(gap +1.107)なアームなので、
  CV を取りに行く代わりに public を捨てる賭けになります。private を 773CV 基準で選ぶなら有効。

★**渡し方は「予測値」が正解でした。** M2 の内部量(材料15列)だけを渡す構成は −0.0687 しか出ず、
予測値+cross を渡す構成が −0.2041。木は1分岐1特徴なので**加重平均や累積積分を自力で作れない**ためです。

## 4. 使い方

```bash
# 移植が壊れていないかの自己検証(773井 LOO、約30秒)。上表の値を再現します
python3 m2_arm.py --comp-dir <競技データ> --selftest

# 訓練 773井の honest OOF(下流のブレンド/スタック用)
python3 m2_arm.py --comp-dir <競技データ> --oof m2_oof.npz

# test を予測して submission を書く(M2 単体提出)
python3 m2_arm.py --comp-dir <競技データ> --submission submission.csv
```

`<競技データ>` は `train/` `test/` `sample_submission.csv` を含むディレクトリ
(Kaggle なら `/kaggle/input/competitions/rogii-wellbore-geology-prediction`)。省略すると自動判定します。

ライブラリとして:

```python
import m2_arm

fit = m2_arm.fit(COMP_DIR)                 # 773井から場と κ を作る(約30秒)
o   = m2_arm.oof(fit)                      # honest OOF → dict(wid, n, drift)
p   = m2_arm.predict(fit, "<well>__horizontal_well.csv")
#  p["drift"] … PS からの TVT 変化(= 予測)。 TVT = p["anchor"] + p["drift"]
#  p["s"]     … PS の行 index。評価行は s+1 .. 末尾
```

**行順の契約**: `oof()` の `drift` は `sorted(glob("train/*__horizontal_well.csv"))` の井順に、
各井の評価行(PS 直後〜末尾)を MD 順で連結したものです。`n` に井ごとの行数が入ります。

## 5. ★honest 性の設計(ここを間違えると評価が壊れます)

M2 が正解 TVT に触るのは3箇所だけで、いずれも対象を除外します(実行時 assert 付き)。

1. ドナー場(セグメント係数)
2. ANCC 面(局所平面フィット)
3. κ(正規方程式 `A=ΣGᵀG` は井ごとに加法的なので `solve(A_full − A_own, y_full − y_own)`)

除外の単位は2通り選べます。

| `exclude` | ドナー数 | 性格 |
|---|---:|---|
| `"loo"`(**既定**) | 772井 | test 井は 773井をドナーにできるので、**deploy とほぼ同密度**=特徴分布が train/test で一致 |
| `"fold"` | 618井 | 下流の fold に情報が漏れるのを断てるが、deploy より20%疎で **M2 を過小評価**(単体 9.3354 → 9.8692) |

★**どちらにも別方向のバイアスがあります。** 下流で評価するときは両方測って併記してください。
我々の実測では、431列 GBDT スタックで LOO 6.5766 → fold-out 6.6355(**+0.0589 = 利得の約29%が消える**)。

```bash
# fold-out 版(foldmap は {"fold_of": {well: fold}} か {well: fold} の JSON)
python3 m2_arm.py --comp-dir <競技データ> --exclude fold --foldmap foldmap.json --oof m2_oof_foldout.npz
```

## 6. 内部量(任意)

`--materials` / `with_materials=True` で、κ を掛ける前の内部量15列(局所線形 D̂ / ドナー距離 /
κ ビン / proj / gate / θ_loc 回転 / 生の path-integral など)も取れます。

⚠**採用構成(431列)はこれを使っていません。** §3 のとおり材料だけ渡す構成は弱かったので、
研究用の任意出力という位置づけです。

## 7. 検証状況

- `--selftest` が §2 の値(9.7576 / 9.3354 / 9.3580 / persistence 15.9099)を **±3e-5 で再現**
- 本ファイルの出力は、EXP/exp283 で報告値を出した実装の成果物と **bit 一致**を実測確認済
  (LOO OOF / fold-out OOF / M3 OOF / 材料15列 / test 予測 いずれも max|Δ| = 0)
- 実行時間: 773井の fit が約30秒(M2 のみ)、test 1井あたり 0.1秒未満
