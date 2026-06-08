# Offset Universal-Kriging プロセス・ビジュアライザ(exp004 平面との差分つき)

[`EXP/exp021`](../../EXP/exp021/) の **オフセット井 Universal Kriging による TVT 予測**

```
TVT = -Z + form_f(X,Y) + b_f
      └既知┘  └**地層トップ面の推定器**┘  └PSで校正(既知ゾーン)┘
```

が、1 坑井について **どう組み立てられるか** を、近傍探索 → 点群キャップ → バリオグラム →
平面/UK 面 → クリギング重み → form_f 復元・分解 → 6地層統合 → 後処理 の順に 1 ステップずつ
眺める Streamlit アプリ。[`viz/viz_offset`](../viz_offset/)(exp004 = IDW 平面版)の姉妹で、
**exp004(IDW 平面)との差分を徹底的に可視化**することに主眼を置く。

> exp021 が exp004 から変えたのは **`form_f(X,Y)` の推定器だけ**:
> 「IDW 重み付き1次平面」→「**Universal Kriging**(バリオグラムで空間相関を表した最適内挿)」。
> その他(PS アンカー / 6地層 knerr 加重 / drift cap / flat ブレンド / damp / N_CAP=200)は
> **据え置き** → これは「推定器だけが違う厳密な A/B」。本アプリは plane と UK を**同一点で併走**させる。

## 起動

```bash
# リポジトリ直下から
streamlit run viz/viz_offset_kri/app.py
```

サイドバーで **対象坑井**(既定 `d41beaf2`)と **K / BLEND_L / DRIFT_CAP / N_CAP**(exp021 のハイパラ)を選ぶ。
初回のみ train 全 773 坑井から reference(地層トップ点群)を構築し `viz_offset_kri/.cache/*.parquet`
にキャッシュ(数十秒)。バリオグラムは [`EXP/exp021/partA_variogram.json`](../../EXP/exp021/partA_variogram.json)
(exp021 Part A が train 全体から global fit した resid_fit)をそのまま読む。

### おすすめ坑井

| 坑井 | UK | 平面 | flat | 用途 |
|---|---|---|---|---|
| `d41beaf2`(既定) | **2.3** | 12.0 | 16.3 | UK が平面に**大勝ち**(残差クリギングが効く好例) |
| `a622ce4d` / `b5aa9634` | ~3 | ~13 | ~13 | 同上 |
| `0a57a29c` / `c6c96179` | 6.7 / 7.2 | 4.9 / 2.3 | 7.0 / 8.8 | 平面が既に良く UK が**僅かに負け**(対照) |

## ステップ(タブ)。★ = exp004→exp021 の差分の核心

| ステップ | 内容 |
|---|---|
| ① **全体像** | 式と問題設定。**紫=exp004 平面 / 青=exp021 UK / 灰=flat** を真値と同時に表示。 |
| ② **近傍探索** | median (X,Y) で K 近傍を選ぶ。**UK 化しても不変**(exp004 と同一機構)。 |
| ③ **点群+間引き** | `STEP=25` 点群 → **N_CAP=200 等間隔間引き**(plane/UK 共通=公平な土俵)。右に IDW 重み `pw`(平面が使う)。 |
| ④ **バリオグラム★** | UK の心臓。残差 `γ(h)`(地層別)・nugget/sill/range。**生場 ×70 発散(→OK 破綻)vs 残差 sill(→UK)** の正規化成長。坑井間隔との比較。異方性アーティファクトの注記。 |
| ⑤ **平面→UK 面★** | 同じ点群に当てた **3D: 剛直な平面(紫)vs 点へ吸い付く UK 曲面(青)**。下に **UK−平面 の差(平面ヒートマップ)** と対象井の軌跡。 |
| ⑥ **クリギング重み★** | target 1点を予測する重み。**IDW=全点正・距離のみ vs UK=局所的・負あり(遮蔽効果)**。両者 Σ=1。target は軌跡上をスライダで移動。 |
| ⑦ **form_f 分解★** | 厳密分解 **UK = トレンド面 `f·β̂`(平面族)+ 残差クリギング `γ₀ᵀΓ⁻¹r`**。水色の帯が **exp004 が捨てている残差補正**。下流ドリフトを plane/UK/真で比較。 |
| ⑧ **6地層統合+b_f** | `wts∝1/(knerr+1)` 加重平均(exp004 と同一)。**knerr を UK vs 平面で棒比較**。 |
| ⑨ **後処理** | drift cap → flat ブレンド → damp(exp004 と同一)を UK 予測に適用。 |
| ⑩ **結果** | UK / 平面 / flat / 真値の最終予測と評価ゾーン誤差。per-well 勝敗 + 全773井 pooled。 |

## 差分の要点(④⑤⑥⑦ が答える)

- **④ 相関の測り方**: IDW は「近いほど重い」を *仮定*。UK は残差バリオグラムで「**何 ft まで相関するか**」を
  *データから測る*。残差は ~8500ft 相関 = 坑井間隔(468ft)を超える → 対象井でも補正が効く。生場は ×70 発散
  (トレンド支配)なので **Ordinary でなく Universal**(トレンド内蔵)が正しい。
- **⑤ 面の形**: 平面は剛直な 1 枚板で点群の残差を捨てる。UK は点に吸い付き間で曲がる曲面。
- **⑥ 重みの作り方**: 平面は全点正・距離のみ。UK は局所的で**負の重み(遮蔽効果)**を持つ。両者とも Σ=1。
- **⑦ 厳密分解**: `UK = (GLS の1次トレンド面) + (残差クリギング補正)`。第1項は exp004 と同じ平面族、
  **第2項こそ exp004 が完全に捨てている量**で UK の利得の源泉。`max|trend+resid − UK| ≈ 3e-11`(下記スモーク)。

## 構成

```
viz_offset_kri/
├── app.py             … Streamlit(①〜⑩の過程, ★が差分の核心)
├── kriging_engine.py  … exp021 UK を忠実再現し、同一点で exp004 平面も併走させ trace を返すエンジン
├── README.md
└── .cache/            … reference(ref/cloud)の parquet キャッシュ(.gitignore 済)
```

## 忠実性

`kriging_engine.predict_well_traced()` は [`exp021_offset_uk.predict_well`](../../EXP/exp021/exp021_offset_uk.py)
と **ロジック・定数(K=3, L=40000, STEP=25, DRIFT_CAP=100, MIN_NB_PTS=10, N_CAP=200, RIDGE=1e-6,
バリオグラム=partA_variogram.json)を一致** させてある。スモークテストで

- `max|pred_final_uk − exp021.predict_well| = 0`(exp021 とビット一致)
- `max|trend+resid − UK_form_f| ≈ 3e-11`(⑦の厳密分解の検算)

を確認できる:

```bash
python viz/viz_offset_kri/kriging_engine.py d41beaf2   # 末尾に照合結果を表示
```

平面側は exp021 と同じ N_CAP=200 でキャップした点に IDW 重み付き WLS をかけた **「plane-capped」**
(exp021 README が `plane-capped=12.2930 ≈ exp004 full-cloud 12.2919` と確認した、推定器だけの公平な A/B)。

## メモ

- 対象は **train 坑井のみ**(TVT 真値と地層トップ列が必要)。reference・バリオグラムも train から作る(リーク制御)。
- 全773井 honest CV: pooled 平面 **12.29 → UK 10.86(−1.43ft, −11.6%)**、511/773 井で UK 改善
  (per-well 中央値 −0.79ft)。500ft 以内にオフセット井が無い359井でも UK−平面=−1.12ft
  → 利得の大半はリーク非依存の本物の空間構造(詳細は [`EXP/exp021/README.md`](../../EXP/exp021/README.md))。
- per-well では UK が負ける井も 262/773 ある(`0a57a29c` 等)。pooled の勝ちと per-well の勝敗は別。
- 必要パッケージ: `streamlit`, `plotly`, `pandas`, `numpy`, `scipy`, `pyarrow`(キャッシュ)。
```
