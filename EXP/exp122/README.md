# exp122 — CNN-SDF ヒートマップの「ローカル窓」版(現時点→次ステップ)+ SDF正解曲線の重ね描き

## 施策

exp042/exp092 で作っていた CNN-SDF の「型井GR × 水平GR の 2D ヒートマップ」は、
PS 先の評価ゾーン**全体**(≒700列 × 16ft ≈ 11,000ft)を一枚に詰めた **マクロ**ビューだった。
評価ゾーンの TVT は地層に沿ってほぼ一定([[exp116-tvt-egfdl-z-identity]] のとおり全域でも
ドリフトは ~10ft 規模)なので、マクロでは正解曲線がほぼ水平に潰れて、**局所の GR マッチ構造が
見えにくい**。

本 exp では、ユーザ要望に従い **PS と同じ発想で「現時点(current point)から次のステップまで」の
ローカル窓**でヒートマップを作る。現時点を PS から評価ゾーン内へ前進させながら、そこから前方
`window_ft`(既定 300ft, MD)ぶんの局所窓を切り、その上に **SDF 場の正解曲線(= SDF=0 等高線 =
真の TVT 軌跡)を重ねた**ヒートマップを生成する。とりあえず 10 井 × 5 窓 = **50 枚**作成。

- 実装: [make_local_sdf_heatmaps.py](make_local_sdf_heatmaps.py)
- 実行: `EXP/exp008/.venv/bin/python EXP/exp122/make_local_sdf_heatmaps.py --n-wells 10 --windows-per-well 5 --window-ft 300 --band-ft 40`
- 出力: [out/](out/) … `{well}_w{k}_md{MD}.png`(窓画像 50 枚)+ `{well}_overview.png`(文脈図 10 枚)+ `manifest.json`

## 軸とヒートマップの中身

- **縦軸(行)** = 型井 TVT を `[current_TVT − band_ft, current_TVT + band_ft]`(既定 ±40ft)の
  0.5ft グリッドに補間した GR。深いほど下。
- **横軸(列)** = 水平坑井 MD `[current_md, current_md + window_ft]` の 1ft ネイティブ。
- **現時点 TVT** = 窓先頭の真 TVT(窓の縦中心)。

各窓 = 1 枚の PNG に 4 パネル:

1. **SDF 場**(符号付き縦距離 ft = `h_TVT[col] − t_TVT[row]`)+ 正解曲線。
   SDF=0 の黒破線等高線も重ね、**緑の正解曲線と一致**することを自己検証(構成上恒等)。
   exp042 定義 `sdf=(h_tvt−t_tvt)/40, clip(-3,3)`([cnn_sdf_core.py:329](../exp042/cnn_sdf_core.py#L329))に忠実(表示は ft, クリップは ±band)。
2. **GR 共分散ヒートマップ(プレーン)** = 窓内 z スコアの外積 `z(t_GR)[i]·z(h_GR)[j]`。
   正の尾根(赤)= 同方向に振れる = マッチ候補。← 「現時点→次ステップのヒートマップ」そのもの。
3. **GR 共分散 + SDF 正解曲線**(重ねたヒートマップ)。← 要望の本体。
4. **GR 差 `|h_GR − t_GR|`**(viridis_r, 黄=小=マッチ)+ 正解曲線。CNN-SDF の実入力 `(h_GR−t_GR)/40` 相当。

`{well}_overview.png` は評価ゾーンの TVT 軌跡(緑)・PS 線(赤破線)・5 窓の位置(橙箱)を
示す文脈図。どの局所窓が評価ゾーンのどこに位置するかが一目で分かる。

## データの扱い(リーク無し)

- **train 773 井**を使用(評価ゾーンでも真 TVT を持つため正解曲線を描ける)。
- 正解曲線は **可視化のための重ね描き**で、モデルには一切渡らない → リークではない。
- 現時点は PS(`TVT_input` が NaN になる最初の行)から評価ゾーン末尾まで等間隔配置。w0 は PS 始点。
- 井選択: 評価ゾーン長 > `window_ft × 2.5` かつ窓内 GR カバレッジ > 0.6 を満たす井から、
  ドリフト大小を混ぜて多様性を確保(曲線が動く高ドリフト井を必ず含める)。
- GR 欠損(水平 ~40%)は MD 方向に線形補間。型井 GR は欠損なし、TVT グリッドへ補間(範囲外は NaN=空白)。

## 結果(観察)

- **near-flat が大多数**: 評価ゾーンの局所窓では真 TVT のドリフトが ~1–9ft と小さく、正解曲線は
  ほぼ水平。これは [[exp116-tvt-egfdl-z-identity]] / persistence ベースラインの強さと整合。
- **高ドリフト窓は曲線が明確に動く**: 例 `0dc5e64d_w3`(窓内ドリフト 27ft)では正解曲線が
  ~10840→10867ft に斜めに降下し、SDF 場のゼロ帯がそれに追従。局所で「GR 尾根が降下曲線を
  追えているか」を視認できる典型例。
- **共分散ヒートマップは rank-1(分離可)**: `z(t_GR)⊗z(h_GR)` は外積なので縦帯×横帯の格子状。
  正解曲線が**正(赤)領域を通る**かがマッチ良否の読みどころ。地質が合えば曲線上で
  `z(t_GR)≈z(h_GR)` → 共分散 ≈ `z(h_GR)²≥0`(赤)になるはず、という診断。
- マクロ([[exp092-heatmap-freq-decomp-no-help]])で「マッチ尾根は broadband/長波長に集中・細振動
  には測位情報なし」だった構造を、**1ft 高解像度の局所窓**で観察できる枠組みを用意した。

## 追加: ΔGR(平滑化GRの勾配)ヒートマップの平滑化スイープ

- 実装: [make_dgr_heatmaps.py](make_dgr_heatmaps.py)(既存ヘルパーを再利用)
- 実行: `EXP/exp008/.venv/bin/python EXP/exp122/make_dgr_heatmaps.py --sigmas 1,2,4,8,16`
- 出力: `out/{well}_w{k}_md{MD}_dGR.png`(既存窓と 1:1 対応、50 枚)+ `manifest_dgr.json`

ユーザ要望「元の GR に適度な平滑化をかけて **ΔGR** のヒートマップを、平滑化強度で数パターン」。
本プロジェクトの語法([[exp101-gr-pos-is-tvt-relabeled]])に従い **ΔGR = 深さ方向の GR 勾配
`d(GR)/d(depth)`**(レベルシフト不変)。微分はノイズを増幅するので、各 σ で **ガウシアン平滑化 →
1 次微分**(`gaussian_filter1d(order=1)`)を一括で行う。

各図 = 2 行 × σ パターン列(既定 σ=1,2,4,8,16 ft):
- 上段: **ΔGR 共分散** `z(Δt_GR)[i]·z(Δh_GR)[j]`。正(赤)= 勾配が同符号 = 形が一致。
- 下段: **|ΔGR 差(標準化)|** `|z(Δh_GR)[j] − z(Δt_GR)[i]|`。小(黄)= 勾配の大きさ・符号が一致。
- 各パネルに SDF 正解曲線を重ねる。型井勾配=per-TVT-ft / 水平勾配=per-MD-ft でスケールが違う
  (評価ゾーンは水平の TVT 変化が小さい)ため、突合せは **z 標準化**で行う。

観察: **σ=1–2ft では ΔGR がスケール不変な赤色雑音([[exp090-gr-spectrum-is-scale-free-redbnoise]])に
支配され格子状のノイズ**、σ=4–8ft で**コヒーレントな広帯域勾配構造**が立ち上がり正解曲線との関係が
見やすくなる(マクロの [[exp092-heatmap-freq-decomp-no-help]]「マッチ信号は broadband/長波長」を
勾配領域でも再確認)。σ=16ft は大局ブロックに潰れる。

注: ΔGR を「型井 vs 水平の GR 差 `h_GR − t_GR`(クロスウェル差)を平滑化したもの」と解釈する版も
容易に作れる(既存 4 パネル図のパネル④の平滑化スイープ相当)。ここでは勾配解釈を採用。

## 追加2: ΔGR 一致場の「横方向だけ残す」= 横長SE の morphological opening

- 実装: [make_dgr_directional.py](make_dgr_directional.py)
- 出力: **別フォルダ** `out_dgr_dir/{well}_w{k}_md{MD}_dGRdir.png`(既存 `out/` は不可触, 50 枚)
- 実行: `EXP/exp008/.venv/bin/python EXP/exp122/make_dgr_directional.py --sigmas 1,2,4,8,16 --sx 24 --tau 0.6`

ユーザ要望「ΔGR 差の **黄色(Δ≈0=一致)を MD方向(横)につなげ、TVT方向(縦)のストリークは消したい**」。
横の連なり=坑井がある層を MD に沿って追えている本物のマッチ。縦ストリーク=ある1点の MD で多数の
typewell 深さが等しく合う=対応の非一意性([[exp074-spike-only-matching]] dominance≈1)なので消す。

**手法 = 横方向 構造要素(SE)による grayscale opening**(表/グリッド検出で横線だけ抜く標準操作):
- 一致度 `M[i,j] = exp(−Δ²/2τ²)`(高=一致), `Δ=|z(Δh_GR)[j]−z(Δt_GR)[i]|`
- `M_open = grey_opening(M, size=(1, L))` … 長さ L の横長SEで erosion→dilation
  - erosion(横 min): 縦ストリーク/孤立点は左右の低い隣に削られ**消える**
  - dilation(横 max): 横に L 以上連なる明部だけ**復元**=横バンドが残る
- 当初の差分系 `relu(H−λV)` は等方ブロブ/ノイズに弱く縦が残った(ユーザ指摘)ため opening に変更=縦除去が確実。

各図 = 2 行 × σ列(正解曲線重ね): 上段=生の ΔGR 差 `|z(Δh)−z(Δt)|`、下段=横 opening 後
`Ddir = 1 − M_open/max`。**配色は元の差ヒートマップと同じ `viridis_r` で「小=Δ≈0=一致=黄」に統一**
(黄が値0側=一致、という対応も統一)。既定 `--sx 24`(SE長=これ以上横に連なる一致だけ残す)/τ=0.6。
σ=4–16ft で横バンドが明瞭。sx を上げるほど横連結が強く(縦・短い一致は消える)。

## 追加3: 全773坑井の断層検出と空間分布(faults/)

- 実装: [analyze_faults.py](analyze_faults.py)
- 出力: **別フォルダ** `faults/` … `fault_map.png`(空間分布=主役)/`fault_density.png`(hexbin密度)/
  `faults_per_well.png`/`throw_hist.png`/`fault_position.png`/`faults_by_group.png` +
  `faults.csv`(全断層イベント)/`well_fault_counts.csv`/`summary.json`
- 実行: `EXP/exp008/.venv/bin/python EXP/exp122/analyze_faults.py --min-throw 2.0`

**検出ロジック**(exp122 で 00bbac68 を解剖して見つけた断層署名を全坑井へ展開): MD 連続(dmd≤1.5,
MDギャップは dip×間隔で偽陽性のため除外)のステップで、**6地層トップが同一量だけ一斉変位**
(有効トップ≥4本・median=throw・一斉性 max|jump−throw|≤max(1ft,0.25|throw|))し |throw|≥2ft を
断層とし、隣接(≤3ft)を1イベントに統合。`TVT=トップ−Z+C`([[exp116-tvt-egfdl-z-identity]])で TVT が
throw ぶん瞬間ジャンプする(=正解曲線の「急上昇」の正体)。

**結果(773坑井, |throw|≥2ft)**:
- **275箇所 / 188坑井(24.3%)が断層保有**。閾値別 ≥2ft:275 / ≥3ft:145 / ≥5ft:48 / ≥10ft:7。
- 中央 |throw|=**3.1ft**、throw は updip/downdip ほぼ対称。最大152ft は1件のみ(坑井 heel, frac0.003=
  初期化アーティファクトor着地部巨大断層の可能性; 坑井端 frac<0.02/>0.98 は8件のみ `edge` フラグ付与)。
- **182/275(66%)が評価ゾーン内**=予測誤差に直結([[exp105-good-vs-bad-well-discriminator]]/
  [[exp106-geology-surface-estimation-error]] のテール誤差の一因)。
- **空間分布**: 一様でなく**北東(X≈3.00–3.03M, Y≈1.10–1.14M)に強く集積**(hexbinで1セル4–7断層=断層帯)。
  南西・中央は疎。typewell-group では grp 3/1/8/16/6/7(=北東フィールド)に集中=地質区画と相関
  ([[exp113-114-typewell-assignment-is-geological]])。

## 追加4: 「1step ΔGR の 0-谷」は学習に足る一意性があるか(CNN-SDF化の可否診断, step_learn/)

- 実装: [step_learn_diag.py](step_learn_diag.py) / 出力: **別フォルダ** `step_learn/`(`valley_uniqueness.png` + `summary.json`)
- 実行: `EXP/exp008/.venv/bin/python EXP/exp122/step_learn_diag.py --n-wells 150 --sigmas 2,4,8,16`

ユーザ提案「ΔGR ヒートマップを CNN-SDF と同様に 1step 単位で学習させたい。正解の経路は 1step で見ると
0 の谷に乗っている」。**観察は本物だが谷が一意かが学習可否を決める**ので 150井 11,299 step で実測:

| 指標(σ=8ft) | 値 | 意味 |
|---|---|---|
| 真の深さの ΔGR 分位 pct_true | **0.466** | ≈0.5=**ランダム**(谷の底でない) |
| 真が大域最小に乗る割合 | **4%** | ほぼ乗らない |
| 谷だけで測位した誤差 naive_err | **中央20ft**(帯±40) | ≒ランダム=測位不能 |
| 同等で>5ft離れた別の谷の数 | **中央72** | 激しい非一意性 |
| オラクル1step誤差(±6ft+完璧記憶) | **3.5ft** | 完璧な連続性でも谷は3.5ft外す |

**実 heatmap で検算**: 真の曲線に沿った D の列内分位は中央0.50–0.71(高ドリフト窓では**0.71=ランダム以下**)
= 診断と一致。**ユーザ観察の正体**: 真は確かに黄(低Δ)に乗るが、**帯の約半分が黄(別の谷72個)**なので
「谷に乗る」は非一意性の錯視で、定量的には真はランダム位置と区別不能。

**機序**([[exp101-gr-pos-is-tvt-relabeled]]): 評価ゾーンは平坦(dTVT/dMD≈0)→ 水平GRのMD勾配Δh は地質の
深さ勾配でなく微小ΔZ揺らぎ+雑音に支配 → 真の深さの Δt と一致しない。加えて **ΔGR は GR の level を
捨てる**が、[[exp073-gr-match-ceiling]] では「**GRは絶対測位でなく level 補正に使え**」=level こそ唯一の
有効信号。ΔGR(勾配)入力は level を捨てる分むしろ不利。

**結論(可否)**: **1step/局所の ΔGR では真の深さを位置決めできず、逐次追従は persistence に負ける**
(オラクルでも谷が3.5ft/step 外す=完璧事前にノイズ注入 [[exp098-hgb-motion-pf-gr-hurts-good-prior]]/
[[exp100-ml-dip-correction-pf-unlearnable-and-diverges]]と整合)。バッチの CNN-SDF(2D+history)化は
本診断だけでは完全否定でないが、生GR版CNN-SDFは既存(exp042)・GR測位天井~13ft([[gr-registration-standalone-ceiling]])・
ΔGRはlevel廃棄で更に不利、の三点で既存HGB(10.4)/blend(8.2)超えは見込み薄。GRで追うなら勾配でなく
**level registration**(exp101, floor11.7)が筋。

## 結論・位置づけ

- 要望どおり「マクロでなく現時点→次ステップのローカル窓」+「SDF 場の正解曲線の重ね描き」を実装し、
  50 枚を生成。SDF=0 等高線が正解曲線と一致することをパネル(1)で自己検証済(構成上恒等)。
- これは**可視化・観察用の枠組み**であり、CV/LB を動かす施策ではない(モデル学習なし)。
  局所窓での GR マッチ構造の目視 EDA に使う。窓長・帯域・井は CLI 引数で可変。
- 関連: [[exp092-heatmap-freq-decomp-no-help]](マクロ版・周波数分解)、
  [[exp074-spike-only-matching]](correspondence 非一意)、[[exp090-gr-spectrum-is-scale-free-redbnoise]](スケール不変=非一意の物理理由)。
