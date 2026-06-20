# exp092 — CNN-SDF の型井×水平GRヒートマップを「周波数帯ごとに分解」して可視化

## 施策

ユーザ要望: [exp091](../exp091/README.md) で FFT を使い GR を周波数分解してマッチングを試した流れを拡張して、
**CNN-SDF([exp042](../exp042/README.md))が使う「型井GR × 水平GR の 2D 相関ヒートマップ」を周波数帯ごとに分解した
ヒートマップ**を見てみたい。**モデルは作らず**、CNN に学習させられそうな画像表現を複数の方法で生成・出力するだけ。

## やったこと

[exp042/cnn_sdf_core.py](../exp042/cnn_sdf_core.py) のデータ前処理(resample / crop / panel 構築)を
torch・cv2 抜きで自己完結再現([_panel.py](_panel.py))し、型井(0.5ft, fs=2.0 cyc/ft)・水平(step ft, fs=1/step)を
exp091 と同じ「波長(ft)で帯域通過(Butterworth, sosfiltfilt)」で各帯域に分解。帯域:
`broadband / LP>32 / BP16-32 / BP8-16 / BP4-8 / HP<8`(波長 ft)。

[gen_panels.py](gen_panels.py) が VALID 3井(`b37fd114`, `fcfcc902`, `a5e6f7dc`)について、CNN 入力候補となる
**7種の画像**を生成([out/](out/)、各井 PNG + 帯域スタック npz)。正解トラジェクトリ(各水平列で TVT 最近接の型井行)を緑で重畳。

| 図 | 内容 | 何が CNN 入力になりうるか |
|----|------|--------------------------|
| **A** reference | broadband の GR差 `(h−t)/40` / 共変動 `z_t·z_h` パネル | 現状 CNN-SDF が見る面(基準) |
| **B** diff_bands | 帯域別 GR差パネル(grid) | 帯域=チャンネルの多チャンネル画像 |
| **C** covar_bands | 帯域別 共変動(z外積)パネル(grid) | マッチ尾根が見える表現 |
| **D** rgb_composite | 3帯域(長/中/短)→ R/G/B 単一画像(diff版 / covar版) | **CNN 直入力できる多帯域カラー画像** |
| **E** highres_bands | 水平 **2ft 刻み**(Nyquist波長4ft)で帯域別 covar | ダウンサンプル(16ft)が捨てる細帯域を露出 |
| **F** 2dfft | パネル自体の **2D-FFT**(log power + 半径バンド再構成 + RGB) | 画像平面の周波数分解 |
| **G** spectrograms | 型井GR(深度×波長)/ 水平GR(距離×波長)STFT | 局所周波数テクスチャの補助チャンネル |

横断: [out/summary_band_contrast.png](out/summary_band_contrast.png) =
**帯域別「トラジェクトリ・コントラスト」**(共変動パネル上で、正解トラジェクトリ尾根上の値が背景平均から
何σ際立つか。高いほど尾根が分離=CNN が学習しやすい)を 16ft グリッド vs 2ft グリッドで比較。

## 結果(画像から読めること)

- **マッチ尾根は broadband / LP>32(長波長)に集中**。トラジェクトリ・コントラストは broadband ≈ 0.2〜0.65、
  LP>32 ≈ 0.2〜0.45。一方 **32ft 未満の全帯域(BP16-32 / BP8-16 / BP4-8 / HP<8)は ≈0〜負**。
- **これは高解像度(2ft)グリッドでも変わらない**(右パネルでも細帯域 ≈0)。つまり「16ft ダウンサンプルで
  細帯域がエイリアスして消えるから」だけでなく、**そもそも GR の細かい振動には正解トラジェクトリを当てる
  情報が乗っていない**。細帯域の covar パネル(図 C/E)は縦縞・横縞の自己相似ノイズで、尾根を形成しない。
- CNN-SDF の 16ft 水平グリッドは Nyquist 波長 32ft なので、**そもそも 32ft 未満の水平 GR 構造はモデルに
  届いていない**(図 B/C の細帯域は型井軸だけが効いた縦縞)。「細かい GR を見せれば改善」という素朴な期待は不発。
- 図 D の RGB 合成は見栄えはするが、情報は実質 R(長波長)チャンネルに集中(G/B はノイズ)。
- 図 F の 2D パワースペクトルは十字パターン(各軸が 1D 信号のブロードキャストである構造の反映)、
  半径低域の再構成だけが尾根を保持。図 G スペクトログラムも低周波(λ≳32ft)に一様にパワーが乗るだけで、
  局所的に際立つ帯域は無い(= exp090 のべき乗則/赤色雑音と一致)。

## 結論・採否

🔴🔬 **「ヒートマップを周波数分解して CNN に見せる」は新しい手がかりを生まない**(画像生成のみ・モデル未学習だが、
学習可能性の指標=トラジェクトリ・コントラストで定量化)。マッチ可能な信号は圧倒的に **broadband / 長波長**で、
帯域分解はそれを低周波チャンネルに濃縮するだけ。高周波チャンネルはノイズで、多チャンネル化は SNR を上げない。

- これは [[exp090-gr-spectrum-is-scale-free-redbnoise]](GR=スケール不変な赤色雑音)・
  [[exp091-bandpass-matching-no-help]](bandpass マッチは不発、マッチは broadband 最良)と完全に整合。
  GR が自己相似なので、どの帯域を切り出しても「似た断片が無数」=尾根は立たない([[exp074-spike-only-matching]] dominance1.10)。
- **CNN 入力として価値があるとすれば帯域分解でなく**、(a) 既存の broadband パネルのまま、
  (b) 水平軸の解像度を上げる(16ft→より細かく)だが図 E の通り細帯域に尾根情報が無いので利得は薄い。
- 本 exp の産物([out/*.npz](out/) の帯域スタック)は、もし将来 CNN を回すなら「帯域=チャンネル」入力の
  即席素材になるが、上記より **standalone の改善は見込み薄**。価値は引き続き幾何 level/slope([[exp087-eval-tvt-is-linear-in-md]])側。

## ファイル

[_panel.py](_panel.py)(パネル構築+帯域分解, torch非依存) / [gen_panels.py](gen_panels.py)(7種図+サマリ+npz生成) /
[out/](out/)(各井 A–G PNG・band_stack.npz・summary_band_contrast.png・band_contrast.json)

## 実行

```bash
cd EXP/exp092
../exp042/.venv/bin/python gen_panels.py   # numpy/scipy/matplotlib/japanize_matplotlib/pandas
```
