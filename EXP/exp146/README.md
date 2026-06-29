# exp146 — 学習済み SCA-U2Net の実効受容野（effective RF）を測る（再学習なし）

## 施策（ユーザ依頼）

exp144 の SCA-U2Net は窓長 L=512 で、5 段の MaxPool（512→256→…→16）＋RSU 内部プーリングにより
**理論受容野は窓全体（512ft）に及ぶ**。ユーザの疑問＝「この坑道に 512ft も統合すべき長距離シグナルは
ほぼ無く、効くのは局所では？理論RFは過剰では？」。これを**再学習せず**、exp144 の凍結 OOF fold モデル
（`EXP/exp144/retrain/full64/fold{0..4}.pt`）への入力摂動で**実効受容野**を実測した。

設計→実装→敵対的検証を多エージェントで実施。**主指標＝因果オクルージョン**、勾配は照合、**切り詰めは
falsification**、**attention凍結**で到達経路を切り分け。検証ワークフローの必須修正（floor減算の循環性・
切り詰め非飽和・分母・attention比較の不公平・アーキ処方の外挿）を本READMEに反映済み。

## 方法（全て中心点 t=256 / 内部band、パディング無、各井はOOFモデル）

- **サニティ（リークフリー門）**: `predict_well_oof` を 20 井で再現し full64/oof.csv と一致
  （max|diff|=9.6e-4<1e-3）→ 測定対象 = honest CV 8.60 を出した**実deploy関数**。
- **オクルージョン（主）**: チャンネル群 g の lag k の入力を中立値(=正規化0=チャンネル平均, 3点パッチ)に
  置換し `|Δfuse_t|`(ft) を測る。**出力自己相関にもチャンネルスケールにも非依存**。
- **勾配（照合）**: `|∂fuse_t/∂x_norm[c,j]|` を 1 backward で全64ch×512位置同時取得→ラグ別平均。
- **切り詰め（falsification）**: `|k|>R` の入力を全て中立化し、フル窓予測との RMSE 変化を R の関数で測る。
- **attention凍結（対照）**: SAM/CAM のゲートを `.detach()`（順伝播値は不変・ゲートの入力勾配経路だけ切断）
  → 到達が **conv深さ由来か CAM大域プール由来か**を判別。
- 120 井（難易度tertile 40×3）、各3窓、勾配8点/窓。ブートストラップは井単位。

## 結果 ★核心: 理論RF 512ft は過剰、実効 conv 到達は LOCAL で ~120-165ft（<<512）

### 実効受容野（生GR+幾何 = LOCAL）

| 指標 | floored | no-floor | 解釈 |
|---|---|---|---|
| occ r90（90%質量半径） | 117ft | **163ft** | floorは実在の裾を引くので **117は下端**。band ~120-165ft |
| occ r95 | 143ft | 198ft | |
| occ τ（1/e減衰長） | 71ft | 91ft | |
| 勾配 r90（照合） | 134ft | — | オクルージョンと整合（≤1.2倍） |
| ±150ft内の感度質量 | 0.96 | 0.87 | no-floorで裾13% |
| **±4ft内の生質量** | **26%** | | コアは超局所（k0=0.27ft） |

- **コアは鋭く局所**（±4ftに26%, k0でピーク）だが、その後**薄く重い裾**が ~256ft まで続く（far-field z=9-10
  @96/128/160/192/224ft＝**統計的に実在**）。GR は冪乗則・スケール不変（[[exp090]]）で特性長を持たないため、
  裾に明確なcutoffは無く、r90 は floor 取り方で 117↔163 と動く＝**「シャープな117」でなく「~120-165ftのband」**。
- **どの群・どの難易度でも同様**: 群別 occ r90 ≈ 99-167ft（GR 118/幾何 118/MATCH 110/構造 101/PF 102/pos 121, floored）。
  **難易度別 easy/mid/hard = 118/113/120ft（floored）, 167/158/163（no-floor）＝難しい井でもRFは伸びない**
  （誤差は遠方情報の欠落ではない）。

### これは「低信号で何もしていない」アーティファクトではない（退化否定）

deploy OOFモデルは persistence を **+7.31ft 上回る**（8.60 vs 15.91, corr(pred_delta,true)=0.84, var比0.75）。
短いRFのネットは本当に偏差を捉えている＝persistence丸写しではない。

### 長距離情報は実在・かつスコアに効くが「前計算チャンネルが点ごとに運ぶ」

- 前計算構造チャンネル（uk_dist_d/tvt116_dip_d/likpf 等）の**単点オクルージョンは~0.8-1.0ft**だが
  **半窓オクルージョンは 3.85-4.69ft**＝**使われている**（DC/レベルの運搬役）。
- 切り詰めで **ALL を遠方除去すると大きく劣化**（±16超でtarget +2.13ft）が、**LOCAL（生GR/幾何）を遠方除去
  しても殆ど不変**（10.77 vs 10.74）。→ **長距離情報は前計算済みで各点に入っており、conv は長いRFを構築せず
  点ごとに読むだけでよい**（ユーザの機序的直感そのもの）。

### attention凍結: 到達は conv 深さ由来（CAM大域プールでない）

同subsetの公平比較で **responsive→frozen が LOCAL/MATCH 137→138ft, 構造 132→136ft（~1ft）**＝
~130ftの到達は CAM の全長プールでなく **conv 深さ（RSUプーリング段）が作る**。

### 留保 ★切り詰めは「飽和」しない（過大主張を禁ずる）

- 切り詰め RMSE は**単調**で plateau 無し。スクリプト自身の絶対判定 **R_tol(0.05ft)=256ft**（LOCAL/MATCH/ALL とも
  中心予測を0.05ftで再現するには全256ft半窓が要る）。**「飽和」とは言えない**。
- 言えるのは**相対的に小さい**こと: LOCAL 遠方(±128超)除去はフル誤差の **5.3%**（±192超で2.0%）。
  ただし**絶対では非ゼロ**（LOCAL@128=0.59ft, ALL@128=2.57ft, ALL@224=0.81ft）。
- **分母 11.14ft は単点proxy**（120井・中心点・オーバーラップ平均なし）で、**8.60の honest CV でも persistence比
  7.31ft でもない**。`frac_of_full` 系の % は全てこの膨らんだ分母基準。

## 結論（ユーザの問いへの回答）

**方向性はユーザが正しい**: 512ftの理論RFは LOCAL の conv 信号に対し**大幅に過剰**で、実効到達は ~120-165ft（<<512）。
ただし精密化が2点：
1. **「局所」は ~120-165ft（数ftではない）**＝[[exp092]] の「測位情報は波長>32ftのbroadband帯」と整合する**中距離**。
   コアは±4ftに集中するが重い裾が中距離まで伸びる。
2. **「長距離シグナルがほぼ無い」は言い過ぎ**。長距離情報（レベルoffset/dip/クリギング面/likpf）は**実在しスコアに必須**だが、
   **前計算チャンネルとして各点に焼き込まれて届く**ので、conv が長いRFで統合する必要がないだけ。

## これが**支持する**こと / **支持しない**こと

- 支持: 「生GR/幾何に対する conv 到達は短い（~120-165ft, <<512）」「長距離信号は点ごとに pre-integrated で届く」
  「到達は conv 深さ由来」「難しい井でもRFは伸びない」。
- **支持しない（＝次に再学習で検証すべき仮説）**: 「窓を256に縮めてもCV維持」「pool 1段削減でもCV維持」。
  本実験は**凍結モデル・全512窓提示・中心固定**の測定で、256窓再学習（crop/norm統計/パディング率/stride256平均が変わる）も
  pool削除（RF だけでなく容量/解像度が変わる）も**やっていない**。これらは **retrain-and-measure** 案件で、
  honest CV の run ノイズ ±0.5ft（[[exp140]]）内かを**同一分割**（[[exp141]]）で見、かつ **LB転移**を要確認
  （CV最適化のLB非転移の前科: [[exp124]]/[[exp132]]/[[exp133]]）。

## 成果物

- `measure_erf.py` … 測定本体（OOF×勾配+オクルージョン+切り詰め+attention凍結, MPS直列, `--quick`スモーク）。
- `recompute_band.py` … floor有無バンド+同subset attention+bulk/tail を erf_raw から再計算（修正反映）。
- `make_figs.py` … fig1-6。`well2fold.json` … OOF対応。
- `erf_numbers.json`（floored 全数値+verdict）/ `erf_band.json`（floor-honest band, **READMEはこちらを正**）/
  `erf_raw.pkl`（井別生プロファイル, 再計算用）/ `measure_erf.log`。
- `fig1_erf_decay.png`（ラグ別減衰: occ実線/grad破線）/ `fig2_cumulative_mass.png`（累積質量vs半径）/
  `fig3_truncation_falsification.png`（遠方除去の予測劣化: LOCAL vs ALL）/ `fig4_channel_heatmap.png`（64ch×lag）/
  `fig5_grad_vs_occ_agreement.png`（井別r90散布+attention凍結bar）/ `fig6_rf_by_difficulty.png`（難易度別r90）。

## サニティ
- deploy-path identity: full64/oof.csv と max|diff|=9.6e-4（測定=実deploy関数）。
- fold map: GroupKFold(5) 再現が well2fold.json と一致（リークフリーOOF）。
- attention凍結は順伝播値を変えない（ゲートの勾配経路だけ切断）。
