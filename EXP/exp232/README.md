# exp232 — exp176 U2Net の **PF特徴(likpf)を GPU(exp180 CUDA PF)に差し替え**て 773井 CV を測る

## 施策（ユーザ指示 2026-07-13）
> 「exp176 の U2Net による予測ですが、特徴量として利用している PF 系統を **GPU 版に差し替えて学習させて
> 773井 CV を計測**するスクリプトを作成してください。Kaggle 上で実行するので **ipynb 形式**で。」

= [exp176](../exp176/)(U2Net 5段 / refined31 / likpf=exp160 正準 CPU-PF, honest CV **9.2589** → LB **9.107**)の
**likpf 4列を [exp180](../exp180/) の numba.cuda fused-kernel PF で作り直し**、同じ 5段 U2Net を
GroupKFold(5) で学習して **773井 leak-free honest CV** を測る Kaggle ノートブック。

### スコープ確認（ユーザ選択）
| 論点 | 選択 |
|---|---|
| 差し替える「PF系統」の範囲 | **likpf 4列のみ**(`likpf_s3/s5/s8/s12_d`)。他 PF 系(pf_ancc_d/pf_ens_d/pf_std/tdpf_n5/dtw_vs_pf)は u2net_core の**別エンジン**(ANCC-PF 600粒子 / 16seed×150粒子)で、CUDA カーネルでは**定義を変えずには作れない**(clip 式・NaN skip・粒子数・雲内std が別)。触ると exp176 との A/B が交絡するので据置 |
| 非PF 27列の供給 | **Kaggle 上で再ビルド**(自己完結。attach はコンペデータのみ) |

## ★位置づけ — [[exp231]] の CNN 版（[[exp230]] の残り律速を外す）

[exp231](../exp231/) は **exp218 CatBoost の PF 特徴を GPU 版に差し替えて 773井 CV を測る**実験。動機は
[exp230](../exp230/)(team 最良 exp226 の推論高速化, 5-6h → ≈3.0-3.5h)が残した律速:

> exp230 README: 「残る律速は**他アームに埋まった CPU PF**(**CB 2本 + CNN likpf 1.06本 = 全体の 6-7割**)。
> GPU PF アームは同じ隠し井の値を**既に計算済**で流用できるのに、**CatBoost/U2Net は numba-MT 実現値の特徴で
> 学習済**・GPU は xoroshiro([[exp186]])ゆえ学習/推論で特徴の実現値がズレる → **やるなら train 特徴も GPU で
> 作り直して再学習が筋**」

**exp231 = CB 側 / exp232 = CNN(U2Net)側**、で対になる。exp232 の likpf が「GPU でも CV 中立」と出れば、
exp230 の **CNN アーム(≈60分)も GPU PF に一本化**でき、exp231 と合わせて exp230 の推論は **≈1.7h 以下**になる。

### exp231 との実装上の違い（こちらは逸脱なし）
- exp231 は CB の主役特徴が `pf_combined_d`(**REF=1 = 自ビルド×型井 ramp**)で、**exp180 pf_cuda は base しか実装が無い**ため
  exp219/gpu エンジンを vendor する**逸脱申告**が必要だった。
- **exp232 の likpf は素の base PF**(u2net_core `lik_pf` = GR 尤度 PF, ramp なし。exp176 が exp160 `run_ens` と
  bit 一致を確認済)なので、**exp180 pf_cuda をそのまま使える = ユーザ指定「GPU 版」に逸脱なく一致**。
- **CUDASIM 検証も可能**: exp231 が発見した「CUDASIM は `cuda.shared.array` を**呼び出し元の行番号**でキーイングする →
  `;` で同一行に 2 宣言するとバッファがエイリアスして PF が破綻」という地雷は、**exp180 は shared 配列を 1行1宣言**
  しているため**該当しない**(exp219/gpu は該当する)。→ 本 exp の T6(CUDASIM 通し)は有効。

## 生成物

| ファイル | 中身 |
|---|---|
| **`exp232_gpu_likpf_u2net_cv.ipynb`** | ★**Kaggle 実行用**(10セル, 自己完結)。`build_cv_nb.py` で生成 |
| `build_cv_nb.py` | NB ジェネレータ。7モジュールを **verbatim 埋め込み**(唯一の改変 = pf_common の自動探索撤去) |
| `exp232_lib.py` | 3-pass ドライバ(特徴ビルド / CPU likpf / GPU likpf / 列注入 / ゲート / 学習・CV) |
| `gpu_likpf.py` | exp180 CUDA PF → likpf(4 scale)。`run_ens_cuda(return_parts=True)` の per-seed preds/liks を softmax 合成 |
| `test_local.py` | ローカル検証 T1〜T6(下記)。**Kaggle に投げる前の関門** |
| `test_nb_cells.py` | NB のセル通し実行(12井/2epoch の縮小版) |
| `plot_design.py` → `exp232_design_validation.png` | 設計 + ローカル検証サマリ図 |

![design](exp232_design_validation.png)

## 設計

### なぜ likpf だけで速度問題が解決するか（実測）
CPU 特徴ビルドの内訳(中央値井 n_eval=4444, 単一コア): **`lik_pf`(128seed×500粒子) が 8.31s = 全体 10.55s の 79%**。
4プロセス並列の壁時計でも **75.3%**(4.07 → 1.01 s/well)。他の PF(pf_ancc 0.08s / pf_ens 0.37s / pf_z 0.10s)は誤差。
→ **likpf だけ GPU に逃がせば律速は消える**。773井の特徴ビルドは Mac 4proc で **52.5分 → 13.0分**。

### 3-pass アーキテクチャ（CUDA と fork を交差させない）
```
pass1  CPU 56特徴ビルド (joblib 4proc, fork)  ★lik_pf は stub 化して skip
         → build_well_features L1319-1322 の `.get(k, np.full(nh,last_tvt))` に落ち、
           likpf 4列は delta=0 のプレースホルダ。**他52列は一切変わらない**
pass2  ★GPU likpf (exp180 pf_cuda, 128seed×512粒子, 単一プロセスで CUDA context を張る)
pass2' (既定ON) CPU likpf (u2net_core 純正, spread4.5) = control アーム
pass2''(既定OFF) exp160 正準 CPU-PF likpf = exp176 treat_r31 と同一エンジン(+2.5h)
pass3  likpf 4列を注入 → refined31(31ch) → U2Net(5段) GroupKFold(5) 学習 → pooled honest CV
```
`lik_pf` の戻り値は **likpf 4列以外のどこからも参照されていない**(u2net_core L1318-1322 のみ)ので、
stub 化は安全。`multiprocessing` を pass1 で終えてから CUDA を触るので、**CUDA×fork の地雷が構造的に消える**。

### GPU likpf の合成（exp176 と同一式）
`pf_cuda.run_ens_cuda(..., return_parts=True)` が per-seed の `preds (128,n)` と `liks (128,)` を返すので、
exp176 `pf_numba_diag.run_ens_multi` と**同じ式**で 4 scale を合成する（カーネル/ホストコードの複製ゼロ）:
```
W(scale) = softmax(liks / scale)          # liks = seed ごとの総 loglik
likpf[scale] = Σ_s W(scale)[s] · preds[s]  # scale ∈ {3,5,8,12}
```
CPU(exp160)との差は exp180 が文書化した **3点のみ**: RNG(xoroshiro128p vs numba MT) / 粒子(512 vs 500) /
精度(f32, pos のみ f64)。**物理ハイパラ(MOM/VN/PN/RP/RR/RESAMP, init_spread=2.0)と prep は 1ビットも同じ**。

### 判定軸 ★重要
exp176 の 9.2731 / 9.2589 は **Mac/MPS 学習**の実現値。学習デバイスが変わる(MPS→CUDA)と U2Net の実現値自体が
動くので、**exp232 の CV をこれらの絶対値と直接比較してはいけない**。
→ **同一セッション・同一分割・同一 seed(49)で control(CPU likpf)アームも学習し、その Δ で判定**する。
判定は「優越」ではなく **同等性**: [[exp180]] は GPU PF の pooled CV が CPU と **seed 実現帯(±0.2〜0.35ft)内で等価**、
[[exp186]] は numba↔GPU の +0.09 が **ほぼ全て RNG stream の実現差(制御不能)** と実証済。likpf swap 自体も
exp176 で **neutral(−0.014, sign-p=1.000)**。→ **「悪化しない」ことが確認できれば PF 特徴生成を GPU に載せてよい**。

## ローカル検証（Kaggle 投入前, 全て PASS）

| | 内容 | 結果 |
|---|---|---|
| T1 | NB が書き出す 7 モジュールが原本と **byte 一致** | ✅ |
| T2 | pf_common の glob 自動探索を撤去 → `COMP_DIR` 参照に(CLAUDE.md のパス集約) | ✅ |
| T3 | LIB_DIR から import 疎通 / refined31 の列名・位置が exp176 と一致 | ✅ |
| **T4** | ★**分解の bit 一致**: 「likpf stub ビルド → 後から likpf 注入」== 一体ビルド。exp137 `features_cache.pkl` の refined31 と **max\|Δ\| = 0**(非likpf 27列 / likpf 4列 / 全31列) | ✅ |
| T5 | likpf 合成式が exp176 `pf_numba_diag` と **bit 一致** | ✅ |
| T6 | CUDASIM で `run_likpf_cuda` が 4 scale とも finite な (n,) を返す | ✅ |
| — | NB セル通し実行(12井/2epoch 縮小版, cell1→9 完走・ゲート実弾発火) | ✅ |

**T4 が最重要**: これにより exp232 の control アームの特徴は exp176 control_r31 と **bit 一致**し、
「likpf 4列だけが差」というクリーンな単一変数 A/B が成立する(NB 内でも `非likpf 27列 max|Δ|=0` をゲート)。

## NB 内の健全性ゲート（1つでも落ちたら学習に進まない）
1. **flat-persistence pooled == 15.9099** … 集計が公式773 CV と同一であることの検算(CLAUDE.md の鉄則)
2. **非likpf 27列 ctrl vs gpu max|Δ| == 0** … likpf 4列だけが差(クリーン A/B)
3. **likpf 4列の corr(target) ≥ 0.50** … PF が壊れていない(exp176 実測 773フル: 旧 +0.75 / exp160 +0.76)

## Kaggle 実行手順
1. `exp232_gpu_likpf_u2net_cv.ipynb` をアップ。**Accelerator = GPU T4 x2**(必須)、Internet Off で可。
2. attach は **コンペデータのみ**(`/kaggle/input/competitions/rogii-wellbore-geology-prediction`)。
   パスは **cell1「🗂️ パス設定」1箇所に集約**(ここだけ直せば済む)。
3. Run All。cell1 で `train wells = 773`、cell3 で `[cuda] numba cuda_available = True` を確認。
4. **実行ログ(.log)を共有 → こちらで CV を読み解く**。

### 実行時間の目安（T4x2 / 4 vCPU）
| 段 | 内容 | 目安 |
|---|---|---|
| pass1 | CPU 56特徴(likpf 抜き, 4proc) | 25〜40分 |
| pass2 | **GPU likpf** 773井 | 5〜8分 |
| pass3 | **GPU アーム** U2Net 5-fold 学習 | 25〜40分 |
| pass4 | control アーム(CPU likpf 50〜90分 + 学習 25〜40分) | +75〜130分 |
- 既定(GPU + control) **約 2〜3.5時間**。`RUN_CTRL_ARM=False` なら **~1.2時間**(本命のみ)。
- `RUN_E160_ARM=True`(既定 OFF)で exp160 正準 CPU-PF アームも学習 = GPU との完全ペア比較(**+2.5h**)。
- `MAX_HOURS=8.3` の時間ガードと **fold 単位の checkpoint resume** 付き(9h 制限で落ちても再実行で続きから)。

### 出力(`/kaggle/working/exp232/`)
`summary_all.json` / `{gpu_likpf,ctrl_likpf}/fold{0..4}.pt` / `norm.pkl` / `oof.npz` /
`per_well_rmse.csv` / `exp232_cv.png`
→ ★**fold 重み(`gpu_likpf/fold{0..4}.pt` + `norm.pkl`)は資産**: CV が中立なら、これを Dataset 化して
[exp230](../exp230/) の CNN アームに差し替えれば、**推論側の likpf も GPU PF で作れる**(train/test の実現が揃う)
= CNN アーム ≈60分 → 数分。[exp231](../exp231/)(CB 側)と合わせて exp230 の推論は ≈1.7h 以下になる。

## ★実行中に踏んだ環境バグ（2026-07-13, 修正済）

初回 Kaggle 実行の **cell5(GPU likpf)** で:
```
TypeError: Expected a Stream object or 0, got NoneType
  pf_cuda.py:251   kernel[n_seeds, TPB, stream](...)
```
- **原因**: Kaggle が新しい **`numba_cuda`(python3.12)** に移行し、`Dispatcher.launch()` 内の
  `driver._stream_handle(stream)` が **None を弾く**ようになった。旧 numba は
  `kernel[grid, block, None]` を 0(デフォルトストリーム)として通していたので、
  **exp180 が T4 で実測した 2026-07-03 時点では動いていた** = コードのロジックバグではなく
  **Kaggle イメージ側の regression**。該当は `pf_cuda.py` の **per-well 起動 1箇所だけ**
  (batched 起動は stream を渡さない → exp219/gpu を使う [[exp230]]/[[exp231]] は**無傷**)。
- **修正**: `build_cv_nb.py` が pf_cuda の**起動行 1行だけ**をパッチして書き出す:
  `kernel[n_seeds, TPB, stream]` → `kernel[n_seeds, TPB, stream if stream is not None else 0]`。
  T1 で「原本との差分がこの 1行のみ・数値定数は無改変」をゲート。
- ★**実 Stream を渡す修正は不可**: pf_cuda は `copy_to_host(stream=stream).astype(...)` の**後**に
  `stream.synchronize()` する順序なので、実 stream を渡すと**非同期コピーと astype が競合**する
  (stream=None のままなら to_device/copy_to_host は同期コピー = 元の挙動と厳密に同一)。
- **セッションを捨てずに直す**: [hotfix_cell.py](hotfix_cell.py) を新セルに貼って実行 → cell5 から再実行。
  (NB を上げ直すとセッションが飛び、pass1 の特徴ビルド 25-40分をやり直すことになる)

## 結果
**未実行**(Kaggle 実行待ち)。ログを共有いただければ CV/A-B を読み解いて本 README に追記する。

想定: `Δ = CV(GPU likpf) − CV(CPU likpf)` は **|Δ| < 0.35ft(seed 実現帯)** に収まる = 同等。
- そうなれば → **PF 特徴生成を GPU に載せ替えて無害**(特徴生成 8.3s/well → 0.4s/well)。
- 帯を超えたら → RNG 実現差では説明できない ⇒ prep/合成/粒子数のどれかを疑う(ゲート3つは先に潰してある)。

## 注意（既知の caveat）
- **BLAS 差**: 非PF列(`form_*`/`tvt_dense_*` 等)は Kaggle で再ビルドするため、Mac の
  `features_cache.pkl` とビットレベルでは一致しない可能性がある(Accelerate vs OpenBLAS)。
  ただし **control と GPU は同一の Kaggle ビルド結果を共有**するので、**NB 内の A/B は完全にクリーン**。
- **KDTree `workers=-1`**(u2net_core `FormationPlaneKNN/DenseANCCImputer.impute`)は 4プロセス下で
  4×4=16スレッドを 4コアに立てる(oversubscription)。**数値は不変**・速度のみの問題なので、
  exp137 と同一挙動を保つため**あえて触っていない**(Mac の 4proc 実測値もこの状態で測っている)。
- `@njit(cache=True)` は**ノートのセルでは落ちる**が、本 NB は**ライブラリを実 .py として書き出してから
  import** するので問題ない(u2net_core 12箇所 / pf_numba_diag 4箇所をそのまま活かせる)。
