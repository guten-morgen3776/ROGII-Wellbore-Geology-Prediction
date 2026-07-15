"""
exp237: **CRF Stage1 学習 + 773 honest CV** の Kaggle T4 NB を生成(自己完結)。

  python build_train_nb.py  -> train_exp237_crf_nb.ipynb

## 何をする NB か
CRF = 「exp223 HMM のポテンシャルを学習で置き換えたもの」。λ=λ_HMM で HMM(11.0444)を厳密復元する
(ローカル verify_crf.py ゲートA: max|Δ|=1e-6 ft で実証済)。この NB は **λ を勾配で学習して 11.0444 を割れるか**を測る。

Stage1 = 大域スカラ **6個**(lam, sig_p, sig_r, mom, start_sig, r0_sig)だけを学習。
  ★この 6 個は exp224 の高速 CUDA エンジン(hmm2_cuda, 2.487 s/well)が**そのまま引数で受け取れる**ノブに限定してある。
    → 学習は torch CRF、**評価は exp224 CUDA エンジン**(engine 改造ゼロ・32分/773)。学習/評価のエンジン不一致を作らない。

損失 = soft-CLL(部分ラベル CRF の条件付き NLL)。★事後平均の MSE は二階微分が要り checkpoint が無効化されて
RSS 9GB(B=2/T=1200)= 実行不能だったため(ローカルで実測、PC が落ちた)。soft-CLL は一階微分のみ。

## 3つの実装上の注意(build 時に assert で担保)
1. ★**hmm2_gpu の `spe` 床を撤廃**: 元コードは `spe = max(sig_p, 0.35*step)` で、deploy(step0.20)では 0.07ft が床。
   exp235 の sweep が sig_p を振れなかったのはこれが理由。CRF は sig_p を ft 単位で学習するので床を外す。
   **base は `sig_p=0.07`(= 旧床の実効値)で走らせる** → 11.0444 を厳密復元(ゲート)。
2. ★**crf.py の `NEG` を `CRF_NEG` に改名**: hmm2_cuda はモジュール大域 `NEG = np.float32(-1e18)` を
   @cuda.jit カーネルがコンパイル時に取り込む。crf.py の `NEG = -1.0e18`(python float)が後から上書きすると
   カーネルの型が f64 に化ける。改名して衝突を断つ。
3. ★**学習も deploy 格子(step0.20/pad150/R41)で行う**。粗格子(step0.5)で学習すると 5-tap の**支持幅が ft で変わる**
   (±1.0ft vs ±0.4ft)ため sig_p が転移しない。T だけ truncate してコストを落とす(TMAX)。
"""
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP224 = os.path.join(ROOT, "EXP", "exp224")

gpu_src = open(os.path.join(EXP224, "hmm2_gpu.py")).read()
cuda_src = open(os.path.join(EXP224, "hmm2_cuda.py")).read()
crf_src = open(os.path.join(HERE, "crf.py")).read()

# --- exp235 と同じ: 同一NBに inline するのでクロスインポートを除去 ---
cuda_src = cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n", "")
assert "from hmm2_gpu import" not in cuda_src

# --- exp235 で発見・修正した per-well rates バグが載っていることを担保 ---
assert 'S["rates"].astype(np.float64) - S["r0"]' in cuda_src, "hmm2_cuda に per-well rates 修正が無い"
assert 'rates_np[b] = S["rates"]' in gpu_src, "hmm2_gpu に per-well rates 修正が無い"

# --- ①spe 床の撤廃(2 箇所: _build_tables と _fb_torch)---
OLD_FLOOR = "        spe = sig_p if sig_p > 0.35 * sp else 0.35 * sp"
NEW_FLOOR = ("        # ★exp237: 床を撤廃(CRF は sig_p を ft 単位で学習する)。\n"
             "        #   旧: spe = max(sig_p, 0.35*sp) → deploy(step0.20)では 0.07ft が床で sig_p が不活性だった(exp235)。\n"
             "        #   base config は sig_p=0.07(=旧床の実効値)で走らせるので 11.0444 を厳密復元する。\n"
             "        spe = sig_p")
assert gpu_src.count(OLD_FLOOR) == 1, f"spe 床の行が {gpu_src.count(OLD_FLOOR)} 箇所(想定 1)"
gpu_src = gpu_src.replace(OLD_FLOOR, NEW_FLOOR)
assert "0.35 * sp" not in gpu_src.split("def _fb_torch")[0], "_build_tables に床が残存"

# --- ②crf.py の NEG 改名(hmm2_cuda の np.float32 NEG を潰さない)---
crf_src = re.sub(r"\bNEG\b", "CRF_NEG", crf_src)
assert "\nCRF_NEG = -1.0e18" in crf_src and not re.search(r"(?<!CRF_)\bNEG\b", crf_src)

# --- fold(exp041 combiner.make_folds(kind="tw") と同一: group 昇順 rank % 5, seed 不使用)---
_st = pd.read_csv(os.path.join(ROOT, "EXP", "exp019", "cache_well_stats.csv"))
_g = _st.set_index("wid")["typewell_group"].to_dict()
_order = sorted(set(_g.values()))
_rank = {g: i for i, g in enumerate(_order)}
FOLD = {w: _rank[g] % 5 for w, g in _g.items()}
assert len(FOLD) == 773 and len(_order) == 54

MD0 = """# exp237 — **CRF(条件付き確率場)Stage1 学習 + 773 honest CV** @ Kaggle T4

## この NB が答える問い
> **CRF のポテンシャルを勾配で学習すると、standalone honest 773 CV で HMM の 11.0444 を割れるか。**
> (ストレッチ目標 = PF の 10.7248 を超える)

## 前提: CRF は 15 ではなく **11.0444 から始まる**
CRF = 「[exp223 HMM] のポテンシャル(emission/遷移/初期事前)を学習可能にしたもの」。
**HMM は λ を手で固定した CRF そのもの**なので、`λ = λ_HMM` で HMM を厳密復元する
(ローカル検証ゲートA: numba CPU 参照と **max|Δ| = 0.000001 ft**、RMSE 4桁一致)。
exp088 の「CRF = 15.35」は*粗い手設定モデル*(12ft ブロック列/前向きフィルタのみ/dz 減算なし/GR σ 較正なし)の値で、
**学習フェーズは一度も走っていない**。

## Stage1 で学習する λ(6個)
`lam`(GR emission の重み)/ `sig_p`(位置カーネル幅 [ft])/ `sig_r`(rate 拡散)/ `mom`(rate の OU persistence)/
`start_sig`(初期位置事前 [ft])/ `r0_sig`(初期 dip 事前)

★この 6 個は **exp224 の CUDA エンジンがそのまま引数で受け取れるノブ**に限定してある
→ **学習は torch CRF / 評価は exp224 CUDA(2.487 s/well = 32分/773)**。学習と評価でエンジンが食い違わない。

## 損失 = soft-CLL(部分ラベル CRF の条件付き NLL)
`L = logZ_free − logZ_clamped`、`logZ_clamped` は真値の許容カーネル `log N(grid[p]; y_t, τ)` を全 t の unary に足した分配関数。
- ★事後平均の MSE は **二階微分**が要り、その瞬間 gradient checkpointing が無効化される
  (ローカル実測: B=2/T=1200 で **RSS 9GB** → 実行不能)。soft-CLL は**一階微分のみ**でメモリがチャンク幅で頭打ち。
- ローカルスモークで **CLL を下げると事後平均の RMSE も下がる**(HMM 7.78 → 6.77, 4井 in-sample)ことを確認済。

## ★このNBに入っているコード修正(2つ)
1. **`spe` 床の撤廃**: 元の HMM は `spe = max(sig_p, 0.35·step)` で、deploy(step=0.20)では **0.07ft が床**。
   exp235 の sweep が `sig_p` を振れなかったのはこれが理由。CRF は `sig_p` を ft 単位で学習するので床を外した。
   **`base` は `sig_p=0.07`(= 旧床の実効値)で走らせる → 11.0444 を厳密復元**(下記ゲート)。
2. **exp235 で発見・修正した per-well rates バグ**(batched の初期 dip 事前がバッチ先頭井の rate 格子を全井に流用)を内包。

## 🗂️ アタッチ / 実行要件
| 用途 | Kaggle パス | 必須 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ 必須 |

- **Accelerator = GPU (T4)** 必須(torch 学習 + numba.cuda 評価)。外部重み: **不要**(CRF は各井自己完結)。
- 出力: `lambda_fold{f}.json`(学習した λ)/ `crf_folds.json`(fold 毎の base vs CRF)/ `crf_oof.npz` / `crf_summary.json`
- パスと実行規模は下の「🗂️ 設定」セル 1 つに集約。

## ★実行の流れ(fold ごとに 学習 → その場で評価)
```
for fold in 0..4:
    λ_f を学習(~27分)                      … soft-CLL を print(移動平均で下降を確認)
    held-out 井を base λ で予測(~8分)      … これの和集合が base OOF になる
    held-out 井を λ_f で予測(~8分)
    ★ 同一井のペア比較 RMSE を print        … 「効いているか」がここで分かる
```
**fold0 が終わる ~40分の時点で「学習が RMSE を改善するのか悪化させるのか」が分かる。**
効いていなければそこで止められる(旧構成は全 fold 学習後にしか分からず、判明が 6 時間後だった)。
別建ての base 773 フルパスは不要(fold の和集合で揃うため)。

## 使い方
1. **まず `SMOKE=True`**(32井・4 step・fold0 のみ, 数分)で最後まで通ることを確認。
2. `SMOKE=False` で本番。見積 ≈ **(学習 27分 + 評価 16分)× 5 fold ≈ 3.6h**。
   - `STEPS=60` は初回実行(150)のログ由来: `lam` は it60 で収束し、以降は 0.28〜0.32 の振動(ミニバッチ雑音)。

## 合否ゲート(必ず確認)
- `persistence pooled = 15.9099`(全773時)→ 集計が公式CVと同一。
- **`base` の pooled が 11.0444 と |Δ| ≤ 0.02** → エンジン健全(f32 ドリフト内。exp224 実測は 11.0503)。
- ★**本命**: `CRF(OOF) の pooled < 11.0444` か。**これが割れなければ Stage2(断層ジャンプ・条件付きゲート)へ進む意味は薄い**。

## ⚠ 損失と評価指標は別物(結果の読み方)
損失 = soft-CLL(**真値の ±τ 以内に確率質量をどれだけ置けたか**)/ 評価 = **事後平均の RMSE**。
**事後を広げれば質量は稼げても、平均が良くなる保証はない。** λ が動いた(= CLL が下がった)ことは
RMSE 改善の証拠にならない。**判断は fold ごとのペア比較 RMSE でのみ行う。**

## CV プロトコル(leak-free)
typewell-group **5-fold**(exp041 `make_folds(kind="tw")` と同一 = group 昇順 rank % 5、seed 不使用の決定論)。
λ は **train fold の井のみ**で学習 → **held-out fold の井を予測** = OOF。スコアは **773 井フル**(CLAUDE.md 鉄則)。
"""

CELL_CFG = '''import os
# =========================================================
# 🗂️ 設定  ここだけ直せば全て済む
# =========================================================
COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
if not os.path.isdir(os.path.join(COMP_DIR, "train")):
    for _c in ("/kaggle/input/rogii-wellbore-geology-prediction", "input", "../input"):
        if os.path.isdir(os.path.join(_c, "train")):
            COMP_DIR = _c; break

OUT_DIR = "/kaggle/working"

# ---- 実行規模 ----
SMOKE   = True    # ★まず True(32井・4 step・fold0 のみ, 数分)で通す → False で本番

# ---- 学習(Stage1)----
STEPS   = 60      # ★Adam ステップ数 / fold。初回実行(STEPS=150)のログで lam は it60 で収束し、
                  #   以降は 0.28〜0.32 の振動(=ミニバッチ雑音)だった → 150 は 2.5倍の無駄。68分→27分/fold。
BATCH   = 8       # 1 ステップあたりの井数
TMAX    = 2000    # ★学習時のみ eval ゾーンを先頭 TMAX 点に truncate(コスト削減)。スコアには使わない
LR      = 0.05
TAU     = 2.0     # soft-CLL の許容幅 [ft](τ→0 で厳密 CLL)
REG     = 1e-3    # λ_HMM への L2(exp088「自由に動かすと +11ft」への構造的防御)
CHUNK   = 8       # gradient checkpoint のチャンク幅(小さいほど省メモリ・遅い)

# ---- 評価(exp224 CUDA エンジン)----
BUDGET_GB = 5.0   # ALPHA メモリ予算。★torch と GPU を交互に使うので exp235 の 8 より控えめ
TPB       = 128
TIME_BUDGET_H = 8.0   # ★これを超える見込みの fold は開始しない(完了分は保存済 = 途中終了しても結果が残る)

print(("OK  " if os.path.isdir(os.path.join(COMP_DIR, "train")) else "⚠ MISSING ") + f"COMP_DIR={COMP_DIR}")
os.makedirs(OUT_DIR, exist_ok=True)

import torch
from numba import cuda
print("torch", torch.__version__, "| torch.cuda:", torch.cuda.is_available(), "| numba.cuda:", cuda.is_available())
assert torch.cuda.is_available() and cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"
'''

CELL_IO = '''# --- データ読込(pf_common 相当を COMP_DIR 版で inline) ---
import glob, json, gc, time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")


def train_dir():
    return os.path.join(COMP_DIR, "train")


def list_train_wells(base=None):
    base = base or train_dir()
    return sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(base, "*__horizontal_well.csv")))


def load_well(wid, base):
    hw = pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(base, f"{wid}__typewell.csv"))
    return hw, tw
'''

CELL_FOLDS = '''# =========================================================
# fold(exp041 combiner.make_folds(kind="tw") と同一 = typewell-group 昇順 rank % 5, seed 不使用)
# 773 井 / 54 グループ。ローカルで生成して埋め込み(exp019 cache_well_stats.csv 由来)。
# =========================================================
FOLD = json.loads(__FOLD_JSON__)
_sz = {f: sum(1 for v in FOLD.values() if v == f) for f in range(5)}
print(f"folds: {len(FOLD)} 井 / サイズ {_sz}")
assert len(FOLD) == 773 and _sz == {0: 194, 1: 170, 2: 146, 3: 139, 4: 124}, "fold が exp041 と不一致"
'''

CELL_DATA = r'''# =========================================================
# 井のキャッシュ + 評価ヘルパ(exp224 CUDA エンジン)
#   ★prep(em=[T,P] f32 ≈ 27MB/井)を 773 井ぶん保持すると 20.7GB → RAM を食い潰す。
#     DataFrame だけキャッシュ(~0.56GB)し、prep は **バケット毎に作って捨てる**。
# =========================================================
HMM_KEYS = ("step", "band_pad", "n_rates", "rate_span", "rate_center", "sig_r", "sig_p",
            "mom", "lam", "emission", "sigma_mode", "df", "start_sig", "r0_sig")
BASE = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, rate_center="zero",
            sig_r=0.002, sig_p=0.07, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std",
            df=4.0, start_sig=0.75, r0_sig=0.01)
# ★sig_p=0.07: 元コードの spe = max(sig_p=0.02, 0.35*0.20) = 0.07 と同値(床を撤廃したので明示する)

base_dir = train_dir()
ALL = [w for w in list_train_wells(base_dir) if w in FOLD]
if SMOKE:
    # ★fold0(held-out)と非fold0(train)を必ず混ぜる。単純な先頭 N 井だと fold0 が 0 本になり
    #   OOF 経路が一度も踏まれない(ローカル検証で実際に踏んだ罠)。
    ALL = [w for w in ALL if FOLD[w] == 0][:8] + [w for w in ALL if FOLD[w] != 0][:24]
    STEPS, BATCH, TMAX, FOLDS_RUN = 4, 4, 600, [0]
else:
    FOLDS_RUN = [0, 1, 2, 3, 4]

HW, TW, WIDS, TRUE, LAST, TMETA, PMETA = [], [], [], [], [], [], []
for w in ALL:
    hw, tw = load_well(w, base_dir)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw["TVT_input"].isna().to_numpy()
    if ev.sum() == 0 or len(kn) == 0:
        continue
    tw_tvt = tw["TVT"].to_numpy(float)
    lt = float(kn.iloc[-1]["TVT_input"])
    gmin = max(tw_tvt.min() - 40.0, lt - BASE["band_pad"]); gmax = min(tw_tvt.max() + 40.0, lt + BASE["band_pad"])
    HW.append(hw); TW.append(tw); WIDS.append(w); TRUE.append(hw["TVT"].to_numpy(float)[ev])
    LAST.append(lt); TMETA.append(int(ev.sum()))
    PMETA.append(len(np.arange(gmin, gmax + BASE["step"], BASE["step"])))
W = len(WIDS)
NPTS = np.array([len(t) for t in TRUE])
true_flat = np.concatenate(TRUE)
per_flat = np.concatenate([np.full(NPTS[i], LAST[i]) for i in range(W)])
pooled_per = float(np.sqrt(np.mean((true_flat - per_flat) ** 2)))
print(f"wells={W}  points={NPTS.sum()}  folds={FOLDS_RUN}  steps={STEPS} batch={BATCH} tmax={TMAX}")
print(f"pooled persistence = {pooled_per:.4f}   (全773なら 15.9099 = 集計健全)")


def make_buckets(idx, R, budget_gb):
    """T 昇順 + ALPHA[(T+1),B,P,R] f32 が budget 以内になるようバケット化。"""
    order = sorted(idx, key=lambda i: TMETA[i])
    budget, buckets, cur = budget_gb * 1e9, [], []
    for i in order:
        cur.append(i)
        need = (max(TMETA[j] for j in cur) + 1) * len(cur) * max(PMETA[j] for j in cur) * R * 4
        if need > budget and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


def run_cfg(idx, cfg, label):
    """idx の井を cfg(HMM ハイパラ)で予測 → {i: mean}。CUDA 融合カーネル(exp224)。"""
    gc.collect(); torch.cuda.empty_cache()          # ★torch が握った GPU を解放してから numba.cuda へ
    out, t0 = {}, time.time()
    for bi, bk in enumerate(make_buckets(idx, cfg["n_rates"], BUDGET_GB)):
        S_list = [_prep(HW[i], TW[i], **{k: cfg[k] for k in HMM_KEYS}) for i in bk]
        for i, (mean, std) in zip(bk, run_batch_cuda(S_list, tpb=TPB)):
            out[i] = mean.astype(np.float32)
        del S_list
        if (bi + 1) % 40 == 0:
            gc.collect()
    dt = time.time() - t0
    print(f"      {label}: {len(idx)}井 {dt/60:.1f}分 ({dt/max(len(idx),1):.2f} s/well)", flush=True)
    return out


def rmse_on(preds, idx):
    """idx の井だけで pooled RMSE(= 同じ井の集合でペア比較できる)。"""
    p = np.concatenate([preds[i] for i in idx])
    t = np.concatenate([TRUE[i] for i in idx])
    return float(np.sqrt(np.mean((p - t) ** 2)))


# warmup(JIT を計測から除外)
_bk = make_buckets(list(range(W)), 41, BUDGET_GB)[0][:2]
_t = time.time(); run_batch_cuda([_prep(HW[i], TW[i], **{k: BASE[k] for k in HMM_KEYS}) for i in _bk], tpb=TPB)
print(f"warmup(JIT) {time.time()-_t:.0f}s"); gc.collect()
'''

CELL_LOOP = r'''# =========================================================
# ★fold ごとに 学習 → その fold の held-out を base λ と 学習 λ の **両方**で予測 → ペア比較 RMSE を print
#
#   こうする理由: λ の値が動いても RMSE がどうなるかは分からない(soft-CLL は「真値±τ に確率質量を置く」目的で、
#   評価指標は「事後平均の RMSE」= 別物)。全 fold の学習を終えてから評価すると、答えが出るのが 6 時間後になる。
#   fold0 の学習直後(~40分)に **同一井でのペア比較**が出れば、効いていない場合そこで止められる。
#
#   ★base OOF も fold の和集合(= 全773井)で自動的に揃うので、別建ての base フルパスは不要。
#
#   学習も **deploy 格子(step0.20/pad150/R41)** で行う。粗格子で学習すると 5-tap の支持幅が ft で変わり
#   (±1.0ft vs ±0.4ft)sig_p が転移しないため。コスト削減は T の truncate(TMAX)だけで行う。
# =========================================================
DEV, DT = "cuda", torch.float32
GRID = dict(HMM_CFG)                       # step=0.20, n_rates=41, rate_span=0.10, band_pad=150.0
TRAIN_PARAMS = ["log_lam", "log_sig_p", "log_sig_r", "logit_mom", "log_start_sig", "log_r0_sig"]
LAM_KEYS = ["lam", "sig_p", "sig_r", "mom", "start_sig", "r0_sig"]


def prep_train(i):
    """井 index i(キャッシュ済 HW/TW)→ 学習用 prep。"""
    S = prep_well(HW[i], TW[i], **GRID)
    if S is None:
        return None
    S["_true"] = HW[i]["TVT"].to_numpy(float)[S["ev_index"]]
    if TMAX and len(S["dm"]) > TMAX:       # ★学習のみ(スコアには使わない)
        for k in ["gr", "miss", "xj", "dmd", "dm", "dz", "_true"]:
            S[k] = S[k][:TMAX]
        S["ev_index"] = S["ev_index"][:TMAX]
    return S


def train_fold(f, rng):
    tr = [i for i in range(W) if FOLD[WIDS[i]] != f]
    par = CRFParams(dtype=DT).to(DEV)      # 全 use_* False = 素の HMM(λ=λ_HMM)
    for n, p in par.named_parameters():
        p.requires_grad_(n in TRAIN_PARAMS)
    tuned = [p for n, p in par.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam(tuned, lr=LR)

    hist, t0 = [], time.time()
    for it in range(STEPS):
        sel = rng.choice(tr, size=min(BATCH, len(tr)), replace=False)
        preps = [q for q in (prep_train(i) for i in sel) if q is not None]
        ba = build_batch(preps, DEV, DT)
        y = torch.zeros((ba["B"], ba["T"]), dtype=DT, device=DEV)
        m = torch.zeros_like(y)
        for b, S in enumerate(preps):
            t = len(S["dm"])
            y[b, :t] = torch.as_tensor(S["_true"], dtype=DT, device=DEV)
            m[b, :t] = 1.0
        L = soft_cll_loss(par, ba, y, m, tau=TAU, chunk=CHUNK)
        obj = L + REG * par.l2_to_hmm()
        opt.zero_grad(); obj.backward()
        torch.nn.utils.clip_grad_norm_(tuned, 5.0)
        opt.step()
        hist.append(float(L))
        del ba, y, m, preps, L, obj
        if it % 5 == 0 or it == STEPS - 1:
            r = par.report()
            # ★soft-CLL は井ごとに水準が違う(ミニバッチ 8 井なので step 毎に大きく揺れる)ため、
            #   単発値でなく **直近10step の移動平均**を見る。これが下がっていなければ学習できていない。
            ma = float(np.mean(hist[-10:]))
            print(f"    fold{f} it{it:3d}  cll={float(hist[-1]):.4f} (ma10 {ma:.4f})  "
                  f"lam={r['lam']:.4f} sig_p={r['sig_p']:.4f} sig_r={r['sig_r']:.5f} "
                  f"mom={r['mom']:.5f} ssig={r['start_sig']:.3f} r0sig={r['r0_sig']:.5f} "
                  f"| {(time.time()-t0)/60:.1f}min", flush=True)
        if it % 20 == 0:
            gc.collect(); torch.cuda.empty_cache()
    r = par.report()
    out = {k: r[k] for k in LAM_KEYS}
    out.update(minutes=(time.time() - t0) / 60, cll_first=float(np.mean(hist[:5])),
               cll_last=float(np.mean(hist[-10:])))
    del par, opt, tuned
    gc.collect(); torch.cuda.empty_cache()
    return out


LAMBDAS, base_preds, crf_preds, ROWS = {}, {}, {}, []
_t0, _done = time.time(), []
for f in FOLDS_RUN:
    # 時間ガード: 完了 fold の平均所要から見積り、超過見込みなら **開始しない**(完了分は保存済)
    if _done and (time.time() - _t0) + float(np.mean(_done)) > TIME_BUDGET_H * 3600:
        print(f"\n⏹ 時間予算 {TIME_BUDGET_H}h を超える見込み → fold{f} 以降は中止。"
              f"完了 fold だけで下の集計を出す。"); break

    print(f"\n=== fold {f}: 学習({len(ALL)-sum(1 for w in ALL if FOLD[w]==f)}井)===", flush=True)
    p_json = os.path.join(OUT_DIR, f"lambda_fold{f}.json")
    if os.path.exists(p_json):                                   # RESUME(再実行時)
        LAMBDAS[f] = json.load(open(p_json)); print(f"  SKIP(既存 {p_json})")
    else:
        LAMBDAS[f] = train_fold(f, np.random.default_rng(100 + f))
        json.dump(LAMBDAS[f], open(p_json, "w"), indent=2)

    idx = [i for i in range(W) if FOLD[WIDS[i]] == f]
    if not idx:
        continue
    lam = LAMBDAS[f]
    print(f"  --- fold{f} held-out {len(idx)}井 で base vs CRF(同一井のペア比較)---", flush=True)
    pb = run_cfg(idx, BASE, "base(λ_HMM)")
    pc = run_cfg(idx, dict(BASE, **{k: lam[k] for k in LAM_KEYS}), "CRF (学習λ)")
    base_preds.update(pb); crf_preds.update(pc)
    rb, rc = rmse_on(pb, idx), rmse_on(pc, idx)
    mark = "🟢 改善" if rc < rb - 0.02 else ("🔴 悪化" if rc > rb + 0.02 else "⚪ wash")
    print(f"  ★ fold{f}  base = {rb:.4f}   CRF = {rc:.4f}   Δ = {rc-rb:+.4f}   {mark}"
          f"   (cll {lam.get('cll_first', float('nan')):.4f} → {lam.get('cll_last', float('nan')):.4f})", flush=True)
    ROWS.append(dict(fold=f, n_wells=len(idx), base=rb, crf=rc, delta=rc - rb, **{k: lam[k] for k in LAM_KEYS}))
    _done.append(time.time() - _t0 - sum(_done))
    json.dump(ROWS, open(os.path.join(OUT_DIR, "crf_folds.json"), "w"), indent=2, default=float)

print(f"\n学習+評価 完了 {len(ROWS)} fold / {(time.time()-_t0)/60:.1f}分")
'''

CELL_SUMMARY = r'''# --- 集計・結論 ---
import pandas as pd

df = pd.DataFrame(ROWS)
print(df[["fold", "n_wells", "base", "crf", "delta"] + LAM_KEYS].to_string(index=False,
      float_format=lambda v: f"{v:.4f}"))

done = sorted(base_preds.keys())
SUM = dict(persistence=pooled_per, n_wells=W, n_eval_wells=len(done), lambdas=LAMBDAS, folds=ROWS)
if done:
    b = rmse_on(base_preds, done)
    c = rmse_on(crf_preds, done)
    SUM["base_pooled"], SUM["crf_pooled"] = b, c
    full = len(done) == W and W >= 700
    np.savez(os.path.join(OUT_DIR, "crf_oof.npz"),
             wid=np.array([WIDS[i] for i in done]), n=np.array([NPTS[i] for i in done]),
             true=np.concatenate([TRUE[i] for i in done]),
             base=np.concatenate([base_preds[i] for i in done]),
             crf=np.concatenate([crf_preds[i] for i in done]),
             fold=np.array([FOLD[WIDS[i]] for i in done]))

    print("\n" + "=" * 70)
    print(f"persistence            {pooled_per:.4f}    (773 なら 15.9099 = 集計健全)")
    gate = ("✅ エンジン健全" if abs(b - 11.0444) <= 0.02 else "🔴 GATE FAIL(|Δ|>0.02)") if full \
        else "(全773井でないのでゲート判定なし)"
    print(f"HMM  (λ=λ_HMM)         {b:.4f}    [CPU 参照 11.0444]  {gate}")
    print(f"PF   (exp160 参照)      10.7248")
    print(f"★ CRF Stage1 (OOF)     {c:.4f}    Δ vs HMM = {c - b:+.4f}   ({len(done)}井)")
    print("=" * 70)
    if not full:
        print("⚠ 全773井ではないので **採否には使えない**(CLAUDE.md 鉄則)。方向の確認のみ。")
    elif c < b - 0.02:
        print("🟢 学習が HMM を割った。→ Stage2(断層ジャンプ・条件付きゲート・Student-t)へ進む価値あり。")
        if c < 10.7248:
            print("🟢🟢 PF(10.7248)も超えた。")
    elif c > b + 0.02:
        print("🔴 学習が RMSE を悪化させた。λ が動いても RMSE が悪くなるのは、"
              "**損失(soft-CLL = 真値±τ に確率質量を置く)と読み出し(事後平均の RMSE)のミスマッチ**が主因の公算。"
              "→ 損失を変える / 読み出しに γ(power posterior)を入れる、が次手。")
    else:
        print("⚪ wash(|Δ|≤0.02)。大域スカラは飽和の公算 → Stage2 の構造項(断層ジャンプ)が本命。")

json.dump(SUM, open(os.path.join(OUT_DIR, "crf_summary.json"), "w"), indent=2, default=float)
print("\n※ この NB は standalone のみを測る。ブレンド価値(exp226 α枠 / ρ 維持)は別途ローカルで評価する。")
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


CELL_FOLDS = CELL_FOLDS.replace("__FOLD_JSON__", repr(json.dumps(FOLD)))

nb = {
    "cells": [md(MD0), code(CELL_CFG), code(CELL_IO),
              code(gpu_src), code(cuda_src), code(crf_src),
              code(CELL_FOLDS), code(CELL_DATA), code(CELL_LOOP), code(CELL_SUMMARY)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

# ---------- 健全性スキャン ----------
txt = json.dumps(nb)
assert "cache=True" not in txt, "njit cache=True 混入(Kaggle ノートで no locator available)"
assert "from hmm2_gpu import" not in txt, "クロスインポートが残存"
assert "run_batch_cuda" in txt and "@cuda.jit" in txt and "_prep" in txt
assert "rates_np[b] = S[" in txt, "per-well rates 修正が NB に載っていない"
assert "spe = sig_p\\n" in txt or "spe = sig_p\n" in "".join(gpu_src), "spe 床の撤廃が NB に載っていない"
assert "CRF_NEG" in txt and "soft_cll_loss" in txt and "CRFParams" in txt

# パス集約ルール(CLAUDE.md): /kaggle/... のリテラルは CONFIG セル(index 1)にしか無いこと
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code" or i == 1:
        continue
    assert "/kaggle/" not in "".join(c["source"]), f"cell {i} に /kaggle パスが散在(集約ルール違反)"

out = os.path.join(HERE, "train_exp237_crf_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "| cells", len(nb["cells"]), "|", os.path.getsize(out) // 1024, "KB")
