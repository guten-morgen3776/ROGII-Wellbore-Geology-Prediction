"""
exp237 Stage2: **CRF 構造項の 773 honest CV sweep** NB を生成(自己完結・Kaggle T4)。

  python build_sweep2_nb.py  -> sweep2_exp237_crf_nb.ipynb

## なぜ「学習」でなく「sweep」なのか(2026-07-14 ユーザ承認)
[[exp235]] sweep が 773 フルで示した事実:
  base(公開NB設定) 11.0443 に対し **lam/sig_r を振った 10 config が全て悪化**(lam0.6 +0.19 / lam1.5 +0.28 /
  sr0.001 +1.34 / sr0.004 +1.96 …)= **base は RMSE 面で既に(鋭い)局所最適**。
一方 exp237 Stage1 の soft-CLL 学習は **lam を 1.0 → 0.30 に押していた** = **RMSE が悪化する方向**。
機序: soft-CLL は `L = −log E_q[exp(−S(x)/2τ²)]` = **カバレッジ目的**(事後のどこかに真値近傍の経路があるか)で、
評価指標は **事後平均(重心)の RMSE**。壊滅井では「事後を広げる」だけで CLL が劇的に下がるため、
勾配は常に**ヘッジ**を指す。→ **この損失で Stage2 を学習させると ε(ジャンプ確率)も同じ理由で吊り上がり、
[[exp158]](AMCL 一様注入で 11 → 34-61)の破滅を再現する公算が高い**。

→ **Stage2 の中核はパラメータが 2 個(ε, σ_w)しかない**ので、勾配学習をやめて **RMSE そのもので直接 sweep** する。
   損失↔指標のミスマッチが原理的に消え、学習パラメータが無いので fold も leak 検討も要らない([[exp235]] と同じ扱い)。
   **モデルは CRF のまま**(断層ジャンプ = HMM のスカラをどう振っても到達できない関数形)。変えるのは当てはめ方だけ。

## エンジン
**torch CRF([crf.py](crf.py))だけ**で完結する。hmm2_gpu/hmm2_cuda の inline は不要:
  - `CRFParams()` 既定(use_* 全 False)= λ_HMM = **HMM を厳密復元**
    (ローカル ゲートA: numba CPU 参照と max|Δ| = 1e-6 ft, RMSE 4桁一致)
  - `use_jump=True` で **wide-tap ジャンプ混合**(Cauchy 裾, ±16ft)が入る = 本 exp の本題

## ε / σ_w の物理アンカー(本 exp で実測)
- **断層レート ≈ 1.02e-4 / ft**(|ΔTVT|>1ft のステップ 386 本 / eval 総長 3.78e6 ft)
- **|throw| 中央値 3.12 ft**(p90 6.35 / [[exp122]] faults.csv 275 イベント)
→ `eps=1e-4, sig_w=3` が **物理的に正しい点**。sweep はこの周りを張る。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
crf_src = open(os.path.join(HERE, "crf.py")).read()

# crf.py が期待どおりの部品を持っていることを build 時に担保
for tok in ("class CRFParams", "def prep_well", "def predict", "def posterior_mean",
            "use_jump", "WIDE_FT", "log_sig_w", "eps_w0"):
    assert tok in crf_src, f"crf.py に {tok} が無い"

MD0 = """# exp237 Stage2 — **CRF 構造項の 773 honest CV sweep**(断層ジャンプ)@ Kaggle T4

## この NB が答える問い
> **HMM の遷移が「確率 0」で棄却している断層ジャンプを CRF に入れると、standalone honest 773 CV は改善するか。**

これは **HMM のハイパラをどう振っても到達できない関数形**の話であり、Stage1(= 既存 6 ノブのチューニング)とは別物。

## 背景: なぜ「学習」でなく「sweep」なのか

**[[exp235]] sweep(773 フル)**: base 11.0443 に対し **lam/sig_r を振った 10 config が全て悪化**
(lam0.6 **+0.19** / lam1.5 **+0.28** / lam2.0 **+1.00** / sr0.001 **+1.34** / sr0.003 **+0.84** / sr0.004 **+1.96**)
→ **公開NB の設定は RMSE 面で既に(しかも鋭い)局所最適**。「未チューニングだから伸びしろがある」は反証された。

**exp237 Stage1(soft-CLL 勾配学習)**: `lam` を 1.0 → **0.30** に押していた = **RMSE が悪化する方向**。
- 機序: `L = −log E_q[ exp(−S(x)/2τ²) ]` は **カバレッジ目的**(事後のどこかに真値近傍の経路があるか)。
  評価指標は **事後平均(重心)の RMSE**。**別物。**
- 壊滅井では「事後を広げる」だけでカバレッジが跳ね上がり CLL が劇的に下がる。log なのでその井が勾配を支配する
  → 勾配は常に **ヘッジ(広げろ)** を指す。
- ★**この損失で ε(ジャンプ確率)を学習させると、同じ理由で ε が吊り上がる** → [[exp158]](AMCL 一様注入で
  11 → 34-61 の破滅)を再現する公算が高い。

→ **Stage2 の中核はパラメータが 2 個(`ε`, `σ_w`)しかない。勾配学習をやめて RMSE そのもので直接 sweep する。**
損失↔指標のミスマッチが原理的に消え、学習パラメータが無いので **fold も leak 検討も不要**([[exp235]] と同じ扱い)。
**モデルは CRF のまま。変えるのは当てはめ方だけ。**

## 何を入れるか — wide-tap 断層ジャンプ混合

現行 HMM の位置カーネルは **5-tap = μ ± 0.4ft のハード打切り**(その外は `masked_fill(NEG)` = **確率 0**)。
eval ゾーンの実測 |ΔTVT| は **最大 15.6ft**、**1ft 超のステップを持つ井が 208/773(26.9%)**。
**≥2ft の断層井 124(16.0%)が HMM 全 SSE の 25.8%** を担う。

```
narrow = 現行 5-tap Gauss(σ_p)                      … 通常のドリフト
wide   = ±{1,2,3.5,6,10,16} ft の 12-tap Cauchy(σ_w) … 断層ジャンプ(重い裾)
cur    = logsumexp( log(1−ε)+narrow ,  log(ε)+wide ) + λ·emission
```
- ⚠ [[exp158]] を踏まないための設計: **帯全域への一様混合はしない**。±16ft の**局所的な重い裾**に限定し、`ε` は小さく保つ。
- ★PF と違い **厳密 FB(後ろ向きパスあり)**なので、**偽のジャンプは「その後の GR」に支持されなければ事後で消える**。
  これが PF(forward-only + resample)には原理的に無い性質であり、AMCL が破滅したのに CRF では通りうる根拠。

## ε / σ_w の物理アンカー(実測)
| | 値 | 出所 |
|---|---|---|
| 断層レート | **≈ 1.02e-4 / ft** | \\|ΔTVT\\|>1ft のステップ 386 本 / eval 総長 3.78e6 ft |
| \\|throw\\| 中央値 | **3.12 ft**(p90 6.35) | [[exp122]] `faults/faults.csv`(275 イベント / 188 井) |

→ **`eps=1e-4, sig_w=3` が物理的に正しい点**。sweep はこの周りを張る。

## エンジン
**torch CRF([crf.py](crf.py))だけ**で完結(hmm2_gpu / hmm2_cuda の inline は不要)。
- `CRFParams()` 既定(`use_*` 全 False)= **λ_HMM = HMM を厳密復元**
  (ローカル検証ゲートA: numba CPU 参照と **max\\|Δ\\| = 0.000001 ft**、RMSE 4桁一致)
- `use_jump=True` で wide-tap ジャンプが入る。

## 🗂️ アタッチ / 実行要件
| 用途 | Kaggle パス | 必須 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ 必須 |

- **Accelerator = GPU (T4)** 必須。外部重み **不要**(CRF は各井自己完結)。
- 出力: `sweep2_meta.npz` / `sweep2_<tag>.npz`(config 毎の 773 予測)/ `sweep2_summary.csv`(**config 完了ごとに追記**)
- パス・実行規模・sweep グリッドは下の 2 セルに集約。

## 使い方
1. **まず `SMOKE=True`**(20井・base + 本命1本, 数分)で通ることを確認。**ここで s/well が出る**ので所要が見積もれる。
2. `SMOKE=False` で本番。1 config ≈ **40–70分**(torch エンジンの T4 実測次第 → smoke の s/well ×773)。
   `TIME_BUDGET_H`(既定 8.0)を超えそうな config は **開始しない**(graceful stop)。続きは `CONFIG_SLICE` で。

## 合否ゲート(必ず確認)
- `persistence pooled = 15.9099`(全773時)→ 集計が公式 CV と同一。
- ★**`base`(ジャンプ off)の pooled が 11.044 ± 0.02** → **torch CRF エンジンが HMM を再現している**証拠。
  ここが崩れたら以降の config は全て無意味。
- ★★**本命**: `jump_*` のいずれかが **base を有意に下回るか**。
  下回らなければ「断層ジャンプは効かない」= CRF の構造項に芽は無い、と結論できる(それも収穫)。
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

SMOKE         = True     # ★まず True(20井 × base+本命1本, 数分)→ False で本番(全773)
BUDGET_GB     = 8.0      # GPU メモリ予算。バケット幅 B を自動決定(T4 16GB なら 8 で安全)
CHUNK         = 16       # gradient checkpoint のチャンク幅(小さいほど省メモリ・遅い)
TIME_BUDGET_H = 8.0      # ★これを超える見込みの config は開始しない(完了分は都度保存済)
CONFIG_SLICE  = (0, 99)  # sweep グリッドの [start,end) を実行。セッション分割用
RESUME        = True     # 既に sweep2_<tag>.npz がある config はスキップ

print(("OK  " if os.path.isdir(os.path.join(COMP_DIR, "train")) else "⚠ MISSING ") + f"COMP_DIR={COMP_DIR}")
os.makedirs(OUT_DIR, exist_ok=True)

import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
assert torch.cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"
print("GPU:", torch.cuda.get_device_name(0))
'''

CELL_IO = '''# --- データ読込 ---
import glob, json, gc, time, csv, math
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

CELL_GRID = '''# =========================================================
# 🎛️ SWEEP グリッド(優先度順。時間切れは後ろから落ちる)
# =========================================================
# 物理アンカー(実測): 断層レート ≈ 1.02e-4 /ft、|throw| 中央値 3.12ft(p90 6.35, max 152)。
#   → eps=1e-4 が物理レート。sig_w は wide-tap の**重い裾の減衰スケール** [ft]。
#   ⚠ sig_w は「throw 中央値そのもの」ではない: wide タップ ±{1,2,3.5,6,10,16}ft は対数間隔で、
#     Cauchy 密度を tap 点で評価して正規化すると小オフセットに質量が寄る(Jacobian 補正なし)。
#     sig_w は「大きい throw をどれだけ許すかのダイヤル」と読む(sig_w↑ で ±6/10/16ft の tap が相対的に重くなる)。
#
# cfg のキー:
#   jump=(eps, sig_w) … wide-tap 断層ジャンプ(Cauchy 裾, ±{1,2,3.5,6,10,16}ft)
#   sig_p=x           … ★control: narrow カーネル幅を x[ft] に(ジャンプ off)。narrow の飽和を示す
#   tstud/calib/emgate … emission 側(遷移の問いとは別軸。時間が余れば)
SWEEP = [
    dict(tag="base"),                                   # ★ゲート: 11.044 ± 0.02(HMM 再現)

    # ★control: narrow を目一杯広げる(ジャンプ off)。narrow は 5-tap = ±0.4ft のハード打切りゆえ
    #   sig_p を上げても質量を ±0.4ft の外に置けず飽和 → base ≈ のはず。
    #   もし jump が改善して control が base のままなら、**改善は ≥1ft の質量(=断層スケール)由来**であり
    #   「位置拡散を初めて入れただけ」という交絡を排除できる(敵対レビュー critical への回答)。
    dict(tag="ctrl_narrow_p0.4", sig_p=0.40),

    # --- ★本命: 断層ジャンプ(sig_w=3 に固定して eps を物理レート ±1桁 振る)---
    dict(tag="jump_e1e-4_w3",  jump=(1e-4, 3.0)),       # ★物理レートそのもの
    dict(tag="jump_e3e-4_w3",  jump=(3e-4, 3.0)),
    dict(tag="jump_e3e-5_w3",  jump=(3e-5, 3.0)),
    dict(tag="jump_e1e-3_w3",  jump=(1e-3, 3.0)),       # 物理の 10倍(exp158 の破滅域に近づくか)

    # --- sig_w(裾の重さ)方向 ---
    dict(tag="jump_e1e-4_w6",  jump=(1e-4, 6.0)),
    dict(tag="jump_e1e-4_w1.5", jump=(1e-4, 1.5)),

    # --- emission 側(遷移の問いとは別軸。時間が余れば)---
    dict(tag="tstud_pi.5_df4", tstud=(0.5, 4.0)),
    dict(tag="calib_full",     calib=(1.0, 1.0)),
    dict(tag="emgate_gm-.5",   emgate=(0.0, -0.5)),     # GR 補間値(欠損)の emission を弱める
]
if SMOKE:
    SWEEP = [SWEEP[0], SWEEP[1], SWEEP[2]]              # base + control + 本命1本
SWEEP = SWEEP[CONFIG_SLICE[0]:CONFIG_SLICE[1]]
print(f"{len(SWEEP)} configs:", [c["tag"] for c in SWEEP])
'''

CELL_DRIVER = r'''# =========================================================
# sweep 本体
#   ★crf の prep は em 行列を持たない(GPU 上で gr/gr_grid から作る)ので **773井ぶん全部キャッシュしても ~0.3GB**。
#     → prep は 1 回だけ作って全 config で使い回す。
# =========================================================
DEV, DT = "cuda", torch.float32
GRID = dict(HMM_CFG)                       # step=0.20, n_rates=41, rate_span=0.10, band_pad=150.0
R = GRID["n_rates"]
K_NARROW, K_WIDE = 5, len(WIDE_FT)

base_dir = train_dir()
wells = list_train_wells(base_dir)
if SMOKE:
    wells = wells[:20]

# ---- prep を全井ぶん作る ----
t0 = time.time()
PREPS, WIDS, TRUE, LAST = [], [], [], []
for w in wells:
    hw, tw = load_well(w, base_dir)
    S = prep_well(hw, tw, **GRID)
    if S is None:
        continue
    PREPS.append(S); WIDS.append(w)
    TRUE.append(hw["TVT"].to_numpy(float)[S["ev_index"]])
    LAST.append(S["last_tvt"])
    del hw, tw
W = len(WIDS)
NPTS = np.array([len(t) for t in TRUE])
TM = np.array([len(S["dm"]) for S in PREPS])
PM = np.array([len(S["grid"]) for S in PREPS])
true_flat = np.concatenate(TRUE)
per_flat = np.concatenate([np.full(NPTS[i], LAST[i]) for i in range(W)])
pooled_per = float(np.sqrt(np.mean((true_flat - per_flat) ** 2)))
print(f"wells={W} points={NPTS.sum()} | T mean={TM.mean():.0f} max={TM.max()} | P max={PM.max()} | prep {time.time()-t0:.0f}s")
print(f"pooled persistence = {pooled_per:.4f}   (全773なら 15.9099 = 集計健全)")
if not SMOKE:                              # ★本番は集計健全性をハードで担保(CLAUDE.md 鉄則, print だけにしない)
    assert W == 773, f"W={W} != 773(井が無言で drop された)"
    assert abs(pooled_per - 15.9099) < 1e-3, f"persistence {pooled_per} != 15.9099(集計バグ)"
np.savez(os.path.join(OUT_DIR, "sweep2_meta.npz"), wid=np.array(WIDS), n=NPTS,
         true=true_flat, last_tvt=np.array(LAST), T=TM, P=PM)


# ---- メモリ予算からバケット(井の束)を決める ----
def mem_bytes(B, T, P, K):
    """f32 での概算ピーク: u/q/unary [B,T,P] ×3 + tap テーブル + checkpoint 境界 + チャンク内の中間量。"""
    per = 3 * T * P                      # u, q, unary
    per += T * R * (K + 8)               # lp_n / lp_w / lrk / b0
    per += (T // CHUNK + 1) * P * R      # checkpoint 境界の alpha
    per += CHUNK * P * R * K * 4         # チャンク内の中間量(gather/mask/logsumexp)
    return 4 * B * per


def make_buckets(K):
    order = sorted(range(W), key=lambda i: TM[i])
    budget, out, cur = BUDGET_GB * 1e9, [], []
    for i in order:
        cur.append(i)
        if mem_bytes(len(cur), int(max(TM[j] for j in cur)), int(max(PM[j] for j in cur)), K) > budget and len(cur) > 1:
            out.append(cur[:-1]); cur = [i]
    if cur:
        out.append(cur)
    return out


def make_par(cfg):
    """sweep の 1 行 → CRFParams(学習しない。値を直接埋める)。"""
    par = CRFParams(use_jump="jump" in cfg, use_tstud="tstud" in cfg,
                    use_calib="calib" in cfg, use_emgate="emgate" in cfg, dtype=DT)
    with torch.no_grad():
        if "sig_p" in cfg:                                       # ★control: narrow を目一杯広げる(ジャンプ off)
            par.log_sig_p.fill_(float(math.log(cfg["sig_p"])))
        if "jump" in cfg:
            eps, sw = cfg["jump"]
            par.eps_w0.fill_(float(math.log(eps / (1 - eps))))   # logit(eps) = 定数ゲート(eps_w=0)
            par.log_sig_w.fill_(float(math.log(sw)))
        if "tstud" in cfg:
            pi, df = cfg["tstud"]
            par.logit_pi.fill_(float(math.log(pi / (1 - pi)))); par.log_df.fill_(float(math.log(df)))
        if "calib" in cfg:
            wm, bb = cfg["calib"]
            par.logit_wmad.fill_(float(math.log(max(wm, 1e-6) / max(1 - wm, 1e-6)))); par.beta_b.fill_(float(bb))
        if "emgate" in cfg:
            gs, gm = cfg["emgate"]
            par.g_s.fill_(float(gs)); par.g_m.fill_(float(gm))
    return par.to(DEV)


def run_config(cfg):
    par = make_par(cfg)
    K = K_NARROW + (K_WIDE if "jump" in cfg else 0)
    buckets = make_buckets(K)
    preds = [None] * W
    t0 = time.time()
    for bi, bk in enumerate(buckets):
        out = predict(par, [PREPS[i] for i in bk], device=DEV, dtype=DT, chunk=CHUNK)
        for i, o in zip(bk, out):
            preds[i] = o["mean_eval"].astype(np.float32)
        del out
        if (bi + 1) % 20 == 0:
            gc.collect(); torch.cuda.empty_cache()
    dt = time.time() - t0
    gc.collect(); torch.cuda.empty_cache()
    pred_flat = np.concatenate(preds)
    assert len(pred_flat) == len(true_flat) and np.isfinite(pred_flat).all(), f"{cfg['tag']}: 予測が不正"
    pooled = float(np.sqrt(np.mean((pred_flat - true_flat) ** 2)))
    rw = np.array([float(np.sqrt(np.mean((preds[i] - TRUE[i]) ** 2))) for i in range(W)])
    return pooled, pred_flat, rw, dt, len(buckets)


# ---- config ループ ----
summary_path = os.path.join(OUT_DIR, "sweep2_summary.csv")
if not os.path.exists(summary_path):
    with open(summary_path, "w", newline="") as f:
        csv.writer(f).writerow(["tag", "pooled", "delta_vs_base", "n_wells", "sec", "sec_per_well", "cfg"])

def cfg_json(cfg):
    """cfg → JSON 文字列。★タプル(jump=(eps,sig_w) 等)は JSON ではリストになるので、
    保存側・照合側で必ずこの関数を通す。素の dict と比較すると tuple != list で
    **常に不一致になり RESUME が効かず同一 config を再計算する**(ローカル検証 G4 で実際に検出)。"""
    return json.dumps({k: v for k, v in cfg.items() if k != "tag"})


results, done_secs, t_start = {}, [], time.time()
for ci, cfg in enumerate(SWEEP):
    tag = cfg["tag"]
    out_path = os.path.join(OUT_DIR, f"sweep2_{tag}.npz")
    if RESUME and os.path.exists(out_path):
        try:
            _o = np.load(out_path, allow_pickle=True)
            same = (int(_o["n_wells"]) == W
                    and json.loads(str(_o["cfg"])) == json.loads(cfg_json(cfg)))
        except Exception:
            same = False
        if same:
            results[tag] = float(_o["pooled"])
            print(f"[{ci+1}/{len(SWEEP)}] {tag}: SKIP(既存 {W}井・同一cfg, pooled={results[tag]:.4f})")
            continue
        print(f"[{ci+1}/{len(SWEEP)}] {tag}: 既存 npz が井数/cfg 不一致 → 再計算")

    if done_secs and (time.time() - t_start) + float(np.mean(done_secs)) > TIME_BUDGET_H * 3600:
        print(f"\n⏹ TIME BUDGET: 残り config を中止({[c['tag'] for c in SWEEP[ci:]]})。"
              f"完了分は保存済 → CONFIG_SLICE=({CONFIG_SLICE[0]+ci},{CONFIG_SLICE[1]}) で続きを実行")
        break

    pooled, pred_flat, rw, dt, nbk = run_config(cfg)
    np.savez(out_path, pred=pred_flat, rw=rw, wid=np.array(WIDS), n=NPTS, pooled=pooled,
             cfg=cfg_json(cfg), n_wells=W)
    with open(summary_path, "a", newline="") as f:
        csv.writer(f).writerow([tag, f"{pooled:.4f}",
                                f"{pooled - results['base']:.4f}" if "base" in results else "",
                                W, f"{dt:.0f}", f"{dt/W:.3f}", cfg_json(cfg)])
    results[tag] = pooled; done_secs.append(dt)

    gate = ""
    if tag == "base":
        gate = ("  (smoke: 全773井でないのでゲート判定なし)" if W < 700 else
                ("  ✅ HMM 再現(エンジン健全)" if abs(pooled - 11.0443) <= 0.02
                 else "  🔴 GATE FAIL(HMM 11.0443 と |Δ|>0.02 → 以降の config は無意味)"))
    d = f"  Δbase={pooled - results['base']:+.4f}" if "base" in results and tag != "base" else ""
    print(f"[{ci+1}/{len(SWEEP)}] {tag:18s} pooled={pooled:.4f}{d}"
          f"  ({dt/60:.1f}分, {dt/W:.2f} s/well, {nbk}バケット){gate}", flush=True)
    if ci == 0 and W < 700:
        print(f"    → 全773井なら 1 config ≈ {dt/W*773/60:.0f}分 の見積り", flush=True)

print(f"\n完了 {len(done_secs)} config / 総 {(time.time()-t_start)/3600:.2f}h")
'''

CELL_SUMMARY = r'''# --- 結果 ---
df = pd.read_csv(os.path.join(OUT_DIR, "sweep2_summary.csv"))
have_base = "base" in set(df.tag)
if have_base:
    b = float(df.loc[df.tag == "base", "pooled"].iloc[0])
    df["delta_vs_base"] = df.pooled - b
print(df.sort_values("pooled")[["tag", "pooled", "delta_vs_base", "sec_per_well"]].to_string(index=False))


# ★per-well ペアド・ブートストラップ(保存済 rw + n から、再計算ゼロ)。
#   pooled の差 0.02ft は「1井の catastrophic 井の生死」で動く(敵対レビュー critical)= thin-tail の罠
#   (exp124/132/133/149)。井を resample して pooled Δ の分布を出し、P(改善) と p95 を見る。
def paired_bootstrap(tag, B=2000):
    zb = np.load(os.path.join(OUT_DIR, "sweep2_base.npz"), allow_pickle=True)
    zc = np.load(os.path.join(OUT_DIR, f"sweep2_{tag}.npz"), allow_pickle=True)
    n = zb["n"].astype(float)
    sse_b = (zb["rw"] ** 2) * n          # 井ごとの SSE
    sse_c = (zc["rw"] ** 2) * n
    Wn = len(n)
    rng = np.random.default_rng(0)
    d = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, Wn, Wn)
        d[k] = np.sqrt(sse_c[idx].sum() / n[idx].sum()) - np.sqrt(sse_b[idx].sum() / n[idx].sum())
    return float(d.mean()), float(np.percentile(d, 95)), float((d < 0).mean())


if have_base:
    jj = df[df.tag.str.startswith("jump")]
    ctrl = df[df.tag == "ctrl_narrow_p0.4"]
    print("\n" + "=" * 72)
    print(f"HMM (base, ジャンプ off)     {b:.4f}   [CPU 参照 11.0443]")
    print(f"PF  (exp160 参照)            10.7248")
    if len(ctrl):
        cp = float(ctrl.pooled.iloc[0])
        # ★control = narrow を広げた light-tail 拡散(±0.4ft 内, 5-tap)。ジャンプ(heavy-tail)との対比で
        #   「改善は heavy-tail 構造由来か / 単なる位置拡散か」を判別する。
        #   control が base 以上に悪化 & ジャンプが改善 → 改善は generic な拡散でなく **heavy-tail(断層)由来**。
        tail = "← 拡散は無益/有害(ジャンプが改善なら heavy-tail 構造が効いた証拠)" if cp >= b - 0.01 \
            else "⚠ light-tail 拡散だけで改善 = ジャンプの寄与は heavy-tail でない可能性"
        print(f"control (narrow 拡散, sig_p=0.4)  {cp:.4f}   Δ={cp - b:+.4f}  {tail}")
    if len(jj):
        best = jj.loc[jj.pooled.idxmin()]
        try:
            mean_d, p95, p_imp = paired_bootstrap(best.tag)
            boot = f" | boot: Δmean={mean_d:+.3f} p95={p95:+.3f} P(改善)={p_imp:.2f}"
        except Exception as e:
            mean_d, p95, p_imp = best.pooled - b, 0.0, float("nan"); boot = f" | boot 失敗: {e}"
        print(f"★ 断層ジャンプ 最良          {best.pooled:.4f}  ({best.tag})   Δ vs HMM = {best.pooled - b:+.4f}{boot}")
        print("=" * 72)
        # ★判定は pooled 単発でなく thin-tail 基準(exp124/132/133/149: P(改善)>=0.9 かつ p95<0)
        if best.pooled < b - 0.02 and p_imp >= 0.9 and p95 < 0:
            print("🟢 断層ジャンプが効いた(thin-tail 基準クリア)= HMM のスカラをどう振っても到達できない改善。")
            print("   → 次: eps を観測ゲート化(exp122 断層ラベルで教師あり学習した検出器を差し込む)/ 断層井層別で帰属確認。")
        elif best.pooled < b - 0.02:
            print("🟡 pooled は改善だが thin-tail 基準(P(改善)>=0.9 & p95<0)未達 = 少数井 draw の疑い。")
            print("   → 断層井(exp122 faults.csv)層別で「断層井だけ改善したか」を確認してから判断。")
        elif best.pooled > b + 0.05:
            print("🔴 悪化。exp158(一様注入の破滅)と同型 → eps をさらに下げるか、ジャンプ自体が NO-GO。")
        else:
            print("⚪ wash。断層は実在するが GR からは位置を決められない(exp122/exp150 と整合)公算。")
print("\n※ standalone のみ。ブレンド価値(exp226 α枠 / ρ 維持)は別途ローカルで評価する。")
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {
    "cells": [md(MD0), code(CELL_CFG), code(CELL_IO), code(crf_src),
              code(CELL_GRID), code(CELL_DRIVER), code(CELL_SUMMARY)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

# ---------- 健全性スキャン ----------
txt = json.dumps(nb)
assert "cache=True" not in txt, "njit cache=True 混入"
assert "CRFParams" in txt and "use_jump" in txt and "WIDE_FT" in txt
assert "soft_cll_loss" in txt          # crf.py 全体が載っている(未使用でよい)
# パス集約ルール(CLAUDE.md): /kaggle/... のリテラルは CONFIG セル(index 1)にしか無いこと
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code" or i == 1:
        continue
    assert "/kaggle/" not in "".join(c["source"]), f"cell {i} に /kaggle パスが散在(集約ルール違反)"

out = os.path.join(HERE, "sweep2_exp237_crf_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "| cells", len(nb["cells"]), "|", os.path.getsize(out) // 1024, "KB")
