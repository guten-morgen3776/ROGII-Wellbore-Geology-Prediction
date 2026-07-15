"""
exp235: HMM(exp223/exp224)の **honest-CV ハイパラ sweep NB** を生成(自己完結・Kaggle T4)。

背景: deploy config は公開NB設定のままで 773 honest CV では未チューニング。
exp224 の GPU 化(2.487 s/well = 32分/773)で初めて sweep が現実的になった。
exp224 診断: HMM は easy/mid 井で **過平滑に負け**(5.35 vs PF 3.36 / 11.43 vs 8.55)、hard 井で大勝(20.27 vs 25.02)。
→ sweep の狙い = 「hard 井の救済(=blend価値)と脱相関を壊さずに easy/mid の過平滑を締める」config を探す。

  python build_sweep_nb.py  -> sweep_exp235_hmm_nb.ipynb

★exp224 で発見・修正したバグを内包(必須): batched 版の初期rate事前が S_list[0]["rates"] を全井に流用していた。
  rates は span=max(rate_span,|ir|+0.04) で井ごと(773中27井が 0.11/0.12)。混在バッチで per-well RMSE 0.47ft ズレ。
  → 修正済 hmm2_gpu.py / hmm2_cuda.py を inline する(この修正なしに rate 系ノブを振ると config 比較が壊れる)。
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
EXP224 = os.path.abspath(os.path.join(HERE, "..", "exp224"))

gpu_src = open(os.path.join(EXP224, "hmm2_gpu.py")).read()
cuda_src = open(os.path.join(EXP224, "hmm2_cuda.py")).read()
# 同一NBに hmm2_gpu を先に inline するのでクロスインポートを除去
cuda_src = cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n", "")

# 修正が inline ソースに載っていることを build 時に担保(バグ再混入の防止)
assert 'S["rates"].astype(np.float64) - S["r0"]' in cuda_src, "hmm2_cuda に per-well rates 修正が無い"
assert "rates_np[b] = S[\"rates\"]" in gpu_src, "hmm2_gpu に per-well rates 修正が無い"

MD0 = """# exp235 — HMM ハイパラ **honest-CV sweep**(full-773 × N config)@ Kaggle T4

exp223/exp224 の厳密HMM(forward-backward)の **deploy config は公開NB設定のままで、我々の 773 honest CV で
一度もチューニングされていない**。exp224 の GPU 化(**32分/773井**)で sweep が現実的になったので、第一波を回す。

## 何を探しているか(exp224 診断より)
| 帯(PF の per-well RMSE で層別) | 井数 | HMM | PF | |
|---|---|---|---|---|
| easy (PF<5) | 335 | **5.35** | 3.36 | HMM が過平滑で負け |
| mid (5–15)  | 342 | **11.43** | 8.55 | 同上 |
| hard (PF>15)| 96 | **20.27** | 25.02 | ★HMM 大勝(= blend 価値の源泉) |

→ **hard の救済を壊さずに easy/mid の過平滑を締める** config を探す。判断は後段ローカルで 3点セット
(standalone CV / exp226 制約付き枠の blend proj / ρ(HMM, PF·WARP) 維持)で行う。ここでは **OOF を全部保存**する。

## 🗂️ アタッチ / 実行要件
| 用途 | Kaggle パス | 必須 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ 必須 |

- **Accelerator = GPU (T4)** 必須(numba.cuda)。外部重み: **不要**(HMM は各井自己完結)。
- 出力: `/kaggle/working/sweep_meta.npz`(wid/n/true/persistence, 1回) + `sweep_<tag>.npz`(config毎の OOF pred/std/per-well RMSE)
  + `sweep_summary.csv`(**config 完了ごとに追記** → 途中で時間切れしても結果は残る)。
- パス・実行規模・sweep グリッドは下の 2 セル(「🗂️ 設定」「🎛️ SWEEP グリッド」)に集約。

## 使い方
1. **まず `N_WELLS=20`(smoke, 数分)** で最後まで通ることを確認 → `N_WELLS=0`(全773)で本番。
2. 本番は 1 config ≈ **32分**。`TIME_BUDGET_H`(既定 8.0h)を超えそうになったら **その config を開始せず graceful stop**。
   セッションを分けるときは `CONFIG_SLICE` で範囲を指定(例 `(0,7)` → 次セッションで `(7,14)`)。
3. 完走後 `sweep_summary.csv` と `sweep_*.npz` を **Output からダウンロード** → ローカルで 3点セット評価。

## 合否ゲート(必ず確認)
- `persistence pooled = 15.9099`(全773時)→ 集計が公式CVと同一。
- **`base` config の pooled が CPU 参照 11.0444 と |Δ| ≤ 0.02** → エンジン健全(f32 ドリフト内)。
  ※ exp224 初回計測 **11.0503(Δ+0.0059)は主に f32 の丸め差**。下記 rates バグの寄与は**その一部にすぎない**
  (影響は 27/773 井に限局)。修正版で Δ は少し縮む見込みだが、**ゼロにはならない**(f32 は残る)。

## ★このNBに入っているバグ修正(exp224, 2026-07-14)
batched 版の**初期 rate 事前**が `S_list[0]["rates"]`(バッチ先頭井の rate 格子)を全井に流用していた。
`rates` は `span = max(rate_span, |ir|+0.04)` ゆえ **井ごとに異なる**(773 中 27 井が span 0.11/0.12)。
混在バッチで該当井の per-well RMSE が **0.47 ft** ずれることを CPU 参照との突合で確認 → **修正済**。
(この修正なしに `rate_span`/`n_rates` を振ると、span が揃った config だけバグが消えて**不当に有利**になり比較が壊れる。)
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

OUT_DIR       = "/kaggle/working"
N_WELLS       = 0        # 0 = 全773井。★まず 20 で smoke → 0 で本番
BUDGET_GB     = 8.0      # ALPHA メモリ予算(T4 16GB なら 8 で安全)。バケットサイズを自動決定
TPB           = 128      # threads / block
TIME_BUDGET_H = 8.0      # ★これを超えそうな config は開始しない(graceful stop, 結果は都度保存済)
CONFIG_SLICE  = (0, 99)  # sweep グリッドの [start,end) を実行。セッション分割用(例 (0,7) → (7,14))
RESUME        = True     # 既に sweep_<tag>.npz がある config はスキップ

print(("OK  " if os.path.isdir(os.path.join(COMP_DIR, "train")) else "⚠ MISSING ") + f"COMP_DIR={COMP_DIR}")
os.makedirs(OUT_DIR, exist_ok=True)

from numba import cuda
print("cuda.is_available():", cuda.is_available())
assert cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"
_d = cuda.get_current_device()
try:
    print("GPU:", _d.name.decode())
except Exception:
    print("GPU:", _d.name)
'''

CELL_IO = '''# --- データ読込(pf_common 相当を COMP_DIR 版で inline) ---
import glob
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
# 🎛️ SWEEP グリッド  (優先度順。時間切れは後ろから落ちる)
# =========================================================
# BASE = exp223/exp224 の deploy config(公開NB由来, 未チューニング)
BASE = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, rate_center="zero",
            sig_r=0.002, sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std",
            df=4.0, start_sig=0.75, r0_sig=0.01)

# ノブの意味(hmm2 のコードに即して):
#   lam    … emission(GR尤度)の重み。lam↑ = GR を信じて事後を締める = 過平滑の是正方向。
#   sig_r  … rate(dip)拡散 [1/√ft]。PF の stiffness に対応(exp201/203 で唯一の実レバー)。sig_r↓ = 経路が硬い。
#            ⚠ OU 3-tap の飽和: v_r=(sig_r√dm/sr)^2, sr=2·span/40≈0.005, dm≈1 → sig_r≳0.0047 で tot>0.9 クリップ常時発火。
#            ゆえに sig_r は 0.004 までに留める(それ以上は kernel が歪むだけ)。
#   mom    … rate の OU persistence(0 への引き戻し)。mom↓ = flat-TVT アンカーが強い。
#   r0_sig … 初期 dip 事前の幅。既定 0.01 は sr の 2 セル = かなりタイト(pre-PS 末尾30点 median の ir に強く commit)。
#   ★sig_p は **不活性**: spe = max(sig_p, 0.35*step) = 0.07 ft がグリッド床。sig_p=0.02 は効かない(振っても無駄)。
SWEEP = [
    dict(tag="base"),                                   # ゲート(CPU 11.0444 と |Δ|≤0.02)
    dict(tag="lam1.5",         lam=1.5),                # 締める(GR信頼↑)
    dict(tag="sr0.001",        sig_r=0.001),            # 硬くする
    dict(tag="lam1.5_sr0.001", lam=1.5, sig_r=0.001),   # ★本命仮説: 締める×硬く = easy/mid の過平滑是正
    dict(tag="lam2.0",         lam=2.0),
    dict(tag="sr0.004",        sig_r=0.004),            # 柔らかく(OUクリップ手前)
    dict(tag="lam0.6",         lam=0.6),                # 緩める(GR信頼↓ = さらにヘッジ)
    dict(tag="lam0.6_sr0.004", lam=0.6, sig_r=0.004),   # 逆方向の端(hard 井にさらに寄せる)
    dict(tag="sr0.003",        sig_r=0.003),
    dict(tag="lam1.5_sr0.004", lam=1.5, sig_r=0.004),   # 交互作用の確認(締める×柔らかい)
    dict(tag="r0sig0.02",      r0_sig=0.02),            # 初期dip事前を緩める(hard/高dip井狙い)
    dict(tag="mom0.99",        mom=0.99),               # flat-TVT アンカー強
    dict(tag="mom0.9995",      mom=0.9995),             # 同 弱
    dict(tag="r0sig0.005",     r0_sig=0.005),           # 初期dip事前を締める
]
SWEEP = [dict(BASE, **c) for c in SWEEP]
SWEEP = SWEEP[CONFIG_SLICE[0]:CONFIG_SLICE[1]]
print(f"{len(SWEEP)} configs:", [c["tag"] for c in SWEEP])
print(f"見積: {len(SWEEP)} × ~32分 = {len(SWEEP)*32/60:.1f}h (全773時)  / TIME_BUDGET_H={TIME_BUDGET_H}")
'''

CELL_DRIVER = r'''# =========================================================
# sweep 本体
#   ★prep(em=[T,P] f32 ≈ 27MB/井)は 773 井を全保持すると 20.7GB → RAM を食い潰す。
#     DataFrame だけキャッシュ(0.56GB)し、prep は **バケット毎に作って捨てる**(17ms/井 = 13s/config)。
# =========================================================
import time, gc, csv

HMM_KEYS = ("step", "band_pad", "n_rates", "rate_span", "rate_center", "sig_r", "sig_p",
            "mom", "lam", "emission", "sigma_mode", "df", "start_sig", "r0_sig")


def hmm_cfg(c):
    unknown = set(c) - set(HMM_KEYS) - {"tag"}
    assert not unknown, f"未知のノブ {unknown}(タイポ? そのままだと base が走って偽のタグで記録される)"
    # ★sigma_mode は GPU 版 _prep では **無視される**(std 分岐がハードコード)。
    #   ここで振っても静かに base が走るので、明示的に落とす(wave-2 で mad を試すなら _prep を直すこと)。
    assert c["sigma_mode"] == "std", "sigma_mode は GPU _prep で dead knob。振るなら _prep を先に直す"
    return {k: c[k] for k in HMM_KEYS}


base_dir = train_dir()
wells = list_train_wells(base_dir)
if N_WELLS:
    wells = wells[:N_WELLS]

# ---- 1) DataFrame キャッシュ + メタ(T, Pw, true, persistence)。em は作らない ----
t0 = time.time()
HW, TW, WIDS, TRUE, LAST, TMETA, PMETA = [], [], [], [], [], [], []
step0, pad0 = SWEEP[0]["step"], SWEEP[0]["band_pad"]
for w in wells:
    hw, tw = load_well(w, base_dir)
    kn = hw[hw["TVT_input"].notna()]
    ev_mask = hw["TVT_input"].isna().to_numpy()
    if ev_mask.sum() == 0 or len(kn) == 0 or "TVT" not in hw.columns:
        continue
    tw_tvt = tw["TVT"].to_numpy(float)
    last_tvt = float(kn.iloc[-1]["TVT_input"])
    gmin = max(tw_tvt.min() - 40.0, last_tvt - pad0)
    gmax = min(tw_tvt.max() + 40.0, last_tvt + pad0)
    HW.append(hw); TW.append(tw); WIDS.append(w)
    TRUE.append(hw["TVT"].to_numpy(float)[ev_mask])
    LAST.append(last_tvt)
    TMETA.append(int(ev_mask.sum()))
    PMETA.append(len(np.arange(gmin, gmax + step0, step0)))
W = len(WIDS)
NPTS = np.array([len(t) for t in TRUE])
true_flat = np.concatenate(TRUE)
per_flat = np.concatenate([np.full(NPTS[i], LAST[i]) for i in range(W)])
pooled_per = float(np.sqrt(np.mean((true_flat - per_flat) ** 2)))
print(f"wells={W}  points={NPTS.sum()}  T(mean)={np.mean(TMETA):.0f}  ({time.time()-t0:.0f}s)")
print(f"pooled persistence = {pooled_per:.4f}   (全773なら 15.9099 で集計健全)")

np.savez(os.path.join(OUT_DIR, "sweep_meta.npz"), wid=np.array(WIDS), n=NPTS,
         true=true_flat, last_tvt=np.array(LAST), T=np.array(TMETA), P=np.array(PMETA))


# ---- 2) T 昇順 + メモリ予算でバケット化(ALPHA[(T+1),B,P,R] f32 が BUDGET_GB 以内) ----
def make_buckets(R, budget_gb):
    order = sorted(range(W), key=lambda i: TMETA[i])
    budget = budget_gb * 1e9
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        need = (max(TMETA[j] for j in cur) + 1) * len(cur) * max(PMETA[j] for j in cur) * R * 4
        if need > budget and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


# ---- 3) warmup(JIT を計測から除外) ----
_bk = make_buckets(SWEEP[0]["n_rates"], BUDGET_GB)
_S = [_prep(HW[i], TW[i], **hmm_cfg(SWEEP[0])) for i in _bk[0][:2]]
t0 = time.time(); _ = run_batch_cuda(_S, tpb=TPB); print(f"warmup(JIT) {time.time()-t0:.0f}s")
del _S, _; gc.collect()

# ---- 4) config ループ ----
summary_path = os.path.join(OUT_DIR, "sweep_summary.csv")
if not os.path.exists(summary_path):
    with open(summary_path, "w", newline="") as f:
        csv.writer(f).writerow(["tag", "pooled", "delta_vs_base", "n_wells", "sec", "sec_per_well", "cfg"])

t_start = time.time()
results, done_secs = {}, []
for ci, cfg in enumerate(SWEEP):
    tag = cfg["tag"]
    out_path = os.path.join(OUT_DIR, f"sweep_{tag}.npz")
    if RESUME and os.path.exists(out_path):
        # ★tag だけで skip すると危険: NB が指示する「N_WELLS=20 で smoke → 0 で本番」を踏むと
        #   **20井で書いた npz** をそのまま本番結果として再利用し、base ゲートも素通りする。
        #   井数と cfg が完全一致した時だけ skip する。
        try:
            _o = np.load(out_path, allow_pickle=True)
            _same = (int(_o["n_wells"]) == W and json.loads(str(_o["cfg"])) == hmm_cfg(cfg))
        except Exception:
            _same = False
        if _same:
            print(f"[{ci+1}/{len(SWEEP)}] {tag}: SKIP(既存 {W}井・同一cfg)"); continue
        print(f"[{ci+1}/{len(SWEEP)}] {tag}: 既存 npz は井数/cfg 不一致 → 再計算")

    # 時間ガード: 平均所要から次 config の完了見込みを立て、超過なら開始しない
    if done_secs:
        est = float(np.mean(done_secs))
        if (time.time() - t_start) + est > TIME_BUDGET_H * 3600:
            print(f"\n⏹ TIME BUDGET: 残り config を中止({[c['tag'] for c in SWEEP[ci:]]})。"
                  f"完了分は保存済 → CONFIG_SLICE=({CONFIG_SLICE[0]+ci},{CONFIG_SLICE[1]}) で続きを実行")
            break

    buckets = make_buckets(cfg["n_rates"], BUDGET_GB)
    preds = [None] * W
    stds = [None] * W
    t0 = time.time()
    for bi, bk in enumerate(buckets):
        S_list = [_prep(HW[i], TW[i], **hmm_cfg(cfg)) for i in bk]
        res = run_batch_cuda(S_list, tpb=TPB)
        for i, (mean, std) in zip(bk, res):
            preds[i] = mean.astype(np.float32); stds[i] = std.astype(np.float32)
        del S_list, res
        if (bi + 1) % 40 == 0:
            gc.collect()
    dt = time.time() - t0
    gc.collect()

    pred_flat = np.concatenate(preds); std_flat = np.concatenate(stds)
    assert len(pred_flat) == len(true_flat) and not np.isnan(pred_flat).any(), f"{tag}: 予測が不正"
    pooled = float(np.sqrt(np.mean((pred_flat - true_flat) ** 2)))
    rw = np.array([float(np.sqrt(np.mean((preds[i] - TRUE[i]) ** 2))) for i in range(W)])

    np.savez(out_path, pred=pred_flat, std=std_flat, rw=rw, wid=np.array(WIDS), n=NPTS,
             pooled=pooled, cfg=json.dumps(hmm_cfg(cfg)), n_wells=W)
    with open(summary_path, "a", newline="") as f:
        csv.writer(f).writerow([tag, f"{pooled:.4f}",
                                f"{pooled - results['base']:.4f}" if "base" in results else "",
                                W, f"{dt:.0f}", f"{dt/W:.3f}", json.dumps(hmm_cfg(cfg))])
    results[tag] = pooled; done_secs.append(dt)
    gate = ""
    if tag == "base":
        if W < 700:
            gate = "  (smoke: 全773井でないのでゲート判定なし)"
        else:
            gate = "  ✅ CV等価" if abs(pooled - 11.0444) <= 0.02 else "  🔴 GATE FAIL(CPU 11.0444 と |Δ|>0.02)"
    print(f"[{ci+1}/{len(SWEEP)}] {tag:16s} pooled={pooled:.4f}"
          f"{'  Δbase=%+.4f' % (pooled - results['base']) if 'base' in results and tag != 'base' else ''}"
          f"  ({dt/60:.1f}分, {dt/W:.3f} s/well){gate}")

print(f"\n完了 {len(done_secs)} config / 総 {(time.time()-t_start)/3600:.2f}h")
'''

CELL_SUMMARY = '''# --- 結果サマリ(Δ は base 比。負 = 改善)---
import pandas as pd
df = pd.read_csv(os.path.join(OUT_DIR, "sweep_summary.csv"))
if "base" in set(df.tag):
    b = float(df.loc[df.tag == "base", "pooled"].iloc[0])
    df["delta_vs_base"] = df.pooled - b
df = df.sort_values("pooled")
print(df[["tag", "pooled", "delta_vs_base", "sec_per_well"]].to_string(index=False))
print("\\n★判断はここでは確定しない。sweep_*.npz を落として **ローカルで 3点セット**:")
print("   (a) standalone honest CV  (b) exp226 制約付き枠の blend proj + bootstrap  (c) ρ(HMM, PF/WARP) 維持")
print("   standalone が良くても corr_PF が上がれば本線 net 負(exp216/exp229 の教訓)。")
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


CELL_IMPORTS = "import json\n"

nb = {
    "cells": [md(MD0), code(CELL_CFG), code(CELL_IO), code(CELL_IMPORTS),
              code(gpu_src), code(cuda_src), code(CELL_GRID), code(CELL_DRIVER), code(CELL_SUMMARY)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

# ---- 健全性スキャン ----
txt = json.dumps(nb)
assert "from hmm2_gpu import" not in txt, "クロスインポートが残存"
assert "cache=True" not in txt, "njit cache=True 混入(Kaggle ノートで no locator available)"
assert "run_batch_cuda" in txt and "_prep" in txt and "@cuda.jit" in txt
assert "rates_np[b] = S[" in txt, "per-well rates 修正が NB に載っていない"

# パス集約ルール: /kaggle/... のリテラルは CONFIG セル(index 1)にしか無いこと
_codes = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
for i in _codes:
    if i == 1:
        continue
    src = "".join(nb["cells"][i]["source"])
    assert "/kaggle/" not in src, f"cell {i} に /kaggle パスが散在(集約ルール違反)"
# 全セルが COMP_DIR/OUT_DIR 変数経由であること
assert "COMP_DIR" in "".join(nb["cells"][2]["source"])

out = os.path.join(HERE, "sweep_exp235_hmm_nb.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "| cells", len(nb["cells"]))
