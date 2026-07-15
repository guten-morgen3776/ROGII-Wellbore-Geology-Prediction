"""
exp232 — Kaggle 実行用 .ipynb を生成する。

出力: EXP/exp232/exp232_gpu_likpf_u2net_cv.ipynb
    exp176(U2Net 5段 / refined31)の **likpf 4列だけ** を exp180 の GPU(CUDA)PF で作り直し、
    773井 honest CV(GroupKFold(5), leak-free)を Kaggle 上で計測する。

★方針(CLAUDE.md 準拠)
  - パスは **先頭の「🗂️ パス設定」コードセル1つに集約**(自動探索/glob フォールバックは使わない)。
  - ライブラリは **実ファイルとして LIB_DIR に書き出してから import** する(セル直書きしない)。理由:
      (a) `@njit(cache=True)` はノートのセルでは `no locator available` で落ちるが、**実 .py なら通る**
          (u2net_core に 12 箇所、pf_numba_diag に 4 箇所ある。cache=False へ書き換える必要が消える)
      (b) 特徴ビルドの multiprocessing(fork)で **モジュール参照の pickle が素直に効く**
  - 埋め込むソースは **一切改変しない(verbatim)**。唯一の例外は pf_common.find_input_dir() を
    パス設定セルの COMP_DIR 参照に差し替える1点(CLAUDE.md「自動探索を config 変数参照にパッチ置換」)。

Run: EXP/exp008/.venv/bin/python EXP/exp232/build_cv_nb.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "exp232_gpu_likpf_u2net_cv.ipynb"

# ---------------------------------------------------------------------------
# 埋め込むライブラリ(すべて verbatim。pf_common だけ find_input_dir を config 参照へ)
# ---------------------------------------------------------------------------
SOURCES = [
    ("u2net_core.py", ROOT / "EXP/exp137/u2net_core.py"),      # 56特徴 + SCA-U2Net + 学習
    ("model5.py", ROOT / "EXP/exp147/model5.py"),              # 5段(最深pool削除)
    ("pf_common.py", ROOT / "EXP/exp160/pf_common.py"),        # exp011/exp160 と同一 prep
    ("pf_numba.py", ROOT / "EXP/exp160/pf_numba.py"),          # CPU fallback(pf_cuda の3段目)
    ("pf_numba_diag.py", ROOT / "EXP/exp176/pf_numba_diag.py"),  # exp160 正準 likpf(任意アーム)
    ("pf_cuda.py", ROOT / "EXP/exp180/pf_cuda.py"),            # ★GPU PF(本実験の主役)
    ("gpu_likpf.py", HERE / "gpu_likpf.py"),                   # GPU PF → likpf(4scale)
    ("exp232_lib.py", HERE / "exp232_lib.py"),                 # 3-pass ドライバ + 学習/CV
]

# ★環境互換の1行修正(2026-07-13, Kaggle 実行で発覚)。
#   Kaggle が新しい numba_cuda(py3.12)に移行し、`kernel[grid, block, None]` が
#   `TypeError: Expected a Stream object or 0, got NoneType` で落ちるようになった
#   (旧 numba は None を 0 扱いで通していた。exp180 の T4 実測時は通っていた)。
#   ★実 Stream を渡す修正は **不可**: pf_cuda は `copy_to_host(stream=stream).astype(...)` の後に
#     `stream.synchronize()` する順序なので、実 stream だと非同期コピーと astype が競合する。
#   → **起動式だけ 0 に落とす**。stream=None のままなので to_device/copy_to_host は同期コピー = 元の挙動と同一。
PF_CUDA_OLD = "    kernel[n_seeds, TPB, stream](\n"
PF_CUDA_NEW = "    kernel[n_seeds, TPB, stream if stream is not None else 0](\n"

PF_COMMON_PATCH = '''def find_input_dir():
    # ★exp232: 自動探索は使わない(CLAUDE.md)。NB 先頭「パス設定」セルの COMP_DIR を環境変数で受ける。
    d = os.environ.get("EXP232_COMP_DIR")
    if d and os.path.isfile(os.path.join(d, "sample_submission.csv")):
        return d
    raise FileNotFoundError(
        "EXP232_COMP_DIR が未設定/不正です。NB のパス設定セルで COMP_DIR を正しく指定してください: "
        f"{d!r}")
'''


def load_sources():
    srcs = {}
    for name, path in SOURCES:
        s = path.read_text()
        if name == "pf_common.py":
            new = re.sub(r"def find_input_dir\(\):\n(?:.*\n)*?    raise FileNotFoundError\(.*\n",
                         PF_COMMON_PATCH, s, count=1)
            assert new != s and "EXP232_COMP_DIR" in new, "pf_common.find_input_dir のパッチ失敗"
            assert "glob.glob(\"/kaggle/input/**" not in new, "glob フォールバックが残っている"
            s = new
        if name == "pf_cuda.py":
            assert s.count(PF_CUDA_OLD) == 1, "pf_cuda: カーネル起動行が見つからない(原本が変わった?)"
            s = s.replace(PF_CUDA_OLD, PF_CUDA_NEW)
            # 差分が「起動行 1行だけ」であることを厳格に担保(数値定数は 1 文字も動かさない)
            orig = path.read_text().splitlines()
            new_lines = s.splitlines()
            diff = [(a, b) for a, b in zip(orig, new_lines) if a != b]
            assert len(orig) == len(new_lines) and len(diff) == 1 and diff[0] == (
                PF_CUDA_OLD.rstrip("\n"), PF_CUDA_NEW.rstrip("\n")), \
                f"pf_cuda: 想定外の差分 {diff}"
        # 埋め込みの安全性(r''' で囲むため)
        assert "'''" not in s, f"{name}: ソースに ''' が含まれる → 埋め込み方法を変える必要あり"
        assert not s.rstrip("\n").endswith("\\"), f"{name}: 末尾がバックスラッシュ"
        assert "__main__" not in s, f"{name}: __main__ ブロックがある(import 時に発火する)"
        srcs[name] = s if s.endswith("\n") else s + "\n"
    return srcs


# ---------------------------------------------------------------------------
# セル
# ---------------------------------------------------------------------------
CELL0_MD = """# exp232 — U2Net(exp176 refined31 / 5段)の **likpf を GPU(CUDA)PF に差し替え**て 773井 honest CV

**やること**: exp176 の U2Net が特徴量として使っている **PF 系統(likpf_s3/s5/s8/s12)** を、
[exp180](../exp180/) の **numba.cuda fused-kernel PF(GPU)** で作り直し、同じ 5段 U2Net を
GroupKFold(5) で学習して **773井 leak-free honest CV** を測る。

差し替えるのは **likpf 4列だけ**。他 27列(gr/beam/dtw/form/pf_ancc/pf_ens/pf_std/tdpf/dtw_vs_pf …)は
同一配列を共有 → **非likpf列は bit 一致**(NB 内でゲート検証)= クリーンな単一変数 A/B。

## 🔌 アタッチが必要な外部データセット

| データ | Kaggle 上の絶対パス | 必須/任意 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須**(`train/` 773井を使う) |
| (外部モデル/コード) | — | **不要**(このNBは自己完結。ライブラリは cell2 が書き出す) |

- **Accelerator = GPU (T4 x2 推奨)** … numba.cuda の PF と PyTorch の学習の両方で使う。**必須**。
- Internet = Off で可(追加 pip 不要)。
- 出力(`/kaggle/working/exp232/`): `summary.json` / `fold{0..4}.pt` / `norm.pkl` / `oof.npz` /
  `per_well_rmse.csv` / `exp232_cv.png`。**fold 重みは exp230(CNN アーム)を GPU 特徴で作り直す際の資産**。

## ⏱ 実行時間の目安(T4x2 / 4 vCPU)

| 段 | 内容 | 目安 |
|---|---|---|
| pass1 | CPU 56特徴ビルド(**likpf は stub で skip**, 4proc) | **25〜40分** |
| pass2 | **GPU likpf**(773井, 128seed×512粒子) | **5〜8分** |
| pass3 | U2Net(5段/31ch) 5-fold 学習 = **GPU アーム(本命)** | **25〜40分** |
| pass4 | control アーム(CPU 純正 likpf)= `RUN_CTRL_ARM` | +**50〜90分**(likpf) +25〜40分(学習) |
| (任意) | exp160 正準 CPU-PF アーム = `RUN_E160_ARM` | +**~2.5時間**(既定 OFF) |

既定(GPU + control)で **約 2〜3.5 時間**。9時間制限に十分収まる。

## 📌 参照値(exp176, ただし **Mac/MPS 学習**の実現値)

| 版 | likpf エンジン | honest CV | 実LB |
|---|---|---|---|
| exp176 control_r31 | u2net_core 純正(spread4.5, 128seed×500粒子) | **9.2731** | — |
| exp176 treat_r31 | exp160 正準 CPU PF(spread2.0, grid) | **9.2589** | **9.107** |
| flat persistence | — | 15.9099 | — |

★**exp176 の絶対値と直接比較しない**こと。学習デバイスが違う(MPS→CUDA)と U2Net の実現値そのものが動く。
本 NB は **同一セッション・同一分割・同一 seed で control と GPU を両方学習し、その Δ で判定**する。
判定軸は「優越」ではなく **同等性**: exp180 が示したとおり GPU PF は CPU PF と *seed 実現帯(±0.2〜0.35ft)内で等価*
であり、likpf swap 自体も exp176 で neutral(−0.014)。**「悪化しないこと」が確認できれば、
PF 特徴の生成を GPU に載せ替えてよい**(= 特徴生成が 8.3s/well → 0.4s/well)。
"""

CELL1_CFG = '''# ═══════════════════════ 🗂️ パス設定(ここだけ直せば全て済む) ═══════════════════════
import os, sys, time, json

COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"  # コンペデータ
LIB_DIR  = "/kaggle/working/exp232_lib"    # cell2 がライブラリ .py を書き出す先(numba cache もここ)
TMP_DIR  = "/kaggle/temp/exp232"           # 中間キャッシュ(出力に残さない)
OUT_DIR  = "/kaggle/working/exp232"        # 成果物(summary/重み/oof/図)

# ═══════════════════════ ⚙️ 実験設定 ═══════════════════════
N_JOBS        = 4        # Kaggle CPU は 4コア
SEED          = 49       # exp176 retrain_r31 と同一
RUN_GPU_ARM   = True     # ★本命: likpf = exp180 CUDA PF
RUN_CTRL_ARM  = True     # 対照: likpf = u2net_core 純正 CPU(=exp176 control_r31 相当)。同一セッション基準線
RUN_E160_ARM  = False    # 任意: likpf = exp160 正準 CPU PF(=exp176 treat_r31 相当)。★+2.5h
PF_PREC       = "f32"    # exp180 既定(T4 向け。pos のみ f64)
PF_N_SEEDS    = 128      # exp160/exp176 と同一
MAX_HOURS     = 8.3      # これを超えそうなら以降のアームを打ち切る(9h 制限の保護)

T_START = time.time()
def elapsed_h():
    return (time.time() - T_START) / 3600.0

for d in (LIB_DIR, TMP_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

print("═══ path check ═══")
for k, p in [("COMP_DIR", COMP_DIR), ("COMP/train", os.path.join(COMP_DIR, "train")),
             ("COMP/sample_submission.csv", os.path.join(COMP_DIR, "sample_submission.csv"))]:
    print(f"  {'OK ' if os.path.exists(p) else '⚠ MISSING'}  {k:28s} {p}")
n_tr = len([f for f in os.listdir(os.path.join(COMP_DIR, "train"))
            if f.endswith("__horizontal_well.csv")]) if os.path.isdir(os.path.join(COMP_DIR, "train")) else 0
print(f"  train wells = {n_tr}  (expect 773)")
assert n_tr == 773, "コンペデータの train が 773井でない → COMP_DIR を確認"

# pf_common.find_input_dir() はこの環境変数を読む(自動探索はしない)
os.environ["EXP232_COMP_DIR"] = COMP_DIR
os.environ["NUMBA_CACHE_DIR"] = LIB_DIR
print(f"\\n  arms: gpu={RUN_GPU_ARM} ctrl={RUN_CTRL_ARM} e160={RUN_E160_ARM} | seed={SEED} | n_jobs={N_JOBS}")
'''

CELL2_HEAD = '''# ═══ ライブラリ書き出し(exp137 u2net_core / exp147 model5 / exp160 pf_common+pf_numba /
#     exp176 pf_numba_diag / exp180 pf_cuda / exp232 gpu_likpf+lib)を LIB_DIR に置いて import ═══
# ★セル直書きではなく実 .py にするのは (a) @njit(cache=True) がセルでは落ちる (b) multiprocessing の
#   pickle がモジュール参照で素直に効く、の2点のため。ソースは verbatim(pf_common の find_input_dir のみ
#   COMP_DIR 参照にパッチ済)。
'''

CELL2_TAIL = '''
import pathlib
for _name, _src in _SRC.items():
    pathlib.Path(LIB_DIR, _name).write_text(_src)
    print(f"  wrote {_name:20s} {len(_src):7,d} bytes")

if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import numpy as np, pandas as pd, torch
import u2net_core as U
import exp232_lib as X

U.CFG.dataset_path = pathlib.Path(COMP_DIR)     # _REPO 相対の既定を上書き
TRAIN_DIR = os.path.join(COMP_DIR, "train")

print(f"\\n  torch {torch.__version__} | device = {U.DEVICE} | cuda = {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")
print(f"  refined31 = {len(X.KEEP_IDX)} feats, likpf at 31ch pos {sorted(X.LIKPF_POS31.values())}")
X._sanity_names()
print("  ✅ refined31 の列名が exp176 feature_names_r31.json と一致")
'''

CELL3_GPU = '''# ═══ GPU(numba.cuda)チェック — PF はここで走るので、無ければ即止める ═══
import pf_cuda
print(f"[cuda] numba cuda_available = {pf_cuda.cuda_available()}   TPB(=粒子数) = {pf_cuda.TPB}")
if not pf_cuda.cuda_available():
    raise RuntimeError("GPU が見えていません。Kaggle の Accelerator を **GPU T4 x2** にして再実行してください。")
from numba import cuda
try:   # CUDASIM 環境では get_current_device が無い(ローカルリハーサル用の保険)
    _d = cuda.get_current_device()
    print(f"[cuda] {_d.name.decode() if isinstance(_d.name, bytes) else _d.name}  CC={_d.compute_capability}")
except Exception as _e:
    print(f"[cuda] device info 取得不可({type(_e).__name__}) — CUDASIM か? 実 GPU なら要確認")
print(f"[cuda] PF hyper: MOM/VN/PN/RP/RR/RESAMP = {pf_cuda.MOM}/{pf_cuda.VN}/{pf_cuda.PN}/"
      f"{pf_cuda.RP}/{pf_cuda.RR}/{pf_cuda.RESAMP}  init_spread=2.0(kernel 内定数)  prec={PF_PREC}")
print("      → exp011/exp160 正準PFと物理は同一。差は RNG(xoroshiro vs MT)/粒子(512 vs 500)/精度のみ。")
'''

CELL4_FEAT = '''# ═══ pass1: CPU 56特徴ビルド(773井) — ★likpf は stub 化して skip ═══
# build_well_features L1319-1322 の `likpf_out.get(k, np.full(nh, last_tvt))` に落ちるので、
# likpf 4列は delta=0 のプレースホルダになり、**他52列は一切変わらない**(lik_pf の戻り値は
# likpf 4列以外のどこからも参照されない)。ローカルで「分解しても既存 cache と bit 一致」を検証済。
# 実測: lik_pf は CPU 特徴生成の 85%(10.2s/well → 1.6s/well)。ここを GPU に逃がすのが本 exp の要。
BASE_PKL = os.path.join(TMP_DIR, "base56_nolikpf.pkl")
wd56 = X.build_base_features(TRAIN_DIR, n_jobs=N_JOBS, skip_likpf=True, cache_path=BASE_PKL)
WIDS = [d["wid"] for d in wd56]
print(f"\\n  wells={len(wd56)}  eval points={sum(d['n_eval'] for d in wd56):,}  "
      f"(expect 773 / 3,783,989)   elapsed={elapsed_h():.2f}h")
'''

CELL5_GPULIK = '''# ═══ pass2: ★GPU likpf(exp180 CUDA PF, 128seed×512粒子)═══
# ※ multiprocessing(fork)は pass1 で終えている。CUDA context はここ(単一プロセス)で初めて張る。
likpf_gpu = X.compute_likpf_gpu(WIDS, n_seeds=PF_N_SEEDS, prec=PF_PREC)
wd31_gpu = X.assemble_r31(wd56, likpf_gpu, tag="gpu")
assert X.gate_report(None, wd31_gpu), "★健全性ゲート NG(persistence / likpf corr)— 学習に進まない"
print(f"\\n  elapsed={elapsed_h():.2f}h")
'''

CELL6_TRAIN_GPU = '''# ═══ GPU 衛生(numba.cuda の後・torch 学習の前)═══
# numba.cuda と torch は CUDA primary context を共有するので同居できるが、numba 側の**遅延解放**を
# flush しておかないと torch の割当と競合しうる。exp230 で修正済のコードをそのまま流用
# (★device 確保の解放キューは context ではなく memory manager 側にある)。失敗しても続行。
import gc
del likpf_gpu
gc.collect()
try:
    from numba import cuda as _c
    if _c.is_available():
        _c.synchronize()
        _ctx = _c.current_context()
        for _q in (getattr(getattr(_ctx, "memory_manager", None), "deallocations", None),
                   getattr(_ctx, "deallocations", None)):
            if _q is not None:
                _q.clear()
        _fr, _tt = _ctx.get_memory_info()
        print(f"[gpu] after PF: numba free={_fr/2**30:.2f} / total={_tt/2**30:.2f} GiB")
except Exception as _e:
    print("[gpu] hygiene skip:", repr(_e))

# ═══ pass3: ★本命アーム — GPU likpf で U2Net(5段/31ch)を 5-fold 学習 → 773井 honest CV ═══
res = {}
if RUN_GPU_ARM:
    res["gpu"] = X.train_cv(wd31_gpu, "gpu_likpf", OUT_DIR, seed=SEED)
    print(f"\\n  elapsed={elapsed_h():.2f}h")
'''

CELL7_CTRL = '''# ═══ pass4: 対照アーム — CPU 純正 likpf(u2net_core, spread4.5)= exp176 control_r31 相当 ═══
# ★同一セッション・同一分割・同一 seed の基準線。exp176 の 9.2731 は Mac/MPS 実現値なので、
#   GPU アームの良し悪しは **この control との Δ** で判定する。
wd31_ctrl = None
if RUN_CTRL_ARM and elapsed_h() < MAX_HOURS - 2.0:
    likpf_cpu = X.compute_likpf_cpu(TRAIN_DIR, WIDS, n_jobs=N_JOBS)
    wd31_ctrl = X.assemble_r31(wd56, likpf_cpu, tag="ctrl")
    # ★非likpf 27列 bit 一致ゲート(= likpf 4列だけが差であることの証明)
    assert X.gate_report(wd31_ctrl, wd31_gpu), "★健全性ゲート NG — control を学習しない"
    res["ctrl"] = X.train_cv(wd31_ctrl, "ctrl_likpf", OUT_DIR, seed=SEED)
elif RUN_CTRL_ARM:
    print(f"⚠ 時間切れ({elapsed_h():.2f}h > {MAX_HOURS-2.0:.1f}h) → control アームを skip")
print(f"\\n  elapsed={elapsed_h():.2f}h")
'''

CELL8_E160 = '''# ═══ (任意) exp160 正準 CPU-PF アーム = exp176 treat_r31 と同一エンジン(★+2.5h)═══
# GPU と「同一物理・同一 prep、違いは RNG/粒子/精度だけ」の完全ペア比較をしたい場合に True。
wd31_e160 = None
if RUN_E160_ARM and elapsed_h() < MAX_HOURS - 3.0:
    likpf_e160 = X.compute_likpf_e160(TRAIN_DIR, WIDS)
    wd31_e160 = X.assemble_r31(wd56, likpf_e160, tag="e160")
    assert X.gate_report(wd31_e160, wd31_gpu, ref_name="e160(CPU PF)"), "★健全性ゲート NG"
    res["e160"] = X.train_cv(wd31_e160, "e160_likpf", OUT_DIR, seed=SEED)
elif RUN_E160_ARM:
    print(f"⚠ 時間切れ({elapsed_h():.2f}h) → e160 アームを skip")
print(f"\\n  elapsed={elapsed_h():.2f}h")
'''

CELL9_REPORT = '''# ═══ 結果まとめ + 図 ═══
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib          # Kaggle は Internet Off で入らない場合が多い
    JP = True
except Exception:
    JP = False                          # → ラベルは ASCII にフォールバック(文字化け回避)

LAB = {
    "gpu":  "GPU likpf (exp180 CUDA PF)",
    "ctrl": "CPU likpf (u2net_core, spread4.5)",
    "e160": "CPU likpf (exp160 canonical PF)",
}
print("=" * 78)
print(" exp232 — U2Net(5段/refined31) 773井 honest CV : likpf エンジン A/B")
print("=" * 78)
print(f"{'arm':34s} {'honest CV':>10s} {'Δ vs ctrl':>10s}   fold RMSE (delta)")
base = res.get("ctrl", {}).get("honest_cv_tvt")
for k in ("ctrl", "e160", "gpu"):
    if k not in res:
        continue
    cv = res[k]["honest_cv_tvt"]
    d = f"{cv - base:+.4f}" if base else "  —"
    print(f"{LAB[k]:34s} {cv:10.4f} {d:>10s}   {[round(x,3) for x in res[k]['fold_rmse_delta']]}")
print("-" * 78)
print(f"{'[参照] exp176 control_r31 (Mac/MPS)':34s} {X.EXP176_CTRL:10.4f}")
print(f"{'[参照] exp176 treat_r31   (Mac/MPS)':34s} {X.EXP176_E160:10.4f}   → 実LB 9.107")
print(f"{'[参照] flat persistence':34s} {X.PERSISTENCE_REF:10.4f}")
print("=" * 78)
if "gpu" in res and "ctrl" in res:
    dd = res["gpu"]["honest_cv_tvt"] - res["ctrl"]["honest_cv_tvt"]
    print(f"★ GPU likpf − CPU likpf = {dd:+.4f} ft  "
          f"({'同等(seed実現帯 ±0.2〜0.35ft 内)' if abs(dd) < 0.35 else '★帯を超えた=要調査'})")
    print(f"  参考: exp176 の likpf swap(CPU 旧→exp160) は {X.EXP176_E160 - X.EXP176_CTRL:+.4f} ft = neutral")

json.dump({k: v for k, v in res.items()},
          open(os.path.join(OUT_DIR, "summary_all.json"), "w"), indent=2, ensure_ascii=False)

# ---- 図 ----
ks = [k for k in ("ctrl", "e160", "gpu") if k in res]
if ks:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    C = {"ctrl": "#888888", "e160": "#3b7dd8", "gpu": "#d1495b"}
    x = np.arange(len(ks))
    cvs = [res[k]["honest_cv_tvt"] for k in ks]
    ax[0].bar(x, cvs, color=[C[k] for k in ks], width=0.55)
    for i, v in enumerate(cvs):
        ax[0].text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax[0].axhline(X.EXP176_CTRL, ls="--", c="gray", lw=1,
                  label=f"exp176 ctrl (MPS) {X.EXP176_CTRL}")
    ax[0].axhline(X.EXP176_E160, ls=":", c="k", lw=1,
                  label=f"exp176 exp160-PF (MPS) {X.EXP176_E160}")
    ax[0].set_xticks(x); ax[0].set_xticklabels([LAB[k].split("(")[0].strip() for k in ks], fontsize=9)
    ax[0].set_ylabel("honest CV (TVT, ft)")
    ax[0].set_ylim(min(cvs) - 0.25, max(cvs + [X.EXP176_CTRL]) + 0.15)
    ax[0].set_title("exp232: 773-well honest CV by likpf engine" if not JP
                    else "exp232: likpf エンジン別 773井 honest CV")
    ax[0].legend(fontsize=8); ax[0].grid(axis="y", alpha=.3)

    for k in ks:
        ax[1].plot(range(5), res[k]["fold_rmse_delta"], "o-", color=C[k], label=LAB[k])
    ax[1].set_xlabel("fold"); ax[1].set_ylabel("val RMSE (delta, ft)")
    ax[1].set_title("per-fold" if not JP else "fold 別 val RMSE")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.suptitle("exp232 — U2Net(5-stage/refined31): likpf on GPU (exp180 CUDA PF) vs CPU",
                 fontsize=12)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "exp232_cv.png")
    fig.savefig(p, dpi=130)
    print(f"\\n  saved {p}")
print(f"\\n  total elapsed = {elapsed_h():.2f}h")
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def main():
    srcs = load_sources()
    embed = [CELL2_HEAD, "_SRC = {}\n"]
    for name, _ in SOURCES:
        # ★r''' 直後に改行を入れない = 書き出したファイルが原本と byte 一致(test_local.py で検証)
        embed.append(f"\n_SRC[{name!r}] = r'''{srcs[name]}'''\n")
    cell2 = "".join(embed) + CELL2_TAIL

    nb = {
        "cells": [
            md(CELL0_MD),
            code(CELL1_CFG),
            code(cell2),
            code(CELL3_GPU),
            code(CELL4_FEAT),
            code(CELL5_GPULIK),
            code(CELL6_TRAIN_GPU),
            code(CELL7_CTRL),
            code(CELL8_E160),
            code(CELL9_REPORT),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {OUT}  ({OUT.stat().st_size:,} bytes, {len(nb['cells'])} cells)")
    for name, _ in SOURCES:
        print(f"  embedded {name:20s} {len(srcs[name]):7,d} bytes")


if __name__ == "__main__":
    main()
