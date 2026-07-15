"""
exp232 — 生成 .ipynb をローカルで検証する(Kaggle に投げる前の関門)。

T1 ソース埋め込みの round-trip: cell2 が書き出す .py が原本と **byte 一致**(pf_common だけパッチ済)
T2 パッチ検証: pf_common.find_input_dir が COMP_DIR(env)を使い、glob 自動探索が消えている
T3 import 疎通: LIB_DIR から u2net_core / model5 / pf_cuda / exp232_lib が import でき、refined31 が一致
T4 ★分解の bit 一致: 「likpf stub でビルド → CPU 純正 likpf を後から注入」した 31ch が、
   exp137 features_cache(元の一体ビルド)の refined31 と **max|Δ|=0**
   (= exp232 の ctrl アームは exp176 control_r31 の特徴と bit 一致)
T5 likpf 合成式: gpu_likpf.likpf_from_parts == exp176 pf_numba_diag の softmax(liks/scale) 合成
T6 GPU コードパス(CUDASIM): pf_cuda の kernel を小 TPB/少 seed で1井回し、shape/finite を確認
   ※CUDASIM は実 GPU の値を保証しない(exp180 の教訓)。ここでは配線のみ見る。

Run: EXP/exp008/.venv/bin/python EXP/exp232/test_local.py
     (T6 だけ別プロセス: NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 ... test_local.py cudasim)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB = HERE / "exp232_gpu_likpf_u2net_cv.ipynb"
TRAIN = ROOT / "input" / "train"

OK = "\033[32m✅\033[0m"
NG = "\033[31m❌\033[0m"
_fail = []


def check(cond, msg):
    print(f"  {OK if cond else NG} {msg}")
    if not cond:
        _fail.append(msg)
    return cond


def cells(nb):
    return ["".join(c["source"]) for c in nb["cells"]]


# ---------------------------------------------------------------------------
def t1_t2_roundtrip(libdir):
    print("\n[T1/T2] ソース埋め込みの round-trip + pf_common パッチ")
    nb = json.load(open(NB))
    cell2 = cells(nb)[2]
    src_block = cell2.split("import pathlib")[0]
    g = {}
    exec(src_block.replace("# ", "# "), g)          # _SRC dict だけを作る
    _SRC = g["_SRC"]
    check(len(_SRC) == 8, f"_SRC に 8 モジュール ({len(_SRC)})")

    for name, s in _SRC.items():
        (libdir / name).write_text(s)

    originals = {
        "u2net_core.py": ROOT / "EXP/exp137/u2net_core.py",
        "model5.py": ROOT / "EXP/exp147/model5.py",
        "pf_numba.py": ROOT / "EXP/exp160/pf_numba.py",
        "pf_numba_diag.py": ROOT / "EXP/exp176/pf_numba_diag.py",
        "gpu_likpf.py": HERE / "gpu_likpf.py",
        "exp232_lib.py": HERE / "exp232_lib.py",
    }
    for name, p in originals.items():
        same = (libdir / name).read_text() == p.read_text()
        check(same, f"{name:18s} 書き出し == 原本 (byte 一致)")

    # pf_cuda は環境互換の 1行だけパッチ(Kaggle の新 numba_cuda は kernel[g,b,None] を弾く)
    orig = (ROOT / "EXP/exp180/pf_cuda.py").read_text().splitlines()
    new = (libdir / "pf_cuda.py").read_text().splitlines()
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(orig, new)) if a != b]
    check(len(orig) == len(new) and len(diff) == 1
          and diff[0][1].strip() == "kernel[n_seeds, TPB, stream]("
          and diff[0][2].strip() == "kernel[n_seeds, TPB, stream if stream is not None else 0](",
          f"pf_cuda.py          原本との差分が **カーネル起動 1行のみ**"
          f"{'' if len(diff) == 1 else f' (実際は {len(diff)} 行)'}")
    check(all("stream" in a for _, a, _ in diff),
          "pf_cuda.py          差分は stream 関連のみ(物理ハイパラ/数値定数は無改変)")

    pc = _SRC["pf_common.py"]
    check("EXP232_COMP_DIR" in pc, "pf_common: find_input_dir が COMP_DIR(env) 参照にパッチ済")
    check("glob.glob(\"/kaggle/input/**" not in pc, "pf_common: glob 自動探索が消えている")
    base = (ROOT / "EXP/exp160/pf_common.py").read_text()
    check(pc.split("def train_dir()")[1] == base.split("def train_dir()")[1],
          "pf_common: find_input_dir 以外は原本と一致(prep_well 等は無改変)")


# ---------------------------------------------------------------------------
def t3_t4_t5(libdir):
    print("\n[T3] LIB_DIR から import")
    os.environ["EXP232_COMP_DIR"] = str(ROOT / "input")
    sys.path.insert(0, str(libdir))
    import u2net_core as U           # noqa: E402
    import pf_common as PC           # noqa: E402
    import exp232_lib as X           # noqa: E402
    import gpu_likpf as GL           # noqa: E402
    import pf_cuda                   # noqa: E402  (CUDA 無しでも import は通るはず)

    check(U.SCA_U2Net_Reg.__name__ == "SCA_U2Net_Reg_5", "u2net_core の既定モデルが 5段に差し替わっている")
    check(PC.find_input_dir() == str(ROOT / "input"), "pf_common.find_input_dir() が COMP_DIR を返す")
    check(len(PC.list_train_wells()) == 773, "pf_common が 773 井を見つける")
    X._sanity_names()
    check(True, "refined31(31ch) の列名/位置が exp176 と一致")
    check(pf_cuda.MOM == 0.998 and pf_cuda.RESAMP == 0.5, "pf_cuda が pf_common の正準ハイパラを共有")

    print("\n[T5] likpf 合成式(GPU ラッパ == exp176 pf_numba_diag)")
    import pf_numba_diag as PD       # noqa: E402
    rng = np.random.default_rng(0)
    preds = rng.normal(11700, 5, (128, 40))
    liks = rng.normal(-800, 30, 128)
    mine = GL.likpf_from_parts(preds, liks, (3.0, 5.0, 8.0, 12.0))

    def _W(scale):                    # pf_numba_diag.run_ens_multi L189-191 と同一
        wq = np.exp((liks - liks.max()) / scale)
        return wq / wq.sum()
    for sc in (3.0, 5.0, 8.0, 12.0):
        ref = (_W(sc)[:, None] * preds).sum(0)
        check(float(np.max(np.abs(ref - mine[sc]))) == 0.0,
              f"scale={sc:<4g} likpf 合成 max|Δ| = 0 (bit 一致)")

    print("\n[T4] ★分解(likpf stub ビルド + 後から likpf 注入)== 一体ビルド, bit 一致")
    import joblib                     # noqa: E402
    wd_ref = joblib.load(ROOT / "EXP/exp137/features_cache.pkl")
    by = {d["wid"]: d for d in wd_ref}
    wids = sorted(by, key=lambda w: by[w]["n_eval"])[:3]      # 短い3井(速さ優先)
    print(f"  test wells: {wids} (n_eval={[by[w]['n_eval'] for w in wids]})")

    wd56 = X.build_base_features(TRAIN, n_jobs=3, skip_likpf=True, only_wids=wids)
    check(len(wd56) == 3, "stub ビルド 3井")
    lp = X.compute_likpf_cpu(TRAIN, [d["wid"] for d in wd56], n_jobs=3)
    wd31 = X.assemble_r31(wd56, lp, tag="test")

    # 参照: 一体ビルド(exp137 cache)の refined31
    mx_all, mx_lik, mx_nonlik = 0.0, 0.0, 0.0
    for d in wd31:
        ref = by[d["wid"]]["features"][:, X.KEEP_IDX].astype(np.float32)
        dif = np.abs(ref - d["features"])
        mx_all = max(mx_all, float(dif.max()))
        mx_lik = max(mx_lik, float(dif[:, list(X.LIKPF_POS31.values())].max()))
        mx_nonlik = max(mx_nonlik, float(dif[:, X.NONLIK_POS31].max()))
    check(mx_nonlik == 0.0, f"非likpf 27列  max|Δ| = {mx_nonlik:.3e}  (stub は他列に触っていない)")
    check(mx_lik == 0.0, f"likpf 4列      max|Δ| = {mx_lik:.3e}  (後乗せ CPU likpf == 一体ビルド)")
    check(mx_all == 0.0, f"refined31 全体 max|Δ| = {mx_all:.3e}  ★分解は無害(exp176 ctrl と bit 一致)")

    # ゲート関数が動くか(persistence は部分集合なので値は 15.9099 にならない → 呼べることだけ確認)
    tgt = np.concatenate([d["target"].astype(np.float64) for d in wd31])
    print(f"  (参考) 3井の flat-persistence = {float(np.sqrt(np.mean(tgt**2))):.4f} "
          f"[773フルでのみ 15.9099 になる]")


# ---------------------------------------------------------------------------
def t6_cudasim(libdir):
    """別プロセスで CUDASIM を有効にして pf_cuda の kernel を1井だけ回す(配線検証)。"""
    print("\n[T6] GPU コードパス(CUDASIM, TPB=32 / n_seeds=2 / 短い井)")
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", EXP180_TPB="32",
               EXP232_COMP_DIR=str(ROOT / "input"), PYTHONPATH=str(libdir))
    code = r"""
import sys, numpy as np
import pf_common as PC, pf_cuda, gpu_likpf as GL
assert pf_cuda.cuda_available(), "CUDASIM で cuda_available が False"
wids = PC.list_train_wells()
base = PC.train_dir()
best, bn = None, 10**9
for w in wids[:60]:
    S = PC.prep_well(w, base=base)
    if S is not None and S["n"] < bn:
        best, bn = S, S["n"]
S = dict(best); k = 40                      # eval を 40 点に切って CUDASIM を現実的な時間に
for key in ("md_v", "z_v", "gr_v"):
    S[key] = S[key][:k]
S["n"] = k
lp = GL.run_likpf_cuda(S, n_seeds=2, prec="f32")
ok = True
for sc, v in lp.items():
    ok &= (v.shape == (k,)) and bool(np.all(np.isfinite(v)))
    print(f"    scale={sc:<5g} shape={v.shape} finite={bool(np.all(np.isfinite(v)))} "
          f"mean={v.mean():.1f} (last_tvt={S['last_tvt']:.1f})")
sys.exit(0 if ok else 1)
"""
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    print(r.stdout.rstrip() or r.stderr[-1500:])
    check(r.returncode == 0, "CUDASIM: run_likpf_cuda が 4 scale とも finite な (n,) を返す")
    print("     ※CUDASIM は実 GPU の数値を保証しない(exp180 の教訓)。実 T4 での CV 等価性は exp180 で実証済。")


if __name__ == "__main__":
    libdir = Path(tempfile.mkdtemp(prefix="exp232_lib_"))
    print(f"LIB_DIR(test) = {libdir}")
    try:
        t1_t2_roundtrip(libdir)
        t3_t4_t5(libdir)
        t6_cudasim(libdir)
    finally:
        shutil.rmtree(libdir, ignore_errors=True)
    print("\n" + "=" * 70)
    if _fail:
        print(f"{NG} FAILED {len(_fail)}:")
        for f in _fail:
            print("   -", f)
        sys.exit(1)
    print(f"{OK} 全テスト PASS — Kaggle にアップして良い")
