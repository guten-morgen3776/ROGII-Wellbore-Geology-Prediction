"""
exp231 提出 NB(submission_exp231_cb_gpupf_nb.ipynb)を **GPU 無しのローカルで検証**する。

  NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 EXP/exp008/.venv/bin/python EXP/exp231/smoke_submission.py

ゲート:
  S1 構造: セル置換 / パス集約 / CPU-PF parquet を読んでいない / pf_source="gpu" の assert / __file__ 無し
  S2 埋め込みセルが exec できる(env → PF エンジン → GPU エンジン)。
     ★GPU エンジンセルが NB 側の prep_well / build_setup / combine を **上書きしていない**こと
  S3 ★**train 側(exp231 build_setup)と test 側(NB build_setup)が同一の自ビルド参照を作る**
     — ここがズレると train/test の PF が別物になり、本 NB の前提(実現の整合)が崩れる
  S4 ★`_build_grid` の上書き(engine 版 vs NB 版)が数値同一
  S5 学習セル: 偽 GPU matrix(scratchpad にコピー+刻印)で疎通、**CPU 版 matrix では assert が発火**する
"""
import os, sys, json, shutil, tempfile
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")

assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", \
    "run with: NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 EXP/exp008/.venv/bin/python EXP/exp231/smoke_submission.py"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp160"))
NB = os.path.join(HERE, "submission_exp231_cb_gpupf_nb.ipynb")
MATRIX_CPU = os.path.join(HERE, "exp231_matrix.npz")
TRAIN = os.path.join(ROOT, "input", "train")

import pf_gpu_engine231 as G231            # train 側が使った build_setup
from pf_common import load_well

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")


nbj = json.load(open(NB))
cells = nbj["cells"]
code_src = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def find_cell(pred):
    return next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred("".join(c["source"])))


# ============================================================ S1 構造
print("=== S1: 構造 ===")
check("Accelerator=GPU", nbj["metadata"].get("accelerator") == "GPU")
check("セル数 18(exp218 の 17 + GPU エンジン 1)", len(cells) == 18, f"{len(cells)}")
check("パス集約: /kaggle/input は COMP_DIR/MATRIX_GPU の 2 定義のみ",
      code_src.count("/kaggle/input/") == 2, f"{code_src.count('/kaggle/input/')} 箇所")
check("CPU-PF parquet を読んでいない",
      "read_parquet" not in code_src and "TRAIN_PARQUET" not in code_src)
check('pf_source=="gpu" の assert がある', 'str(Z["pf_source"]) == "gpu"' in code_src)
check("__file__ が無い", "__file__" not in code_src)
check("TEST が GPU PF(run_store でなく run_batched)",
      'B[wid]["std"]' in code_src and 'E_comb["run_batched"]' in code_src)
check("出力は submission.csv", 'submission.to_csv("submission.csv"' in code_src)

i_env = find_cell(lambda s: s.startswith("import os, glob, time, json, warnings"))
i_pf = find_cell(lambda s: s.startswith("VARIANTS = {'base'"))
i_gpu = find_cell(lambda s: "build_momentum_engine" in s and "GPU PF エンジン" in s)
i_cfg = find_cell(lambda s: "MATRIX_GPU" in s and "CB_KW" in s)
i_cb = find_cell(lambda s: "CatBoost combo を全 train で学習" in s)
i_test = find_cell(lambda s: s.startswith("# ===== TEST 特徴"))
check("GPU エンジンセルは PF エンジンセルの直後", i_gpu == i_pf + 1, f"pf={i_pf} gpu={i_gpu}")
check("セル順: env < pf < gpu < cfg < cb < test",
      i_env < i_pf < i_gpu < i_cfg < i_cb < i_test,
      f"{i_env}<{i_pf}<{i_gpu}<{i_cfg}<{i_cb}<{i_test}")


# ============================================================ S2 exec
print("\n=== S2: 埋め込みセルの exec(パス設定 → env → PF エンジン → GPU エンジン) ===")
# パス設定セル(cell 1)を実行して PREC/RNG_SEED を取り出す(COMP_DIR だけローカルに向け直す)
i_paths = find_cell(lambda s: s.startswith("# ========================== 🗂️ パス設定"))
ns = {}
exec(compile("".join(cells[i_paths]["source"]), "paths", "exec"), ns)
check("パス設定セルが PREC/RNG_SEED を定義している",
      ns.get("PREC") == "f32" and ns.get("RNG_SEED") == 12345,
      f"PREC={ns.get('PREC')} RNG_SEED={ns.get('RNG_SEED')}")
ns["COMP_DIR"] = os.path.join(ROOT, "input")     # ローカル検証用に差し替え

for idx, nm in ((i_env, "env"), (i_pf, "PF エンジン(exp202)"), (i_gpu, "★GPU エンジン(exp231)")):
    try:
        exec(compile("".join(cells[idx]["source"]), f"cell{idx}", "exec"), ns)
        check(f"{nm} セルが exec できる", True)
    except Exception as e:
        check(f"{nm} セルが exec できる", False, f"{type(e).__name__}: {e}")

check("build_momentum_engine が定義される", callable(ns.get("build_momentum_engine")))
# ★GPU エンジンセルは NB 側の prep_well / build_setup / combine を上書きしてはいけない
import inspect
bs_sig = str(inspect.signature(ns["build_setup"])) if callable(ns.get("build_setup")) else "?"
check("build_setup は NB 版(hw, RAMP_D=2400)のまま(engine 版に上書きされていない)",
      "RAMP_D" in bs_sig, f"signature{bs_sig}")
check("prep_well は NB 版(hw, tw)のまま",
      callable(ns.get("prep_well")) and "tw" in str(inspect.signature(ns["prep_well"])))


# ============================================================ S3 build_setup の train/test 同一性
print("\n=== S3: ★train 側(exp231)と test 側(NB)の build_setup が同一 ===")
wids = sorted(os.path.basename(f).split("__")[0]
              for f in os.listdir(TRAIN) if f.endswith("__horizontal_well.csv"))[:6]
worst = {"ggb": 0.0, "w_steps": 0.0, "a0b": 0.0, "a1b": 0.0}
nb_bs = ns["build_setup"]
for wid in wids:
    hw, _tw = load_well(wid, TRAIN)
    ev = hw["TVT_input"].isna().values
    a = nb_bs(hw)                                                    # test 側(NB)
    b = G231.build_setup(hw, int(ev.sum()), hw["X"].values[ev], hw["Y"].values[ev])   # train 側(exp231)
    assert a["has_build"] == b["has_build"], f"{wid}: has_build 不一致"
    if not a["has_build"]:
        continue
    worst["ggb"] = max(worst["ggb"], float(np.max(np.abs(a["ggb"] - b["ggb"]))))
    worst["w_steps"] = max(worst["w_steps"], float(np.max(np.abs(a["w_steps"] - b["w_steps"]))))
    worst["a0b"] = max(worst["a0b"], abs(a["a0b"] - b["a0b"]))
    worst["a1b"] = max(worst["a1b"], abs(a["a1b"] - b["a1b"]))
for k, v in worst.items():
    check(f"{k} が train/test で一致", v == 0.0, f"max|Δ|={v:.3e}  ({len(wids)} 井)")


# ============================================================ S4 _build_grid の上書きが同一
print("\n=== S4: engine の _build_grid が NB 版と数値同一(上書きしても無害) ===")
rng = np.random.default_rng(0)
tvt = np.sort(rng.uniform(-200, 200, 500)); gr = rng.uniform(20, 150, 500)
g1, v1, s1 = ns["_build_grid"](tvt, gr)          # NB 名前空間で最終的に見えるもの(engine 版が勝つ)
g2, v2, s2 = G231._build_grid(tvt, gr)
check("_build_grid が一致", np.array_equal(g1, g2) and v1 == v2 and s1 == s2,
      f"len={len(g1)}  max|Δ|={float(np.max(np.abs(g1-g2))):.3e}")


# ============================================================ S5 学習セル
print("\n=== S5: 学習セル(偽 GPU matrix で疎通 / CPU matrix では assert 発火) ===")
tmp = tempfile.mkdtemp(prefix="exp231_smoke_")
fake = os.path.join(tmp, "exp231_matrix_gpu.npz")
Z = np.load(MATRIX_CPU, allow_pickle=True)
np.savez(fake, **{k: Z[k] for k in Z.files}, pf_source=np.array("gpu"))   # ★中身は CPU-PF。疎通確認専用

cfg_src = "".join(cells[i_cfg]["source"])
ns2 = dict(np=np, pd=pd, os=os, time=__import__("time"), MATRIX_GPU=fake)
try:
    exec(compile(cfg_src, "cfg", "exec"), ns2)
    check("cfg_train セルが exec できる(GPU matrix)", True,
          f"X={ns2['Xtr'].shape} wells={len(np.unique(ns2['wtr']))}")
except Exception as e:
    check("cfg_train セルが exec できる(GPU matrix)", False, f"{type(e).__name__}: {e}")

check("aug_top50 の列順が matrix と一致(セル内 assert が通った)", "Xtr" in ns2 and ns2["Xtr"].shape[1] == 50)
check("persistence が 15.9099", abs(float(np.sqrt(np.mean(ns2["y"] ** 2))) - 15.9099) < 1e-3)
check("TRAIN_MED が 50 列ぶん", len(ns2.get("TRAIN_MED", {})) == 50)
check("md_since / pf_ancc_delta を X から取れている",
      np.isfinite(ns2["md_since_tr"]).all() and np.isfinite(ns2["pf_ancc_tr"]).all())

# ★CPU 版 matrix を掴んだら止まること(exp231_matrix.npz には pf_source が無い)
ns3 = dict(np=np, pd=pd, os=os, time=__import__("time"), MATRIX_GPU=MATRIX_CPU)
try:
    exec(compile(cfg_src, "cfg", "exec"), ns3)
    check("★CPU 版 matrix を掴んだら assert で止まる", False, "止まらなかった(危険)")
except AssertionError as e:
    check("★CPU 版 matrix を掴んだら assert で止まる", True, str(e)[:60])
except Exception as e:
    check("★CPU 版 matrix を掴んだら assert で止まる", False, f"想定外: {type(e).__name__}: {e}")

# ES 分割が exp202/exp218 deploy と同一(default_rng(0) で 10% well)
rng0 = np.random.default_rng(0)
uw = np.unique(ns2["wtr"])
esw = rng0.choice(uw, max(1, len(uw) // 10), replace=False)
check("ES holdout = 10% well(default_rng(0))", len(esw) == len(uw) // 10, f"{len(esw)}/{len(uw)} wells")

shutil.rmtree(tmp, ignore_errors=True)

print("\n" + "=" * 72)
print(f"  {sum(OK)}/{len(OK)} PASS" + ("  ✅ 全ゲート通過" if all(OK) else "  ❌ 失敗あり"))
print("=" * 72)
sys.exit(0 if all(OK) else 1)
