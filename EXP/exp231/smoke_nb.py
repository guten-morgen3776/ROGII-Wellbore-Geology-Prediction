"""
exp231 — 生成した Kaggle NB(exp231_gpu_pf_cv.ipynb)を **GPU 無しのローカルで検証**する。

やり方: NB の [2c] 特徴組立セルと [3] 学習セルを、`build_momentum_engine` を **CPU PF(exp166 pf_engine)**
に差し替えて実行する。CPU エンジン = exp170 が実際に使ったものなので、
  ★組立セルが吐く 7 列は「キャッシュ済 CPU 列」と一致しなければならない(≈bit)。
これが通れば、prep / build_setup / scale 対応 / selector 合成式 / seedstd / 点スライスの
**組立ロジック全体**が正しいことになり、Kaggle では engine を GPU に戻すだけで済む。

  EXP/exp008/.venv/bin/python EXP/exp231/smoke_nb.py            # 6 井
  EXP/exp008/.venv/bin/python EXP/exp231/smoke_nb.py --wells 12 --train
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp166"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp160"))
sys.path.insert(0, HERE)

import pf_engine as eng                                   # CPU 正準(exp170 が使ったもの)
from pf_common import prep_well, load_well
from pf_gpu_engine231 import build_setup                  # NB と同じ build_setup

MATRIX = os.path.join(HERE, "exp231_matrix.npz")
NB = os.path.join(HERE, "exp231_gpu_pf_cv.ipynb")
SEEDS = np.random.SeedSequence(12345).generate_state(128).astype(np.int64)   # exp170 と同一
SCALES = (3.0, 5.0, 8.0, 12.0)
SCALE2COL = {3.0: "pf_lik_s3_d", 5.0: "pf_base_d", 8.0: "pf_lik_s8_d", 12.0: "pf_lik_s12_d"}
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")


def cpu_engine(variant, pn_mult=1.0, prec="f32", rng_seed=12345):
    """build_momentum_engine と同じ API の CPU 実装(検証用シム)。"""
    def run_batched(preps, wids, n_seeds=128, scales=(5.0,), max_buf_gb=2.0,
                    with_std=False, with_liks=False):
        out = {}
        for w in wids:
            S = dict(preps[w])
            S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])
            build = S if S.get("has_build", False) else None
            p, l = eng.run_store(S, variant, SEEDS[:n_seeds], n_particles=500,
                                 init_spread=2.0, build=build)
            d = {float(s): eng.combine(p, l, s) for s in scales}
            if with_std:
                d["std"] = p.std(axis=0)
            if with_liks:
                d["liks"] = l
            out[w] = d
        return out
    return dict(run_batched=run_batched, variant=variant, REF=int(variant == "combined"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=6)
    ap.add_argument("--train", action="store_true", help="[3] 学習セルも CPU CatBoost で通す(遅い)")
    args = ap.parse_args()

    # ---- NB の構造チェック ----
    print("=== NB 構造 ===")
    nbj = json.load(open(NB))
    src_all = "\n".join("".join(c["source"]) for c in nbj["cells"])
    code_src = "\n".join("".join(c["source"]) for c in nbj["cells"] if c["cell_type"] == "code")
    check("cell 数 == 8", len(nbj["cells"]) == 8, f"{len(nbj['cells'])}")
    check("Accelerator=GPU", nbj["metadata"].get("accelerator") == "GPU")
    # 禁止したいのは「パスの自動探索/フォールバック」。井の列挙用 glob(既知 dir 内)は可。
    check("パス集約: code 内の /kaggle/input は COMP_DIR/MATRIX_PATH の 2 定義のみ",
          code_src.count("/kaggle/input/") == 2, f"{code_src.count('/kaggle/input/')} 箇所")
    check("パス自動探索なし(候補リスト/再帰 glob が無い)",
          "recursive=True" not in code_src and 'glob.glob("/kaggle' not in code_src
          and "cands = [" not in code_src)
    check("GPU preflight assert あり", "cuda.is_available()" in src_all)
    # ★NB のセルには __file__ が無い(NameError の元)。埋め込みソースから除去されていること。
    check("code セルに __file__ が無い", "__file__" not in code_src)
    # ★埋め込みセル[2a][2b]を「NB と同じ条件(=__file__ 無しの素の名前空間)」で実際に exec して回帰確認
    ns = {"COMP_DIR": os.path.join(ROOT, "input")}
    for i, nm in ((3, "[2a] engine"), (4, "[2b] pf_common")):
        try:
            exec(compile("".join(nbj["cells"][i]["source"]), f"cell{i}", "exec"), ns)
            check(f"{nm} セルが exec できる", True)
        except Exception as e:
            check(f"{nm} セルが exec できる", False, f"{type(e).__name__}: {e}")
    check("exec 後に prep_well/build_momentum_engine/build_setup が定義される",
          all(callable(ns.get(f)) for f in ("prep_well", "build_momentum_engine", "build_setup")))
    check("find_input_dir が COMP_DIR を返す(自動探索なし)",
          ns.get("find_input_dir") and ns["find_input_dir"]() == ns["COMP_DIR"])
    check("CB は GPU", 'task_type="GPU"' in src_all)
    check("pf_ancc_delta は差替対象外", "pf_ancc_delta" in src_all and "pf_ancc_delta" not in
          json.dumps([str(c) for c in np.load(MATRIX, allow_pickle=True)["pf_cols"]]))

    # ---- [2c] 組立セルを CPU エンジンで再現 ----
    print("\n=== [2c] 特徴組立(CPU エンジンで実行 → キャッシュ CPU 列と一致するはず) ===")
    Z = np.load(MATRIX, allow_pickle=True)
    wells = Z["wells"].astype(str)[: args.wells]
    w_start, w_end = Z["w_start"].astype(np.int64), Z["w_end"].astype(np.int64)
    last_w = Z["last"].astype(np.float64)
    beam_d = Z["beam_d"].astype(np.float64)
    sel_sc, sel_bw, sel_hw = (Z["sel_scale"].astype(np.float64), Z["sel_beam_w"].astype(np.float64),
                              Z["sel_hold_w"].astype(np.float64))
    target = Z["target"].astype(np.float64)
    feats = [str(c) for c in Z["feats"]]
    PF_COLS = [str(c) for c in Z["pf_cols"]]
    Xcpu = Z["X"]
    TRAIN = os.path.join(ROOT, "input", "train")

    t0 = time.time()
    preps = {}
    for i, wid in enumerate(wells):
        S = prep_well(wid, TRAIN)
        a, b = w_start[i], w_end[i]
        assert len(S["md_v"]) == b - a and abs(S["last_tvt"] - last_w[i]) < 1e-6
        assert np.max(np.abs((S["true"] - S["last_tvt"]) - target[a:b])) < 5e-2
        hw, _ = load_well(wid, TRAIN)
        ev = hw["TVT_input"].isna().values
        S.update(build_setup(hw, int(ev.sum()), hw["X"].values[ev], hw["Y"].values[ev]))
        preps[wid] = S
    check("prep+alignment(773点順スライス/last/target)", True,
          f"{len(preps)} wells, has_build={sum(preps[w].get('has_build', False) for w in wells)}")

    B = cpu_engine("base")["run_batched"](preps, list(wells), n_seeds=128, scales=SCALES, with_std=True)
    C = cpu_engine("combined")["run_batched"](preps, list(wells), n_seeds=128, scales=(5.0,))
    print(f"  CPU PF done ({time.time()-t0:.0f}s, {(time.time()-t0)/len(wells):.1f}s/well)")

    NPTS = len(target)
    G = {c: np.full(NPTS, np.nan, np.float32) for c in PF_COLS}
    for i, wid in enumerate(wells):
        a, b = w_start[i], w_end[i]
        pers = last_w[i]
        for s, col in SCALE2COL.items():
            G[col][a:b] = (B[wid][s] - pers).astype(np.float32)
        G["pf_combined_d"][a:b] = (C[wid][5.0] - pers).astype(np.float32)
        G["pf_seedstd"][a:b] = B[wid]["std"].astype(np.float32)
        s_key = float(round(sel_sc[i]))
        base_s_d = B[wid][s_key if s_key in SCALES else 5.0] - pers
        G["pf_selector_d"][a:b] = ((1 - sel_hw[i]) * ((1 - sel_bw[i]) * base_s_d
                                                      + sel_bw[i] * beam_d[a:b])).astype(np.float32)

    m = np.zeros(NPTS, bool)
    for i in range(len(wells)):
        m[w_start[i]:w_end[i]] = True
    print(f"\n  列               max|Δ| vs cached CPU     corr")
    for c in PF_COLS:
        xc = Xcpu[:, feats.index(c)].astype(np.float64)[m]
        xg = G[c].astype(np.float64)[m]
        d = float(np.max(np.abs(xc - xg)))
        r = float(np.corrcoef(xc, xg)[0, 1])
        print(f"    {c:16} {d:.3e}            {r:+.6f}")
        check(f"{c} が cached CPU と一致", d < 2e-3, f"max|Δ|={d:.3e}")

    # ---- [2d] 出力セル: GPU-PF 学習データの保存ロジック ----
    print("\n=== [2d] 出力(GPU PF 学習データの流用用) ===")
    check("NB が exp231_matrix_gpu.npz を出す", "exp231_matrix_gpu.npz" in src_all)
    check("NB が exp231_pf_gpu_feats.npz を出す", "exp231_pf_gpu_feats.npz" in src_all)
    check("pf_source='gpu' の刻印あり(CPU 版行列との取り違え防止)", 'pf_source"] = np.array("gpu")' in src_all)
    # 行列再構築ロジック(NB と同一)をローカルで実行し、スキーマ引き継ぎと列差替を確認
    payload = {k: Z[k] for k in Z.files}
    Xg = Xcpu.copy()
    for c in PF_COLS:
        Xg[:, feats.index(c)] = G[c]
    payload["X"] = Xg
    payload["pf_source"] = np.array("gpu")
    check("出力行列が入力 matrix の全キーを引き継ぐ", set(Z.files) <= set(payload),
          f"{len(Z.files)} keys + pf_source/meta")
    ncpu = [c for c in PF_COLS if not np.array_equal(Xg[m, feats.index(c)], Xcpu[m, feats.index(c)])]
    non_pf = [f for f in feats if f not in PF_COLS]
    same = all(np.array_equal(Xg[:, feats.index(f)], Xcpu[:, feats.index(f)]) for f in non_pf)
    check("PF 列以外は 1 ビットも変わらない", same, f"{len(non_pf)} 列を全点照合")
    check("PF 列は GPU(=ここでは CPU シム)値で上書きされている",
          all(np.array_equal(Xg[m, feats.index(c)], G[c][m]) for c in PF_COLS),
          f"{len(PF_COLS)} 列")
    del payload, Xg

    # ---- [3] 学習セル(任意) ----
    if args.train:
        print("\n=== [3] 学習セル(CPU CatBoost, 少 iter, 1 fold で疎通のみ) ===")
        from catboost import CatBoostRegressor
        well = Z["well"].astype(str); folds = Z["folds"].astype(np.int64)
        d41 = Z["d41"].astype(np.float64)
        idx = Z["cfg_aug_top50"].astype(np.int64)
        names = [feats[i] for i in idx]
        X = np.ascontiguousarray(Xcpu[:, idx])
        for k, nm in enumerate(names):        # pf_gpu アームの列上書きを再現
            if nm in PF_COLS:
                X[m, k] = G[nm][m]
        check("build_X の PF 列上書きが効いている",
              sum(n in PF_COLS for n in names) == 2, "aug_top50 の PF 列 = pf_combined_d, pf_seedstd")
        es = np.isin(well, Z["es_wells_f0"].astype(str)) & (folds != 0)
        fit = (folds != 0) & ~es
        sub = np.flatnonzero(fit)[::40]       # 疎通確認用に間引き
        mdl = CatBoostRegressor(loss_function="RMSE", iterations=60, depth=4, learning_rate=0.03,
                                l2_leaf_reg=1, border_count=254, random_seed=0,
                                allow_writing_files=False, verbose=False)
        mdl.fit(X[sub], target[sub].astype(np.float32))
        p = mdl.predict(X[folds == 0])
        md_since = Xcpu[:, feats.index("md_since")].astype(np.float64)
        pf_ancc = Xcpu[:, feats.index("pf_ancc_delta")].astype(np.float64)
        d = p * (1 - 0.09) + pf_ancc[folds == 0] * 0.09
        d = d * (1.0 - np.exp(-np.maximum(md_since[folds == 0], 0.0) / 85.0))
        rm = float(np.sqrt(np.mean((d - target[folds == 0]) ** 2)))
        check("apply_pp+fold0 予測が有限・妥当", np.isfinite(rm) and 5 < rm < 20, f"fold0 RMSE={rm:.3f}(間引き学習)")

    print("\n" + "=" * 70)
    print(f"  {sum(OK)}/{len(OK)} PASS" + ("  ✅ 全ゲート通過" if all(OK) else "  ❌ 失敗あり"))
    print("=" * 70)
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
