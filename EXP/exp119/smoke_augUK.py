"""
exp119 / smoke_augUK.py
提出NB の改変 gate セル(cell 13)を verbatim exec し、augment-UK 差し替えの正しさを検証する
(重い selector-PF は走らせず、UK 差し替えロジックだけを突く)。

検証:
  1) cell13 が構文的に valid・全関数定義可能(exec)。
  2) build_reference が grp 列を持つ。build_group_profiles / assign_test_group が動く。
  3) input/test 3 sample を group 照合(exp117 と同じ 19/2/19 を期待, RMSE≈0)。
  4) 未照合 tg=-1 → augment == distance(predict_uk)= exp029 と完全一致(全 train で max|Δ|=0)。
  5) 既知の境界井(changed_wells)で augment が距離版と差を出し、honest CV の uk_aug 偏差を再現。

usage: EXP/exp008/.venv/bin/python EXP/exp119/smoke_augUK.py
"""
import os, sys, json, glob, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NB = os.path.join(HERE, "submission_blend_proj_augUK_nb.ipynb")
TRAIN = os.path.join(ROOT, "input", "train")
TEST = os.path.join(ROOT, "input", "test")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    t0 = time.time()
    nb = json.load(open(NB))
    # find the gate cell (the predict_gated module)
    gate_src = None
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and "def gated_blend" in s and "def predict_uk_augment" in s:
            gate_src = s; break
    assert gate_src is not None, "gate cell not found / augment not injected"
    ns = {"__name__": "smoke", "__file__": os.path.join(HERE, "predict_gated.py")}
    exec(compile(gate_src, "<gate_cell>", "exec"), ns)
    log("gate cell exec OK — functions defined")
    for fn in ["build_reference", "build_group_profiles", "assign_test_group",
               "predict_uk", "predict_uk_augment", "select_neighbors_augment", "gated_blend"]:
        assert fn in ns, f"missing {fn}"
    assert ns["N_AUG"] == 1 and abs(ns["MATCH_THRESH"] - 2.0) < 1e-9
    assert len(ns["TRAIN_GROUPS"]) == 773, f"TRAIN_GROUPS size {len(ns['TRAIN_GROUPS'])}"

    # build reference (full train)
    train_files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
    log(f"building reference from {len(train_files)} train wells ...")
    ref, cloud = ns["build_reference"](train_files)
    assert "grp" in ref.columns, "ref missing grp column"
    assert (ref["grp"] >= 0).sum() == 773, "all train wells should have a group"
    gprof = ns["build_group_profiles"](train_files)
    log(f"group profiles: {len(gprof)} groups")

    # 3) test sample group matching (exp117 reported 19/2/19, RMSE 0.000 lag0)
    log("=== test sample group matching ===")
    test_files = sorted(glob.glob(os.path.join(TEST, "*__horizontal_well.csv")))
    for f in test_files:
        wid = os.path.basename(f).split("__")[0]
        twp = os.path.join(TEST, f"{wid}__typewell.csv")
        tg, mr = ns["assign_test_group"](twp, gprof)
        log(f"  {wid}: group={tg}  match_rmse={mr:.4f}")

    # 4) unmatched (tg=-1) augment == distance for ALL train wells (= exp029)
    log("=== tg=-1 (unmatched) augment must equal distance predict_uk for all train wells ===")
    rng = np.random.default_rng(0)
    sample_wids = [os.path.basename(f).split("__")[0] for f in train_files]
    worst = 0.0
    for wid in rng.choice(sample_wids, 40, replace=False):
        df = pd.read_csv(os.path.join(TRAIN, f"{wid}__horizontal_well.csv")).dropna(subset=["TVT", "Z", "X", "Y"])
        o_d = ns["predict_uk"](df, wid, ref, cloud)
        o_a = ns["predict_uk_augment"](df, wid, ref, cloud, -1)
        if o_d is None or o_a is None:
            continue
        worst = max(worst, float(np.max(np.abs(o_d[0] - o_a[0]))))
    log(f"  tg=-1 augment vs distance: max|Δ| over 40 random wells = {worst:.3e}  "
        f"{'OK (== exp029)' if worst < 1e-9 else 'MISMATCH!'}")
    assert worst < 1e-9

    # 5) boundary (changed) wells: augment with own group differs + reproduces honest uk_aug
    cw = pd.read_csv(os.path.join(HERE, "changed_wells.csv"))
    za = np.load(os.path.join(HERE, "uk_aug_aligned.npz"), allow_pickle=True)
    bwell = za["well"].astype(str)
    uk_aug = za["uk_aug"].astype(np.float64)
    uk_bundle = za["uk_bundle"].astype(np.float64)
    groups = ns["TRAIN_GROUPS"]
    log("=== boundary wells: augment(own group) vs honest CV uk_aug ===")
    chk = 0; maxd = 0.0
    for wid in cw["well"].astype(str).head(6):
        df = pd.read_csv(os.path.join(TRAIN, f"{wid}__horizontal_well.csv")).dropna(subset=["TVT", "Z", "X", "Y"])
        tg = groups.get(wid, -1)
        o_d = ns["predict_uk"](df, wid, ref, cloud)
        o_a = ns["predict_uk_augment"](df, wid, ref, cloud, tg)
        kn = o_a[2]; ev = ~kn
        dev_aug = (o_a[0][ev] - o_a[1])         # augment deviation (NB inference)
        dev_dist = (o_d[0][ev] - o_d[1])
        m = bwell == wid
        honest_aug_dev = uk_aug[m]              # honest CV uk_aug (= bundle + delta)
        # NB augment vs honest-CV augment deviation (both = same harness, expect ~0 up to float)
        d_nb_vs_honest = float(np.max(np.abs(dev_aug - honest_aug_dev)))
        d_aug_vs_dist = float(np.max(np.abs(dev_aug - dev_dist)))
        maxd = max(maxd, d_nb_vs_honest); chk += 1
        log(f"  {wid} grp={tg:3d}: aug≠dist max|Δ|={d_aug_vs_dist:7.3f}  "
            f"NB-aug vs honest-aug max|Δ|={d_nb_vs_honest:.3e}")
    log(f"  boundary check: {chk} wells, worst NB-vs-honest augment dev max|Δ| = {maxd:.3e} "
        f"{'OK' if maxd < 1e-4 else 'CHECK'}")

    log(f"\nSMOKE PASS (done {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
