"""
exp119 / smoke_endtoend.py
改変 gate セルの run_predictions を force_hidden=True で input/test 3井に実行し、
group照合→augment-UK→selector-PF→gated_blend→出力 の全経路が完走することを確認。
(gate は exp94 のまま exp041_train_table.csv で学習。selector-PF 64seed × 3井 のみで軽い。)

usage: EXP/exp008/.venv/bin/python EXP/exp119/smoke_endtoend.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NB = os.path.join(HERE, "submission_blend_proj_augUK_nb.ipynb")


def main():
    t0 = time.time()
    nb = json.load(open(NB))
    gate_src = None
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and "def gated_blend" in s and "def predict_uk_augment" in s:
            gate_src = s; break
    assert gate_src is not None
    # __file__ -> exp041 dir so find_train_table locates exp041_train_table.csv
    ns = {"__name__": "smoke", "__file__": os.path.join(ROOT, "EXP", "exp041", "predict_gated.py")}
    exec(compile(gate_src, "<gate_cell>", "exec"), ns)

    ma, mb, med = ns["train_gbdt"]()
    input_dir = ns["find_input_dir"]()
    print(f"[smoke] input_dir={input_dir}", flush=True)
    sub = ns["run_predictions"](input_dir, ma, mb, med, force_hidden=True, verbose=True)

    # checks
    sample = pd.read_csv(os.path.join(input_dir, "sample_submission.csv"))
    print(f"\n[checks] sub rows={len(sub)}  sample rows={len(sample)}")
    assert len(sub) == len(sample), "row count != sample"
    assert set(sub["id"]) == set(sample["id"]), "id set != sample"
    v = sub["tvt"].to_numpy(float)
    assert np.isfinite(v).all(), "non-finite tvt"
    print(f"[checks] tvt finite=OK  range=[{v.min():.1f},{v.max():.1f}]  mean={v.mean():.1f} std={v.std():.1f}")
    print(f"\nSMOKE-E2E PASS (done {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
