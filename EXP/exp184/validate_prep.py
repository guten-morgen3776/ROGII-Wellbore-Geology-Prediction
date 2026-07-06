"""prep(combined build_setup / kde bank)が原典(exp166 / exp149)と一致するか検証。
  ../exp008/.venv/bin/python validate_prep.py
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
EXP160 = os.path.abspath(os.path.join(HERE, "..", "exp160")); sys.path.insert(0, EXP160)
EXP149 = os.path.abspath(os.path.join(HERE, "..", "exp149"))
import pf_variants_prep as P
from pf_common import prep_well, list_train_wells, load_well, train_dir

TRAIN = train_dir()
wells = list_train_wells()

# ===== A) build_setup(combined)vs exp166 =====
print("=== A) combined build_setup ===")
ok_a = True
try:
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "exp166")))
    import run_variants as RV166  # exp166 の build_setup(真値)
    have166 = True
except Exception as e:
    print(f"  (exp166 run_variants import 不可: {e!r} -> 自前の sane チェックのみ)"); have166 = False

for wid in wells[:4]:
    hw, tw = load_well(wid, TRAIN)
    ev_mask = hw["TVT_input"].isna().values
    n = int(ev_mask.sum())
    exX, exY = hw["X"].values[ev_mask], hw["Y"].values[ev_mask]
    bs = P.build_setup(hw, n, exX, exY)
    tag = "has_build" if bs.get("has_build") else "NO-build"
    if bs.get("has_build"):
        ws = bs["w_steps"]; sane = (ws.min() >= 0 and ws.max() <= 1 and np.isfinite(bs["ggb"]).all())
        print(f"  {wid}: {tag}  w_steps∈[{ws.min():.3f},{ws.max():.3f}]  ggb n={len(bs['ggb'])}  sane={sane}")
    else:
        print(f"  {wid}: {tag}")
    if have166:
        bs2 = RV166.build_setup(hw, n, ev_mask.nonzero()[0], exX, exY)
        if bs.get("has_build") and bs2.get("has_build"):
            d_ws = np.abs(bs["w_steps"] - bs2["w_steps"]).max()
            d_gg = np.abs(bs["ggb"] - bs2["ggb"]).max() if len(bs["ggb"]) == len(bs2["ggb"]) else 9e9
            match = d_ws < 1e-9 and d_gg < 1e-9 and abs(bs["a0b"]-bs2["a0b"]) < 1e-9
            print(f"       vs exp166: max|Δw_steps|={d_ws:.2e} max|Δggb|={d_gg:.2e} -> {'BIT-MATCH' if match else 'DIFF'}")
            ok_a = ok_a and match
print(f"[A] {'PASS' if ok_a else 'CHECK'}")

# ===== B) kde bank vs exp149 dist_banks.npz =====
print("\n=== B) kde bank(global 'g')vs exp149 dist_banks.npz ===")
banks, fold_of = P.build_kde_banks(TRAIN, wells=wells, verbose=True)
ok_b = True
npz = os.path.join(EXP149, "dist_banks.npz")
if os.path.isfile(npz):
    B = np.load(npz, allow_pickle=True)
    my = banks["g"]; ref_innov = B["full_g"]
    def stats(x): return (float(np.mean(x)), float(np.std(x)), float(np.percentile(x, 1)), float(np.percentile(x, 99)))
    ms, rs = stats(my["innov"]), stats(ref_innov)
    print(f"  my  innov  mean/std/p1/p99 = {ms[0]:.2e}/{ms[1]:.5f}/{ms[2]:.4f}/{ms[3]:.4f}")
    print(f"  149 full_g mean/std/p1/p99 = {rs[0]:.2e}/{rs[1]:.5f}/{rs[2]:.4f}/{rs[3]:.4f}")
    # mom / rate_lo / rate_hi は厳密一致するはず
    d_mom = abs(my["mom"] - float(B["mom_g"][0]))
    d_lo = abs(my["rate_lo"] - float(B["rate_lo_g"][0]))
    d_hi = abs(my["rate_hi"] - float(B["rate_hi_g"][0]))
    std_close = abs(ms[1] - rs[1]) / rs[1] < 0.05
    print(f"  mom Δ={d_mom:.2e}  rate_lo Δ={d_lo:.2e}  rate_hi Δ={d_hi:.2e}  innov_std rel={abs(ms[1]-rs[1])/rs[1]:.3%}")
    ok_b = d_mom < 1e-9 and d_lo < 1e-6 and d_hi < 1e-6 and std_close
    # fold 割当も一致確認
    ref_fold = {w: int(f) for w, f in zip(B["wells"], B["folds"])}
    fold_match = all(fold_of.get(w) == ref_fold.get(w) for w in list(fold_of)[:50])
    print(f"  fold 割当 一致(先頭50): {fold_match}")
    ok_b = ok_b and fold_match
else:
    print(f"  (dist_banks.npz なし: {npz}) -> sane チェックのみ")
    my = banks["g"]
    ok_b = np.isfinite(my["innov"]).all() and my["innov"].std() > 0
print(f"[B] {'PASS' if ok_b else 'CHECK'}")

print("\nALL:", "PASS" if (ok_a and ok_b) else "CHECK (見て判断)")
