"""Lightweight bit-check: exp218 evaluate() on cached HGB OOF must reproduce exp202_results.csv."""
import os, sys, json
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp071")); import exp071_run as E

d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
sel = d["sel_delta"].astype(np.float64); uk = d["uk_delta"].astype(np.float64)
tgt = d["target"].astype(np.float64); well = d["well"].astype(str)
aw, bw, group_map, fmap_tw, pooled41 = E.build_exp041_oof()
a_pt = np.array([aw[w] for w in well]); b_pt = np.array([bw[w] for w in well])
d41 = a_pt * sel + b_pt * uk

ws = np.round(np.arange(0.0, 1.0001, 0.05), 2)
def pooled(x): return float(np.sqrt(np.mean((x - tgt) ** 2)))
def evaluate(d_sub1):
    pp = pooled(d_sub1)
    wb, bb = min(((w, pooled(w * d41 + (1 - w) * d_sub1)) for w in ws), key=lambda x: x[1])
    return pp, bb, wb

CACHE = {
    "base_top30": os.path.join(ROOT, "EXP", "exp075", "oof_combined_top30.npz"),
    "aug_top30": os.path.join(ROOT, "EXP", "exp202", "oof_aug_top30.npz"),
    "top50+exp195+pf": os.path.join(ROOT, "EXP", "exp202", "oof_top50+exp195+pf.npz"),
    "aug_top50": os.path.join(ROOT, "EXP", "exp202", "oof_aug_top50.npz"),
}
EXP202 = pd.read_csv(os.path.join(ROOT, "EXP", "exp202", "exp202_results.csv")).set_index("set")
print(f"{'config':18} {'my_pp':>9} {'exp202_pp':>10} {'Δpp':>8} | {'my_blend':>9} {'exp202_bl':>10}")
for name, c in CACHE.items():
    z = np.load(c); pp, bb, wb = evaluate(z["d_sub1"])
    e_pp = EXP202.loc[name, "pp"]; e_bl = EXP202.loc[name, "best_blend"]
    print(f"{name:18} {pp:9.4f} {e_pp:10.4f} {pp-e_pp:+8.4f} | {bb:9.4f} {e_bl:10.4f}  {'OK' if abs(pp-e_pp)<1e-3 else 'MISMATCH'}")
