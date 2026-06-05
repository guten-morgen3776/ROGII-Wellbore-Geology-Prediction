"""Load skeptic_harness npz outputs and compute leak/significance/concentration stats."""
import glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as e
FORMS = e.FORMS; INPUT = e.INPUT


def load(tag):
    d = np.load(HERE / f"{tag}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def pooled(sse, n):
    return float(np.sqrt(sse.sum() / n.sum()))


# canonical planar npz now hold a=1e9 results (10.8322 / 11.6984)
A0 = load("skep_A_md0_planar")
C0 = load("skep_C_md0_planar")
A5 = load("skep_A_md500_planar")
C5 = load("skep_C_md500_planar")
# all share identical wids order
assert (A0["wids"] == C0["wids"]).all() and (A0["wids"] == A5["wids"]).all() and (A0["wids"] == C5["wids"]).all()
wids = A0["wids"]; n = A0["n"].astype(float)
assert (A0["n"] == C0["n"]).all() and (A0["n"] == A5["n"]).all() and (A0["n"] == C5["n"]).all()

print("=== POOLED RMSE ===")
pA0 = pooled(A0["sse"], n); pC0 = pooled(C0["sse"], n)
pA5 = pooled(A5["sse"], n); pC5 = pooled(C5["sse"], n)
print(f"FULL (md0):    A={pA0:.4f}  C={pC0:.4f}  C-A={pC0-pA0:+.4f}")
print(f"DEDUP (md500): A={pA5:.4f}  C={pC5:.4f}  C-A={pC5-pA5:+.4f}")

# --- identify wells WITH a near-clone neighbor (median within 500 ft) ---
files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
ref, cloud, clouds = e.build_reference(files)
mx = ref["mx"].to_dict(); my = ref["my"].to_dict()
allw = list(ref.index)
amx = np.array([mx[w] for w in allw]); amy = np.array([my[w] for w in allw])
has_clone = {}
nn_dist = {}
for w in wids:
    others = [ww for ww in allw if ww != w]
    ox = np.array([mx[ww] for ww in others]); oy = np.array([my[ww] for ww in others])
    dd = np.hypot(ox - mx[w], oy - my[w])
    nn_dist[w] = float(dd.min())
    has_clone[w] = bool(dd.min() < 500.0)
clone_mask = np.array([has_clone[w] for w in wids])
print(f"\nwells with a near-clone (<500ft median): {clone_mask.sum()}/{len(wids)}")

# --- C-A increment on the SUBSET of wells that do NOT have a near-clone (md0 preds) ---
# subset pooled = recompute pooled over only those wells' eval points
def subset_pooled_delta(Adict, Cdict, mask):
    sA = Adict["sse"][mask].sum(); sC = Cdict["sse"][mask].sum(); nn = n[mask].sum()
    return float(np.sqrt(sC/nn) - np.sqrt(sA/nn)), float(np.sqrt(sA/nn)), float(np.sqrt(sC/nn))

noclone = ~clone_mask
dCA_noclone, A_nc, C_nc = subset_pooled_delta(A0, C0, noclone)
dCA_clone, A_c, C_c = subset_pooled_delta(A0, C0, clone_mask)
print(f"\n=== C-A on md0 preds, split by near-clone availability ===")
print(f"  NO near-clone subset (n={noclone.sum()}): A={A_nc:.4f} C={C_nc:.4f} C-A={dCA_noclone:+.4f}")
print(f"  HAS near-clone subset (n={clone_mask.sum()}): A={A_c:.4f} C={C_c:.4f} C-A={dCA_clone:+.4f}")

# --- CONCENTRATION: per-well squared-error reduction by A vs C (md0, planar) ---
# pooled SE reduction = sum over wells of (sse_A - sse_C); positive = C improves
red = A0["sse"] - C0["sse"]          # >0 means C reduces SE on that well
total_red = red.sum()
order = np.argsort(-red)             # most-improved first
top10 = red[order[:10]].sum()
top50 = red[order[:50]].sum()
print(f"\n=== CONCENTRATION (md0 planar, pooled SE reduction by C vs A) ===")
print(f"total pooled SE reduction (A-C) = {total_red:.1f}")
print(f"top-10 wells share = {100*top10/total_red:.1f}%   top-50 wells share = {100*top50/total_red:.1f}%")
print("top-10 most-improved wells (well, n, sse_red, perwell_rmse_A->C):")
for i in order[:10]:
    w = wids[i]
    print(f"   {w}  n={int(n[i]):4d}  red={red[i]:9.1f}  "
          f"rmseA={np.sqrt(A0['sse'][i]/n[i]):.3f}->C={np.sqrt(C0['sse'][i]/n[i]):.3f}  nn_dist={nn_dist[w]:.0f}")

# drop top-10 improved wells, recompute pooled C-A
keep = np.ones(len(wids), bool); keep[order[:10]] = False
A_d10 = pooled(A0["sse"][keep], n[keep]); C_d10 = pooled(C0["sse"][keep], n[keep])
print(f"\nDROP top-10 improved: A={A_d10:.4f} C={C_d10:.4f} C-A={C_d10-A_d10:+.4f}  "
      f"(C still beats A? {C_d10 < A_d10})")
keep50 = np.ones(len(wids), bool); keep50[order[:50]] = False
A_d50 = pooled(A0["sse"][keep50], n[keep50]); C_d50 = pooled(C0["sse"][keep50], n[keep50])
print(f"DROP top-50 improved: A={A_d50:.4f} C={C_d50:.4f} C-A={C_d50-A_d50:+.4f}  (C beats A? {C_d50 < A_d50})")

# --- SIGN TEST on per-well rmse delta (md0) ---
rmseA = np.sqrt(A0["sse"]/n); rmseC = np.sqrt(C0["sse"]/n)
dwell = rmseC - rmseA
winners = int((dwell < -1e-9).sum()); losers = int((dwell > 1e-9).sum()); ties = int((np.abs(dwell) <= 1e-9).sum())
print(f"\n=== SIGN TEST (per-well rmse, md0 planar) ===")
print(f"winners(C<A)={winners}  losers(C>A)={losers}  ties={ties}  median delta={np.median(dwell):+.5f}")
from scipy.stats import binomtest
ns = winners + losers
bt = binomtest(min(winners, losers), ns, 0.5, alternative="two-sided")
print(f"two-sided sign-test p (excl ties) = {bt.pvalue:.4f}  (winners are minority; tests if split != 50/50)")
# Wilcoxon signed-rank as a complementary test
from scipy.stats import wilcoxon
try:
    wstat, wp = wilcoxon(dwell[np.abs(dwell) > 1e-12])
    print(f"Wilcoxon signed-rank p = {wp:.4f}")
except Exception as ex:
    print("wilcoxon failed", ex)

# --- PROPER POOLED bootstrap of the pooled-RMSE delta (well-level resample of sse & n) ---
rng = np.random.default_rng(0)
NB = 5000
sseA = A0["sse"]; sseC = C0["sse"]; nv = n
idx = rng.integers(0, len(wids), size=(NB, len(wids)))
def pooled_vec(sse):
    s = sse[idx].sum(1); cnt = nv[idx].sum(1)
    return np.sqrt(s/cnt)
boot = pooled_vec(sseC) - pooled_vec(sseA)
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"\n=== PROPER POOLED bootstrap (well-level, pooled SE) of C-A (md0 planar) ===")
print(f"point C-A = {pC0-pA0:+.4f}   boot95% = [{lo:+.4f}, {hi:+.4f}]   "
      f"excludes 0? {(lo<0 and hi<0)}   p(C-A>=0) = {(boot>=0).mean():.4f}")

# same for a=20000 default C
try:
    C0b = load("skep_C_md0_a20000")
    assert (C0b["wids"] == wids).all()
    pC0b = pooled(C0b["sse"], n)
    bootb = (np.sqrt(C0b["sse"][idx].sum(1)/nv[idx].sum(1))) - pooled_vec(sseA)
    lob, hib = np.percentile(bootb, [2.5, 97.5])
    print(f"[a=20000 C] point C-A={pC0b-pA0:+.4f} boot95%=[{lob:+.4f},{hib:+.4f}] p(>=0)={(bootb>=0).mean():.4f}")
except FileNotFoundError:
    pass
