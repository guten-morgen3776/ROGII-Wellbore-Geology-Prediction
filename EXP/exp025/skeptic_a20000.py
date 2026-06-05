"""Same concentration/dedup logic but for the a=20000 default C (the variant whose
pooled bootstrap excluded 0). Question: is even THAT significance top-10-driven?
Also run dedup for a=20000 to confirm leak-dependence is not specific to planar."""
import glob, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as e
INPUT = e.INPUT

def load(tag):
    d = np.load(HERE / f"{tag}.npz", allow_pickle=True); return {k: d[k] for k in d.files}
def pooled(sse, n): return float(np.sqrt(sse.sum()/n.sum()))

A0 = load("skep_A_md0_planar")        # A is identical regardless of iso
C0 = load("skep_C_md0_a20000")
wids = A0["wids"]; n = A0["n"].astype(float)
assert (C0["wids"] == wids).all()
pA0 = pooled(A0["sse"], n); pC0 = pooled(C0["sse"], n)
print(f"a=20000  FULL: A={pA0:.4f} C={pC0:.4f} C-A={pC0-pA0:+.4f}")

red = A0["sse"] - C0["sse"]; total = red.sum(); order = np.argsort(-red)
print(f"total pooled SE reduction = {total:.0f}")
print(f"top-10 share = {100*red[order[:10]].sum()/total:.1f}%  top-50 share = {100*red[order[:50]].sum()/total:.1f}%")
for k in (10, 50):
    keep = np.ones(len(wids), bool); keep[order[:k]] = False
    Ad = pooled(A0["sse"][keep], n[keep]); Cd = pooled(C0["sse"][keep], n[keep])
    print(f"DROP top-{k}: A={Ad:.4f} C={Cd:.4f} C-A={Cd-Ad:+.4f} (C beats A? {Cd<Ad})")

# sign test
rmseA = np.sqrt(A0["sse"]/n); rmseC = np.sqrt(C0["sse"]/n); d = rmseC - rmseA
w = int((d<-1e-9).sum()); l = int((d>1e-9).sum())
from scipy.stats import binomtest
print(f"sign test: winners(C<A)={w} losers={l} median={np.median(d):+.5f} "
      f"p={binomtest(min(w,l), w+l, 0.5).pvalue:.4f}")

# bootstrap
rng = np.random.default_rng(0); NB=5000
idx = rng.integers(0, len(wids), size=(NB, len(wids)))
bA = np.sqrt(A0["sse"][idx].sum(1)/n[idx].sum(1)); bC = np.sqrt(C0["sse"][idx].sum(1)/n[idx].sum(1))
boot = bC - bA; lo, hi = np.percentile(boot,[2.5,97.5])
print(f"pooled boot95% C-A = [{lo:+.4f},{hi:+.4f}] p(>=0)={(boot>=0).mean():.4f}")
