"""VERIFIER: is a2's fixed (all8,k=200,s0.8)=8.1192 honestly selectable?

The narrow curated grid (min k=100, hand-picked) gives nested 8.1206 (beats); the
deliberately-wide grid gives 8.1597 (loses). The honest question: with a NATURAL grid a
practitioner would actually write (all8 features = the obvious choice, a plain k-range,
plain shrink range), does inner-CV land on a wall-beating config? Also: is inner-CV's own
optimum even at k~200 (if not, the outer-fold 8.12 is an outer-draw coincidence)?
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2_knn_robust as R   # reuse its exact honest machinery

LEAKFREE = R.LEAKFREE
WALL = R.WALL
FOLDS = R.FOLDS
fold = R.fold; n = R.n; G = R.G; W = R.W

# natural practitioner grid: all8 features, plain k range, plain shrink range
krange = [50, 100, 150, 200, 300, 400]
srange = [0.6, 0.8, 1.0]
grid = [(LEAKFREE, k, s) for k in krange for s in srange]

oof, Wm, picks = R.nested_oof(grid)
print(f'WALL = {WALL:.4f}')
print(f'[natural all8 grid, k in {krange}, shrink in {srange}]  ({len(grid)} candidates)')
print(f'  honest nested OOF = {R.pooled(oof):.4f}   Δwall = {R.pooled(oof)-WALL:+.4f}')
print(f'  per-fold picks (k,shrink) = {[(c[1],c[2]) for c in picks.values()]}')

# is inner-CV's own optimum at k~200? Show the pure inner-OOF score per k (all8, s0.8) using
# leave-one-fold-out over ALL 5 folds (i.e. the plain OOF the inner CV would see).
print('\n[what does a plain OOF sweep say per-k, all8 s0.8? (the surface inner-CV navigates)]')
for k in [30, 50, 100, 150, 200, 300, 400, 600]:
    o, _ = R.config_oof(LEAKFREE, k, 0.8)
    star = '  <- best-so-far region' if abs(k-200) < 1 else ''
    print(f'  k={k:4d}: OOF={R.pooled(o):.4f}  Δwall={R.pooled(o)-WALL:+.4f}{star}')
