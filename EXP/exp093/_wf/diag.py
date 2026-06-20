import numpy as np

d = np.load('EXP/exp093/analysis_bundle.npz', allow_pickle=True)
target = d['target'].astype(np.float64)
d41 = d['d41'].astype(np.float64)
sub93 = d['sub93'].astype(np.float64)
sub75 = d['sub75'].astype(np.float64)
sub59 = d['sub59'].astype(np.float64)
group = d['group']
N = target.shape[0]

def rmse(x):
    return float(np.sqrt(np.mean((x - target) ** 2)))

# standalone pooled
print("STANDALONE pooled RMSE")
print("  exp041 :", rmse(d41))
print("  sub93  :", rmse(sub93))
print("  sub75  :", rmse(sub75))
print("  sub59  :", rmse(sub59))

# residuals
r41 = d41 - target
r93 = sub93 - target
r75 = sub75 - target
r59 = sub59 - target

def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])

print("\nCORR of residuals with r41")
c93 = corr(r41, r93); c75 = corr(r41, r75); c59 = corr(r41, r59)
print("  corr(r41,r93) :", c93)
print("  corr(r41,r75) :", c75)
print("  corr(r41,r59) :", c59)
print("  => sub93 errors MORE correlated with exp041 than sub75?", c93 > c75)

# 1-param blend sweep blend(w)=w*d41 + (1-w)*sub
def best_blend(sub, ws=None):
    if ws is None:
        ws = np.linspace(0, 1, 101)
    best = (None, 1e18)
    for w in ws:
        r = rmse(w * d41 + (1 - w) * sub)
        if r < best[1]:
            best = (w, r)
    # fine sweep around best
    w0 = best[0]
    ws2 = np.linspace(max(0, w0 - 0.02), min(1, w0 + 0.02), 81)
    bestf = best
    for w in ws2:
        r = rmse(w * d41 + (1 - w) * sub)
        if r < bestf[1]:
            bestf = (w, r)
    return best, bestf

print("\n1-PARAM BLEND SWEEP  blend(w)=w*d41+(1-w)*sub")
for name, sub in [("sub59", sub59), ("sub75", sub75), ("sub93", sub93)]:
    c, f = best_blend(sub)
    print(f"  {name}: coarse w={c[0]:.2f} rmse={c[1]:.4f} | fine w={f[0]:.4f} rmse={f[1]:.4f}")

# 2-var least squares floor: target ~ a*d41 + b*sub  (with intercept)
def twovar_floor(sub):
    # design with intercept
    X = np.column_stack([np.ones(N), d41, sub])
    # normal equations
    coef, *_ = np.linalg.lstsq(X, target, rcond=None)
    pred = X @ coef
    return float(np.sqrt(np.mean((pred - target) ** 2))), coef

print("\n2-VAR LS FLOOR  target ~ a*d41 + b*sub (with intercept)")
floors = {}
for name, sub in [("sub59", sub59), ("sub75", sub75), ("sub93", sub93)]:
    fl, coef = twovar_floor(sub)
    floors[name] = fl
    print(f"  {name}: floor_rmse={fl:.4f}  coef(int,d41,sub)={coef}")

print("\n  diff floor sub93 vs sub75 :", floors['sub93'] - floors['sub75'])
print("  diff floor sub75 vs sub59 :", floors['sub75'] - floors['sub59'])

# partial correlation of sub with target controlling for d41
# = corr of residuals after regressing out d41 from both target and sub
def resid_on_d41(y):
    X = np.column_stack([np.ones(N), d41])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef

tgt_perp = resid_on_d41(target)
print("\nPARTIAL CORR( sub , target | d41 )")
for name, sub in [("sub59", sub59), ("sub75", sub75), ("sub93", sub93)]:
    sub_perp = resid_on_d41(sub)
    pc = corr(sub_perp, tgt_perp)
    # also the magnitude of orthogonal-to-d41 component of sub
    print(f"  {name}: partial_corr={pc:.4f}  std(sub_perp)={np.std(sub_perp):.4f}")

np.save('EXP/exp093/_wf/floors.npy', floors)
print("\nDONE main")
