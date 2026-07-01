"""Fully independent adversarial re-derivation. Parses per_well.csv directly,
does NOT import blend_lib. Tries to refute exp168's claims."""
import numpy as np
import pandas as pd

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp166/per_well.csv')
W = len(df)
n = df['n'].values.astype(np.float64)
fold = df['fold'].values.astype(int)
N = n.sum()
print(f"wells={W}  pts={int(N)}  folds={sorted(set(fold))}  fold_counts={np.bincount(fold)}")

# Build 4x4 Gram per well directly from g_i_j columns (0=base,1=t8,2=combined,3=kde)
g = {}
for i in range(4):
    for j in range(i, 4):
        g[(i, j)] = df[f'g_{i}_{j}'].values.astype(np.float64)
        g[(j, i)] = g[(i, j)]

# ---- single-arm pooled RMSE ----
for a, name in [(0, 'base'), (1, 't8'), (2, 'combined'), (3, 'kde')]:
    print(f"  arm {name:9s} pooled = {np.sqrt(g[(a,a)].sum()/N):.6f}")

# ---- leak-free disagreement dis_base_combined = sqrt((g00+g22-2g02)/n) ----
Dbc = g[(0,0)] + g[(2,2)] - 2*g[(0,2)]
print(f"\nmin (g00+g22-2g02) over wells = {Dbc.min():.6e}  (should be >= ~0)")
RAW = np.sqrt(np.maximum(Dbc, 0)/n)

R = np.array([0.0, 0.0, 0.55, 0.45])
TAU = 1.0
ALPHA = 0.2

def well_sse(w):
    # w: (W,4); SSE_w = sum_ab w_a g_ab w_b
    s = np.zeros(W)
    for i in range(4):
        for j in range(4):
            s += w[:, i] * g[(i, j)] * w[:, j]
    return s

def weights(raw, mu, sd, alpha):
    z = (raw - mu)/sd
    gg = np.clip(alpha*(z - TAU), 0.0, 1.0)
    w = np.zeros((len(raw), 4))
    w[:, 0] = 1 - gg
    w += gg[:, None]*R[None, :]
    return w, gg

base_sse = g[(0,0)]
base_w = np.sqrt(base_sse / np.maximum(n, 1))

# ---- 5-fold OOF: mu/sd fit on TRAIN folds only ----
oof = np.zeros(W); g_oof = np.zeros(W)
for te in sorted(set(fold)):
    tr = fold != te; tem = fold == te
    mu = RAW[tr].mean(); sd = RAW[tr].std() + 1e-9
    w, gg = weights(RAW[tem], mu, sd, ALPHA)
    s = np.zeros(tem.sum())
    idx = np.where(tem)[0]
    for i in range(4):
        for j in range(4):
            s += w[:, i]*g[(i, j)][idx]*w[:, j]
    oof[tem] = s; g_oof[tem] = gg

gate_all = np.sqrt(oof.sum()/N)
base_all = np.sqrt(base_sse.sum()/N)
print(f"\n=== OOF (mu/sd on train folds) ===")
print(f"  base ALL = {base_all:.6f}   (claim 10.7248)")
print(f"  gate ALL = {gate_all:.6f}   (claim 10.4641)")
print(f"  delta    = {gate_all-base_all:+.6f}   (claim -0.261)")

# easy stratum harm
em = base_w < 8
easy_base = np.sqrt(base_sse[em].sum()/n[em].sum())
easy_gate = np.sqrt(oof[em].sum()/n[em].sum())
print(f"  easy(base_w<8, {em.sum()} wells) base={easy_base:.4f} gate={easy_gate:.4f} HARM={easy_gate-easy_base:+.6f} (claim -0.003)")

# divergent stratum
dm = base_w >= 30
div_base = np.sqrt(base_sse[dm].sum()/n[dm].sum())
div_gate = np.sqrt(oof[dm].sum()/n[dm].sum())
print(f"  div(base_w>=30, {dm.sum()} wells) base={div_base:.4f} gate={div_gate:.4f} (claim 42.06->39.88)")

# ---- deploy mu/sd on all 773 ----
mu_d = RAW.mean(); sd_d = RAW.std() + 1e-9
print(f"\n  deploy mu={mu_d:.6f} (claim 1.484405)  sd={sd_d:.6f} (claim 3.310379)")

# ---- ADVERSARIAL: is gate really no-harm per-well or only pooled? ----
dsse_easy = base_sse[em] - oof[em]  # positive = improvement
harmed_easy = (dsse_easy < -1e-6).sum()
improved_easy = (dsse_easy > 1e-6).sum()
print(f"\n  [adversarial] easy wells: improved={improved_easy} harmed={harmed_easy} untouched={(np.abs(dsse_easy)<=1e-6).sum()}")
print(f"  worst-harmed easy well dSSE = {dsse_easy.min():.0f}, best easy dSSE = {dsse_easy.max():.0f}")

# ---- ADVERSARIAL: concentration of gain ----
dsse = base_sse - oof
order = np.argsort(dsse)[::-1]
tot = dsse.sum()
for k in [1, 10, 25, 50]:
    print(f"  [concentration] top{k} wells = {dsse[order[:k]].sum()/tot*100:.1f}% of total gain")
# single whale
print(f"  largest single-well dSSE = {dsse.max():.0f} at well {df['wid'].values[dsse.argmax()]} (base_w={base_w[dsse.argmax()]:.1f})")

# ---- ADVERSARIAL: does dis_base_kde flip easy-harm? ----
Dbk = g[(0,0)] + g[(3,3)] - 2*g[(0,3)]
RAW2 = np.sqrt(np.maximum(Dbk, 0)/n)
oof2 = np.zeros(W)
for te in sorted(set(fold)):
    tr = fold != te; tem = fold == te
    mu = RAW2[tr].mean(); sd = RAW2[tr].std() + 1e-9
    w, gg = weights(RAW2[tem], mu, sd, ALPHA)
    idx = np.where(tem)[0]
    s = np.zeros(len(idx))
    for i in range(4):
        for j in range(4):
            s += w[:, i]*g[(i,j)][idx]*w[:, j]
    oof2[tem] = s
easy_gate2 = np.sqrt(oof2[em].sum()/n[em].sum())
print(f"\n  [alt score dis_base_kde] easy harm = {easy_gate2-easy_base:+.4f}  ALL = {np.sqrt(oof2.sum()/N):.4f}")

# ---- ADVERSARIAL: fixed global blend 0.55comb+0.45kde (no gate) ----
wfix = np.tile(R, (W, 1))
fix_sse = well_sse(wfix)
print(f"\n  [fixed 0.55c+0.45k global blend] ALL = {np.sqrt(fix_sse.sum()/N):.4f}  easy harm = {np.sqrt(fix_sse[em].sum()/n[em].sum())-easy_base:+.4f}")
