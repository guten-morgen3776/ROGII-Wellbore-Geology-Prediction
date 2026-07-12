"""exp225: HMM を exp219 winner に足す blend uplift の頑健性(nested-w / well-bootstrap / tail集中)。"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
pf = np.load(os.path.join(ROOT, "exp213/oof_pf_arms.npz"), allow_pickle=True)
cs = np.load(os.path.join(ROOT, "exp222/oof_cseg.npz"), allow_pickle=True)
hm = np.load(os.path.join(ROOT, "exp223/cv773_hmm.npz"), allow_pickle=True)
tgt = pf["target"]; wid, n = hm["wid"], hm["n"]; gpt = np.repeat(pf["g_r"], n)
anchor = 0.65 * pf["selector_decorr"] + 0.35 * cs["cseg"]
win = (1 - gpt) * anchor + gpt * pf["uk"]
rb = win - tgt                      # winner219 residual
rh = hm["hmm"] - hm["true"]         # HMM residual
W = len(wid)
# per-well slices
sl = []; off = 0
for nn in n:
    sl.append(slice(off, off + nn)); off += nn

def pooled(r, idx):
    seg = np.concatenate([r[sl[i]] for i in idx])
    return float(np.sqrt(np.mean(seg ** 2)))

def best_w(idx):
    ws = np.linspace(0, 0.6, 121); best = (0.0, 1e9)
    hb = np.concatenate([rh[sl[i]] for i in idx]); bb = np.concatenate([rb[sl[i]] for i in idx])
    for w in ws:
        rr = float(np.sqrt(np.mean((w * hb + (1 - w) * bb) ** 2)))
        if rr < best[1]: best = (w, rr)
    return best

allidx = np.arange(W)
base_rmse = pooled(rb, allidx)
w_all, r_all = best_w(allidx)
print(f"winner219 baseline = {base_rmse:.4f}")
print(f"in-sample best: {r_all:.4f} (w={w_all:.2f}, Δ{r_all-base_rmse:+.4f})")

# --- nested: fit w on half, eval other half (2-fold, both directions) ---
rng = np.random.RandomState(0); perm = rng.permutation(W)
A, B = perm[:W // 2], perm[W // 2:]
def blend_rmse(idx, w):
    h = np.concatenate([rh[sl[i]] for i in idx]); b = np.concatenate([rb[sl[i]] for i in idx])
    return float(np.sqrt(np.mean((w * h + (1 - w) * b) ** 2)))
wA, _ = best_w(A); wB, _ = best_w(B)
oos = np.sqrt((blend_rmse(B, wA) ** 2 * sum(n[i] for i in B) + blend_rmse(A, wB) ** 2 * sum(n[i] for i in A)) /
              (sum(n[i] for i in B) + sum(n[i] for i in A)))
base_oos = base_rmse
print(f"nested (fit half→apply other): OOS {oos:.4f} (Δ{oos-base_oos:+.4f}, wA={wA:.2f} wB={wB:.2f})")

# --- well-bootstrap of Δ at fixed w=w_all ---
sse_b = np.array([np.sum(rb[sl[i]] ** 2) for i in range(W)])
sse_x = np.array([np.sum((w_all * rh[sl[i]] + (1 - w_all) * rb[sl[i]]) ** 2) for i in range(W)])
nn = n.astype(float)
B_ = 2000; deltas = np.empty(B_); rng = np.random.RandomState(1)
for b in range(B_):
    idx = rng.randint(0, W, W)
    rmse_b = np.sqrt(sse_b[idx].sum() / nn[idx].sum())
    rmse_x = np.sqrt(sse_x[idx].sum() / nn[idx].sum())
    deltas[b] = rmse_x - rmse_b
print(f"bootstrap Δ(w={w_all:.2f}): mean {deltas.mean():+.4f}, "
      f"CI95 [{np.percentile(deltas,2.5):+.4f}, {np.percentile(deltas,97.5):+.4f}], P(改善)={float((deltas<0).mean()):.3f}")

# --- tail集中: per-well SSE 削減の分布 ---
red = sse_b - sse_x                  # >0 = HMM足して改善した井
order = np.argsort(-red)
tot = red.sum()
for topk in (10, 30, 50):
    print(f"  top{topk}井 が SSE削減の {100*red[order[:topk]].sum()/tot:.0f}% | 改善井 {int((red>0).sum())}/{W} ({100*(red>0).mean():.0f}%)")
