"""
exp212 敵対検証 — 主張「C_segment_pf は accurate かつ脱相関で有意 blend gain(-0.431)の
使える別クラスアーム」を thin-tail / geographic block-holdout で潰しにかかる。
guard(設計WF): honest-CV blend gain は thin-tail / 空間非転移で消えることが多い([[exp124]]/[[exp133]]/[[exp197]])。
"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp160"))
from pf_common import find_input_dir  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(HERE, "factorial.npz"), allow_pickle=True)
true = D["true"]; ns = D["ns"]; wids = [str(w) for w in D["wids"]]
bnd = np.concatenate([[0], np.cumsum(ns)]); Wn = len(ns)
e0 = D["base"] - true
ARMS = ["B_cauchy", "C_segment_pf", "full_backbone", "full_backbone_gauss"]

# per-well centroid X,Y for spatial blocks
base = find_input_dir()
XY = np.zeros((Wn, 2))
for i, w in enumerate(wids):
    df = __import__("pandas").read_csv(os.path.join(base, "train", f"{w}__horizontal_well.csv"))
    XY[i] = [df.X.mean(), df.Y.mean()]


def pooled(err, mask=None):
    e = err if mask is None else err[mask]
    return np.sqrt(np.mean(e ** 2))


def wstar(ev, mask=None):
    e0m = e0 if mask is None else e0[mask]
    evm = ev if mask is None else ev[mask]
    best = (1.0, np.sqrt(np.mean(e0m ** 2)))
    for w in np.linspace(0, 1, 201):
        r = np.sqrt(np.mean((w * e0m + (1 - w) * evm) ** 2))
        if r < best[1]:
            best = (w, r)
    return best[0]


def kmeans_blocks(XY, k=8, iters=50):
    rng = np.random.default_rng(0)
    C = XY[rng.choice(len(XY), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((XY[:, None, :] - C[None]) ** 2).sum(2), axis=1)
        for j in range(k):
            if (lab == j).any():
                C[j] = XY[lab == j].mean(0)
    return lab


lab = kmeans_blocks(XY, 8)
pt_block = np.concatenate([np.full(ns[i], lab[i]) for i in range(Wn)])

print("=== exp212 verify (773) — thin-tail & spatial block-holdout ===\n")
out = {}
for arm in ARMS:
    ev = D[arm] - true
    w = wstar(ev)
    eb = w * e0 + (1 - w) * ev
    gain = pooled(eb) - pooled(e0)
    # thin-tail: per-well SSE削減
    dsse = np.array([np.sum(e0[bnd[i]:bnd[i+1]]**2) - np.sum(eb[bnd[i]:bnd[i+1]]**2) for i in range(Wn)])
    order = np.argsort(-dsse); cum = np.cumsum(dsse[order]); tot = dsse.sum()
    top2 = cum[int(Wn*0.02)] / tot * 100; top5 = cum[int(Wn*0.05)] / tot * 100
    nwin = (dsse > 0).mean() * 100
    # block holdout: 各ブロックを test に、残りで w* fit → test の gain
    ho = []
    for j in range(8):
        tr = pt_block != j; te = pt_block == j
        wtr = wstar(ev, tr)
        ebte = wtr * e0[te] + (1 - wtr) * ev[te]
        ho.append(pooled(ebte) - pooled(e0[te]))
    ho = np.array(ho)
    out[arm] = dict(wstar=float(w), gain=float(gain), top2=float(top2), top5=float(top5),
                    nwin=float(nwin), holdout_mean=float(ho.mean()),
                    holdout_all_neg=bool((ho < 0).all()), holdout=[float(x) for x in ho])
    print(f"{arm}:")
    print(f"  full w*={w:.2f} gain={gain:+.3f} | 改善井{nwin:.0f}% | net削減の top2%={top2:.0f}% top5%={top5:.0f}%")
    print(f"  block-holdout(8) gain: mean={ho.mean():+.3f} | 全fold負={'YES' if (ho<0).all() else 'NO'} | per-fold {[round(x,2) for x in ho]}")
    print()

json.dump(out, open(os.path.join(HERE, "verify.json"), "w"), indent=2)
print("saved verify.json")
