"""exp120 図: a を近傍へ寄せる補正の λ スイープ。"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
EXP116 = os.path.join(ROOT, "EXP", "exp116")
OUT = os.path.dirname(os.path.abspath(__file__))
A0, C, KB = -0.6, 0.6, 80

ref = pd.read_csv(os.path.join(EXP116, "well_features.csv")).set_index("case")
grp_all = ref["grp"].to_dict()
W = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in grp_all:
        continue
    df = pd.read_csv(f)
    md, X, Y, Z, TVT, TI = df.MD.values, df.X.values, df.Y.values, df.Z.values, df.TVT.values, df.TVT_input.values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; true = TVT[ev]; tps = TVT[ps]; dt = true - tps
    if np.sum(dN * dN) <= 0 or np.sum(dZ * dZ) <= 0:
        continue
    cf, *_ = np.linalg.lstsq(np.c_[dZ, dN], dt, rcond=None)
    b_am1 = float(np.sum(dN * (dt + dZ)) / np.sum(dN * dN))
    dx, dy = X[-1] - X[0], Y[-1] - Y[0]; nn = np.hypot(dx, dy)
    u = np.array([dx / nn, dy / nn]) if nn > 1e-9 else np.array([1.0, 0.0])
    W[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps, a_free=float(cf[0]), b_am1=b_am1,
                   ux=u[0], uy=u[1], psx=X[ps], psy=Y[ps])
cases = list(W); N = len(cases)
pos = np.array([[W[c]["psx"], W[c]["psy"]] for c in cases]); U = np.array([[W[c]["ux"], W[c]["uy"]] for c in cases])
b_am1 = np.array([W[c]["b_am1"] for c in cases]); a_free = np.array([W[c]["a_free"] for c in cases])
tree = cKDTree(pos)
b_drill = np.empty(N)
for i in range(N):
    _, idx = tree.query(pos[i], k=KB + 1); idx = np.array([j for j in idx if j != i][:KB])
    dd = np.hypot(*(pos[idx] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
    D, *_ = np.linalg.lstsq(U[idx] * np.sqrt(w)[:, None], b_am1[idx] * np.sqrt(w), rcond=None)
    b_drill[i] = D @ U[i]
Astar = np.array([np.sum(W[c]["dZ"] * (W[c]["true"] - W[c]["tps"] - C * b_drill[i] * W[c]["dN"])) /
                  np.sum(W[c]["dZ"] ** 2) for i, c in enumerate(cases)])

def idw(vals, K=80):
    vp = np.empty(N)
    for i in range(N):
        _, idx = tree.query(pos[i], k=K + 1); idx = np.array([j for j in idx if j != i][:K])
        dd = np.hypot(*(pos[idx] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
        vp[i] = np.sum(w * vals[idx])
    return vp

def pooled(A):
    sse = n = 0
    for i, c in enumerate(cases):
        w = W[c]; e = (w["tps"] + A[i] * w["dZ"] + C * b_drill[i] * w["dN"]) - w["true"]
        sse += float(np.sum(e * e)); n += len(e)
    return np.sqrt(sse / n)

lams = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0])
ah1 = idw(a_free); ah2 = idw(Astar)
r1 = [pooled(A0 + l * (ah1 - ah1.mean())) for l in lams]
r2 = [pooled(A0 + l * (ah2 - ah2.mean())) for l in lams]
base = pooled(np.full(N, A0)); orc = pooled(Astar)

fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
ax[0].plot(lams, r1, "o-", color="#d62728", label="S1: a_free 近傍信号")
ax[0].plot(lams, r2, "s-", color="#2ca02c", label="S2: A* 近傍信号(残差整合)")
ax[0].axhline(base, color="k", ls="--", lw=1, label=f"baseline λ=0 ({base:.2f})")
ax[0].axhline(15.91, color="#7f7f7f", ls=":", label="persistence 15.91")
ax[0].set_xlabel("寄せ係数 λ (a_i = -0.6 + λ·(近傍信号-平均))")
ax[0].set_ylabel("pooled RMSE (ft, 773 honest)")
ax[0].set_title("(a) a を近傍へ寄せる効果\nλ>0 は改善せず(S1悪化 / S2は誤差レベル)")
ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)
# zoom
ax[1].plot(lams, r1, "o-", color="#d62728", label="S1")
ax[1].plot(lams, r2, "s-", color="#2ca02c", label="S2(残差整合)")
ax[1].axhline(base, color="k", ls="--", lw=1, label=f"baseline {base:.3f}")
ax[1].axhline(orc, color="#1f77b4", ls=":", lw=1.5, label=f"oracle A* (a既知) {orc:.2f}")
ax[1].set_ylim(6.5, 13.5)
ax[1].set_xlabel("λ"); ax[1].set_ylabel("pooled RMSE")
ax[1].set_title(f"(b) 伸び代 vs 実現値\nA*既知なら {orc:.1f} だが近傍では到達不能(λ最適≈0)")
ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)
fig.suptitle("exp120  a を -0.6 中心に近傍へ寄せる補正: 効果なし(a固定が最適)", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_a_nudge.png"), dpi=110)
plt.close(fig)
print(f"saved fig1_a_nudge.png  base={base:.4f} S1min={min(r1):.4f} S2min={min(r2):.4f} oracleA*={orc:.4f}")
