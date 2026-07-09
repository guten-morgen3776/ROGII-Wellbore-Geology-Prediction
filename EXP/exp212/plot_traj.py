"""
exp212 — base PF vs C_segment_pf の実軌道を1井で重ね描き。
factorial.npz の予測を使い、(A) C が base を救済する井 (B) 典型井 を2枚。
MAP(full_backbone) も薄く重ねて「MAP は間違って発散/C は硬く近い」を可視化。
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp160"))
from pf_common import prep_well  # noqa
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(HERE, "factorial.npz"), allow_pickle=True)
true = D["true"]; ns = D["ns"]; wids = [str(w) for w in D["wids"]]
bnd = np.concatenate([[0], np.cumsum(ns)]); Wn = len(ns)


def wrmse(arr):
    return np.array([np.sqrt(np.mean((arr[bnd[i]:bnd[i+1]] - true[bnd[i]:bnd[i+1]]) ** 2)) for i in range(Wn)])


rb = wrmse(D["base"]); rc = wrmse(D["C_segment_pf"])
# 救済井: base 悪い & C がよく救う (差最大, base>15)
cand = np.where(rb > 15)[0]
resc = cand[np.argmax((rb - rc)[cand])]
# 典型井: base も C も小さく近い (両者 < 6, 差小)
easy_mask = (rb < 6) & (rc < 6)
typ = np.where(easy_mask)[0]
typ = typ[np.argmin(np.abs(rb[typ] - np.median(rb[easy_mask])))]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, wi, tag in [(axes[0], resc, "救済井"), (axes[1], typ, "典型井")]:
    wid = wids[wi]
    S = prep_well(wid)
    md = S["md_v"]; last = S["last_tvt"]
    sl = slice(bnd[wi], bnd[wi + 1])
    t = true[sl]
    ax.plot(md, t, color="k", lw=2.4, label="真 TVT", zorder=5)
    ax.axhline(last, color="gray", ls="--", lw=1.2, label=f"persistence (={last:.1f})")
    ax.plot(md, D["base"][sl], color="#1f77b4", lw=1.6, label=f"base PF (RMSE {rb[wi]:.1f})")
    ax.plot(md, D["C_segment_pf"][sl], color="#ff7f0e", lw=1.6, label=f"C_segment_pf (RMSE {rc[wi]:.1f})")
    ax.plot(md, D["full_backbone"][sl], color="#d62728", lw=1.0, alpha=0.55, ls=":",
            label=f"full_backbone (MAP, RMSE {np.sqrt(np.mean((D['full_backbone'][sl]-t)**2)):.1f})")
    ax.set_xlabel("MD [ft]"); ax.set_ylabel("TVT [ft]")
    ax.set_title(f"{tag}: {wid}")
    ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)
    ax.invert_yaxis()   # TVT は下ほど深い
fig.suptitle("exp212: base PF(うねって流れる) vs C_segment_pf(区分線形で硬い) — 実予測軌道", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "traj_base_vs_C.png"), dpi=120)
print(f"rescue well {wids[resc]}: base {rb[resc]:.2f} C {rc[resc]:.2f} full {np.sqrt(np.mean((D['full_backbone'][bnd[resc]:bnd[resc+1]]-true[bnd[resc]:bnd[resc+1]])**2)):.2f}")
print(f"typical well {wids[typ]}: base {rb[typ]:.2f} C {rc[typ]:.2f}")
print("saved traj_base_vs_C.png")
