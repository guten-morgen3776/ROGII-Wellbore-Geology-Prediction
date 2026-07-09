"""
exp204: PF×(純GR WARP) ブレンド利得(-0.91)が広範か thin-tail か、well 単位 bootstrap +
テール分解で検証。leak-free honest OOF(WARP=held-out fold, PF=無学習)同士なので honest。
  ../exp008/.venv/bin/python verify_blend.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
W_PF = 0.65

w = np.load(HERE / "oof_preds_tw.npz", allow_pickle=True)
warp_pred = w["pred"]; true = w["true"]; n = w["n"]; wid = list(w["wid"])
d = np.load(HERE.parent / "exp201" / "blend_cache.npz", allow_pickle=True)
assert list(d["wid"]) == wid
pf = d["base"]
bounds = np.cumsum(np.concatenate([[0], n]))

blend = W_PF * pf + (1 - W_PF) * warp_pred


def per_well_sse(pred):
    return np.array([np.sum((true[bounds[k]:bounds[k+1]] - pred[bounds[k]:bounds[k+1]]) ** 2)
                     for k in range(len(n))])


pf_sse = per_well_sse(pf); bl_sse = per_well_sse(blend); warp_sse = per_well_sse(warp_pred)
pf_pool = np.sqrt(pf_sse.sum() / n.sum()); bl_pool = np.sqrt(bl_sse.sum() / n.sum())
warp_pool = np.sqrt(warp_sse.sum() / n.sum())
print(f"PF={pf_pool:.4f}  WARP={warp_pool:.4f}  blend(w_pf={W_PF})={bl_pool:.4f}  Δ={bl_pool-pf_pool:+.4f}")

# per-well
rb = np.sqrt(pf_sse / n); rl = np.sqrt(bl_sse / n); dd = rl - rb
print(f"改善井={int((dd<-1e-6).sum())} 悪化井={int((dd>1e-6).sum())} / {len(n)}  "
      f"井別中央値Δ={np.median(dd):+.4f}")
order = np.argsort(pf_sse)[::-1]; tot = pf_sse.sum() - bl_sse.sum()
for frac, lab in [(0.013, "worst10井(1.3%)"), (0.052, "worst40井"), (0.10, "worst77井(10%)")]:
    k = int(round(frac * len(n))); idx = order[:k]
    print(f"  {lab}: pooled SSE削減の {100*(pf_sse[idx].sum()-bl_sse[idx].sum())/tot:5.1f}%")

# bootstrap
rng = np.random.default_rng(0); B = 3000; deltas = np.empty(B)
for b in range(B):
    idx = rng.integers(0, len(n), len(n)); nn = n[idx].sum()
    deltas[b] = np.sqrt(bl_sse[idx].sum() / nn) - np.sqrt(pf_sse[idx].sum() / nn)
print(f"bootstrap(B={B}): Δmean={deltas.mean():+.4f} 95%CI=[{np.percentile(deltas,2.5):+.4f},"
      f"{np.percentile(deltas,97.5):+.4f}] P(改善)={np.mean(deltas<0):.3f}")

# blend 重み掃引 + 図
ws = np.round(np.arange(0.40, 1.001, 0.05), 2)
sweep = np.array([np.sqrt(per_well_sse(wp*pf+(1-wp)*warp_pred).sum()/n.sum()) for wp in ws])
plt.figure(figsize=(7.5, 4.6))
plt.plot(ws, sweep, "o-", color="tab:purple")
plt.axhline(pf_pool, color="tab:blue", ls="--", label=f"PF単体={pf_pool:.3f}")
plt.axvline(0.65, color="gray", ls=":", label="w_pf=0.65")
plt.xlabel("ブレンド重み w_pf (1-w_pf が 純GR WARP)")
plt.ylabel("pooled TVT RMSE (ft, 773 honest)")
plt.title(f"exp204: PF×純GR WARP ブレンド (corr=0.41, 異手法脱相関)")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(HERE / "pf_warp_blend.png", dpi=120)
print("saved pf_warp_blend.png | best w:", float(ws[np.argmin(sweep)]), "pooled:", float(sweep.min()))
