"""
exp208 analyze — pf_ab_perwell.csv から oracle headroom の頑健性/機序を検証(PF不要)。
1. pooled delta の well-level bootstrap CI (点推定 −0.43 が薄利/頑健か)
2. per-well oracle gain vs |Δ_eval| 相関 (機序: offset大の井ほど効くはず)
3. gain の集中度 (thin-tail か broad か)
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(HERE, "pf_ab_perwell.csv"))
N = D.n.values
arms = ["raw", "eval", "known", "heel"]
pooled = {a: np.sqrt(D[a + "_sse"].sum() / N.sum()) for a in arms}
print("=== pooled (773) ===")
for a in arms:
    print(f"  {a:6s} {pooled[a]:.4f}  Δ={pooled[a]-pooled['raw']:+.4f}")

# 1. bootstrap CI of pooled delta (resample wells)
rng = np.random.default_rng(0)
W = len(D)
idx_all = np.arange(W)
B = 4000
def pooled_delta(a, idx):
    ns = N[idx].sum()
    return np.sqrt(D[a + "_sse"].values[idx].sum()/ns) - np.sqrt(D["raw_sse"].values[idx].sum()/ns)
print("\n=== bootstrap 95%% CI of pooled Δ vs raw (well-resample, B=%d) ===" % B)
for a in ["eval", "known", "heel"]:
    boot = np.array([pooled_delta(a, rng.integers(0, W, W)) for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pt = pooled_delta(a, idx_all)
    sig = "有意" if hi < 0 or lo > 0 else "0跨ぎ"
    print(f"  {a:6s} Δ={pt:+.4f}  CI[{lo:+.3f},{hi:+.3f}]  {sig}")

# 2. per-well oracle gain vs |Δ_eval|
gain = np.sqrt(D.raw_sse.values/N) - np.sqrt(D.eval_sse.values/N)   # +なら oracle 改善
ad = D.d_eval.abs().values
r = np.corrcoef(ad, gain)[0, 1]
print("\n=== 機序: per-well oracle gain vs |Δ_eval| ===")
print(f"  corr(|Δ_eval|, gain) = {r:+.3f}  (正なら offset大の井ほど改善=機序整合)")
for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 100)]:
    m = (ad >= lo) & (ad < hi)
    if m.sum() < 5: continue
    print(f"  |Δ_eval| {lo}-{hi:>3} API: n={m.sum():3d}  mean gain {gain[m].mean():+.3f} ft  "
          f"(pooled Δ {np.sqrt(D.eval_sse.values[m].sum()/N[m].sum())-np.sqrt(D.raw_sse.values[m].sum()/N[m].sum()):+.3f})")

# 3. 集中度: net SSE 削減の何%が上位何%井から来るか
dsse = D.raw_sse.values - D.eval_sse.values   # +なら削減
order = np.argsort(-dsse)
cum = np.cumsum(dsse[order]); tot = dsse.sum()
print("\n=== 集中度 (net SSE削減 %.3e の内訳) ===" % tot)
print(f"  oracle改善井: {(gain>0).mean()*100:.0f}%  悪化井: {(gain<0).mean()*100:.0f}%")
for f in [0.02, 0.05, 0.10, 0.25]:
    k = int(W*f)
    print(f"  上位{f*100:>4.0f}% 井({k:3d})が net削減の {cum[k]/tot*100:5.1f}%")

# figure
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(ad, gain, s=9, alpha=0.4)
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xlabel("|Δ_eval| 真のGRレベルズレ [API]"); ax[0].set_ylabel("oracle gain [ft] (+=改善)")
ax[0].set_title(f"機序: offset大ほど改善  corr={r:+.2f}"); ax[0].grid(alpha=0.3)
ax[1].plot(np.arange(1, W+1)/W*100, cum/tot*100, lw=1.5)
ax[1].axhline(100, color="k", lw=0.5, ls="--")
ax[1].set_xlabel("井 (net削減 大きい順) [%]"); ax[1].set_ylabel("累積 net SSE削減 [%]")
ax[1].set_title("集中度 (急なら thin-tail)"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "analyze.png"), dpi=120)
print("\nsaved analyze.png")
