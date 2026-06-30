"""
exp164 解析: z_span/n_eval の信頼性を (A)難易度/発散予測力 (B)オラクル頭打ち (C)CV router で検証。
他特徴と head-to-head。全 leak-free / 真TVTは scoring・オラクルのみ。

  python analyze_table.py
出力: fig_predictive.png / fig_oracle_headroom.png / analyze_summary.json
"""
import os, json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "table.npz"), allow_pickle=True)
wids = d["wids"]; n = d["n"].astype(float)
feat = d["feat"].astype(float)                      # (W,F)
fn = [str(x) for x in d["feat_names"]]
sse = d["sse"].astype(float)                         # (W,32)
sse_pers = d["sse_pers"].astype(float)
sse_sel = d["sse_sel"].astype(float)                 # selector 実 config の SSE
treat = d["treat"].astype(float)                     # (32,3): scale,hold,beam
W, F = feat.shape
NT = sse.shape[1]


def pooled(scol):
    return float(np.sqrt(scol.sum() / n.sum()))


i8 = [k for k in range(NT) if treat[k, 0] == 8 and treat[k, 1] == 0 and treat[k, 2] == 0][0]
mse = sse / n[:, None]
rmse8 = np.sqrt(sse[:, i8] / n)
rmse_pers = np.sqrt(sse_pers / n)
log_mse8 = np.log(mse[:, i8] + 1e-9)
div20 = (rmse8 > 20).astype(int)
div15 = (rmse8 > 15).astype(int)

oracle_idx = sse.argmin(1)
oracle_scale = treat[oracle_idx, 0]
oracle_hold = treat[oracle_idx, 1]
oracle_beam = treat[oracle_idx, 2]

# ---------- (A) 特徴予測力 ----------
def safe_auc(y, x):
    if len(np.unique(y)) < 2:
        return float('nan')
    a = roc_auc_score(y, x)
    return float(max(a, 1 - a))   # 向き不問の分離力


rows = []
for j, name in enumerate(fn):
    x = feat[:, j]
    rho = spearmanr(x, log_mse8).correlation
    rows.append(dict(
        feat=name,
        spearman_logMSE=round(float(rho), 3),
        auc_div20=round(safe_auc(div20, x), 3),
        auc_div15=round(safe_auc(div15, x), 3),
        auc_oracle_hold=round(safe_auc((oracle_hold > 0).astype(int), x), 3),
        auc_oracle_scaleCons=round(safe_auc((oracle_scale >= 8).astype(int), x), 3),
        auc_oracle_beam=round(safe_auc((oracle_beam > 0).astype(int), x), 3),
    ))
rows.sort(key=lambda r: -abs(r["spearman_logMSE"]))

print(f"== (A) 特徴の予測力 (W={W}, div20陽性={div20.sum()}, div15陽性={div15.sum()}) ==")
print(f"{'feature':18s} {'sp(logMSE)':>11} {'AUCdiv20':>9} {'AUCdiv15':>9} "
      f"{'AUC.hold':>9} {'AUC.scl≥8':>10} {'AUC.beam':>9}")
for r in rows:
    star = ' <<' if r['feat'] in ('z_span', 'n_eval') else ''
    print(f"{r['feat']:18s} {r['spearman_logMSE']:>11.3f} {r['auc_div20']:>9.3f} {r['auc_div15']:>9.3f} "
          f"{r['auc_oracle_hold']:>9.3f} {r['auc_oracle_scaleCons']:>10.3f} {r['auc_oracle_beam']:>9.3f}{star}")

# ---------- (B) オラクル頭打ち ----------
pooled_pers = pooled(sse_pers)
pooled_scale8 = pooled(sse[:, i8])
single = [(k, pooled(sse[:, k])) for k in range(NT)]
best_k, best_single = min(single, key=lambda t: t[1])
pooled_selector = pooled(sse_sel)
pooled_oracle = pooled(sse.min(1))

print("\n== (B) pooled (773 honest) ==")
print(f"  persistence              : {pooled_pers:.4f}")
print(f"  scale8_global (素PF)      : {pooled_scale8:.4f}")
print(f"  best_single_global       : {best_single:.4f}  (treat scale={treat[best_k,0]:.0f} "
      f"hold={treat[best_k,1]} beam={treat[best_k,2]})")
print(f"  selector (z_span/n_eval) : {pooled_selector:.4f}")
print(f"  oracle_per_well          : {pooled_oracle:.4f}")
gap = best_single - pooled_oracle
cap = (best_single - pooled_selector) / gap if gap > 1e-9 else float('nan')
print(f"  → routing余地 best_single→oracle = {gap:.4f}ft, selector が回収 = {cap*100:.1f}%")

# ---------- (C) CV router: 特徴集合ごとに argmin 予測 ----------
FSETS = {
    'zspan_neval': ['z_span', 'n_eval'],
    'confidence':  ['seed_std_mean', 'seed_std_max', 'lik_std', 'lik_range', 'lik_ess', 'lik_top',
                    'mean_loglik_step', 'pred_drift'],
    'geom+gs':     ['z_span', 'n_eval', 'ps_md_span', 'ir_abs', 'z_total_var', 'gs'],
    'all':         fn,
}
mse_rel = mse - mse[:, i8][:, None]     # scale8 比のベネフィット(難易度オフセット除去)
kf = KFold(n_splits=5, shuffle=True, random_state=0)

def cv_router(cols):
    idx = [fn.index(c) for c in cols]
    X = feat[:, idx]
    chosen = np.empty(W, int)
    for tr, te in kf.split(X):
        preds_te = np.empty((len(te), NT))
        for k in range(NT):
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=120,
                                              learning_rate=0.08, random_state=0)
            m.fit(X[tr], mse_rel[tr, k])
            preds_te[:, k] = m.predict(X[te])
        chosen[te] = preds_te.argmin(1)
    return pooled(sse[np.arange(W), chosen]), chosen

print("\n== (C) leak-free CV router (5-fold, argmin 予測 rel-MSE) ==")
router_res = {}
for name, cols in FSETS.items():
    p, ch = cv_router(cols)
    router_res[name] = p
    print(f"  router[{name:12s}] : {p:.4f}")
print(f"  (参考) selector(hardcoded z_span/n_eval): {pooled_selector:.4f} / best_single {best_single:.4f} / oracle {pooled_oracle:.4f}")

# ---------- save + figs ----------
out = dict(W=W, npts=int(n.sum()), persist=pooled_pers, scale8=pooled_scale8,
           best_single=best_single, best_single_treat=[float(treat[best_k,0]), float(treat[best_k,1]), float(treat[best_k,2])],
           selector=pooled_selector, oracle=pooled_oracle, selector_captures_pct=round(cap*100, 1),
           feature_power=rows, routers=router_res)
with open(os.path.join(HERE, "analyze_summary.json"), "w") as f:
    json.dump(out, f, indent=2)

try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fig1: 特徴予測力
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
names = [r['feat'] for r in rows]
sp = [abs(r['spearman_logMSE']) for r in rows]
cols = ['crimson' if nm in ('z_span', 'n_eval') else 'steelblue' for nm in names]
ax[0].barh(range(len(names))[::-1], sp, color=cols)
ax[0].set_yticks(range(len(names))[::-1]); ax[0].set_yticklabels(names, fontsize=8)
ax[0].set_xlabel("|spearman| (feature vs log per-well MSE)")
ax[0].set_title("難易度予測力 (赤=selectorが使う特徴)")
ax[0].grid(alpha=.3, axis='x')
adiv = [r['auc_div20'] for r in rows]
ax[1].barh(range(len(names))[::-1], adiv, color=cols)
ax[1].axvline(0.5, ls=':', color='gray')
ax[1].set_yticks(range(len(names))[::-1]); ax[1].set_yticklabels(names, fontsize=8)
ax[1].set_xlabel("AUC (発散 RMSE>20 の分離力)")
ax[1].set_title("発散予測力")
ax[1].grid(alpha=.3, axis='x')
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_predictive.png"), dpi=120)

# fig2: オラクル頭打ち + router
fig, ax = plt.subplots(figsize=(9, 5))
labels = ['persist', 'scale8\n(素PF)', 'best_single\nglobal', 'selector\n(zspan/neval)',
          'router\nzspan_neval', 'router\nconfidence', 'router\nall', 'oracle']
vals = [pooled_pers, pooled_scale8, best_single, pooled_selector,
        router_res['zspan_neval'], router_res['confidence'], router_res['all'], pooled_oracle]
bcol = ['gray', 'C0', 'C1', 'crimson', 'salmon', 'C2', 'C4', 'green']
ax.bar(range(len(labels)), vals, color=bcol)
for i, v in enumerate(vals):
    ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 4), ha='center', fontsize=9)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("pooled RMSE (773 honest)")
ax.set_ylim(min(vals) - 0.3, pooled_scale8 + 0.3)
ax.set_title("オラクル頭打ちと router 比較 (低いほど良)")
ax.grid(alpha=.3, axis='y')
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_oracle_headroom.png"), dpi=120)
print("\nsaved fig_predictive.png / fig_oracle_headroom.png / analyze_summary.json")
