"""
exp165: selector-PF 腕「それ自体」を改善できるか(arm-level standalone honest CV, 上位ブレンド非考慮)。
ユーザ案: scale 使い分けは廃止(固定)、hold/beam の混合は z_span/n_eval でなく **proper signal
(seed不一致: seed_std/lik 等)** でルーティングする。

exp164 の table.npz(per-well: 全処置グリッド32=scale{3,5,8,12}×hold{0,.05,.15,.2}×beam{0,.2} の SSE,
14 leak-free 特徴, sse_pers, sse_sel=現selector実config) を使い、PF 再計算せず post-hoc 評価。
ルーティングは全て **leak-free 5-fold CV**(train で fit, test を route)。

  python improve_selpf.py
"""
import os, json
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
T = np.load(os.path.join(HERE, "..", "exp164", "table.npz"), allow_pickle=True)
n = T["n"].astype(float)
feat = T["feat"].astype(float)
fn = [str(x) for x in T["feat_names"]]
sse = T["sse"].astype(float)               # (W,32)
sse_pers = T["sse_pers"].astype(float)
sse_sel = T["sse_sel"].astype(float)       # 現 selector(z_span/n_eval)実config
treat = T["treat"].astype(float)           # (32,3) scale,hold,beam
W, NT = sse.shape

CONF = ['seed_std_mean', 'seed_std_max', 'lik_std', 'lik_range', 'lik_ess', 'lik_top',
        'mean_loglik_step', 'pred_drift']   # proper signal(seed不一致系)
i8 = [k for k in range(NT) if tuple(treat[k]) == (8, 0, 0)][0]
mse = sse / n[:, None]
mse_rel = mse - mse[:, i8][:, None]
kf = KFold(n_splits=5, shuffle=True, random_state=0)


def pooled(scol):
    return float(np.sqrt(scol.sum() / n.sum()))


def best_fixed(subset):
    """subset(処置index)の中で pooled 最小の単一固定処置。"""
    b = min(subset, key=lambda k: pooled(sse[:, k]))
    return b, pooled(sse[:, b])


def cv_router(feat_names, subset, seed_offset=0):
    """leak-free 5-fold: subset 内で予測 rel-MSE 最小の処置を test 井へ割当。"""
    idx = [fn.index(c) for c in feat_names]
    X = feat[:, idx]
    chosen = np.empty(W, int)
    for tr, te in kf.split(X):
        pr = np.empty((len(te), len(subset)))
        for j, k in enumerate(subset):
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=120,
                                              learning_rate=0.08, random_state=0)
            m.fit(X[tr], mse_rel[tr, k])
            pr[:, j] = m.predict(X[te])
        chosen[te] = np.array(subset)[pr.argmin(1)]
    return pooled(sse[np.arange(W), chosen]), chosen


# 処置サブセット
ALL = list(range(NT))
S5 = [k for k in range(NT) if treat[k, 0] == 5]                       # scale=5 固定 (hold×beam=8)
S5_h = [k for k in range(NT) if treat[k, 0] == 5 and treat[k, 2] == 0]  # scale=5,beam0, hold可変(4)

ref = {
    'persistence': pooled(sse_pers),
    'selector(z_span/n_eval 現行)': pooled(sse_sel),
    'oracle_per_well': pooled(sse.min(1)),
}
bk_all, bv_all = best_fixed(ALL)
bk_s5, bv_s5 = best_fixed(S5)

print("== 参照 ==")
for k, v in ref.items():
    print(f"  {k:28s}: {v:.4f}")
print(f"  best_single_global(32)      : {bv_all:.4f}  treat={tuple(treat[bk_all])}")
print(f"  best_fixed scale5           : {bv_s5:.4f}  treat={tuple(treat[bk_s5])}")

print("\n== proper-signal routing (leak-free 5-fold, 特徴=seed不一致系) ==")
res = {}
res['scale5+hold/beam routed'], ch_s5 = cv_router(CONF, S5)
res['scale5+hold routed (beam0)'], _ = cv_router(CONF, S5_h)
res['free-scale routed (全32)'], _ = cv_router(CONF, ALL)
for k, v in res.items():
    print(f"  {k:28s}: {v:.4f}")

# 学習されたルールの解釈: chosen hold と seed_std の関係
hold_chosen = treat[ch_s5, 1]
rho = spearmanr(feat[:, fn.index('seed_std_mean')], hold_chosen).correlation
print(f"\n  [解釈] scale5 router の割当 hold と seed_std_mean の spearman = {rho:+.3f}"
      f"  (正=高disagreementほど高hold)")
import numpy as _np
for q in [0, 0.05, 0.15, 0.2]:
    print(f"    hold={q}: {_np.mean(_np.isclose(hold_chosen, q))*100:4.1f}% の井")

best_proper = min(res.values())
sel = ref['selector(z_span/n_eval 現行)']
print(f"\n== まとめ ==")
print(f"  現selector {sel:.4f} → proper-signal最良 {best_proper:.4f} = {sel-best_proper:+.4f}ft")
print(f"  best_single_global {bv_all:.4f} → proper {best_proper:.4f} = {bv_all-best_proper:+.4f}ft")
print(f"  oracle 余地 {bv_all-ref['oracle_per_well']:.4f}ft のうち proper が回収 "
      f"{(bv_all-best_proper)/(bv_all-ref['oracle_per_well'])*100:.1f}%")

out = dict(ref=ref, best_single_global=bv_all, best_single_treat=list(map(float, treat[bk_all])),
           best_fixed_scale5=bv_s5, routers=res,
           hold_vs_seedstd_spearman=float(rho))
with open(os.path.join(HERE, "improve_summary.json"), "w") as f:
    json.dump(out, f, indent=2)

# figure
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
labels = ['persist', 'best_single\nglobal', 'best_fixed\nscale5', 'selector\n(z_span/n_eval)',
          'scale5+hold\nrouted(proper)', 'scale5+hold/beam\nrouted(proper)', 'free-scale\nrouted', 'oracle']
vals = [ref['persistence'], bv_all, bv_s5, sel,
        res['scale5+hold routed (beam0)'], res['scale5+hold/beam routed'],
        res['free-scale routed (全32)'], ref['oracle_per_well']]
cols = ['gray', 'C1', 'orange', 'crimson', 'C2', 'green', 'C4', 'darkgreen']
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.bar(range(len(labels)), vals, color=cols)
for i, v in enumerate(vals):
    ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 4), ha='center', fontsize=9)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(min(vals) - 0.3, ref['persistence'] + 0.2)
ax.set_ylabel("pooled RMSE (773 honest, arm standalone)")
ax.set_title("selector-PF 腕の改善: z_span/n_eval routing → proper-signal routing")
ax.grid(alpha=.3, axis='y')
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_improve.png"), dpi=120)
print("saved fig_improve.png / improve_summary.json")
