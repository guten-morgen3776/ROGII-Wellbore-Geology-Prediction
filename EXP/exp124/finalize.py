"""exp124 finalize — regenerate the winning blend OOF, per-well gain decomposition (thin-tail),
and the summary figure. Winner = joint gate{pf,uk,hgb} shallow GBDT(depth2/leaf7/minleaf40) lambda0.5 + proj."""
import numpy as np, harness as H, combine as C
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

a = H.load_arms()
t = a["target"]; well = a["well"]; fold = a["fold"]; md = a["md_since"]; dz = a["dz"]; ss = a["seed_std"]
arms_pt = {k: a[k] for k in ["pf", "uk", "hgb", "e116"]}
GBDT_SHALLOW = dict(max_depth=2, max_leaf_nodes=7, learning_rate=0.05, max_iter=250, l2_regularization=1.0, min_samples_leaf=40, random_state=0)
GBDT_DEFAULT = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250, l2_regularization=1.0, min_samples_leaf=25, random_state=0)

def wfmap(uniq):
    m = {}
    for w, f in zip(well, fold):
        m.setdefault(w, f)
    return np.array([m[w] for w in uniq])

def gate_pred(subset, gbdt, lam, hgb_outside=None):
    st, Sij, Sit, Stt, uniq, inv = C.per_well_stats(arms_pt, t, well, ss, subset)
    Wp, _, _ = C.gate_oof(st, Sij, Sit, Stt, wfmap(uniq), subset, lam=lam, gbdt_kw=gbdt)
    pred = C.predict_points(Wp, arms_pt, inv, subset)
    if hgb_outside is not None:
        pred = (1 - hgb_outside) * pred + hgb_outside * arms_pt["hgb"]
    return pred, inv, uniq

# ---- final winner + clean production (both with projection) ----
clean_raw, _, _ = gate_pred(["pf", "uk"], GBDT_DEFAULT, 0.5, hgb_outside=0.15)
clean = H.project(clean_raw, well, md, dz)
win_raw, inv, uniq = gate_pred(["pf", "uk", "hgb"], GBDT_SHALLOW, 0.5)
win = H.project(win_raw, well, md, dz)
print(f"clean production (gate{{pf,uk}}+0.15hgb default lam0.5) +proj = {H.rmse(clean,t):.4f}")
print(f"WINNER (joint gate{{pf,uk,hgb}} shallow lam0.5) +proj        = {H.rmse(win,t):.4f}")

np.savez_compressed("exp124_winner_oof.npz", well=well, target=t, fold=fold,
                    winner=win, winner_preproj=win_raw, clean=clean)

# ---- per-well thin-tail decomposition (SSE gain = clean - winner) ----
nW = len(uniq)
sse_clean = np.bincount(inv, weights=(clean - t) ** 2, minlength=nW)
sse_win = np.bincount(inv, weights=(win - t) ** 2, minlength=nW)
gain = sse_clean - sse_win  # positive = winner better
order = np.argsort(gain)[::-1]
ntot = len(t)
def pooled(sse): return np.sqrt(sse.sum() / ntot)
full_gain = pooled(sse_clean) - pooled(sse_win)
print(f"\nthin-tail: pooled gain full = {full_gain:.4f}")
for kk in [2, 5, 10]:
    rm = order[:kk]
    keep = np.ones(nW, bool); keep[rm] = False
    # recompute pooled over remaining wells only
    npts = np.bincount(inv, minlength=nW)
    n_keep = npts[keep].sum()
    g = np.sqrt(sse_clean[keep].sum()/n_keep) - np.sqrt(sse_win[keep].sum()/n_keep)
    print(f"  after removing top-{kk:2d} wells: gain = {g:.4f}   (top wells: {[uniq[i] for i in order[:kk]]})")
n_help = (gain > 0).sum(); n_hurt = (gain < 0).sum()
print(f"  wells helped {n_help} / hurt {n_hurt}")

# ================= FIGURE =================
fig, ax = plt.subplots(2, 2, figsize=(15, 10))

# (1) strategy ranking bars (post-proj, honest)
labels = ["flat\n15.91", "linear\n3-arm", "GBDT\nstacker", "ridge\nstack", "clean prod\ngate{pf,uk}\n+0.15hgb",
          "joint gate\n{pf,uk,hgb}\ndefault", "WINNER\njoint+shallow\nλ0.5", "winner\n+e116"]
vals = [15.9099, 8.3414, 8.2970, 8.2780, 8.2364, 8.1814, H.rmse(win, t), 8.2784]
colors = ["#999", "#c0a0a0", "#c0a0a0", "#c0a0a0", "#4a90d0", "#7ab0e0", "#2ca02c", "#d62728"]
b = ax[0, 0].bar(range(len(vals)), vals, color=colors)
ax[0, 0].set_ylim(7.9, 8.7)
ax[0, 0].set_xticks(range(len(vals))); ax[0, 0].set_xticklabels(labels, fontsize=8)
ax[0, 0].axhline(8.2364, color="#4a90d0", ls="--", lw=1, alpha=0.7)
ax[0, 0].set_ylabel("pooled RMSE (post-proj, ft)")
ax[0, 0].set_title("ブレンド戦略の比較 (honest CV, 773井)  — flat除く拡大")
for i, v in enumerate(vals):
    ax[0, 0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)

# (2) lambda sweep tw vs well-fold mean
lam = [0.3, 0.5, 0.7, 1.0]
tw = [8.1304, 8.0559, 8.0354, 8.1073]
wfm = [8.1535, 8.1003, 8.0996, 8.1963]
ax[0, 1].plot(lam, tw, "o-", label="tw-fold (canonical, 楽観端)", color="#2ca02c")
ax[0, 1].plot(lam, wfm, "s-", label="well-fold mean (honest)", color="#ff7f0e")
ax[0, 1].axhline(8.2364, color="#4a90d0", ls="--", label="clean production 8.236")
ax[0, 1].set_xlabel("λ (gate shrink)"); ax[0, 1].set_ylabel("RMSE (post-proj)")
ax[0, 1].set_title("joint gate{pf,uk,hgb} shallow: λ sweep")
ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=0.3)

# (3) e116 marginal across strategies (positive = hurts)
strat = ["linear", "ridge", "per-well\ngate", "per-step", "GBDT\nstacker"]
e116marg = [+0.0015, -0.025, +0.093, +0.006, +0.019]  # post-proj, honest (positive=hurts); ridge thin
cols = ["#d62728" if x > 0 else "#2ca02c" for x in e116marg]
ax[1, 0].bar(strat, e116marg, color=cols)
ax[1, 0].axhline(0, color="k", lw=0.8)
ax[1, 0].set_ylabel("e116 marginal (ΔRMSE, +=悪化)")
ax[1, 0].set_title("e116 を加えた時の効果 — どの戦略でも改善せず")
for i, v in enumerate(e116marg):
    ax[1, 0].text(i, v + (0.003 if v >= 0 else -0.006), f"{v:+.3f}", ha="center", fontsize=8)

# (4) thin-tail: cumulative gain vs #wells removed
ax[1, 1].axhline(full_gain, color="#2ca02c", ls="--", label=f"full gain {full_gain:.3f}")
xs = [0, 2, 5, 10]
ys = [full_gain]
npts = np.bincount(inv, minlength=nW)
for kk in [2, 5, 10]:
    rm = order[:kk]; keep = np.ones(nW, bool); keep[rm] = False
    n_keep = npts[keep].sum()
    ys.append(np.sqrt(sse_clean[keep].sum()/n_keep) - np.sqrt(sse_win[keep].sum()/n_keep))
ax[1, 1].plot(xs, ys, "o-", color="#d62728")
ax[1, 1].set_xlabel("除外した上位寄与井の数")
ax[1, 1].set_ylabel("clean-winner pooled gain (ft)")
ax[1, 1].set_title(f"thin-tail: 上位井除外で利得が縮む (helped {n_help}/hurt {n_hurt})")
ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_exp124.png", dpi=110)
print("\nsaved fig_exp124.png, exp124_winner_oof.npz")
