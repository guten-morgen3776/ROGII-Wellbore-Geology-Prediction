"""
exp105 c_knerr_calib: Is knerr (known-zone UK-fit RMSE) a CALIBRATED leak-free
confidence for eval-zone accuracy, or does UK suffer 'confidently wrong' failures
like PF (exp015/exp031)?

ALL leak-free except rmse_fin/rmse_flat/gain which are ORACLE targets.
OOS = GroupKFold on tw_group.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, r2_score

RNG = 0
w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
w["gain"] = w["rmse_fin"] - w["rmse_flat"]
N = len(w)
groups = w["tw_group"].values
n_eval = w["n_eval"].values

def pooled(rmse, ne):
    return np.sqrt(np.sum(rmse**2 * ne) / np.sum(ne))

print("=" * 70)
print("N wells", N, " groups", w["tw_group"].nunique())
print("pooled UK   ", round(pooled(w.rmse_fin.values, n_eval), 4))
print("pooled flat ", round(pooled(w.rmse_flat.values, n_eval), 4))

# ============================================================
# 1. CALIBRATION CURVE: knerr_min deciles -> eval rmse_fin / rmse_flat
# ============================================================
print("\n" + "=" * 70)
print("[1] CALIBRATION: knerr_min deciles vs eval rmse_fin")
w["kbin"] = pd.qcut(w["knerr_min"], 10, labels=False)
calib = w.groupby("kbin").agg(
    knerr_med=("knerr_min", "median"),
    fin_mean=("rmse_fin", "mean"),
    fin_med=("rmse_fin", "median"),
    fin_std=("rmse_fin", "std"),
    flat_mean=("rmse_flat", "mean"),
    n=("rmse_fin", "size"),
).reset_index()
# within-bin spread = std of rmse_fin / mean (CoV) and absolute std
calib["fin_cov"] = calib["fin_std"] / calib["fin_mean"]
print(calib.round(3).to_string(index=False))

sp_r, sp_p = spearmanr(w["knerr_min"], w["rmse_fin"])
print(f"\nSpearman(knerr_min, rmse_fin) = {sp_r:.3f}  (p={sp_p:.2e})")
sp_flat, _ = spearmanr(w["knerr_min"], w["rmse_flat"])
print(f"Spearman(knerr_min, rmse_flat[oracle difficulty]) = {sp_flat:.3f}")
# Pearson on logs (tail)
print(f"mean within-bin rmse_fin std = {calib['fin_std'].mean():.2f}ft "
      f"(vs global rmse_fin std {w.rmse_fin.std():.2f}ft)")
print(f"mean within-bin CoV = {calib['fin_cov'].mean():.3f} "
      "(tight confidence -> low CoV)")

# ============================================================
# 2. CONFIDENTLY-WRONG RATE
#    LOW knerr (bottom quartile = UK confident) but HIGH eval error
# ============================================================
print("\n" + "=" * 70)
print("[2] CONFIDENTLY-WRONG: low knerr_min (bottom quartile) but high rmse_fin")
q25 = w["knerr_min"].quantile(0.25)
conf = w[w["knerr_min"] <= q25].copy()
print(f"knerr_min bottom-quartile threshold = {q25:.2f}  (n={len(conf)})")
for thr in [10, 12, 15]:
    cw = conf[conf["rmse_fin"] > thr]
    print(f"  among confident wells: rmse_fin > {thr:>2}ft : "
          f"{len(cw):3d} ({100*len(cw)/len(conf):4.1f}%)")
# confident but UK worse than persistence
cw_flat = conf[conf["rmse_fin"] > conf["rmse_flat"]]
print(f"  among confident wells: UK WORSE than persistence (gain>0): "
      f"{len(cw_flat):3d} ({100*len(cw_flat)/len(conf):4.1f}%)")
# SSE share of confidently-wrong tail
conf_sse = (conf["rmse_fin"]**2 * conf["n_eval"]).sum()
cw15 = conf[conf["rmse_fin"] > 15]
print(f"  confident-but-rmse>15 wells carry "
      f"{100*(cw15['rmse_fin']**2*cw15['n_eval']).sum() / (w['rmse_fin']**2*w['n_eval']).sum():.1f}% "
      "of TOTAL pooled SSE")

# egregious examples
print("\n  egregious confidently-wrong (low knerr, high rmse_fin), top 6 by rmse_fin:")
eg = conf.sort_values("rmse_fin", ascending=False).head(6)
cols = ["knerr_min", "rmse_fin", "rmse_flat", "frac_extrap", "max_absdrift_pred",
        "gr_tw_rmse_known", "nbR", "nb_maxgap_deg", "group_size"]
print(eg[cols].round(2).to_string())

# ============================================================
# 3. Does a 2-feature GATE catch confidently-wrong cases? (OOS)
#    Target = "confidently wrong" label among ALL wells: rmse_fin>15.
#    Compare OOS AUC: knerr alone vs knerr + 2nd leak-free signal.
# ============================================================
print("\n" + "=" * 70)
print("[3] OOS GATE: predict 'bad well' (rmse_fin>15) from leak-free features")
y_bad = (w["rmse_fin"] > 15).astype(int).values
print(f"  base rate (rmse_fin>15) = {y_bad.mean():.3f}  ({y_bad.sum()} wells)")

LEAKFREE = ["knerr_min", "knerr_wmean", "knerr_spread", "frac_extrap", "max_h",
            "p90_h", "max_absdrift_pred", "mean_drift_pred", "dip_pred",
            "nbR", "align", "nb_maxgap_deg", "nb_area_log", "reach_ratio",
            "gr_tw_rmse_known", "gr_tw_corr_known", "group_size", "n_eval"]

gkf = GroupKFold(n_splits=5)

def oos_auc_clf(feats):
    oof = np.zeros(N)
    X = w[feats].values
    for tr, te in gkf.split(X, y_bad, groups):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                           max_depth=3, random_state=RNG)
        m.fit(X[tr], y_bad[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y_bad, oof), oof

# single-feature monotone gates (just knerr_min sorted) -> AUC is rank-based
auc_knerr1 = roc_auc_score(y_bad, w["knerr_min"].values)
print(f"  knerr_min alone (raw rank)         OOS-free AUC = {auc_knerr1:.3f}")
auc_grtw1 = roc_auc_score(y_bad, w["gr_tw_rmse_known"].values)
print(f"  gr_tw_rmse_known alone (raw rank)  AUC = {auc_grtw1:.3f}")
auc_fe1 = roc_auc_score(y_bad, w["frac_extrap"].values)
print(f"  frac_extrap alone (raw rank)       AUC = {auc_fe1:.3f}")
auc_drift1 = roc_auc_score(y_bad, w["max_absdrift_pred"].values)
print(f"  max_absdrift_pred alone (raw rank) AUC = {auc_drift1:.3f}")

print("\n  OOS GroupKFold classifier AUC (predict-the-mean baseline AUC=0.5):")
auc_k, _ = oos_auc_clf(["knerr_min", "knerr_wmean", "knerr_spread"])
print(f"    knerr-only (3 knerr feats)            OOS AUC = {auc_k:.3f}")
for second in ["gr_tw_rmse_known", "frac_extrap", "max_absdrift_pred"]:
    auc2, _ = oos_auc_clf(["knerr_min", "knerr_wmean", "knerr_spread", second])
    print(f"    knerr + {second:18s}  OOS AUC = {auc2:.3f}")
auc_all, oof_all = oos_auc_clf(LEAKFREE)
print(f"    ALL leak-free                         OOS AUC = {auc_all:.3f}")

# miss-rate of confidently-wrong at fixed alarm budget
# 'alarm' = flag top-25% riskiest. how many of the rmse_fin>15 wells are caught?
def recall_at_budget(score, budget=0.25):
    thr = np.quantile(score, 1 - budget)
    flagged = score >= thr
    caught = (flagged & (y_bad == 1)).sum()
    return caught / max(1, y_bad.sum())
print("\n  recall of bad wells when flagging riskiest 25% (leak-free score):")
print(f"    knerr_min alone        recall = {recall_at_budget(w['knerr_min'].values):.3f}")
_, oof_k = oos_auc_clf(["knerr_min", "knerr_wmean", "knerr_spread"])
print(f"    knerr-only clf (OOS)   recall = {recall_at_budget(oof_k):.3f}")
print(f"    ALL leak-free (OOS)    recall = {recall_at_budget(oof_all):.3f}")

# ============================================================
# 4. PRACTICAL: knerr gate to blend UK -> persistence. OOS pooled RMSE.
#    Per-point flat err is rmse_flat; UK err is rmse_fin.
#    Blend per-well: pred = alpha*UK + (1-alpha)*persistence ?  But errors
#    are RMSE; we can only model at well level by SELECTING UK or flat (or
#    soft weight on the per-point predictions). We DON'T have per-point preds
#    here for a continuous blend of the curve; use per-well selection/weighting
#    on the SSE which is the honest pooled quantity for a per-well decision.
#    Selection: if gate says trust UK -> use UK SSE, else use flat SSE.
#    Ramp: w_uk in [0,1] but blending two predictions' RMSE is NOT linear;
#    a fair model: a per-well convex blend of curves has SSE between, lower-
#    bounded by... we cannot reconstruct. So we evaluate the achievable
#    SELECTION policies (the realistic gate) + an oracle-free soft selection.
# ============================================================
print("\n" + "=" * 70)
print("[4] PRACTICAL: knerr gate UK<->persistence, OOS pooled RMSE")
sse_uk = w["rmse_fin"].values**2 * n_eval
sse_flat = w["rmse_flat"].values**2 * n_eval
tot_ne = n_eval.sum()

def pooled_from_sse(sse):
    return np.sqrt(sse.sum() / tot_ne)

print(f"  fixed UK            pooled = {pooled_from_sse(sse_uk):.4f}")
print(f"  fixed persistence   pooled = {pooled_from_sse(sse_flat):.4f}")
# oracle per-well best (upper bound of any gate)
sse_best = np.minimum(sse_uk, sse_flat)
print(f"  oracle per-well min pooled = {pooled_from_sse(sse_best):.4f}  (unreachable ceiling)")

# knerr-threshold selection, OOS: pick threshold on TRAIN folds, apply on TEST.
# decision: use UK if knerr_min <= T else persistence.
def oos_threshold_gate():
    sse_pol = np.empty(N)
    for tr, te in gkf.split(w, y_bad, groups):
        # search T minimizing TRAIN pooled SSE
        kn_tr = w["knerr_min"].values[tr]
        cand = np.quantile(kn_tr, np.linspace(0.0, 1.0, 41))
        best_T, best_s = None, np.inf
        for T in cand:
            use_uk = kn_tr <= T
            s = np.where(use_uk, sse_uk[tr], sse_flat[tr]).sum()
            if s < best_s:
                best_s, best_T = s, T
        use_uk_te = w["knerr_min"].values[te] <= best_T
        sse_pol[te] = np.where(use_uk_te, sse_uk[te], sse_flat[te])
    return pooled_from_sse(sse_pol)
print(f"  knerr-threshold gate (OOS) pooled = {oos_threshold_gate():.4f}")

# knerr-ramp soft selection via per-point flat curve: we cannot blend curves,
# but a per-well SOFT GATE is meaningless on RMSE. Instead test a learned OOS
# gate (HGB regressor) that predicts which is better -> selection policy.
def oos_learned_gate(feats):
    # target: per-well does UK beat flat? (binary) -> select accordingly OOS
    y_ukbetter = (sse_uk < sse_flat).astype(int)
    sse_pol = np.empty(N)
    X = w[feats].values
    for tr, te in gkf.split(X, y_ukbetter, groups):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                           max_depth=3, random_state=RNG)
        m.fit(X[tr], y_ukbetter[tr])
        p = m.predict_proba(X[te])[:, 1]
        use_uk = p >= 0.5
        sse_pol[te] = np.where(use_uk, sse_uk[te], sse_flat[te])
    return pooled_from_sse(sse_pol)
print(f"  knerr-only learned gate (OOS) pooled = "
      f"{oos_learned_gate(['knerr_min','knerr_wmean','knerr_spread']):.4f}")
print(f"  ALL-leakfree learned gate (OOS) pooled = "
      f"{oos_learned_gate(LEAKFREE):.4f}")
# how often does UK beat flat? (context: gate has little to gain if UK ~always wins)
print(f"  UK beats persistence per-well in {100*(sse_uk<sse_flat).mean():.1f}% of wells")
print(f"  but UK loses (gain>0) in {100*(sse_uk>sse_flat).mean():.1f}% -> "
      f"those carry {100*(sse_flat[sse_uk>sse_flat]-sse_uk[sse_uk>sse_flat]>-1e18).sum()/N:.0f}% wells; "
      f"their UK-excess SSE = "
      f"{100*(sse_uk[sse_uk>sse_flat]-sse_flat[sse_uk>sse_flat]).sum()/sse_uk.sum():.1f}% of total UK SSE")

# ============================================================
# FIGURE
# ============================================================
fig, ax = plt.subplots(2, 2, figsize=(13, 10))

# (a) calibration curve
a = ax[0, 0]
a.plot(calib["knerr_med"], calib["fin_mean"], "o-", label="eval rmse_fin (mean)", color="C0")
a.plot(calib["knerr_med"], calib["fin_med"], "s--", label="eval rmse_fin (median)", color="C0", alpha=0.6)
a.fill_between(calib["knerr_med"], calib["fin_mean"] - calib["fin_std"],
               calib["fin_mean"] + calib["fin_std"], alpha=0.15, color="C0",
               label="±1σ within bin")
a.plot(calib["knerr_med"], calib["flat_mean"], "^-", label="rmse_flat (mean, oracle)", color="C3")
a.set_xlabel("knerr_min (median per decile)")
a.set_ylabel("eval RMSE (ft)")
a.set_title(f"[1] Calibration: knerr deciles\nSpearman(knerr,rmse_fin)={sp_r:.2f}, within-bin σ̄={calib['fin_std'].mean():.1f}ft")
a.legend(fontsize=8)
a.grid(alpha=0.3)

# (b) scatter knerr vs rmse_fin, color confidently-wrong
a = ax[0, 1]
sc = a.scatter(w["knerr_min"], w["rmse_fin"], c=(w["rmse_fin"] > w["rmse_flat"]),
               cmap="coolwarm", s=14, alpha=0.6)
a.axvline(q25, color="k", ls=":", label=f"knerr Q25={q25:.1f} (confident)")
a.axhline(15, color="gray", ls="--", label="rmse_fin=15 (bad)")
a.set_xlabel("knerr_min (leak-free confidence; low=confident)")
a.set_ylabel("eval rmse_fin (ft)")
a.set_xlim(0, 40)
a.set_ylim(0, 40)
a.set_title("[2] Confidently-wrong = lower-right quadrant\n(red=UK worse than persistence)")
a.legend(fontsize=8)
a.grid(alpha=0.3)

# (c) OOS AUC bars
a = ax[1, 0]
labels = ["knerr\nonly", "+gr_tw", "+frac_ex", "+drift", "ALL\nleakfree"]
aucs = [auc_k]
for second in ["gr_tw_rmse_known", "frac_extrap", "max_absdrift_pred"]:
    aucs.append(oos_auc_clf(["knerr_min", "knerr_wmean", "knerr_spread", second])[0])
aucs.append(auc_all)
bars = a.bar(labels, aucs, color=["C0", "C1", "C1", "C1", "C2"])
a.axhline(0.5, color="k", ls="--", label="chance")
a.set_ylim(0.4, 1.0)
a.set_ylabel("OOS AUC (predict rmse_fin>15)")
a.set_title("[3] Does 2nd leak-free signal catch confidently-wrong?\n(GroupKFold on tw_group)")
for b, v in zip(bars, aucs):
    a.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
a.legend(fontsize=8)
a.grid(alpha=0.3, axis="y")

# (d) gate policies pooled RMSE
a = ax[1, 1]
pol_labels = ["fixed\nUK", "fixed\nflat", "knerr\nthresh\n(OOS)",
              "knerr\nlearned\n(OOS)", "ALL-lf\nlearned\n(OOS)", "oracle\nmin\n(ceil)"]
pol_vals = [pooled_from_sse(sse_uk), pooled_from_sse(sse_flat),
            oos_threshold_gate(),
            oos_learned_gate(['knerr_min', 'knerr_wmean', 'knerr_spread']),
            oos_learned_gate(LEAKFREE), pooled_from_sse(sse_best)]
bars = a.bar(pol_labels, pol_vals,
             color=["C0", "C3", "C2", "C2", "C2", "gold"])
a.set_ylabel("OOS pooled RMSE (ft)")
a.set_title("[4] knerr gate UK<->persistence")
for b, v in zip(bars, pol_vals):
    a.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
a.grid(alpha=0.3, axis="y")
a.set_ylim(0, max(pol_vals) * 1.18)

plt.tight_layout()
plt.savefig("EXP/exp105/c_knerr_calib.png", dpi=110)
print("\nsaved EXP/exp105/c_knerr_calib.png")
