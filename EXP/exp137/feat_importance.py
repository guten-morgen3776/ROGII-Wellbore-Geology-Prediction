"""
exp137 add-on — feature ablation importance for the FROZEN SCA-U2Net weights.

For each of the 56 features, set that channel to its global mean (=> normalised to ~0,
information removed) and re-measure the leak-free honest CV (each well predicted by its
RECOVERED excluded model). importance_f = RMSE(feature f ablated) - baseline(10.759).

- ~0 importance  => the trained net barely uses that feature => safe to prune on a retrain
  (and a cluster of such features = headroom for HGB-style feature refinement).
- large importance => critical channel, keep.

NOTE: this measures what the FROZEN net relies on. It evidences pruning *headroom*
(redundant/dead channels), not that a pruned retrain will beat 10.41. Only a retrain shows that.
"""
import os, sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, joblib, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import u2net_core as U

HERE = Path(__file__).resolve().parent
dev = U.DEVICE


def honest_pooled(well_data, models, rec, mean, std, ablate=None):
    """pooled TVT RMSE; if ablate=f, set feature col f to mean[f] (ablated) on a copy."""
    sse = 0.0; npt = 0
    for w, d in enumerate(well_data):
        feat = d["features"]
        if ablate is not None:
            feat = feat.copy()
            feat[:, ablate] = mean[ablate]            # -> normalised ~0, info removed
            dd = dict(d); dd["features"] = feat; d_use = dd
        else:
            d_use = d
        pred = U.predict_well_oof(models[int(rec[w])], d_use, mean, std, dev,
                                  U.TRCFG.window_size, U.TRCFG.stride)
        tt = d["target"] + d["last_tvt"]; pp = pred.astype(np.float32) + d["last_tvt"]
        sse += float(np.sum((tt - pp) ** 2)); npt += len(tt)
    return float(np.sqrt(sse / npt))


def main():
    well_data = joblib.load(HERE / "features_cache.pkl")
    rec = np.load(HERE / "recovered_fold.npy")
    norm = joblib.load(U.NORM_FILE)
    mean, std = norm["mean"].astype(np.float32), norm["std"].astype(np.float32)
    models = []
    for f in range(5):
        m = U.SCA_U2Net_Reg(U.UCFG)
        m.load_state_dict(torch.load(Path(U.MODEL_DIR) / f"sca_u2net_fold{f}.pt",
                                     map_location="cpu", weights_only=True))
        m.eval(); models.append(m.to(dev))

    base = honest_pooled(well_data, models, rec, mean, std, ablate=None)
    print(f"[base] honest pooled = {base:.4f}", flush=True)

    imp = np.zeros(56)
    for f in range(56):
        r = honest_pooled(well_data, models, rec, mean, std, ablate=f)
        imp[f] = r - base
        print(f"[abl] {f:2d} {U.FEATURE_NAMES[f]:>16s}  RMSE={r:.4f}  dImp={imp[f]:+.4f}", flush=True)

    order = np.argsort(imp)[::-1]
    np.save(HERE / "feat_importance.npy", imp)
    print("\n=== top-15 most important (ablation hurts most) ===")
    for f in order[:15]:
        print(f"  {U.FEATURE_NAMES[f]:>16s}  {imp[f]:+.4f}")
    print("\n=== bottom-15 (near-zero => prune candidates) ===")
    for f in order[-15:]:
        print(f"  {U.FEATURE_NAMES[f]:>16s}  {imp[f]:+.4f}")
    n_dead = int((imp < 0.02).sum())
    print(f"\n[summary] features with |dImp|<0.02ft (effectively unused): {n_dead}/56")
    _plot(imp, base)


def _plot(imp, base):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    order = np.argsort(imp)
    names = [U.FEATURE_NAMES[i] for i in order]
    fig, ax = plt.subplots(figsize=(9, 14))
    colors = ["crimson" if imp[i] > 0.1 else ("gray" if imp[i] < 0.02 else "steelblue") for i in order]
    ax.barh(range(56), imp[order], color=colors)
    ax.set_yticks(range(56)); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("ablation ΔRMSE (ft)  [大=重要 / ~0=未使用→刈込候補]")
    ax.set_title(f"exp137 frozen U2Net 特徴 ablation 重要度 (baseline={base:.3f})")
    ax.axvline(0.02, color="gray", ls=":", lw=1)
    fig.tight_layout(); fig.savefig(HERE / "feat_importance.png", dpi=110); plt.close(fig)
    print("[save] feat_importance.png")


if __name__ == "__main__":
    main()
