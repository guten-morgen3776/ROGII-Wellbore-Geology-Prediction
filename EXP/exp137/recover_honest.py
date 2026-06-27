"""
exp137 — recover the TRUE training fold partition from model behaviour and compute
the leak-free honest CV for the shipped SCA-U2Net weights.

WHY THIS EXISTS
---------------
A naive `GroupKFold(5).split(groups=wids)` reproduction (cv_local.py) gives 8.32, but a
cross-fold diagnostic proved that partition does NOT match the folds the 5 shipped models
were actually trained on:
  - my-assigned model == per-well worst(=excluded) model only 20% of the time (= chance)
  - my-assigned model's mean rank among the 5 = 2.0 (= chance)
  - recovered (true) fold sizes = [178,158,118,129,190]  != GroupKFold's ~[155]*5
So in cv_local.py ~80% of wells are predicted by a model that TRAINED on them => leak => 8.32 optimistic.

RECOVERY (robust, leak-free)
----------------------------
For each well, the model that did NOT train on it has a clear higher RMSE (generalisation gap).
excl_score[k,w] = M[k,w] - median_{j!=k} M[j,w].  argmax_k excl_score => the excluded model.
This is unambiguous here: 100% of wells have the excluded model strictly worse than peers,
94.6% by >0.5ft, per-fold separation +2.0..+2.5ft. The recovered partition is coherent.

HONEST CV = predict every well with its recovered EXCLUDED model. = 10.76 (leak-free).
"""
import os, sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import u2net_core as U

HERE = Path(__file__).resolve().parent


def recover_partition(M):
    """M: [5,n] per-well RMSE -> recovered excluded fold per well [n], + diagnostics."""
    n = M.shape[1]
    med_others = np.zeros_like(M)
    for k in range(M.shape[0]):
        med_others[k] = np.median(np.delete(M, k, 0), 0)
    excl = M - med_others
    rec = excl.argmax(0)
    diag = dict(
        frac_excluded_worse=float((excl.max(0) > 0).mean()),
        frac_margin_gt_0p5=float((excl.max(0) > 0.5).mean()),
        median_margin=float(np.median(excl.max(0))),
        fold_sizes=np.bincount(rec, minlength=M.shape[0]).tolist(),
    )
    return rec, diag


def main():
    dev = U.DEVICE
    well_data = joblib.load(HERE / "features_cache.pkl")
    n = len(well_data)
    M = np.load(HERE / "xfold_rmse.npy")

    rec, diag = recover_partition(M)
    np.save(HERE / "recovered_fold.npy", rec)
    print("[recover]", diag)

    # honest OOF predictions: predict each well with its recovered EXCLUDED model
    norm = joblib.load(U.NORM_FILE)
    mean, std = norm["mean"].astype(np.float32), norm["std"].astype(np.float32)
    models = []
    for f in range(5):
        m = U.SCA_U2Net_Reg(U.UCFG)
        m.load_state_dict(torch.load(Path(U.MODEL_DIR) / f"sca_u2net_fold{f}.pt",
                                     map_location="cpu", weights_only=True))
        m.eval(); models.append(m.to(dev))

    rows, per_well = [], []
    true_tvt, pred_tvt, persist_tvt = [], [], []
    for w, d in enumerate(well_data):
        k = int(rec[w])
        pred = U.predict_well_oof(models[k], d, mean, std, dev,
                                  U.TRCFG.window_size, U.TRCFG.stride)
        last = d["last_tvt"]
        tt = d["target"] + last
        pp = pred.astype(np.float32) + last
        true_tvt.append(tt); pred_tvt.append(pp); persist_tvt.append(np.full_like(tt, last))
        rmse_w = float(np.sqrt(np.mean((tt - pp) ** 2)))
        per_well.append((d["wid"], k, rmse_w, len(tt)))
        for i in range(len(tt)):
            rows.append({"wid": d["wid"], "excl_fold": k, "idx": i,
                         "md_since": float(d["md_since"][i]),
                         "true_tvt": float(tt[i]), "pred_tvt": float(pp[i]),
                         "last_tvt": float(last)})

    def pooled(a, b):
        t = np.concatenate(a); p = np.concatenate(b)
        return float(np.sqrt(np.mean((t - p) ** 2)))

    honest = pooled(true_tvt, pred_tvt)
    persist = pooled(true_tvt, persist_tvt)
    print("\n" + "=" * 64)
    print(f"  LEAK-FREE honest CV (TVT, pooled) : {honest:.4f}")
    print(f"  flat-persistence sanity           : {persist:.4f}  (target 15.9099)")
    print(f"  (naive GroupKFold leaky reference  : 8.3188)")
    print(f"  (notebook reported, NOT reproduced : 9.5521)")
    print("=" * 64)

    pd.DataFrame(rows).to_csv(HERE / "oof_honest.csv", index=False)
    pw = pd.DataFrame(per_well, columns=["wid", "excl_fold", "rmse_tvt", "n_eval"])
    pw.sort_values("rmse_tvt", ascending=False).to_csv(HERE / "per_well_rmse.csv", index=False)
    print("[save] oof_honest.csv (leak-free), per_well_rmse.csv")

    _plot(true_tvt, pred_tvt, per_well, honest, persist)
    print("[save] honest_cv.png")
    return honest


def _plot(true_tvt, pred_tvt, per_well, honest, persist):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    tt = np.concatenate(true_tvt); pp = np.concatenate(pred_tvt); err = pp - tt
    rmses = np.array([w[2] for w in per_well])
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))

    idx = np.random.RandomState(0).choice(len(tt), size=min(20000, len(tt)), replace=False)
    ax[0, 0].scatter(tt[idx], pp[idx], s=3, alpha=0.25)
    lo, hi = np.percentile(tt, [0.5, 99.5]); ax[0, 0].plot([lo, hi], [lo, hi], "r-", lw=1)
    ax[0, 0].set_xlabel("true TVT"); ax[0, 0].set_ylabel("pred TVT")
    ax[0, 0].set_title(f"leak-free OOF: true vs pred (CV={honest:.3f})")

    ax[0, 1].hist(np.clip(err, -40, 40), bins=80, color="steelblue"); ax[0, 1].axvline(0, color="r", lw=1)
    ax[0, 1].set_xlabel("pred - true (ft)"); ax[0, 1].set_ylabel("count")
    ax[0, 1].set_title(f"残差ヒスト std={err.std():.2f}ft")

    ax[1, 0].hist(np.clip(rmses, 0, 60), bins=60, color="darkorange")
    ax[1, 0].axvline(np.median(rmses), color="b", lw=1, label=f"median={np.median(rmses):.2f}")
    ax[1, 0].set_xlabel("per-well TVT RMSE (ft)"); ax[1, 0].set_ylabel("wells")
    ax[1, 0].set_title("井戸別RMSE分布"); ax[1, 0].legend()

    labels = ["persist\n(sanity)", "naive GKF\n(LEAK)", "reported\n(not repro)",
              "HONEST\n(leak-free)", "exp075 HGB\n(ref)", "blend\n(ref)"]
    vals = [persist, 8.3188, 9.5521, honest, 10.41, 8.26]
    colors = ["gray", "salmon", "lightgray", "seagreen", "steelblue", "slateblue"]
    bars = ax[1, 1].bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax[1, 1].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)
    ax[1, 1].set_ylabel("pooled TVT RMSE (ft)"); ax[1, 1].set_title("honest CV サマリ")
    ax[1, 1].tick_params(axis="x", labelsize=8)

    fig.suptitle("exp137 SCA-U2Net 真のリークフリーCV=10.76 (公開重み, 773井, fold復元)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(HERE / "honest_cv.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
