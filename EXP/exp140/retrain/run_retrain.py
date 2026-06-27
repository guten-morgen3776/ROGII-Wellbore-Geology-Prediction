"""
exp140 retrain — retrain the PUBLIC notebook (lb-9-130 / unet-rogii) with its OWN exact
settings, locally, and measure leak-free honest CV.

- Uses exp140's own code verbatim (retrain/src/ = copy of EXP/exp140/src, only the Kaggle
  output path patched to a local dir; training settings byte-identical).
- Uses exp140's own features_cache.pkl (built by exp140/build_features.py with exp140 utils).
- Calls exp140's run_cv_training: GroupKFold(5) + train_one_fold (AdamW 1e-3/wd1e-4,
  CosineAnnealing, deep-supervision RMSE, epochs50 patience7 seed49). It computes OOF
  (each val well predicted by its own fold model => leak-free) and returns cv_rmse_tvt.
- Fresh artifacts dir => trains from scratch (does NOT load/overwrite the shipped weights).

Device: MPS (the Mac-local equivalent of the NB's cuda).
"""
import os, sys, time, json
from pathlib import Path
import numpy as np, joblib, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
import train as T   # exp140's training module (local-path-patched copy)

DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
CACHE = HERE.parent / "features_cache.pkl"      # exp140's own cached features (its builder)


def main():
    print("=" * 70)
    print(f" exp140 PUBLIC-settings retrain  (device={DEVICE})")
    print(f" artifacts -> {T.CFG.artifacts_path}")
    print("=" * 70, flush=True)

    well_data = joblib.load(CACHE)
    print(f"[data] wells={len(well_data)}  eval_pts={sum(len(d['target']) for d in well_data):,}", flush=True)

    t0 = time.time()
    models, oof, mean, std, cv_tvt = T.run_cv_training(well_data, DEVICE, T.TRCFG, T.UCFG)
    print(f"\n[train] done in {time.time()-t0:.0f}s", flush=True)

    # independent cross-check: pooled TVT RMSE + persistence sanity (must be 15.9099)
    true_tvt, pred_tvt, persist = [], [], []
    rows, per_well = [], []
    for d in well_data:
        last = d["last_tvt"]; tt = d["target"] + last; pp = oof[d["wid"]] + last
        true_tvt.append(tt); pred_tvt.append(pp); persist.append(np.full_like(tt, last))
        per_well.append((d["wid"], float(np.sqrt(np.mean((tt - pp) ** 2))), len(tt)))
        for i in range(len(tt)):
            rows.append({"wid": d["wid"], "idx": i, "true_tvt": float(tt[i]),
                         "pred_tvt": float(pp[i]), "last_tvt": float(last)})
    def pooled(a, b):
        return float(np.sqrt(np.mean((np.concatenate(a) - np.concatenate(b)) ** 2)))
    honest = pooled(true_tvt, pred_tvt)
    pers = pooled(true_tvt, persist)

    print("\n" + "=" * 70)
    print(f"  exp140 retrain (public settings) HONEST CV (TVT) = {honest:.4f}")
    print(f"  (run_cv_training returned cv_rmse_tvt           = {cv_tvt:.4f})")
    print(f"  flat-persistence sanity                          = {pers:.4f}  (target 15.9099)")
    print(f"  reference: exp140 SHIPPED weights honest = 10.18 / exp137 SHIPPED = 10.76")
    print("=" * 70, flush=True)

    import pandas as pd
    pd.DataFrame(rows).to_csv(HERE / "oof_honest_retrain.csv", index=False)
    pw = pd.DataFrame(per_well, columns=["wid", "rmse_tvt", "n_eval"]).sort_values("rmse_tvt", ascending=False)
    pw.to_csv(HERE / "per_well_rmse_retrain.csv", index=False)
    json.dump({"honest_cv_tvt": honest, "cv_rmse_tvt_returned": cv_tvt, "persistence": pers,
               "n_wells": len(well_data)}, open(HERE / "summary.json", "w"), indent=2)
    print(f"[save] oof_honest_retrain.csv / per_well_rmse_retrain.csv / summary.json")
    _plot(true_tvt, pred_tvt, per_well, honest, pers)


def _plot(true_tvt, pred_tvt, per_well, honest, pers):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    tt = np.concatenate(true_tvt); pp = np.concatenate(pred_tvt); err = pp - tt
    rmses = np.array([w[1] for w in per_well])
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    labels = ["persist\n(sanity)", "exp137\nSHIPPED", "exp140\nSHIPPED", "exp140 retrain\n(public set)"]
    vals = [pers, 10.76, 10.18, honest]
    colors = ["gray", "salmon", "khaki", "seagreen"]
    b = ax[0].bar(labels, vals, color=colors)
    for bb, v in zip(b, vals):
        ax[0].text(bb.get_x() + bb.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=9)
    ax[0].set_ylabel("pooled TVT RMSE (ft)"); ax[0].set_title("exp140 公開設定で再学習 → honest CV")
    ax[0].tick_params(axis="x", labelsize=8)
    ax[1].hist(np.clip(rmses, 0, 60), bins=60, color="seagreen")
    ax[1].axvline(np.median(rmses), color="b", lw=1, label=f"median={np.median(rmses):.2f}")
    ax[1].set_xlabel("per-well TVT RMSE"); ax[1].set_ylabel("wells"); ax[1].legend()
    ax[1].set_title(f"井別RMSE分布  pooled={honest:.3f} std={err.std():.2f}")
    fig.suptitle("exp140 retrain (公開NBと同一設定, balanced GroupKFold5, MPS)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(HERE / "retrain_cv.png", dpi=110); plt.close(fig)
    print("[save] retrain_cv.png")


if __name__ == "__main__":
    main()
