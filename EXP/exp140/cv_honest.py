"""
exp140 — leak-free honest CV for the (newly shipped) SCA-U2Net 5-fold weights.

WHY FOLD RECOVERY IS NEEDED
---------------------------
At deploy time the 5 fold models are *ensembled* over every test well (all 5 are
OOF there). But for a TRAIN well, 4 of the 5 models trained on it. The honest CV
must predict each train well with the ONE model that excluded it. The author's
GroupKFold partition (seed/order) is not shipped, and a naive GroupKFold(5)
reproduction does NOT match it (exp137: 8.32, leaky). So we recover the true
partition from model behaviour:

  M[k,w] = per-well TVT RMSE of fold-k model on well w   (5 x 773)
  excl[k,w] = M[k,w] - median_{j!=k} M[j,w]
  recovered_excluded_fold(w) = argmax_k excl[k,w]

The excluded model has a clear generalisation gap (strictly worst on its own val
wells), so argmax is unambiguous. HONEST CV = pool predictions from each well's
recovered excluded model.

Reported numbers:
  - HONEST CV (leak-free)         : headline
  - naive 5-fold ENSEMBLE on train: leaky upper-reference (all 5 see most wells)
  - flat-persistence sanity        : must == 15.9099 (validates pooled aggregation)
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from model import SCA_U2Net_Reg, UNetRegConfig  # noqa: E402

CACHE = HERE / "features_cache.pkl"
ART = HERE / "artifacts"
NORM_FILE = ART / "sca_u2net_norm_stats.pkl"
WINDOW, STRIDE = 512, 256
DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else ("cuda:0" if torch.cuda.is_available() else "cpu"))


# --- predict_well_oof: lifted verbatim from src/train.py (delta-TVT prediction) ---
def predict_well_oof(model, well_data, norm_mean, norm_std, device,
                     window_size=512, stride=256):
    model.eval()
    feat_raw = well_data['features']; L = len(feat_raw)
    feat = ((feat_raw - norm_mean) / norm_std).astype(np.float32); feat_t = feat.T
    if L <= window_size:
        pad_len = window_size - L
        feat_pad = np.pad(feat_t, ((0, 0), (0, pad_len)), mode='constant')
        with torch.no_grad():
            x = torch.from_numpy(feat_pad).unsqueeze(0).to(device)
            fuse, _ = model(x)
        return fuse[0, :L].cpu().numpy()
    starts = list(range(0, L - window_size + 1, stride))
    if starts[-1] + window_size < L:
        starts.append(L - window_size)
    pred_sum = np.zeros(L, dtype=np.float64); pred_cnt = np.zeros(L, dtype=np.float64)
    VAL_BATCH = 16
    with torch.no_grad():
        for bi in range(0, len(starts), VAL_BATCH):
            bstarts = starts[bi:bi + VAL_BATCH]
            x_batch = np.stack([feat_t[:, s:s + window_size] for s in bstarts])
            x = torch.from_numpy(x_batch).to(device)
            fuse, _ = model(x); out_np = fuse.cpu().numpy()
            for j, s in enumerate(bstarts):
                pred_sum[s:s + window_size] += out_np[j]
                pred_cnt[s:s + window_size] += 1.0
    return (pred_sum / np.maximum(pred_cnt, 1.0)).astype(np.float32)


def sg(delta, win=61, poly=3):
    if len(delta) < win:
        return delta
    try:
        return savgol_filter(delta, win, poly).astype(np.float32)
    except Exception:
        return delta


def pooled_rmse(true_list, pred_list):
    t = np.concatenate(true_list); p = np.concatenate(pred_list)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def recover_partition(M):
    n = M.shape[1]; K = M.shape[0]
    med_others = np.zeros_like(M)
    for k in range(K):
        med_others[k] = np.median(np.delete(M, k, 0), 0)
    excl = M - med_others
    rec = excl.argmax(0)
    diag = dict(
        frac_excluded_worse=float((excl.max(0) > 0).mean()),
        frac_margin_gt_0p5=float((excl.max(0) > 0.5).mean()),
        median_margin=float(np.median(excl.max(0))),
        fold_sizes=np.bincount(rec, minlength=K).tolist(),
    )
    return rec, excl, diag


def main():
    print("=" * 70)
    print(f" exp140 SCA-U2Net honest CV (device={DEVICE})")
    print("=" * 70)
    well_data = joblib.load(CACHE)
    n = len(well_data)
    print(f"[load] {n} wells from features_cache.pkl")
    n_eval = sum(len(d['target']) for d in well_data)
    print(f"[load] total eval points: {n_eval:,}")

    norm = joblib.load(NORM_FILE)
    mean = np.asarray(norm['mean'], np.float32); std = np.asarray(norm['std'], np.float32)

    # 1) 5 x n delta predictions + per-well TVT RMSE matrix M
    K = 5
    delta_preds = [[None] * n for _ in range(K)]   # raw delta (no SG)
    M = np.zeros((K, n), dtype=np.float64)
    for k in range(K):
        m = SCA_U2Net_Reg(UNetRegConfig())
        m.load_state_dict(torch.load(ART / f"sca_u2net_fold{k}.pt",
                                     map_location="cpu", weights_only=True))
        m.eval(); m.to(DEVICE)
        for w, d in enumerate(well_data):
            dp = predict_well_oof(m, d, mean, std, DEVICE, WINDOW, STRIDE)
            delta_preds[k][w] = dp.astype(np.float32)
            last = d['last_tvt']
            tt = d['target'] + last; pp = dp + last
            M[k, w] = np.sqrt(np.mean((tt - pp) ** 2))
        m.cpu()
        print(f"[infer] fold{k}: predicted {n} wells, mean per-well RMSE={M[k].mean():.3f}")
    np.save(HERE / "xfold_rmse.npy", M)

    # 2) recover excluded fold
    rec, excl, diag = recover_partition(M)
    np.save(HERE / "recovered_fold.npy", rec)
    print("\n[recover]", diag)

    # 3) honest CV (each well predicted by its recovered excluded model)
    true_tvt, pred_tvt, pred_tvt_sg, persist_tvt, ens_tvt = [], [], [], [], []
    per_well, rows = [], []
    for w, d in enumerate(well_data):
        k = int(rec[w]); last = d['last_tvt']
        tt = d['target'] + last
        pp = delta_preds[k][w] + last
        pp_sg = sg(delta_preds[k][w]) + last
        ens = np.mean([delta_preds[j][w] for j in range(K)], axis=0) + last
        true_tvt.append(tt); pred_tvt.append(pp); pred_tvt_sg.append(pp_sg)
        persist_tvt.append(np.full_like(tt, last)); ens_tvt.append(ens)
        rmse_w = float(np.sqrt(np.mean((tt - pp) ** 2)))
        per_well.append((d['wid'], k, rmse_w, len(tt)))
        for i in range(len(tt)):
            rows.append({"wid": d['wid'], "excl_fold": k,
                         "md_since": float(d['md_since'][i]),
                         "true_tvt": float(tt[i]), "pred_tvt": float(pp[i]),
                         "last_tvt": float(last)})

    honest = pooled_rmse(true_tvt, pred_tvt)
    honest_sg = pooled_rmse(true_tvt, pred_tvt_sg)
    ens_leaky = pooled_rmse(true_tvt, ens_tvt)
    persist = pooled_rmse(true_tvt, persist_tvt)

    print("\n" + "=" * 70)
    print(f"  LEAK-FREE honest CV (TVT, pooled, no-SG) : {honest:.4f}")
    print(f"  LEAK-FREE honest CV (TVT, pooled, +SG)   : {honest_sg:.4f}")
    print(f"  naive 5-fold ENSEMBLE on train (LEAKY)   : {ens_leaky:.4f}")
    print(f"  flat-persistence sanity                  : {persist:.4f}  (target 15.9099)")
    print(f"  exp075 single HGB (ref)                  : 10.41")
    print(f"  exp041/093 blend (ref, LB8.64)           : 8.26")
    print("=" * 70)

    pd.DataFrame(rows).to_csv(HERE / "oof_honest.csv", index=False)
    pw = pd.DataFrame(per_well, columns=["wid", "excl_fold", "rmse_tvt", "n_eval"])
    pw.sort_values("rmse_tvt", ascending=False).to_csv(HERE / "per_well_rmse.csv", index=False)
    print("[save] oof_honest.csv, per_well_rmse.csv, xfold_rmse.npy, recovered_fold.npy")
    print("\n[worst 10 wells]")
    for _, r in pw.sort_values("rmse_tvt", ascending=False).head(10).iterrows():
        print(f"  {r.wid} fold{int(r.excl_fold)}: RMSE={r.rmse_tvt:.2f} (n={int(r.n_eval)})")

    _plot(true_tvt, pred_tvt, per_well, honest, honest_sg, ens_leaky, persist, diag)
    print("[save] honest_cv.png")
    return honest


def _plot(true_tvt, pred_tvt, per_well, honest, honest_sg, ens_leaky, persist, diag):
    import matplotlib
    matplotlib.use("Agg")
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

    labels = ["persist\n(sanity)", "5fold ens\n(LEAK)", "HONEST\n(leak-free)",
              "HONEST+SG", "exp075 HGB", "blend\n(LB8.64)"]
    vals = [persist, ens_leaky, honest, honest_sg, 10.41, 8.26]
    colors = ["gray", "salmon", "seagreen", "mediumseagreen", "steelblue", "slateblue"]
    bars = ax[1, 1].bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax[1, 1].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)
    ax[1, 1].set_ylabel("pooled TVT RMSE (ft)"); ax[1, 1].set_title("honest CV サマリ")
    ax[1, 1].tick_params(axis="x", labelsize=8)

    fig.suptitle(f"exp140 SCA-U2Net 真のリークフリーCV={honest:.2f} "
                 f"(新公開重み, 773井, fold復元 sizes={diag['fold_sizes']})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(HERE / "honest_cv.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
