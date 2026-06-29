"""
exp145 — learning-rate sweep: compare how the loss descends across several lr (ユーザ依頼).

Setup = exp144 full64 (the current best standalone U2Net, 64 features). To compare the *loss
descent shape* fairly we hold everything fixed except lr:
  - same fold (fold0 of the same GroupKFold(5) used in exp144 retrain),
  - same weight init + data-shuffle order (identical fold_seed across all lr),
  - same AdamW(wd=1e-4) + CosineAnnealing(T_max=EPOCHS, eta_min=1e-6) schedule,
  - FIXED EPOCHS, NO early stop, so every curve runs the same length and is directly comparable.
Only lr (the cosine PEAK lr) changes. Records per-epoch train_rmse and val_rmse(delta).

Production baseline = lr 1e-3 (exp137 TrainConfig). Sweep brackets it.

Out: EXP/exp145/lr_curves.json  +  lr_sweep.png  +  per-lr console summary.
Run: EXP/exp008/.venv/bin/python EXP/exp145/lr_sweep.py
Resumable: lr already in lr_curves.json is skipped.
"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np, joblib, torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "EXP" / "exp137"))
import u2net_core as U   # noqa: E402

DEV = U.DEVICE
EPOCHS = 30
LRS = [2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 7e-3, 1e-2, 2e-2]   # cosine peak lr; 1e-3 = production baseline
CACHE = ROOT / "EXP" / "exp144" / "features_cache_aug.pkl"
CURVES_PATH = HERE / "lr_curves.json"


def fold0_data():
    wd = joblib.load(CACHE)
    wids = np.array([d["wid"] for d in wd])
    n = len(wd)
    gkf = GroupKFold(n_splits=5)
    tr, va = next(iter(gkf.split(np.arange(n), groups=wids)))
    train_data = [wd[i] for i in tr]
    val_data = [wd[i] for i in va]
    cat = np.concatenate([d["features"] for d in train_data], 0)
    mean = cat.mean(0).astype(np.float32)
    std = np.maximum(cat.std(0), 1e-6).astype(np.float32)
    return train_data, val_data, mean, std, wd[0]["features"].shape[1]


def train_lr(lr, train_data, val_data, mean, std, in_ch, cfg_t):
    """Fixed-EPOCHS training, no early stop, identical seed -> records (train,val) curve."""
    fold_seed = cfg_t.seed + 0 * 1000   # fold0, same seed across all lr (fair comparison)
    torch.manual_seed(fold_seed); np.random.seed(fold_seed)

    train_ds = U.WellSeqDataset(train_data, cfg_t.window_size, cfg_t.stride, mean, std)
    g = torch.Generator(); g.manual_seed(fold_seed)
    train_dl = DataLoader(train_ds, batch_size=cfg_t.batch_size, shuffle=True,
                          num_workers=0, pin_memory=True, drop_last=True, generator=g)

    model = U.SCA_U2Net_Reg(U.UNetRegConfig(in_ch=in_ch)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg_t.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)

    tr_curve, va_curve, lr_curve = [], [], []
    for epoch in range(EPOCHS):
        model.train()
        ls, nn = 0.0, 0
        for batch in train_dl:
            feat_b, tgt_b, mask_b, pos_b = [t.to(DEV) for t in batch]
            opt.zero_grad()
            fuse, sides = model(feat_b.transpose(1, 2))
            loss = U.deep_supervision_rmse(fuse, sides, tgt_b, mask_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            ls += loss.item() * mask_b.sum().item(); nn += mask_b.sum().item()
        lr_curve.append(float(sched.get_last_lr()[0]))
        sched.step()
        tr_rmse = ls / max(nn, 1)

        model.eval()
        all_t, all_p = [], []
        for d in val_data:
            all_p.append(U.predict_well_oof(model, d, mean, std, DEV, cfg_t.window_size, cfg_t.stride))
            all_t.append(d["target"])
        va_rmse = float(np.sqrt(np.mean((np.concatenate(all_t) - np.concatenate(all_p)) ** 2)))
        tr_curve.append(float(tr_rmse)); va_curve.append(va_rmse)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    lr={lr:.0e} ep{epoch+1:02d}: train={tr_rmse:.4f} val={va_rmse:.4f}", flush=True)
    model.cpu(); del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return tr_curve, va_curve, lr_curve


def main():
    cfg_t = U.TrainConfig()
    train_data, val_data, mean, std, in_ch = fold0_data()
    print(f"[lr_sweep] fold0: {len(train_data)} train / {len(val_data)} val wells, in_ch={in_ch}, "
          f"EPOCHS={EPOCHS} (fixed, no early stop), device={DEV}", flush=True)
    curves = json.load(open(CURVES_PATH)) if CURVES_PATH.exists() else {}
    for lr in LRS:
        key = f"{lr:.0e}"
        if key in curves:
            print(f"[lr_sweep] {key} cached", flush=True); continue
        t0 = time.time()
        tr, va, lc = train_lr(lr, train_data, val_data, mean, std, in_ch, cfg_t)
        curves[key] = {"lr": lr, "train": tr, "val": va, "lr_sched": lc}
        json.dump(curves, open(CURVES_PATH, "w"), indent=2)
        best = min(va); ep = int(np.argmin(va)) + 1
        print(f"[lr_sweep] ★ lr={key}: best_val={best:.4f}@ep{ep}  final_val={va[-1]:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ---- summary + plot ----
    print(f"\n{'lr':>8s} {'best_val':>9s} {'@ep':>4s} {'final_val':>10s} {'ep5_val':>8s}")
    rows = []
    for key in sorted(curves, key=lambda k: curves[k]["lr"]):
        c = curves[key]; va = c["val"]; best = min(va); ep = int(np.argmin(va)) + 1
        rows.append((c["lr"], best, ep, va[-1], va[4] if len(va) > 4 else va[-1]))
        print(f"{key:>8s} {best:9.4f} {ep:4d} {va[-1]:10.4f} {va[4] if len(va)>4 else va[-1]:8.4f}")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try: import japanize_matplotlib  # noqa
    except Exception: pass
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(curves)))
    for col, key in zip(colors, sorted(curves, key=lambda k: curves[k]["lr"])):
        c = curves[key]; ep = np.arange(1, len(c["val"]) + 1)
        lab = f"lr={key}" + (" (baseline)" if abs(c["lr"] - 1e-3) < 1e-9 else "")
        lw = 2.5 if abs(c["lr"] - 1e-3) < 1e-9 else 1.6
        axes[0].plot(ep, c["train"], color=col, lw=lw, label=lab)
        axes[1].plot(ep, c["val"], color=col, lw=lw, marker="o", ms=3, label=lab)
        bi = int(np.argmin(c["val"]))
        axes[1].scatter([bi + 1], [c["val"][bi]], color=col, s=70, zorder=5, edgecolor="k", linewidth=0.6)
    axes[0].set_title("train loss (delta-RMSE) vs epoch"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("train RMSE (delta, ft)")
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)
    axes[1].set_title("val loss (delta-RMSE) vs epoch ●=best"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val RMSE (delta, ft)")
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)
    axes[1].set_ylim(min(min(curves[k]["val"]) for k in curves) - 0.3,
                     np.percentile([v for k in curves for v in curves[k]["val"]], 90))
    fig.suptitle(f"exp145 LR sweep on exp144 full64 (fold0, {EPOCHS}ep fixed, cosine, 同一init) — "
                 f"baseline lr=1e-3 (exp137)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(HERE / "lr_sweep.png", dpi=130)
    print("\nsaved lr_sweep.png")


if __name__ == "__main__":
    main()
