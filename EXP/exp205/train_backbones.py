"""
exp205 — WARP 枠組みでバックボーン(u2net/tcn/gru/transformer)を差し替え honest OOF + PF 相関/ブレンド。

  ../exp008/.venv/bin/python train_backbones.py --backbone tcn
  ../exp008/.venv/bin/python train_backbones.py --backbone gru --epochs 40
  ../exp008/.venv/bin/python train_backbones.py --backbone transformer --lmax 1536 --batch 4

exp204 と同一: 純GR 15ch + typewell cross-attn + dTVT 増分→cumsum 積分、exp140 recovered_fold で
honest 5-fold OOF、device=MPS。増分は cumsum が loss/推論側(transformer の窓分割対応のため)。
判定=pooled TVT RMSE(flat 15.9099 併記) + PF(exp201 base)との誤差相関 + PF×arm ブレンド利得。
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp204"))
from warp_backbones import WARP_Net, warp_ds_loss  # noqa
from train_warp import WARPDataset, collate, compute_norm, pooled_rmse  # noqa: reuse exp204

DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else ("cuda:0" if torch.cuda.is_available() else "cpu"))
# GRU(RNN)は MPS のカーネルが病的に遅い(双方向×長系列で per-step fallback)ため --device cpu 推奨。
CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"


@torch.no_grad()
def predict_well(model, w, norm, device, chunk_len=2048, stride=1024):
    feat = ((w["features"] - norm["fmean"]) / norm["fstd"]).astype(np.float32)   # (L,C)
    tw = ((w["tw_tokens"] - norm["tmean"]) / norm["tstd"]).astype(np.float32)
    L = feat.shape[0]
    twt = torch.from_numpy(tw).unsqueeze(0).to(device)
    if (not model.needs_chunk) or L <= chunk_len:
        x = torch.from_numpy(feat.T).unsqueeze(0).to(device)
        inc = model(x, twt)[0][0].cpu().numpy()
    else:
        starts = list(range(0, L - chunk_len + 1, stride))
        if starts[-1] + chunk_len < L:
            starts.append(L - chunk_len)
        isum = np.zeros(L); cnt = np.zeros(L)
        for s in starts:
            x = torch.from_numpy(feat[s:s + chunk_len].T).unsqueeze(0).to(device)
            isum[s:s + chunk_len] += model(x, twt)[0][0].cpu().numpy()
            cnt[s:s + chunk_len] += 1.0
        inc = isum / np.maximum(cnt, 1.0)
    return np.cumsum(inc) + w["last_tvt"]


def train_fold(fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000); np.random.seed(49 + fold * 1000)
    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True),
                    batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = WARP_Net(backbone=args.backbone, in_ch=tr[0]["features"].shape[1],
                     use_typewell=not args.no_typewell).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    best = float("inf"); best_state = None; patience = 0
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); ls = 0.0; nb = 0
        for feat, tw, tgt, mask in dl:
            feat = feat.transpose(1, 2).to(DEVICE); tw = tw.to(DEVICE)
            tgt = tgt.to(DEVICE); mask = mask.to(DEVICE)
            opt.zero_grad()
            inc_f, inc_s = model(feat, tw)
            loss = warp_ds_loss(inc_f, inc_s, tgt, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ls += loss.item(); nb += 1
        sch.step()
        model.eval()
        vr = pooled_rmse(va, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va})
        if vr < best:
            best = vr; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; patience = 0
        else:
            patience += 1
        if ep == 0 or (ep + 1) % 3 == 0 or patience == 0:
            print(f"  [{args.backbone}] fold{fold} ep{ep+1:02d} loss={ls/max(nb,1):.3f} "
                  f"val={vr:.4f} best={best:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if patience >= args.patience:
            print(f"  [{args.backbone}] fold{fold} early stop ep{ep+1}"); break
    model.load_state_dict(best_state); model.eval()
    return {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}, best, flat


def corr_and_blend(wells, oof):
    wid_order = [w["wid"] for w in wells]
    by = {w["wid"]: w for w in wells}
    pred = np.concatenate([oof[w] for w in wid_order])
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    pooled = float(np.sqrt(np.mean((pred - true) ** 2)))
    d = np.load(EXP201, allow_pickle=True)
    out = dict(pooled=pooled)
    if list(d["wid"]) == wid_order:
        pf = d["base"]; pf_true = d["true"]
        corr = float(np.corrcoef(pred - true, pf - pf_true)[0, 1])
        pf_pool = float(np.sqrt(np.mean((pf - pf_true) ** 2)))
        sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred - true) ** 2)))
                 for wb in np.arange(0.5, 1.001, 0.05)}
        bw = min(sweep, key=sweep.get)
        out.update(corr=corr, pf_pool=pf_pool, blend_best_w=bw, blend_best=sweep[bw],
                   blend_delta=sweep[bw] - pf_pool)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["u2net", "tcn", "gru", "transformer"])
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default=None, help="cpu/mps/cuda を強制(GRU は cpu 推奨)")
    args = ap.parse_args()

    global DEVICE
    if args.device:
        DEVICE = torch.device(args.device)

    wells = joblib.load(CACHE)
    print(f"[exp205] backbone={args.backbone} | {len(wells)} wells | device={DEVICE} | "
          f"typewell={'OFF' if args.no_typewell else 'ON'} epochs={args.epochs} batch={args.batch} lmax={args.lmax}")
    oof = {}; folds_info = {}
    t0 = time.time()
    for f in range(5):
        preds, best, flat = train_fold(f, wells, args)
        oof.update(preds); folds_info[f] = dict(best=best, flat=flat)
        print(f"[{args.backbone} fold{f}] best={best:.4f} flat={flat:.4f} Δ={best-flat:+.4f}", flush=True)
    stats = corr_and_blend(wells, oof)
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    print(f"\n=== exp205 {args.backbone} 5-fold honest OOF = {stats['pooled']:.4f} | flat={flat_all:.4f} ===")
    if "corr" in stats:
        print(f"    WARP↔PF corr={stats['corr']:.4f} | PF×arm blend w_pf={stats['blend_best_w']} "
              f"= {stats['blend_best']:.4f} (PF {stats['pf_pool']:.4f}, Δ={stats['blend_delta']:+.4f})")
    wid_order = [w["wid"] for w in wells]
    np.savez_compressed(HERE / f"oof_{args.backbone}.npz",
                        wid=np.array(wid_order), pred=np.concatenate([oof[w] for w in wid_order]))
    json.dump(dict(backbone=args.backbone, folds=folds_info, flat=flat_all, time_s=time.time() - t0, **stats),
              open(HERE / f"res_{args.backbone}.json", "w"), indent=2)
    print(f"[exp205] {args.backbone} done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
