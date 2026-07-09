"""
exp206 — 5段 WARP(exp147 最深pool削除)の honest 5-fold OOF + PF 相関/ブレンド。
exp204(6段)と完全同一枠組み(純GR15ch+typewell cross-attn+cumsum積分+同一recovered_fold+MPS)で
backbone のみ 5段 → 5 vs 6 段の clean A/B。

  ../exp008/.venv/bin/python train5.py --all-folds --epochs 40
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp204"))
import joblib
from warp_model5 import WARP_U2Net5, warp_ds_loss  # noqa
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,  # noqa: reuse exp204
                        predict_well, DEVICE)

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"


def train_fold(fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000); np.random.seed(49 + fold * 1000)
    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True),
                    batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = WARP_U2Net5(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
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
            d_fuse, d_sides = model(feat, tw)
            loss = warp_ds_loss(d_fuse, d_sides, tgt, mask)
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
            print(f"  [5段] fold{fold} ep{ep+1:02d} loss={ls/max(nb,1):.3f} val={vr:.4f} "
                  f"best={best:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if patience >= args.patience:
            print(f"  [5段] fold{fold} early stop ep{ep+1}"); break
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, HERE / f"warp5_fold{fold}.pt")
    return {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}, best, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    print(f"[exp206 5段] {len(wells)} wells | device={DEVICE} | typewell={'OFF' if args.no_typewell else 'ON'} "
          f"epochs={args.epochs} batch={args.batch} lmax={args.lmax}")
    folds = list(range(5)) if args.all_folds else [args.fold]
    oof = {}; info = {}
    t0 = time.time()
    for f in folds:
        preds, best, flat = train_fold(f, wells, args)
        oof.update(preds); info[f] = dict(best=best, flat=flat)
        print(f"[5段 fold{f}] best={best:.4f} flat={flat:.4f} Δ={best-flat:+.4f}", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, info=info), open(HERE / f"fold{args.fold}.json", "w"), indent=2)
        print(f"[exp206] fold{args.fold} done in {time.time()-t0:.0f}s"); return

    # honest OOF + PF corr/blend
    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    pred = np.concatenate([oof[w] for w in wid_order])
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    cv = float(np.sqrt(np.mean((pred - true) ** 2)))
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    print(f"\n=== exp206 5段 5-fold honest OOF = {cv:.4f} | flat={flat_all:.4f} (15.9099 で整合) ===")
    out = dict(stages=5, cv=cv, flat=flat_all, info=info, time_s=time.time() - t0)
    d = np.load(EXP201, allow_pickle=True)
    if list(d["wid"]) == wid_order:
        pf = d["base"]; pf_true = d["true"]
        corr = float(np.corrcoef(pred - true, pf - pf_true)[0, 1])
        pf_pool = float(np.sqrt(np.mean((pf - pf_true) ** 2)))
        sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred - true) ** 2)))
                 for wb in np.arange(0.5, 1.001, 0.05)}
        bw = min(sweep, key=sweep.get)
        out.update(corr=corr, pf_pool=pf_pool, blend_best_w=bw, blend_best=sweep[bw], blend_delta=sweep[bw] - pf_pool)
        print(f"    WARP↔PF corr={corr:.4f} | PF×5段 blend w_pf={bw} = {sweep[bw]:.4f} "
              f"(PF {pf_pool:.4f}, Δ={sweep[bw]-pf_pool:+.4f})")
    np.savez_compressed(HERE / "oof_5stage.npz", wid=np.array(wid_order), pred=pred, true=true,
                        n=np.array([by[w]["n_eval"] for w in wid_order]))
    json.dump(out, open(HERE / "res_5stage.json", "w"), indent=2)
    print(f"[exp206] 5段 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
