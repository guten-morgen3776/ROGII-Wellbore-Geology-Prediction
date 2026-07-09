"""
exp207 — 純GR WARP(6段, exp204)の上乗せ探索 Step2: EMA(重み指数移動平均)。

exp204 と完全同一枠組み(純GR15ch+typewell cross-attn+dTVT cumsum積分+同一recovered_fold+MPS、
6段 WARP_U2Net)を土台に、**EMA のみ追加**の clean A/B。狙い=長尺 cumsum drift による val 振動を
平滑化し安定した checkpoint を得る(writeup「WARP + multi-scale + EMA」でも併用)。

  ../exp008/.venv/bin/python train_ema.py --all-folds --epochs 40 --decay 0.999

各 step 後に shadow = decay·shadow + (1-decay)·param を更新。val/best/OOF は **EMA 重み**で評価。
比較対象: exp204 6段 raw = standalone 13.16 / PF corr0.411 / PF×arm −0.91。
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp204"))
import joblib
from warp_model import WARP_U2Net, warp_ds_loss  # noqa: 6段
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,  # noqa: reuse exp204
                        predict_well, DEVICE)

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"


class EMA:
    """重み指数移動平均。shadow を保持し、eval 時に model へ swap-in/out。"""
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                s.copy_(v)   # BN num_batches_tracked 等は非平均でコピー

    def swap_in(self, model):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def swap_out(self, model):
        model.load_state_dict(self._backup); self._backup = None


def train_fold(fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000); np.random.seed(49 + fold * 1000)
    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True),
                    batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                       use_typewell=not args.no_typewell).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    best = float("inf"); best_state = None; patience = 0
    best_raw = float("inf"); best_raw_state = None   # raw-best checkpoint も別途保持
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
            opt.step(); ema.update(model); ls += loss.item(); nb += 1
        sch.step()
        # raw val(参考)
        model.eval()
        vr_raw = pooled_rmse(va, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va})
        # EMA val(主指標)
        ema.swap_in(model); model.eval()
        vr = pooled_rmse(va, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va})
        ema.swap_out(model)
        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}; patience = 0
        else:
            patience += 1
        if ep == 0 or (ep + 1) % 3 == 0 or patience == 0:
            print(f"  [EMA] fold{fold} ep{ep+1:02d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} "
                  f"val_raw={vr_raw:.4f} bestEMA={best:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if patience >= args.patience:
            print(f"  [EMA] fold{fold} early stop ep{ep+1}"); break
    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, HERE / f"warp_ema_fold{fold}.pt")
    torch.save(best_raw_state, HERE / f"warp_raw_fold{fold}.pt")  # report 失敗時の保険
    oof_ema = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--decay", type=float, default=0.999)
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    print(f"[exp207 EMA decay={args.decay}] {len(wells)} wells | device={DEVICE} "
          f"| typewell={'OFF' if args.no_typewell else 'ON'} epochs={args.epochs} batch={args.batch} lmax={args.lmax}")
    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e = {}; oof_r = {}; info = {}
    t0 = time.time()
    for f in folds:
        oe, orw, best, best_raw, flat = train_fold(f, wells, args)
        oof_e.update(oe); oof_r.update(orw); info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[EMA fold{f}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} Δflat={best-flat:+.4f}", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, info=info), open(HERE / f"fold{args.fold}.json", "w"), indent=2)
        print(f"[exp207] fold{args.fold} done in {time.time()-t0:.0f}s"); return

    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    d = np.load(EXP201, allow_pickle=True)
    pf = d["base"] if list(d["wid"]) == wid_order else None
    pf_true = d["true"] if pf is not None else None

    def report(tag, oof):
        pred = np.concatenate([oof[w] for w in wid_order])
        cv = float(np.sqrt(np.mean((pred - true) ** 2)))
        rec = dict(cv=cv)
        line = f"[{tag}] standalone OOF = {cv:.4f}"
        if pf is not None:
            corr = float(np.corrcoef(pred - true, pf - pf_true)[0, 1])
            pf_pool = float(np.sqrt(np.mean((pf - pf_true) ** 2)))
            sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred - true) ** 2)))
                     for wb in np.arange(0.5, 1.001, 0.05)}
            bw = min(sweep, key=sweep.get)
            rec.update(corr=corr, blend_best_w=bw, blend_best=sweep[bw], blend_delta=sweep[bw] - pf_pool)
            line += f" | PF corr={corr:.4f} | PF×arm blend w_pf={bw}={sweep[bw]:.4f} (Δ={sweep[bw]-pf_pool:+.4f})"
        print(line, flush=True)
        np.savez_compressed(HERE / f"oof_{tag}.npz", wid=np.array(wid_order), pred=pred, true=true, n=n)
        return rec

    print(f"\n=== exp207 EMA(decay={args.decay}) 5-fold honest OOF | flat={flat_all:.4f} (15.9099 で整合) ===")
    out = dict(method=f"ema{args.decay}", flat=flat_all, info=info, time_s=time.time() - t0,
               ema=report("ema", oof_e), raw=report("raw", oof_r))
    json.dump(out, open(HERE / "res_ema.json", "w"), indent=2)
    print(f"[exp207] EMA done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
