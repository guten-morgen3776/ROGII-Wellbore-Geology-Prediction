"""
exp274 — GRNoise 転移拡張を WARP に移植した学習(raw + EMA を同時出力)。

土台は exp207(純GR WARP 6段, exp204 と同一枠組み, MPS, 100ep 収束土台)。
違いは学習 DataLoader のみ: WARPDataset → **WARPAugDataset**(GRNoise 拡張, aug_dataset.py)。
1 epoch = (1+n_synth)×N サンプル(N_SYNTH=4 なら 5倍)。検証/OOF は **本物特徴のみ**(predict_well,
拡張なし)。

raw WARP は損失が不安定なので EMA 版も同時に測る(exp207 と同じ dual-checkpoint):
各 step 後 shadow = decay·shadow + (1−decay)·param。best 選択 = raw val の min(楽観) と
EMA val の min(平滑・頑健)を別々に保持し、両方の honest OOF を出力。

  ../exp008/.venv/bin/python train_aug.py --all-folds --epochs 100 --n-synth 4 --donor random --seed 0

A/B 相手 = exp207(拡張なし): raw 11.3089 / EMA 11.4567(honest OOF, 100ep)。
★分散フロア(fold 間 sd≈1.57)を越えるには multi-seed(--seed 0/1/2)で測ること。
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
from warp_model import WARP_U2Net, warp_ds_loss  # noqa: 6段
from train_warp import (compute_norm, collate, pooled_rmse, predict_well, DEVICE)  # reuse exp204
from aug_dataset import WARPAugDataset

CACHE = HERE / "gr_features_aug_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"


class EMA:
    """重み指数移動平均(exp207 と同一)。shadow を保持し eval 時に swap-in/out。"""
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
                s.copy_(v)

    def swap_in(self, model):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def swap_out(self, model):
        model.load_state_dict(self._backup); self._backup = None


def train_fold(fold, wells, args, tag):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    base_seed = 49 + fold * 1000 + args.seed * 7
    torch.manual_seed(base_seed); np.random.seed(base_seed)

    ds = WARPAugDataset(tr, norm, L_max=args.lmax, train=True,
                        n_synth=args.n_synth, donor=args.donor, knn_k=args.knn_k,
                        seed=base_seed + 123)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                    collate_fn=collate, num_workers=0)
    model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                       use_typewell=not args.no_typewell).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    best = float("inf"); best_state = None; patience = 0
    best_raw = float("inf"); best_raw_state = None
    n_synth_batches = len(dl)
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
        model.eval()
        vr_raw = pooled_rmse(va, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va})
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
            print(f"  [{tag}] fold{fold} ep{ep+1:02d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} "
                  f"val_raw={vr_raw:.4f} bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} "
                  f"nb={n_synth_batches} ({time.time()-t0:.0f}s)", flush=True)
        if patience >= args.patience:
            print(f"  [{tag}] fold{fold} early stop ep{ep+1}"); break
    torch.save(best_state, HERE / f"warp_ema_fold{fold}_{tag}.pt")
    torch.save(best_raw_state, HERE / f"warp_raw_fold{fold}_{tag}.pt")
    model.load_state_dict(best_state); model.eval()
    oof_ema = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=100)  # 収束土台=実質早停なし(exp207)
    ap.add_argument("--decay", type=float, default=0.999)
    ap.add_argument("--n-synth", type=int, default=4)
    ap.add_argument("--donor", type=str, default="random", choices=["random", "knn"])
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tag = f"ns{args.n_synth}_{args.donor}_s{args.seed}"
    wells = joblib.load(CACHE)
    print(f"[exp274 GRNoise-WARP tag={tag} decay={args.decay}] {len(wells)} wells | device={DEVICE} "
          f"| typewell={'OFF' if args.no_typewell else 'ON'} epochs={args.epochs} batch={args.batch} "
          f"lmax={args.lmax} n_synth={args.n_synth} donor={args.donor}")
    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e = {}; oof_r = {}; info = {}
    t0 = time.time()
    for f in folds:
        oe, orw, best, best_raw, flat = train_fold(f, wells, args, tag)
        oof_e.update(oe); oof_r.update(orw); info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[{tag} fold{f}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} "
              f"Δflat={best-flat:+.4f}", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, tag=tag, info=info),
                  open(HERE / f"fold{args.fold}_{tag}.json", "w"), indent=2)
        print(f"[exp274] fold{args.fold} done in {time.time()-t0:.0f}s"); return

    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    d = np.load(EXP201, allow_pickle=True)
    pf = d["base"] if list(d["wid"]) == wid_order else None
    pf_true = d["true"] if pf is not None else None

    def report(name, oof):
        pred = np.concatenate([oof[w] for w in wid_order])
        cv = float(np.sqrt(np.mean((pred - true) ** 2)))
        rec = dict(cv=cv)
        line = f"[{name}] standalone OOF = {cv:.4f}"
        if pf is not None:
            corr = float(np.corrcoef(pred - true, pf - pf_true)[0, 1])
            pf_pool = float(np.sqrt(np.mean((pf - pf_true) ** 2)))
            sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred - true) ** 2)))
                     for wb in np.arange(0.5, 1.001, 0.05)}
            bw = min(sweep, key=sweep.get)
            rec.update(corr=corr, blend_best_w=bw, blend_best=sweep[bw], blend_delta=sweep[bw] - pf_pool)
            line += f" | PF corr={corr:.4f} | PF×arm blend w_pf={bw}={sweep[bw]:.4f} (Δ={sweep[bw]-pf_pool:+.4f})"
        print(line, flush=True)
        np.savez_compressed(HERE / f"oof_{name}_{tag}.npz",
                            wid=np.array(wid_order), pred=pred, true=true, n=n)
        return rec

    print(f"\n=== exp274 GRNoise-WARP {tag} 5-fold honest OOF | flat={flat_all:.4f} (15.9099 で整合) ===")
    out = dict(method=f"grnoise_{tag}", decay=args.decay, n_synth=args.n_synth, donor=args.donor,
               seed=args.seed, epochs=args.epochs, flat=flat_all, info=info, time_s=time.time() - t0,
               ema=report("ema", oof_e), raw=report("raw", oof_r),
               baseline_exp207=dict(raw=11.3089, ema=11.4567))
    json.dump(out, open(HERE / f"res_{tag}.json", "w"), indent=2)
    print(f"[exp274] {tag} done in {time.time()-t0:.0f}s  (exp207 base: raw 11.3089 / ema 11.4567)")


if __name__ == "__main__":
    main()
