"""exp260 学習: 2層 biGRU を 5-fold(exp140 recovered_fold)で回して OOF を出す。

★prefix-cut サンプルは **train 側にしか入らない**。検証は必ず元の隠れゾーンのみ
  (writeup: "validation uses only the original hidden zones")。
★主指標は **終盤20epochの平均**。best-over-epochs は振動の大きいアームを不当に
  良く見せる選択バイアス(memory: best-over-epochs-is-selection-bias)。epoch間sdも出す。

使い方 (EXP/exp008/.venv/bin/python):
  python train_5fold.py --probe            # 2epoch×両device で速度計測のみ
  python train_5fold.py --folds 0          # fold0 だけ(脱相関の早期判定用)
  python train_5fold.py                    # 5fold フル
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common260 as C  # noqa: E402
from gru_model import GRUArm, masked_loss  # noqa: E402


def pick_device(name):
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    return torch.device(name)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone().float()

    def state(self, model):
        return {k: self.shadow[k].to(v.dtype) for k, v in model.state_dict().items()}


class SeqDS(Dataset):
    def __init__(self, wells, norm, lmax, train=True):
        self.w = wells
        self.norm = norm
        self.lmax = lmax
        self.train = train

    def __len__(self):
        return len(self.w)

    def __getitem__(self, i):
        w = self.w[i]
        f = (w["features"] - self.norm["mean"]) / self.norm["std"]
        t = w["target4"]
        L = len(t)
        if self.train and L > self.lmax:
            s = np.random.randint(0, L - self.lmax + 1)
            e = s + self.lmax
            # 窓が先頭でない場合はアンカーを窓直前の真値に付け替える(exp204 と同じ扱い)。
            # s==0 のときは target4 が既に last_tvt 相対なのでアンカーは 0。
            anchor = 0.0 if s == 0 else float(t[s - 1])
            t = t[s:e] - anchor
            f = f[s:e]
        return torch.from_numpy(np.ascontiguousarray(f, np.float32)), torch.from_numpy(np.ascontiguousarray(t, np.float32))


def collate(batch):
    Ls = [b[0].shape[0] for b in batch]
    Lm = max(Ls)
    Ch = batch[0][0].shape[1]
    B = len(batch)
    f = torch.zeros(B, Lm, Ch)
    t = torch.zeros(B, Lm)
    m = torch.zeros(B, Lm)
    for j, (fi, ti) in enumerate(batch):
        L = fi.shape[0]
        f[j, :L] = fi
        t[j, :L] = ti
        m[j, :L] = 1.0
    return f, t, m


def compute_norm(wells):
    F = np.concatenate([w["features"] for w in wells], 0)
    return dict(mean=F.mean(0).astype(np.float32),
                std=np.maximum(F.std(0), 1e-6).astype(np.float32))


@torch.no_grad()
def predict_wells(model, wells, norm, device):
    """4ft 予測 → 1ft へ補間 → 絶対 TVT。"""
    model.eval()
    out = {}
    for w in wells:
        f = (w["features"] - norm["mean"]) / norm["std"]
        x = torch.from_numpy(np.ascontiguousarray(f, np.float32)).unsqueeze(0).to(device)
        d4 = model(x)[0].float().cpu().numpy()
        d1 = C.upsample_to_1ft(d4, w["n_eval"])
        out[w["wid"]] = (d1 + w["last_tvt"]).astype(np.float32)
    return out


def train_fold(fold, orig, cut, args, device):
    tr = [w for w in orig if w["fold"] != fold]
    va = [w for w in orig if w["fold"] == fold]
    aug = [w for w in cut if w["fold"] != fold] if args.aug else []
    tr_all = tr + aug
    norm = compute_norm(tr_all)
    torch.manual_seed(args.seed + fold * 1000)
    np.random.seed(args.seed + fold * 1000)

    dl = DataLoader(SeqDS(tr_all, norm, args.lmax, True), batch_size=args.batch, shuffle=True,
                    drop_last=True, collate_fn=collate, num_workers=0)
    model = GRUArm(orig[0]["features"].shape[1], hidden=args.hidden,
                   layers=args.layers, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.ema_decay)

    flat = C.pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    print(f"[fold{fold}] train={len(tr)}+aug{len(aug)} val={len(va)} flat={flat:.4f} dev={device}")

    hist = []
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        tot = 0.0
        nb = 0
        for f, t, m in dl:
            f, t, m = f.to(device), t.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(model(f), t, m, args.loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            tot += float(loss.detach())
            nb += 1
        sch.step()
        raw = C.pooled_rmse(va, predict_wells(model, va, norm, device))
        bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.state(model))
        emv = C.pooled_rmse(va, predict_wells(model, va, norm, device))
        model.load_state_dict(bak)
        hist.append(dict(ep=ep, loss=tot / max(nb, 1), raw=raw, ema=emv, sec=time.time() - t0))
        print(f"  ep{ep+1:03d} loss={tot/max(nb,1):.3f} raw={raw:.4f} ema={emv:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if args.probe and ep + 1 >= args.probe:
            return dict(hist=hist, flat=flat, probe=True), None, None

    # 主指標 = 終盤 tail epoch の平均(best-over-epochs を避ける)
    tail = hist[-args.tail:]
    res = dict(fold=fold, flat=flat,
               raw_tail=float(np.mean([h["raw"] for h in tail])),
               raw_sd=float(np.std([h["raw"] for h in tail])),
               ema_tail=float(np.mean([h["ema"] for h in tail])),
               ema_sd=float(np.std([h["ema"] for h in tail])),
               raw_last=hist[-1]["raw"], ema_last=hist[-1]["ema"],
               n_train=len(tr), n_aug=len(aug), n_val=len(va), hist=hist)
    model.load_state_dict(ema.state(model))
    preds = predict_wells(model, va, norm, device)
    return res, preds, dict(model=model.state_dict(), norm=norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=1536)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--loss", default="mse", choices=["mse", "huber"])
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--tail", type=int, default=20)
    ap.add_argument("--folds", default="all")
    ap.add_argument("--aug", type=int, default=1, help="1=prefix-cut を train に足す")
    ap.add_argument("--probe", type=int, default=0, help=">0 なら N epoch で打ち切る速度計測")
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()

    import joblib
    device = pick_device(args.device)
    orig = joblib.load(os.path.join(HERE, "feats_orig.pkl"))
    cut = joblib.load(os.path.join(HERE, "feats_cut.pkl")) if args.aug else []
    print(f"[data] orig={len(orig)} cut={len(cut)} C={orig[0]['features'].shape[1]}")
    C.assert_flat_anchor(orig)

    folds = list(range(5)) if args.folds == "all" else [int(x) for x in args.folds.split(",")]
    all_res = []
    oof = {}
    for f in folds:
        res, preds, ckpt = train_fold(f, orig, cut, args, device)
        all_res.append(res)
        if preds is not None:
            oof.update(preds)
            torch.save(ckpt, os.path.join(HERE, f"gru_{args.tag}_fold{f}.pt"))
    if args.probe:
        print(json.dumps(all_res, indent=2)[:2000])
        return

    with open(os.path.join(HERE, f"res_{args.tag}.json"), "w") as fh:
        json.dump(dict(args=vars(args), folds=all_res), fh, indent=1)

    if len(folds) == 5:
        wells = [w for w in orig if w["wid"] in oof]
        pooled = C.pooled_rmse(wells, oof)
        print(f"\n=== exp260 {args.tag}: pooled OOF RMSE = {pooled:.4f} "
              f"(fold tail mean {np.mean([r['ema_tail'] for r in all_res]):.4f}) ===")
        np.savez_compressed(os.path.join(HERE, f"oof_{args.tag}.npz"),
                            **{w: oof[w] for w in oof})
        print(f"wrote oof_{args.tag}.npz ({len(oof)} wells)")
    else:
        np.savez_compressed(os.path.join(HERE, f"oof_{args.tag}_folds{args.folds}.npz"),
                            **{w: oof[w] for w in oof})
        print(f"\n[partial] folds={folds} "
              f"ema_tail={np.mean([r['ema_tail'] for r in all_res]):.4f}")


if __name__ == "__main__":
    main()
