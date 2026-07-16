"""
exp241 C1: capacity を変えた WARP を honest 再学習し「表現力で精度が伸びるか」を直接測る。
exp204/train_warp の枠組み(best-val checkpoint, 100ep相当)を忠実に流用し、model だけ CapacityWARP に差替。
width(mid_ch/out_ch)・attention(ctx_ch/attn_d)・epochs・weight_decay を CLI で振れる。

  python train_capacity.py --tag base   --mid-ch 16 --out-ch 64 --ctx-ch 8  --attn-d 64  --folds 0
  python train_capacity.py --tag w2     --mid-ch 32 --out-ch 128 --ctx-ch 16 --attn-d 128 --folds 0
★単一fold の絶対比較は罠(exp145)。C1 は方向のみ、有望なら --folds 0,1,2,3,4 で 5-fold honest。
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp204"))
import joblib
from warp_model import TypewellCrossAttn, warp_ds_loss  # noqa: E402
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse, predict_well, DEVICE)  # noqa: E402
sys.path.insert(0, str(HERE.parent / "exp140" / "src"))
from model import SCA_U2Net_Reg, UNetRegConfig  # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"


class CapacityWARP(nn.Module):
    """WARP_U2Net と同一構造で mid_ch/out_ch/ctx_ch/attn_d/heads を可変にしたもの。persistence 初期化も同一。"""
    def __init__(self, in_ch, tw_T, ctx_ch=8, mid_ch=16, out_ch=64, attn_d=64, heads=4, use_typewell=True):
        super().__init__()
        self.use_typewell = use_typewell
        self.xattn = TypewellCrossAttn(in_ch, tw_in=2, d=attn_d, ctx_ch=ctx_ch, heads=heads) if use_typewell else None
        u_in = in_ch + (ctx_ch if use_typewell else 0)
        self.unet = SCA_U2Net_Reg(UNetRegConfig(in_ch=u_in, mid_ch=mid_ch, out_ch=out_ch))
        nn.init.zeros_(self.unet.outconv.bias); nn.init.normal_(self.unet.outconv.weight, std=1e-4)
        for s in (self.unet.side1, self.unet.side2, self.unet.side3,
                  self.unet.side4, self.unet.side5, self.unet.side6):
            nn.init.zeros_(s.bias); nn.init.normal_(s.weight, std=1e-4)

    def forward(self, feat_bcl, tw_tokens):
        if self.use_typewell:
            ctx = self.xattn(feat_bcl, tw_tokens)
            x = torch.cat([feat_bcl, ctx], dim=1)
        else:
            x = feat_bcl
        inc_fuse, inc_sides = self.unet(x)
        d_fuse = torch.cumsum(inc_fuse, dim=1)
        d_sides = [torch.cumsum(s, dim=1) for s in inc_sides]
        return d_fuse, d_sides


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def train_fold(fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000 + args.seed); np.random.seed(49 + fold * 1000 + args.seed)
    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True), batch_size=args.batch,
                    shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = CapacityWARP(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                         ctx_ch=args.ctx_ch, mid_ch=args.mid_ch, out_ch=args.out_ch,
                         attn_d=args.attn_d, heads=args.heads).to(DEVICE)
    npar = n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    best = float("inf"); best_state = None; patience = 0; best_train = float("inf")
    for ep in range(args.epochs):
        model.train(); ls = 0.0; nb = 0
        for feat, tw, tgt, mask in dl:
            feat = feat.transpose(1, 2).to(DEVICE); tw = tw.to(DEVICE); tgt = tgt.to(DEVICE); mask = mask.to(DEVICE)
            opt.zero_grad(); d_fuse, d_sides = model(feat, tw)
            loss = warp_ds_loss(d_fuse, d_sides, tgt, mask); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); ls += loss.item(); nb += 1
        sch.step(); model.eval()
        vr = pooled_rmse(va, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va})
        if vr < best:
            best = vr; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; patience = 0
        else:
            patience += 1
        if ep == 0 or (ep + 1) % 10 == 0 or patience == 0:
            print(f"    [{args.tag}] fold{fold} ep{ep+1:03d} loss={ls/max(nb,1):.4f} val={vr:.4f} best={best:.4f} flat={flat:.4f}", flush=True)
        if patience >= args.patience:
            print(f"    [{args.tag}] fold{fold} early stop ep{ep+1}"); break
    # best checkpoint の train(in-sample)RMSE も測る(train/val gap)
    model.load_state_dict(best_state); model.eval()
    tr_sample = tr if len(tr) <= 250 else [tr[i] for i in range(0, len(tr), max(1, len(tr)//250))]
    train_rmse = pooled_rmse(tr_sample, {w["wid"]: predict_well(model, w, norm, DEVICE) for w in tr_sample})
    return dict(fold=fold, best_val=best, flat=flat, train_rmse=train_rmse, n_params=npar)


def overfit_run(wells, args):
    """★代表容量テスト(安価): 小さな N 井だけを val 無しで過学習し、達成可能な最小 train RMSE を測る。
    1× が小 N を shape≈0 まで暗記できれば『full の頭打ちは label-noise(nugget)であって capacity ではない』、
    暗記できず 2× でできれば『capacity 律速』。→ representational capacity の直接判定。"""
    idx = list(range(min(args.overfit, len(wells))))
    sub = [wells[i] for i in idx]
    norm = compute_norm(sub)
    torch.manual_seed(49 + args.seed); np.random.seed(49 + args.seed)
    dl = DataLoader(WARPDataset(sub, norm, L_max=args.lmax, train=True), batch_size=min(args.batch, len(sub)),
                    shuffle=True, drop_last=False, collate_fn=collate, num_workers=0)
    model = CapacityWARP(in_ch=sub[0]["features"].shape[1], tw_T=sub[0]["tw_tokens"].shape[0],
                         ctx_ch=args.ctx_ch, mid_ch=args.mid_ch, out_ch=args.out_ch,
                         attn_d=args.attn_d, heads=args.heads).to(DEVICE)
    npar = n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)  # 過学習させたいので wd=0
    traj = []
    for ep in range(args.epochs):
        model.train()
        for feat, tw, tgt, mask in dl:
            feat = feat.transpose(1, 2).to(DEVICE); tw = tw.to(DEVICE); tgt = tgt.to(DEVICE); mask = mask.to(DEVICE)
            opt.zero_grad(); d_fuse, d_sides = model(feat, tw)
            loss = warp_ds_loss(d_fuse, d_sides, tgt, mask); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if ep == 0 or (ep + 1) % 25 == 0:
            model.eval()
            pr = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in sub}
            e = np.concatenate([pr[w["wid"]] - w["target_tvt"] for w in sub])
            offs = np.concatenate([np.full(w["n_eval"], np.mean(pr[w["wid"]] - w["target_tvt"])) for w in sub])
            tr_total = float(np.sqrt(np.mean(e ** 2)))
            tr_shape = float(np.sqrt(np.mean((e - offs) ** 2)))
            traj.append(dict(ep=ep + 1, train_total=tr_total, train_shape=tr_shape))
            print(f"    [{args.tag} overfit N={len(sub)}] ep{ep+1:03d} train_total={tr_total:.4f} train_shape={tr_shape:.4f}", flush=True)
    out = dict(tag=args.tag, mode="overfit", n_wells=len(sub), config=vars(args), n_params=npar, traj=traj,
               final_train_total=traj[-1]["train_total"], final_train_shape=traj[-1]["train_shape"])
    json.dump(out, open(HERE / f"overfit_{args.tag}.json", "w"), indent=2)
    print(f"[exp241 overfit {args.tag}] N={len(sub)} params={npar:,} final train_total={traj[-1]['train_total']:.4f} "
          f"train_shape={traj[-1]['train_shape']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--folds", default="0")  # "0" or "0,1,2,3,4"
    ap.add_argument("--overfit", type=int, default=0)  # >0: 代表容量テスト(N井を過学習)
    ap.add_argument("--mid-ch", type=int, default=16); ap.add_argument("--out-ch", type=int, default=64)
    ap.add_argument("--ctx-ch", type=int, default=8); ap.add_argument("--attn-d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    wells = joblib.load(CACHE)
    if args.overfit > 0:
        print(f"[exp241 overfit {args.tag}] mid={args.mid_ch} out={args.out_ch} ctx={args.ctx_ch} attn_d={args.attn_d} "
              f"N={args.overfit} ep={args.epochs} device={DEVICE}", flush=True)
        overfit_run(wells, args); return
    folds = [int(x) for x in args.folds.split(",")]
    t0 = time.time()
    print(f"[exp241 C1 {args.tag}] mid={args.mid_ch} out={args.out_ch} ctx={args.ctx_ch} attn_d={args.attn_d} "
          f"ep={args.epochs} wd={args.wd} folds={folds} device={DEVICE}", flush=True)
    res = [train_fold(f, wells, args) for f in folds]
    npar = res[0]["n_params"]
    if len(folds) == 1:
        r = res[0]
        out = dict(tag=args.tag, config=vars(args), n_params=npar, fold=folds[0],
                   val=r["best_val"], train=r["train_rmse"], flat=r["flat"], time_s=time.time()-t0)
        print(f"[exp241 C1 {args.tag}] fold{folds[0]} val={r['best_val']:.4f} train={r['train_rmse']:.4f} "
              f"params={npar:,} ({time.time()-t0:.0f}s)", flush=True)
    else:
        # 5-fold: per-fold best-val を報告(方向確認用)。厳密 pooled honest CV が要る時は exp207 harness を使う。
        vals = [r["best_val"] for r in res]
        out = dict(tag=args.tag, config=vars(args), n_params=npar, folds=folds,
                   per_fold_val=vals, mean_val=float(np.mean(vals)), time_s=time.time()-t0)
        print(f"[exp241 C1 {args.tag}] 5fold per-fold val={['%.4f'%v for v in vals]} mean={np.mean(vals):.4f} params={npar:,}", flush=True)
    json.dump(out, open(HERE / f"cap_{args.tag}.json", "w"), indent=2)
    print(f"[exp241 C1 {args.tag}] saved cap_{args.tag}.json", flush=True)


if __name__ == "__main__":
    main()
