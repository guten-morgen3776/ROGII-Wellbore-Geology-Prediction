"""
exp251 — WARP 機構別 ablation の fold0 100ep 比較(ざっくり比較用、honest CV ではない)。

exp204 の訓練枠(特徴 cache / recovered_fold / 正規化 / crop / AdamW+cosine / deep-supervision /
persistence 初期化 / seed 49 / MPS)を**そのまま流用**し、モデルだけ AblationWARP に差し替える
clean A/B。判定は fold0 val の pooled TVT RMSE。

  ../exp008/.venv/bin/python train_ablation.py --arm base
  ../exp008/.venv/bin/python train_ablation.py --all-arms          # 6アーム逐次(~4h)

★注意(README にも記載): fold0 単一・1seed の比較なので順位は目安。exp145 の「単一fold比較の罠」に
留意し、決定的な採否には使わない(機構の寄与の当たりを付けるのが目的)。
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
from ablation_model import AblationWARP, ARMS                              # noqa: E402
from warp_model import warp_ds_loss                                        # noqa: E402
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,   # noqa: E402
                        predict_well, DEVICE)

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
FOLD = 0


def train_arm(arm, wells, args):
    kw = ARMS[arm]
    tr = [w for w in wells if w["fold"] != FOLD]
    va = [w for w in wells if w["fold"] == FOLD]
    norm = compute_norm(tr)
    # exp204/207 と同一 seed(fold0 → 49)
    torch.manual_seed(49 + FOLD * 1000); np.random.seed(49 + FOLD * 1000)

    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True), batch_size=args.batch,
                    shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = AblationWARP(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                         **kw).to(DEVICE)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    print(f"\n=== [exp251] arm={arm} {kw} | params={npar:,} | fold{FOLD} "
          f"(train={len(tr)} val={len(va)}) | flat={flat:.4f} | {args.epochs}ep on {DEVICE} ===", flush=True)

    best = float("inf"); best_ep = -1; curve = []
    t_arm = time.time()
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
        curve.append(vr)
        if vr < best:
            best = vr; best_ep = ep + 1
            torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                       HERE / f"warp_{arm}_fold0.pt")
        if ep == 0 or (ep + 1) % 10 == 0 or ep == args.epochs - 1:
            print(f"  [{arm}] ep{ep+1:03d} loss={ls/max(nb,1):.3f} val={vr:.4f} "
                  f"best={best:.4f}@ep{best_ep} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)

    rec = dict(arm=arm, kwargs=kw, params=npar, best=best, best_ep=best_ep,
               last=curve[-1], last10=float(np.mean(curve[-10:])), flat=flat,
               curve=curve, time_s=time.time() - t_arm)
    json.dump(rec, open(HERE / f"res_{arm}.json", "w"), indent=2)
    print(f"[{arm}] best={best:.4f}@ep{best_ep} last={curve[-1]:.4f} "
          f"last10avg={rec['last10']:.4f} Δflat={best-flat:+.4f} ({rec['time_s']/60:.0f}min)", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="base", choices=list(ARMS))
    ap.add_argument("--all-arms", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    # 集計健全性: 全773井の flat persistence が exp001 の 15.9099 と一致するか
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    print(f"[exp251] {len(wells)} wells | flat(all)={flat_all:.4f} (15.9099 で整合) | device={DEVICE}")

    arms = list(ARMS) if args.all_arms else [args.arm]
    t0 = time.time(); recs = {}
    for a in arms:
        recs[a] = train_arm(a, wells, args)
        json.dump(recs, open(HERE / "res_all.json", "w"), indent=2)

    if len(arms) > 1:
        b = recs.get("base", {}).get("best")
        print(f"\n=== exp251 fold0 {args.epochs}ep ablation サマリ ===")
        print(f"{'arm':10s} {'params':>9s} {'best':>8s} {'Δbase':>8s} {'last10':>8s} {'ep':>4s}")
        for a in arms:
            r = recs[a]
            d = f"{r['best']-b:+.4f}" if b is not None else "  n/a"
            print(f"{a:10s} {r['params']:>9,} {r['best']:>8.4f} {d:>8s} {r['last10']:>8.4f} {r['best_ep']:>4d}")
    print(f"\n[exp251] done in {(time.time()-t0)/60:.0f}min")


if __name__ == "__main__":
    main()
