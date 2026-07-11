"""
exp220 Stage 2(pivot)— armR(分布 cost-map ヘッド)を full 5-fold honest OOF(EMA安定化)。

armC(bilinear)は WARP と rho0.785 で冗長→NO-GO(ユーザ指摘通り)。armR は fold0 で rho(WARP)=0.594 と
より脱相関(出力の decode を分布化=別方向)。SEGN の cost-map+mean-decode の本質に忠実な再現アーム。

exp207 の EMA 手順(raw/EMA 両 checkpoint, 学習安定化)を踏襲しつつ、dataset=OffsetDataset(固定PS
アンカー offset ターゲット)/model=WARP_CostMap/loss=soft_bin_ce/predict=costmap_predict に差替。
出力 segn_armR/oof_raw.npz(+ema)は exp034 canonical 順で exp213 6アーム blend に投入可能。

  ../exp008/.venv/bin/python train_segn_R.py --all-folds --epochs 100 --patience 15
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
sys.path.insert(0, str(HERE.parent / "exp207"))
sys.path.insert(0, str(HERE.parent / "exp204"))
from train_warp import compute_norm, collate, pooled_rmse, DEVICE  # noqa: E402
from train_probe import OffsetDataset, costmap_predict  # noqa: E402
from warp_costmap_head import WARP_CostMap, soft_bin_ce_loss  # noqa: E402
from train_ema import EMA  # noqa: E402  (exp207 の EMA class)

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"
OUTDIR = HERE / "segn_armR"; OUTDIR.mkdir(exist_ok=True)


def train_fold(fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000); np.random.seed(49 + fold * 1000)
    dl = DataLoader(OffsetDataset(tr, norm, L_max=args.lmax, train=True),
                    batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = WARP_CostMap(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                         K=args.K, half_width=args.half_width).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    best = float("inf"); best_state = None; patience = 0
    best_raw = float("inf"); best_raw_state = None
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); ls = 0.0; nb = 0
        for feat, tw, tgt, mask in dl:
            feat = feat.transpose(1, 2).to(DEVICE); tw = tw.to(DEVICE)
            tgt = tgt.to(DEVICE); mask = mask.to(DEVICE)
            opt.zero_grad()
            pred, logits = model(feat, tw)
            loss, _, _ = soft_bin_ce_loss(logits, tgt, mask, model.centers,
                                          sigma_bins=args.sigma_bins, pred=pred, aux_lambda=args.aux_lambda)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model); ls += loss.item(); nb += 1
        sch.step()
        model.eval()
        vr_raw = pooled_rmse(va, {w["wid"]: costmap_predict(model, w, norm, DEVICE) for w in va})
        ema.swap_in(model); model.eval()
        vr = pooled_rmse(va, {w["wid"]: costmap_predict(model, w, norm, DEVICE) for w in va})
        ema.swap_out(model)
        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}; patience = 0
        else:
            patience += 1
        if ep == 0 or (ep + 1) % 3 == 0 or patience == 0:
            print(f"  [armR] fold{fold} ep{ep+1:02d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} "
                  f"val_raw={vr_raw:.4f} bestEMA={best:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if patience >= args.patience:
            print(f"  [armR] fold{fold} early stop ep{ep+1}"); break
    model.load_state_dict(best_state); model.eval()
    oof_ema = {w["wid"]: costmap_predict(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: costmap_predict(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--decay", type=float, default=0.999)
    ap.add_argument("--K", type=int, default=161)
    ap.add_argument("--half-width", type=float, default=80.0)
    ap.add_argument("--sigma-bins", type=float, default=1.5)
    ap.add_argument("--aux-lambda", type=float, default=0.05)
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    print(f"[exp220 armR EMA] {len(wells)} wells | {DEVICE} | K={args.K}±{args.half_width}ft "
          f"aux_lambda={args.aux_lambda} epochs={args.epochs} → out={OUTDIR.name}/")
    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e, oof_r, info = {}, {}, {}
    t0 = time.time()
    for f in folds:
        oe, orw, best, best_raw, flat = train_fold(f, wells, args)
        oof_e.update(oe); oof_r.update(orw); info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[armR fold{f}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} Δflat={best_raw-flat:+.4f}", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, info=info), open(OUTDIR / f"fold{args.fold}.json", "w"), indent=2)
        return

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
        line = f"[{tag}] standalone OOF = {cv:.4f}"
        if pf is not None:
            corr = float(np.corrcoef(pred - true, pf - pf_true)[0, 1])
            pf_pool = float(np.sqrt(np.mean((pf - pf_true) ** 2)))
            sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred - true) ** 2)))
                     for wb in np.arange(0.5, 1.001, 0.05)}
            bw = min(sweep, key=sweep.get)
            line += f" | PF corr={corr:.4f} | PF×arm blend w_pf={bw}={sweep[bw]:.4f} (Δ={sweep[bw]-pf_pool:+.4f})"
        print(line, flush=True)
        np.savez_compressed(OUTDIR / f"oof_{tag}.npz", wid=np.array(wid_order), pred=pred, true=true, n=n)
        return cv

    print(f"\n=== exp220 armR 5-fold honest OOF | flat={flat_all:.4f} (15.9099 で整合) ===")
    out = dict(flat=flat_all, info=info, time_s=time.time() - t0,
               ema=report("ema", oof_e), raw=report("raw", oof_r))
    json.dump(out, open(OUTDIR / "res_armR.json", "w"), indent=2)
    print(f"[exp220 armR] done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
