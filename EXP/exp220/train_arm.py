"""
exp220 統一トレーナ(★early-stop バグ修正版)— armC(bilinear)/ armR(分布ヘッド)を同一 harness で full 5-fold。

修正: 旧 train_segn.py / train_segn_R.py は exp207 harness の **EMA-val 早停**を使い、EMA warmup 中に
val_ema が伸び悩む難fold(flat大 fold1/4)で ep16-17 早停→persistence に潰れ、armC standalone を
+1.23 偽悪化させた(検証WFが摘出)。本版は:
  (1) **early-stop を val_RAW(=deploy する checkpoint)にキー**(EMA lag を除去)
  (2) **grace period**(--min-epochs 前は patience を数えない)= warmup での誤爆を封じる
raw/EMA 両 OOF を exp034 canonical 順で保存。deploy/blend は raw(exp210)。

  ../exp008/.venv/bin/python train_arm.py --arm C --all-folds   # armC bilinear
  ../exp008/.venv/bin/python train_arm.py --arm R --all-folds   # armR 分布ヘッド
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
from train_warp import (compute_norm, collate, pooled_rmse, WARPDataset,  # noqa: E402
                        predict_well as warp_predict, DEVICE)
from train_probe import OffsetDataset, costmap_predict  # noqa: E402
from warp_segn_model import WARP_SEGN, segn_ds_loss  # noqa: E402
from warp_costmap_head import WARP_CostMap, soft_bin_ce_loss  # noqa: E402
from train_ema import EMA  # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"


def build(arm, in_ch, tw_T, args):
    """(dataset_cls, model, predict_fn) を arm 別に返す。"""
    if arm == "C":
        model = WARP_SEGN(in_ch=in_ch, tw_T=tw_T, use_bilinear=not args.no_bilinear, use_gate=args.gate)
        return WARPDataset, model, warp_predict
    model = WARP_CostMap(in_ch=in_ch, tw_T=tw_T, K=args.K, half_width=args.half_width)
    return OffsetDataset, model, costmap_predict


def step_loss(arm, model, feat, tw, tgt, mask, args):
    if arm == "C":
        d_fuse, d_sides = model(feat, tw)
        return segn_ds_loss(d_fuse, d_sides, tgt, mask)
    pred, logits = model(feat, tw)
    loss, _, _ = soft_bin_ce_loss(logits, tgt, mask, model.centers,
                                  sigma_bins=args.sigma_bins, pred=pred, aux_lambda=args.aux_lambda)
    return loss


def train_fold(arm, fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000); np.random.seed(49 + fold * 1000)
    ds_cls, model, predict = build(arm, tr[0]["features"].shape[1], tr[0]["tw_tokens"].shape[0], args)
    model = model.to(DEVICE)
    dl = DataLoader(ds_cls(tr, norm, L_max=args.lmax, train=True), batch_size=args.batch,
                    shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    best = float("inf"); best_state = None                 # EMA-best(参考OOF)
    best_raw = float("inf"); best_raw_state = None; patience = 0  # ★deploy=raw, early-stop も raw
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); ls = 0.0; nb = 0
        for feat, tw, tgt, mask in dl:
            feat = feat.transpose(1, 2).to(DEVICE); tw = tw.to(DEVICE)
            tgt = tgt.to(DEVICE); mask = mask.to(DEVICE)
            opt.zero_grad()
            loss = step_loss(arm, model, feat, tw, tgt, mask, args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model); ls += loss.item(); nb += 1
        sch.step(); model.eval()
        vr_raw = pooled_rmse(va, {w["wid"]: predict(model, w, norm, DEVICE) for w in va})
        ema.swap_in(model); model.eval()
        vr = pooled_rmse(va, {w["wid"]: predict(model, w, norm, DEVICE) for w in va})
        ema.swap_out(model)
        # ★ early-stop = raw-val + grace period(warmup中は patience を数えない)
        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        elif ep + 1 > args.min_epochs:
            patience += 1
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
        if ep == 0 or (ep + 1) % 5 == 0 or patience == 0:
            print(f"  [arm{arm}] fold{fold} ep{ep+1:03d} loss={ls/max(nb,1):.3f} val_raw={vr_raw:.4f} "
                  f"val_ema={vr:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} pat={patience} ({time.time()-t0:.0f}s)", flush=True)
        if ep + 1 > args.min_epochs and patience >= args.patience:
            print(f"  [arm{arm}] fold{fold} early stop ep{ep+1} (grace={args.min_epochs})"); break
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: predict(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_state); model.eval()
    oof_ema = {w["wid"]: predict(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C", "R"], required=True)
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-bilinear", action="store_true")   # armC 対照
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--K", type=int, default=161)
    ap.add_argument("--half-width", type=float, default=80.0)
    ap.add_argument("--sigma-bins", type=float, default=1.5)
    ap.add_argument("--aux-lambda", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--min-epochs", type=int, default=35)   # ★grace period(warmup 保護)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--decay", type=float, default=0.999)
    args = ap.parse_args()

    outname = {"C": ("segn_bilinear_fix" if not args.no_bilinear else "segn_control_fix"), "R": "segn_armR_fix"}[args.arm]
    OUTDIR = HERE / outname; OUTDIR.mkdir(exist_ok=True)
    wells = joblib.load(CACHE)
    print(f"[exp220 train_arm {args.arm}] {len(wells)} wells | {DEVICE} | epochs={args.epochs} "
          f"grace={args.min_epochs} patience={args.patience}(raw-keyed) → {outname}/")
    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e, oof_r, info = {}, {}, {}
    t0 = time.time()
    for f in folds:
        oe, orw, best, best_raw, flat = train_fold(args.arm, f, wells, args)
        oof_e.update(oe); oof_r.update(orw); info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[arm{args.arm} fold{f}] bestRAW={best_raw:.4f} bestEMA={best:.4f} flat={flat:.4f} Δflat={best_raw-flat:+.4f}", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, info=info), open(OUTDIR / f"fold{args.fold}.json", "w"), indent=2); return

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

    print(f"\n=== exp220 arm{args.arm} 5-fold honest OOF | flat={flat_all:.4f} (15.9099 で整合) ===")
    out = dict(arm=args.arm, flat=flat_all, info=info, time_s=time.time() - t0,
               ema=report("ema", oof_e), raw=report("raw", oof_r))
    json.dump(out, open(OUTDIR / f"res_arm{args.arm}.json", "w"), indent=2)
    print(f"[exp220 arm{args.arm}] done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
