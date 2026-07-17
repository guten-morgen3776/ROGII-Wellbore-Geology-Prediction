"""
exp251 追加 — `no_sam` の **5-fold honest OOF**(raw / EMA 両方)。

ユーザ依頼: 「no_sam については一応 5foldCV を見たい。raw だけでなく EMA をかけた方が損失曲線が
滑らかになるので実力の見極めには適している気がする」

★EMA の位置づけ: **性能を上げる手段ではなく「測定器」**。[[exp207-ema-nonlever-and-undertraining]] で
EMA 自体は非レバー(EMA OOF 11.4567 > raw 11.3089 = むしろ悪い)と確定済み。ここでは
「重み平均で val 曲線を平滑化 → best-over-epochs の選択バイアス([[best-over-epochs-is-selection-bias-on-noisy-curves]])
を減らし、-0.405 が本物か見極める」ために使う。

★対照(base)は **exp207 の 5-fold をそのまま流用**(再学習しない)。根拠 = 本スクリプトの base 経路は
exp207 train_ema.py と同一であり、exp251 で **fold0 best_raw=9.383370678… が exp207 の記録値と10桁一致**
することを確認済(bit-exact 再現)。
  base 5-fold: raw OOF = 11.3089 / EMA OOF = 11.4567 (exp207/res_ema.json)

  ../exp008/.venv/bin/python train_5fold_ema.py --arm no_sam        # 5-fold(~2.5h)
  ../exp008/.venv/bin/python train_5fold_ema.py --arm base --fold 0 # 再現性の再確認用

出力: res_5fold_<arm>.json(per-fold best/曲線/最終epoch)、oof_5fold_<arm>.npz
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
sys.path.insert(0, str(HERE.parent / "exp207"))
from ablation_model import AblationWARP, ARMS                              # noqa: E402
from warp_model import warp_ds_loss                                        # noqa: E402
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,   # noqa: E402
                        predict_well, DEVICE)
from train_ema import EMA                                                  # noqa: E402 (exp207 と同一実装)

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"
# exp207 res_ema.json(base 5-fold, 100ep, decay0.999)の記録値
BASE_REF = dict(raw=11.30889892578125, ema=11.456709861755371,
                fold_raw={0: 9.383370678485385, 1: 10.866821195972946, 2: 10.561577047172483,
                          3: 13.300607614282733, 4: 12.311379687826042},
                fold_ema={0: 9.593315061664013, 1: 11.388269779331909, 2: 10.233759613996487,
                          3: 13.405257000641962, 4: 12.788400875238784})


def train_fold(fold, wells, args):
    """exp207 train_ema.train_fold と同一手順(モデル生成のみ AblationWARP に差替)。"""
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    torch.manual_seed(49 + fold * 1000); np.random.seed(49 + fold * 1000)
    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True), batch_size=args.batch,
                    shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = AblationWARP(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                         **ARMS[args.arm]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})

    best = float("inf"); best_state = None
    best_raw = float("inf"); best_raw_state = None
    cur_ema, cur_raw = [], []
    t_f = time.time()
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
        cur_ema.append(vr); cur_raw.append(vr_raw)
        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
        if ep == 0 or (ep + 1) % 10 == 0 or ep == args.epochs - 1:
            print(f"  [{args.arm}] fold{fold} ep{ep+1:03d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} "
                  f"val_raw={vr_raw:.4f} bestEMA={best:.4f} bestRAW={best_raw:.4f} "
                  f"flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # --- OOF を4通りで取る(best選択の有無を分離) ---
    oof = {}
    model.load_state_dict(best_state); model.eval()
    oof["ema_best"] = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof["raw_best"] = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    # 最終epoch(=選択バイアス皆無)
    model.load_state_dict({k: v for k, v in ema.shadow.items()}); model.eval()
    oof["ema_final"] = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    torch.save(best_state, HERE / f"warp5_{args.arm}_ema_fold{fold}.pt")
    torch.save(best_raw_state, HERE / f"warp5_{args.arm}_raw_fold{fold}.pt")

    ref_r = BASE_REF["fold_raw"].get(fold); ref_e = BASE_REF["fold_ema"].get(fold)
    tag = ""
    if args.arm == "base" and ref_r is not None:
        tag = f" | exp207 base fold{fold}: raw={ref_r:.6f} ema={ref_e:.6f} " \
              f"(Δraw={best_raw-ref_r:+.6f} Δema={best-ref_e:+.6f})"
    print(f"[{args.arm} fold{fold}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} "
          f"({(time.time()-t_f)/60:.0f}min){tag}", flush=True)
    return oof, dict(best_ema=best, best_raw=best_raw, flat=flat,
                     curve_ema=cur_ema, curve_raw=cur_raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="no_sam", choices=list(ARMS))
    ap.add_argument("--fold", type=int, default=-1, help="-1 = 全fold")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=0.999)
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    print(f"[exp251 5fold] arm={args.arm} {ARMS[args.arm]} | {len(wells)} wells | "
          f"flat(all)={flat_all:.4f} (15.9099 で整合) | device={DEVICE} | "
          f"{args.epochs}ep decay={args.decay}", flush=True)

    folds = list(range(5)) if args.fold < 0 else [args.fold]
    oof = {k: {} for k in ("ema_best", "raw_best", "ema_final")}
    info = {}; t0 = time.time()
    for f in folds:
        o, rec = train_fold(f, wells, args)
        for k in oof:
            oof[k].update(o[k])
        info[f] = rec
        json.dump(dict(arm=args.arm, info=info), open(HERE / f"res_5fold_{args.arm}.json", "w"), indent=2)

    if len(folds) < 5:
        print(f"[exp251] fold{folds[0]} only, done in {(time.time()-t0)/60:.0f}min"); return

    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    d = np.load(EXP201, allow_pickle=True)
    pf = d["base"] if list(d["wid"]) == wid_order else None
    pf_true = d["true"] if pf is not None else None

    out = dict(arm=args.arm, kwargs=ARMS[args.arm], flat=flat_all, info=info,
               time_s=time.time() - t0, base_ref=BASE_REF)
    print(f"\n=== exp251 arm={args.arm} 5-fold honest OOF | flat={flat_all:.4f} (15.9099 で整合) ===")
    for k in ("raw_best", "ema_best", "ema_final"):
        pred = np.concatenate([oof[k][w] for w in wid_order])
        cv = float(np.sqrt(np.mean((pred - true) ** 2)))
        rec = dict(cv=cv)
        line = f"[{args.arm}/{k}] OOF = {cv:.4f}"
        ref = BASE_REF.get(k.replace("_best", "").replace("ema_final", "ema"))
        if k in ("raw_best", "ema_best"):
            ref = BASE_REF["raw"] if k == "raw_best" else BASE_REF["ema"]
            line += f"  (base {ref:.4f} → Δ={cv-ref:+.4f})"
            rec["delta_vs_base"] = cv - ref
        if pf is not None:
            corr = float(np.corrcoef(pred - true, pf - pf_true)[0, 1])
            pf_pool = float(np.sqrt(np.mean((pf - pf_true) ** 2)))
            sweep = {round(float(wb), 2): float(np.sqrt(np.mean((wb * pf + (1 - wb) * pred - true) ** 2)))
                     for wb in np.arange(0.5, 1.001, 0.05)}
            bw = min(sweep, key=sweep.get)
            rec.update(corr=corr, blend_best_w=bw, blend_best=sweep[bw], blend_delta=sweep[bw] - pf_pool)
            line += f" | PF corr={corr:.4f} | PF×arm w_pf={bw}={sweep[bw]:.4f} (Δ={sweep[bw]-pf_pool:+.4f})"
        print(line, flush=True)
        out[k] = rec
        np.savez_compressed(HERE / f"oof_5fold_{args.arm}_{k}.npz",
                            wid=np.array(wid_order), pred=pred, true=true, n=n)
    json.dump(out, open(HERE / f"res_5fold_{args.arm}.json", "w"), indent=2)
    print(f"\n[exp251] arm={args.arm} 5fold done in {(time.time()-t0)/60:.0f}min")


if __name__ == "__main__":
    main()
