"""
exp253 — GeomGate / GeomFiLM の 5-fold honest OOF(raw / EMA)。

特徴は **exp204 の base 15ch のまま**(exp252 の拡張特徴は使わない)。学習枠(fold/正規化/crop/
AdamW+cosine/DS損失/persistence初期化/seed49/MPS/100ep/EMA decay0.999)は exp207 train_ema.py と同一。
→ **差分はモデルの幾何 conditioning のみ** の clean A/B。

★base は再学習しない = exp207 の 5-fold を対照に流用(raw 11.3089 / EMA 11.4567)。
  根拠: [verify_geom.py](verify_geom.py) で base が exp204 と state_dict 一致 + exp207 の重みで出力
  bit 一致、かつ本スクリプトの base 再現ゲート(ep001 が exp207 と完全一致)。

## ★測定プロトコル(実行前に固定)

- 主指標 = **EMA(best) OOF**、副 = raw(best) OOF。井単位 対応ブートストラップ(B=4000)。
- **採用条件**: EMA の 95%CI が 0 を除外 **かつ** 5fold 中 4本以上が同符号。それ以外は WASH。
- 全ep の val 曲線を保存 → **収束解析**([[exp252]] の型)。中盤だけ勝って同じ床に着くなら
  「最適化の加速」であって情報利得ではない → 不採用。
- [[exp145]] 単一fold罠 / [[best-over-epochs-is-selection-bias-on-noisy-curves]] を踏まえ、
  fold0 だけの差や best 値だけでの判断はしない。

  ../exp008/.venv/bin/python train_5fold.py --arm base --fold 0 --epochs 1   # 再現ゲート
  ../exp008/.venv/bin/python train_5fold.py --all-arms                       # 3アーム(~5h)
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
from geom_model import GeomWARP, ARMS                                      # noqa: E402
from warp_model import warp_ds_loss                                        # noqa: E402
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,   # noqa: E402
                        predict_well, DEVICE)
from train_ema import EMA                                                  # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"
# Phase 1 は完了(gate_e1/film_e1/film_e6)。Phase 2 = ユーザ提案の gate_e6。
RUN_ARMS = ["gate_e6"]     # base は exp207 流用

BASE_REF = dict(raw=11.30889892578125, ema=11.456709861755371,
                fold_raw={0: 9.383370678485385, 1: 10.866821195972946, 2: 10.561577047172483,
                          3: 13.300607614282733, 4: 12.311379687826042},
                fold_ema={0: 9.593315061664013, 1: 11.388269779331909, 2: 10.233759613996487,
                          3: 13.405257000641962, 4: 12.788400875238784})


def _tag(args):
    """既定 seed(49)ならアーム名のみ。seed を変えたら接尾辞を付けて成果物を分離する。"""
    return args.arm if args.seed == 49 else f"{args.arm}_s{args.seed}"


def train_fold(fold, wells, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)
    # ★seed 既定 49 = exp207/exp251/exp252 と同一(base 流用の前提)。
    #   --seed で上書きすると film_e6 の seed 複製ができる([[exp229-idea5]] seed 間 ρ0.768)
    torch.manual_seed(args.seed + fold * 1000); np.random.seed(args.seed + fold * 1000)
    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True), batch_size=args.batch,
                    shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = GeomWARP(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                     **ARMS[args.arm]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})

    best = float("inf"); best_state = None
    best_raw = float("inf"); best_raw_state = None
    ce, cr = [], []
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
        ce.append(vr); cr.append(vr_raw)
        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
        # ★exp252 の教訓: 疎なログは収束比較で内挿できない → 5ep ごとに出す
        if ep == 0 or (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            print(f"  [{args.arm}] fold{fold} ep{ep+1:03d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} "
                  f"val_raw={vr_raw:.4f} bestEMA={best:.4f} bestRAW={best_raw:.4f} "
                  f"flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)

    oof = {}
    model.load_state_dict(best_state); model.eval()
    oof["ema_best"] = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof["raw_best"] = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    torch.save(best_state, HERE / f"warp_{_tag(args)}_ema_fold{fold}.pt")
    torch.save(best_raw_state, HERE / f"warp_{_tag(args)}_raw_fold{fold}.pt")

    tag = ""
    if args.arm == "base":
        r, e = BASE_REF["fold_raw"][fold], BASE_REF["fold_ema"][fold]
        tag = f" | exp207: raw={r:.6f} ema={e:.6f} (Δraw={best_raw-r:+.6f} Δema={best-e:+.6f})"
    print(f"[{args.arm} fold{fold}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} "
          f"({(time.time()-t_f)/60:.0f}min){tag}", flush=True)
    return oof, dict(best_ema=best, best_raw=best_raw, flat=flat, curve_ema=ce, curve_raw=cr)


def run_arm(arm, wells, args):
    args.arm = arm
    npar = sum(p.numel() for p in GeomWARP(in_ch=15, tw_T=192, **ARMS[arm]).parameters())
    print(f"\n=== [exp253] arm={arm} {ARMS[arm]} | params={npar:,} | seed={args.seed} ===", flush=True)
    folds = list(range(5)) if args.fold < 0 else [args.fold]
    oof = {k: {} for k in ("ema_best", "raw_best")}
    info = {}; t0 = time.time()
    for f in folds:
        o, rec = train_fold(f, wells, args)
        for k in oof:
            oof[k].update(o[k])
        info[f] = rec
        json.dump(dict(arm=arm, seed=args.seed, info=info),
                  open(HERE / f"res_{_tag(args)}.json", "w"), indent=2)
    if len(folds) < 5:
        # ★単一fold実行は pooled 成果物(res_{arm}.json)を「壊さないよう」上書き禁止にする。
        #   本セッションで smoke(film_e6 fold0 1ep)が Phase1 の pooled json と 100ep 重みを2度クロバーした。
        #   → 単一fold の json は res_{arm}_f{fold}.json に退避(pooled は触らない)。
        #   ⚠ .pt(fold重み)は同名に書く=意図的な fold 再生成を許すが、**smoke(<10ep)なら警告**。
        import shutil
        pooled = HERE / f"res_{_tag(args)}.json"; part = HERE / f"res_{_tag(args)}_f{folds[0]}.json"
        if pooled.exists():
            shutil.move(str(pooled), str(part))
        if args.epochs < 10:
            print(f"⚠⚠ [exp253] epochs={args.epochs}<10 の単一fold実行 = smoke。"
                  f"warp_{_tag(args)}_*_fold{folds[0]}.pt を smoke 重みで上書きした可能性 → 本走で再生成せよ")
        print(f"[exp253] {arm} fold{folds[0]} only ({(time.time()-t0)/60:.0f}min)")
        return None

    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    d = np.load(EXP201, allow_pickle=True)
    pf = d["base"] if list(d["wid"]) == wid_order else None
    pf_true = d["true"] if pf is not None else None

    out = dict(arm=arm, seed=args.seed, kwargs=ARMS[arm], params=npar, info=info,
               time_s=time.time() - t0)
    for k in ("raw_best", "ema_best"):
        pred = np.concatenate([oof[k][w] for w in wid_order])
        cv = float(np.sqrt(np.mean((pred - true) ** 2)))
        ref = BASE_REF["raw"] if k == "raw_best" else BASE_REF["ema"]
        rec = dict(cv=cv, base=ref, delta_vs_base=cv - ref)
        line = f"[{arm}/{k}] OOF = {cv:.4f}  (base {ref:.4f} → Δ={cv-ref:+.4f})"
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
        np.savez_compressed(HERE / f"oof_{_tag(args)}_{k}.npz", wid=np.array(wid_order),
                            pred=pred, true=true, n=n)
    json.dump(out, open(HERE / f"res_{_tag(args)}.json", "w"), indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="film_e1", choices=list(ARMS))
    ap.add_argument("--all-arms", action="store_true")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=49, help="49=exp207 と同一(既定)")
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    print(f"[exp253] {len(wells)} wells | flat(all)={flat_all:.4f} (15.9099 で整合) | device={DEVICE} | "
          f"{args.epochs}ep decay={args.decay}", flush=True)

    arms = RUN_ARMS if args.all_arms else [args.arm]
    t0 = time.time(); res = {}
    for a in arms:
        r = run_arm(a, wells, args)
        if r:
            res[a] = r
            json.dump(res, open(HERE / "res_all.json", "w"), indent=2)

    if len(res) > 1:
        print(f"\n=== exp253 5-fold honest OOF(base = exp207: raw {BASE_REF['raw']:.4f} / "
              f"EMA {BASE_REF['ema']:.4f}) ===")
        print(f"{'arm':9s} {'params':>9s} {'raw':>8s} {'Δbase':>8s} {'EMA':>8s} {'Δbase':>8s}")
        for a in arms:
            if a in res:
                r = res[a]
                print(f"{a:9s} {r['params']:>9,} {r['raw_best']['cv']:>8.4f} "
                      f"{r['raw_best']['delta_vs_base']:>+8.4f} {r['ema_best']['cv']:>8.4f} "
                      f"{r['ema_best']['delta_vs_base']:>+8.4f}")
    print(f"\n[exp253] done in {(time.time()-t0)/60:.0f}min")


if __name__ == "__main__":
    main()
