"""exp261 — WARP(exp207 raw) に lateral prefix-cut augmentation を足す clean A/B。

★EXP/exp207/train_ema.py の**逐語コピー**が土台。モデル/損失/optimizer/scheduler/EMA/
  checkpoint 選択は一切触っていない。差分は Dataset への aug 注入のみ。

  base : ../exp008/.venv/bin/python train_aug.py --all-folds --epochs 100 --aug none --tag A1
  aug  : ../exp008/.venv/bin/python train_aug.py --all-folds --epochs 100 --aug sub --tag B1

★aug は "sub"(置換)が既定。aug 井を**追加**すると 1 epoch のステップ数が変わり、
  cosine LR スケジュールまでズレて A/B が汚れる。置換なら __len__ 不変 =
  ステップ数も各ステップの LR も base と完全に同一。

★★`--aug none` は **RNG 完全不活性**でなければならない。aug 判定には専用の
  np.random.Generator を使い、既存の L_max クロップを駆動するグローバル np.random を
  一切触らない。これが G2(ep001 が exp207 と一致)通過の前提。
  根拠: exp253 で kv() を2回呼ぶだけで勾配が 1e-7 ズレ → loss 147.696→141.258(−4.4%)、
  しかも**壊れた方が良く見えた**。ゆえに再現ゲート無しの数値は一切信用できない。

BASE_REF(EXP/exp207/res_ema.json, 100ep, MPS):
  raw pooled = 11.30889892578125 / ema pooled = 11.456709861755371
  ※出荷アーティファクトは train_ema100.log(100ep)。train_ema.log は 50ep の別物(OOF 12.8592)。
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp204"))
sys.path.insert(0, str(HERE.parent / "exp207"))
import joblib
from warp_model import WARP_U2Net, warp_ds_loss  # noqa: 6段
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,  # noqa: reuse exp204
                        predict_well, DEVICE)
from train_ema import EMA  # noqa: exp207 の EMA をそのまま使う(再実装しない)

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"

BASE_REF = dict(raw=11.30889892578125, ema=11.456709861755371)
FOLD_SIZES = [169, 89, 212, 149, 154]
# G2: exp207 train_ema100.log の ep01 行(全5fold)。--aug none はこれを再現しなければならない
G2_REF = {
    0: dict(loss=147.696, val_ema=14.2711, val_raw=14.8914, flat=14.2705),
    1: dict(loss=145.865, val_ema=17.5870, val_raw=17.7727, flat=17.5858),
    2: dict(loss=182.813, val_ema=13.5673, val_raw=14.5651, flat=13.5826),
    3: dict(loss=150.131, val_ema=18.3885, val_raw=19.9899, flat=18.3906),
    4: dict(loss=132.710, val_ema=16.8205, val_raw=17.3940, flat=16.8140),
}


class AugWARPDataset(Dataset):
    """exp204 WARPDataset の薄いラッパ。確率 aug_p で打ち切り版に**置き換える**。

    ★__len__ は tr の長さのまま(置換であって追加ではない) = ステップ数・LR 完全同一。
    ★rng が None のときは分岐に一切入らず、乱数も消費しない = exp207 と bit 同一の挙動。
    """

    def __init__(self, wells, by_parent, norm, L_max, aug_p, rng):
        self.inner = WARPDataset(wells, norm, L_max=L_max, train=True)
        self.wells = wells
        self.by_parent = by_parent
        self.aug_p = aug_p
        self.rng = rng

    def __len__(self):
        return len(self.wells)

    def __getitem__(self, i):
        if self.rng is not None:
            lst = self.by_parent.get(self.wells[i]["wid"])
            if lst and self.rng.random() < self.aug_p:
                # ★multi-cut: 親に複数カットがあれば毎回1本を一様に選ぶ
                c = lst[0] if len(lst) == 1 else lst[int(self.rng.integers(len(lst)))]
                saved = self.inner.wells
                try:
                    self.inner.wells = [c]
                    return self.inner[0]
                finally:
                    self.inner.wells = saved
        return self.inner[i]


def train_fold(fold, wells, cuts, args):
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    aug = [c for c in cuts if c["fold"] != fold]

    # ---- リーク検査(★(4) の最後が本命の label-leak ガード) ----
    assert len(va) == FOLD_SIZES[fold], f"fold{fold} val 数 {len(va)} != {FOLD_SIZES[fold]}"
    va_wids = {w["wid"] for w in va}
    assert not ({w["wid"] for w in tr} & va_wids), "train に val 井が居る"
    assert not any(a.get("parent_wid", a["wid"]) in va_wids for a in aug), \
        "★val 井の打ち切りコピーが train に居る(合成尾は元の隠れゾーンの上位集合ゆえ致命的)"

    norm = compute_norm(tr + aug) if aug else compute_norm(tr)
    torch.manual_seed(args.seed + fold * 1000); np.random.seed(args.seed + fold * 1000)
    # ★aug 専用 RNG。グローバル np.random(=L_max クロップ)を汚さない
    rng = np.random.Generator(np.random.PCG64(args.seed + fold * 1000 + 7)) if args.aug != "none" else None
    # ★multi-cut 対応: 親 → カットの**リスト**
    by_parent = {}
    for c in aug:
        by_parent.setdefault(c.get("parent_wid", c["wid"]), []).append(c)

    ds = AugWARPDataset(tr, by_parent, norm, args.lmax, args.aug_p, rng)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                    collate_fn=collate, num_workers=0)
    model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                       use_typewell=not args.no_typewell).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    print(f"  [fold{fold}] tr={len(tr)} aug={len(aug)} va={len(va)} flat={flat:.4f} "
          f"aug={args.aug}(p={args.aug_p if rng else 0}) norm={'tr+aug' if aug else 'tr'}", flush=True)

    best = float("inf"); best_state = None; patience = 0
    best_raw = float("inf"); best_raw_state = None
    hist = []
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
        hist.append(dict(ep=ep + 1, loss=ls / max(nb, 1), val_ema=vr, val_raw=vr_raw))

        # ---- G2: ep001 が exp207 と一致するか(--aug none のときのみ) ----
        if ep == 0 and args.aug == "none" and args.gate:
            r = G2_REF[fold]
            d = dict(loss=abs(ls / max(nb, 1) - r["loss"]), val_ema=abs(vr - r["val_ema"]),
                     val_raw=abs(vr_raw - r["val_raw"]), flat=abs(flat - r["flat"]))
            ok = d["loss"] < 5e-3 and d["val_ema"] < 5e-4 and d["val_raw"] < 5e-4 and d["flat"] < 5e-4
            print(f"  [G2 fold{fold}] Δloss={d['loss']:.4f} Δval_ema={d['val_ema']:.5f} "
                  f"Δval_raw={d['val_raw']:.5f} Δflat={d['flat']:.5f}  "
                  f"{'✅ exp207 再現' if ok else '*** 不一致 ***'}", flush=True)
            if args.gate == 2:
                assert ok, f"G2 fold{fold} 不通過: {d}"

        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}; patience = 0
        else:
            patience += 1
        if ep == 0 or (ep + 1) % 5 == 0 or patience == 0:
            print(f"  [{args.tag}] fold{fold} ep{ep+1:03d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} "
                  f"val_raw={vr_raw:.4f} bestEMA={best:.4f} bestRAW={best_raw:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if patience >= args.patience:
            print(f"  [{args.tag}] fold{fold} early stop ep{ep+1}"); break

    model.load_state_dict(best_state); model.eval()
    torch.save(best_state, HERE / f"warp_{args.tag}_ema_fold{fold}.pt")
    torch.save(best_raw_state, HERE / f"warp_{args.tag}_raw_fold{fold}.pt")
    oof_ema = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)   # ★出荷は 100ep(docstring の 40 は stale)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--aug", default="none", choices=["none", "sub"])
    ap.add_argument("--aug-p", dest="aug_p", type=float, default=0.5)
    ap.add_argument("--rule", default="A")
    ap.add_argument("--n-splits", dest="n_splits", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gate", type=int, default=1, help="0=無 1=印字のみ 2=assert")
    args = ap.parse_args()
    if not args.tag:
        args.tag = f"{args.aug}_s{args.seed}"

    print(f"[env] OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
          f"torch={torch.__version__} numpy={np.__version__} device={DEVICE}")
    wells = joblib.load(CACHE)
    _sfx = f"_n{args.n_splits}" if args.n_splits > 1 else ""
    cuts = joblib.load(HERE / f"gr_features_cut_{args.rule}{_sfx}.pkl") if args.aug != "none" else []
    orig_wids = {w["wid"] for w in wells}
    assert all(c.get("parent_wid", c["wid"]) in orig_wids for c in cuts), "親が居ない cut がある"
    print(f"[exp261 {args.tag}] wells={len(wells)} cuts={len(cuts)} | device={DEVICE} "
          f"| epochs={args.epochs} batch={args.batch} lmax={args.lmax} seed={args.seed} "
          f"aug={args.aug} p={args.aug_p} rule={args.rule}")

    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e = {}; oof_r = {}; info = {}; hists = {}
    t0 = time.time()
    for f in folds:
        oe, orw, best, best_raw, flat, hist = train_fold(f, wells, cuts, args)
        oof_e.update(oe); oof_r.update(orw)
        info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        hists[f] = hist
        print(f"[{args.tag} fold{f}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f}", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, info=info, hist=hists), open(HERE / f"res_{args.tag}_f{args.fold}.json", "w"), indent=1)
        print(f"[exp261] fold{args.fold} done in {time.time()-t0:.0f}s"); return

    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    flat_all = pooled_rmse(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})
    assert abs(flat_all - 15.9099) < 1e-3, f"集計バグ: flat={flat_all}"

    def report(tag, oof):
        pred = np.concatenate([oof[w] for w in wid_order])
        cv = float(np.sqrt(np.mean((pred - true) ** 2)))
        # 終盤20ep平均(best-over-epochs の選択バイアスを避ける副指標)
        key = "val_raw" if tag == "raw" else "val_ema"
        t20 = [float(np.mean([h[key] for h in hists[f][-20:]])) for f in folds]
        sd20 = [float(np.std([h[key] for h in hists[f][-20:]])) for f in folds]
        ref = BASE_REF[tag]
        print(f"[{tag}] standalone OOF = {cv:.4f}   (BASE_REF {ref:.4f}, Δ={cv-ref:+.4f})")
        print(f"       fold 終盤20ep平均 = {[round(x,3) for x in t20]}  sd={[round(x,3) for x in sd20]}")
        np.savez_compressed(HERE / f"oof_{args.tag}_{tag}.npz",
                            wid=np.array(wid_order), pred=pred, true=true, n=n)
        return dict(cv=cv, vs_base_ref=cv - ref, tail20=t20, tail20_sd=sd20)

    print(f"\n=== exp261 {args.tag} 5-fold honest OOF | flat={flat_all:.4f} ===")
    out = dict(tag=args.tag, args=vars(args), flat=flat_all, info=info, time_s=time.time() - t0,
               raw=report("raw", oof_r), ema=report("ema", oof_e), hist=hists)
    json.dump(out, open(HERE / f"res_{args.tag}.json", "w"), indent=1)
    print(f"[exp261] {args.tag} done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
