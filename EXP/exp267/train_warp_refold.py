"""exp267 — WARP(exp207 raw)を **チーム共有 typewell fold** で再学習し 773 honest CV を測る.

背景: WARP 系(exp204/207/229, exp260 GRU)は `EXP/exp140/recovered_fold.npy`
(公開 U2Net NB の出荷重みから復元した分割)を引きずっており、valid 井の 98.1% が
同じ型井・同じ油田の井を train 側に持つ。チーム方針で group key を
`docs/typewell_cv_share/typewell_group_5fold.csv` に統一したので測り直す。

★本ファイルは [EXP/exp207/train_ema.py](../exp207/train_ema.py) の**忠実なコピー**で、
違いは (1) fold 割当の差し替え (2) 出力先が exp267 (3) 監査/再現ゲートの追加 のみ。
モデル・損失・最適化・正規化・checkpoint 選択は 1 文字も変えていない
([[warp-training-is-chaotic-1e-7-grows-to-percent]] — 触ると数%動く)。

特徴キャッシュ `EXP/exp204/gr_features_cache.pkl` は **fold 非依存**:
[build_gr_features.py](../exp204/build_gr_features.py) の `build_one()` は自井の
水平GR・自井の型井・自井の last_tvt しか見ておらず、fold は後から
`r["fold"] = fold_by_wid[w]` で貼るだけ。よって**キャッシュを再利用して fold キーだけ
上書きすればよい**(特徴の再生成は不要・リークも生じない)。

oof_raw.npz(11.3089)を生んだ正確な条件 = `--all-folds --epochs 100 --decay 0.999`
(EXP/exp207/train_ema100.log, 8884s)。exp267 も同一条件で回す。

使い方:
  VENV=EXP/exp008/.venv/bin/python
  $VENV EXP/exp267/train_warp_refold.py --repro-gate                    # 再現ゲートのみ(~3分)
  $VENV EXP/exp267/train_warp_refold.py --all-folds --epochs 100 --decay 0.999   # 本番(~2.5h)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp204"))
sys.path.insert(0, str(HERE.parent / "exp266"))
import joblib  # noqa: E402
from warp_model import WARP_U2Net, warp_ds_loss  # noqa: E402  6段
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,  # noqa: E402
                        predict_well, DEVICE)
from foldmap import audit, fold_of  # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"
LEGACY_FOLD = HERE.parent / "exp140" / "recovered_fold.npy"

# 再現ゲート: legacy fold・fold0・ep01 の実測値(EXP/exp207/train_ema.log と train_ema100.log で一致)
GATE_EP01 = dict(loss=147.696, val_ema=14.2711, val_raw=14.8914, flat=14.2705)
REF_LEGACY = dict(raw=11.3089, ema=11.4567)   # 旧 fold 上の値。新 fold の値と直接比較禁止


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


def train_fold(fold, wells, args, max_epochs=None, gate=None, hist=None):
    """exp207 train_ema.py::train_fold と同一。max_epochs/gate は再現ゲート用の追加のみ。"""
    tr = [w for w in wells if w["fold"] != fold]
    va = [w for w in wells if w["fold"] == fold]
    norm = compute_norm(tr)                       # ★train 側のみ = leak-free
    seed = int(getattr(args, "seed_root", 49)) + fold * 1000
    torch.manual_seed(seed); np.random.seed(seed)
    dl = DataLoader(WARPDataset(tr, norm, L_max=args.lmax, train=True),
                    batch_size=args.batch, shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    model = WARP_U2Net(in_ch=tr[0]["features"].shape[1], tw_T=tr[0]["tw_tokens"].shape[0],
                       use_typewell=not args.no_typewell).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(model, args.decay)
    flat = pooled_rmse(va, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in va})
    print(f"  [fold{fold}] train={len(tr)}井 val={len(va)}井 flat={flat:.4f}", flush=True)
    best = float("inf"); best_state = None; patience = 0
    best_raw = float("inf"); best_raw_state = None
    n_ep = args.epochs if max_epochs is None else min(args.epochs, max_epochs)
    for ep in range(n_ep):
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
        if hist is not None:
            hist.append({"ep": ep + 1, "val_raw": vr_raw, "val_ema": vr, "loss": ls / max(nb, 1)})
        if vr_raw < best_raw:
            best_raw = vr_raw; best_raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vr < best:
            best = vr; best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}; patience = 0
        else:
            patience += 1
        if ep == 0 or (ep + 1) % 3 == 0 or patience == 0:
            print(f"  [EMA] fold{fold} ep{ep+1:02d} loss={ls/max(nb,1):.3f} val_ema={vr:.4f} "
                  f"val_raw={vr_raw:.4f} bestEMA={best:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ep == 0 and gate is not None:
            gate.update(loss=ls / max(nb, 1), val_ema=vr, val_raw=vr_raw, flat=flat)
            return None, None, None, None, flat
        if patience >= args.patience:
            print(f"  [EMA] fold{fold} early stop ep{ep+1}"); break
    model.load_state_dict(best_state); model.eval()
    # ★tag を必ず入れる。入れないと run のたびに前回の重みを潰す(2026-07-22 に実害)
    _t = getattr(args, "tag", "") or getattr(args, "fold_source", "csv")
    torch.save(best_state, HERE / f"warp_ema_fold{fold}_{_t}.pt")
    torch.save(best_raw_state, HERE / f"warp_raw_fold{fold}_{_t}.pt")
    oof_ema = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat


def apply_folds(wells, source):
    """wells(list of dict)の 'fold' を差し替える。source: 'csv'(本線) / 'legacy'(旧対照)."""
    if source == "legacy":
        # exp204 build 時と同じ順序: gr_features_cache は exp140 の wid 順(= 昇順、確認済)で作られている
        rf = np.load(LEGACY_FOLD)
        wid_sorted = sorted(w["wid"] for w in wells)
        assert len(rf) == len(wid_sorted), "recovered_fold と井数が不一致"
        fmap = {w: int(f) for w, f in zip(wid_sorted, rf)}
    else:
        fmap = fold_of()
    missing = [w["wid"] for w in wells if w["wid"] not in fmap]
    assert not missing, f"fold が引けない井: {missing[:5]}"
    for w in wells:
        w["fold"] = int(fmap[w["wid"]])
    return fmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-source", default="csv", choices=["csv", "legacy"],
                    help="csv=共有typewell fold(本線) / legacy=exp140 recovered_fold(旧対照)")
    ap.add_argument("--repro-gate", action="store_true",
                    help="legacy fold・fold0・1epoch だけ回して exp207 の ep01 を再現できるか確認")
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--decay", type=float, default=0.999)
    ap.add_argument("--seed-root", type=int, default=49,
                    help="seed = seed_root + fold*1000。既定49=exp207/exp267 本走と同一")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    print(f"[exp267 refold={args.fold_source} EMA decay={args.decay}] {len(wells)} wells | device={DEVICE} "
          f"| typewell={'OFF' if args.no_typewell else 'ON'} epochs={args.epochs} batch={args.batch} lmax={args.lmax}",
          flush=True)

    # ---------------- 再現ゲート ----------------
    if args.repro_gate:
        apply_folds(wells, "legacy")
        got = {}
        train_fold(0, wells, args, max_epochs=1, gate=got)
        print("\n=== 再現ゲート(legacy fold / fold0 / ep01) ===")
        ok = True
        for k, exp in GATE_EP01.items():
            g = got[k]
            tol = 0.5 if k == "loss" else 0.02
            good = abs(g - exp) <= tol
            ok = ok and good
            print(f"  {k:8s} got={g:.4f}  expect={exp:.4f}  {'OK' if good else '🔴 NG'}  (tol {tol})")
        print(f"  => {'PASS — exp207 と同一の学習系である' if ok else '🔴 FAIL — 系が変わっている。先へ進むな'}",
              flush=True)
        raise SystemExit(0 if ok else 1)

    # ---------------- fold 差し替え + 監査 ----------------
    fmap = apply_folds(wells, args.fold_source)
    a = audit(fmap, f"exp267/{args.fold_source}")
    if args.fold_source == "csv" and (not a["ok"] or a["n_group_span"] != 0):
        raise SystemExit("🔴 共有 fold の監査に失敗。学習を中止する。")

    tag = args.tag or args.fold_source
    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e = {}; oof_r = {}; info = {}
    t0 = time.time()
    for f in folds:
        # ★fold ごとにチェックポイント。再実行時は完了済み fold をスキップする
        # (2026-07-22 に PC が落ちて 5fold 中 1fold 分の学習を失ったため追加)
        ck = HERE / f"_ckpt_fold{f}_{tag}.npz"
        if ck.exists():
            z = np.load(ck, allow_pickle=True)
            wid_f = [str(w) for w in z["wid"]]
            off = np.concatenate([[0], np.cumsum(z["n"])]).astype(int)
            for i, w in enumerate(wid_f):
                oof_e[w] = z["pred_ema"][off[i]:off[i + 1]]
                oof_r[w] = z["pred_raw"][off[i]:off[i + 1]]
            info[f] = dict(best_ema=float(z["best_ema"]), best_raw=float(z["best_raw"]),
                           flat=float(z["flat"]))
            print(f"[resume] fold{f} を {ck.name} から復元 "
                  f"(bestRAW={info[f]['best_raw']:.4f}, {len(wid_f)}井)", flush=True)
            continue
        h = []
        oe, orw, best, best_raw, flat = train_fold(f, wells, args, hist=h)
        # ★best-over-epochs は選択バイアスを持つので、終盤20ep の平均/sd も併記する
        tail = [r["val_raw"] for r in h[-20:]]
        info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat, n_epochs=len(h),
                       tail20_mean=float(np.mean(tail)), tail20_sd=float(np.std(tail, ddof=1)),
                       best_raw_ep=int(min(h, key=lambda r: r["val_raw"])["ep"]))
        oof_e.update(oe); oof_r.update(orw)
        json.dump(h, open(HERE / f"hist_fold{f}_{tag}.json", "w"), indent=1)
        print(f"    [fold{f}] best_raw={best_raw:.4f}(ep{info[f]['best_raw_ep']}) "
              f"終盤20ep平均={info[f]['tail20_mean']:.4f} sd={info[f]['tail20_sd']:.4f} "
              f"({len(h)}ep 完走)", flush=True)
        wid_f = sorted(oe)
        np.savez_compressed(ck, wid=np.array(wid_f),
                            n=np.array([len(oe[w]) for w in wid_f]),
                            pred_ema=np.concatenate([oe[w] for w in wid_f]),
                            pred_raw=np.concatenate([orw[w] for w in wid_f]),
                            best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[EMA fold{f}] bestEMA={best:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} "
              f"Δflat={best-flat:+.4f}  → {ck.name} 保存", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, info=info), open(HERE / f"fold{args.fold}_{tag}.json", "w"), indent=2)
        print(f"[exp267] fold{args.fold} done in {time.time()-t0:.0f}s"); return

    wid_order = [w["wid"] for w in wells]; by = {w["wid"]: w for w in wells}
    true = np.concatenate([by[w]["target_tvt"] for w in wid_order])
    n = np.array([by[w]["n_eval"] for w in wid_order])
    fold_arr = np.array([by[w]["fold"] for w in wid_order])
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
                            wid=np.array(wid_order), pred=pred, true=true, n=n, fold=fold_arr)
        return rec

    print(f"\n=== exp267 WARP refold[{args.fold_source}] 5-fold honest OOF | "
          f"flat={flat_all:.4f} (15.9099 で整合) ===", flush=True)
    out = dict(fold_source=args.fold_source, method=f"ema{args.decay}", flat=flat_all, info=info,
               epochs=args.epochs, time_s=time.time() - t0, audit=a,
               ref_legacy=REF_LEGACY,
               ema=report("ema", oof_e), raw=report("raw", oof_r))
    json.dump(out, open(HERE / f"res_{tag}.json", "w"), indent=2, default=float)
    print(f"\n参照(旧 recovered_fold 上): raw {REF_LEGACY['raw']:.4f} / ema {REF_LEGACY['ema']:.4f}", flush=True)
    print("★ 分割が違うので新旧の直接比較は不可。優劣は同一 fold 上でのみ言うこと。", flush=True)
    print(f"[exp267] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
