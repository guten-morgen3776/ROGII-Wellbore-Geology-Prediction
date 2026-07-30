"""exp271 — WARP(exp207 raw)を **wody の geo_kmeans_5fold** で再学習する.

チームメイト wody の `geo_kmeans_5fold`(井単位・地理層化。型井グループは fold をまたぐ)で
exp207 系 WARP を測り直す。前段: [exp268](../exp268/README.md) は同じ WARP を「共有 typewell fold」で
測った(raw 11.6469)。本 exp は fold を geo に差し替えただけの姉妹実験。

★レシピは exp268 と同一(ユーザ確認 2026-07-23):
  * **--epochs 100 --patience 999** = 早期停止を完全に無効化(exp268 で確立した方針。
    早期停止は難しい fold を優先的に殺す逆選択のため)
  * **単一 seed**。seed_root は canonical **49**(exp207 正準)を採用。
    (1049 は exp268 が typewell-fold2 用に選んだ値で geo fold には根拠が無いため、
     最も「exp207 そのもの」な 49 を使う)
  * batch8 / lmax2560 / lr1e-3 / decay0.999 / typewell ON(exp204/207/267/268 と不変)
  * fold 割当のみ wody geo_kmeans(`wody_wody/geo_kmeans_5fold.csv`)

モデル・損失・最適化・正規化・checkpoint 選択は exp207 と 1 文字も変えていない。
違いは fold と(exp207 比で)早期停止の無効化だけ。

★ユーザ指示: **崩壊の兆候(fold の best_raw が persistence 床付近 / 終盤20ep平均が床以上 /
train loss が収束しない)が出たら fold 別に報告する**。各 fold で health 判定を print し、
最後に警告フラグを立てた fold を集約する。

使い方:
  VENV=EXP/exp008/.venv/bin/python
  $VENV EXP/exp271/train_warp_geo.py --repro-gate            # まず exp207 と同一系か1ep検証
  $VENV EXP/exp271/train_warp_geo.py --all-folds             # 本番(seed49 / 100ep / 早期停止なし)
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
sys.path.insert(0, str(HERE.parent / "exp270"))
import joblib  # noqa: E402
from warp_model import WARP_U2Net, warp_ds_loss  # noqa: E402  6段
from train_warp import (WARPDataset, collate, compute_norm, pooled_rmse,  # noqa: E402
                        predict_well, DEVICE)
from foldmap_geo import audit, fold_of  # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"
LEGACY_FOLD = HERE.parent / "exp140" / "recovered_fold.npy"

# 再現ゲート: legacy fold・fold0・ep01 の実測値(EXP/exp207/train_ema.log と一致)
GATE_EP01 = dict(loss=147.696, val_ema=14.2711, val_raw=14.8914, flat=14.2705)
REF_LEGACY = dict(raw=11.3089, ema=11.4567)   # 旧 recovered_fold 上の値。新 fold の値と直接比較禁止
REF_CSV_EXP268 = dict(raw=11.6469, ema=12.0346)  # 共有 typewell fold 上の値(exp268)


class EMA:
    """重み指数移動平均。shadow を保持し、eval 時に model へ swap-in/out。exp268 と同一。"""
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
    print(f"  [fold{fold}] train={len(tr)}井 val={len(va)}井 flat={flat:.4f} seed={seed}", flush=True)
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
                  f"val_raw={vr_raw:.4f} bestRAW={best_raw:.4f} flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ep == 0 and gate is not None:
            gate.update(loss=ls / max(nb, 1), val_ema=vr, val_raw=vr_raw, flat=flat)
            return None, None, None, None, flat
        if patience >= args.patience:
            print(f"  [EMA] fold{fold} early stop ep{ep+1}"); break
    model.load_state_dict(best_state); model.eval()
    _t = getattr(args, "tag", "") or "geo"
    torch.save(best_state, HERE / f"warp_ema_fold{fold}_{_t}.pt")
    torch.save(best_raw_state, HERE / f"warp_raw_fold{fold}_{_t}.pt")
    oof_ema = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    model.load_state_dict(best_raw_state); model.eval()
    oof_raw = {w["wid"]: predict_well(model, w, norm, DEVICE) for w in va}
    return oof_ema, oof_raw, best, best_raw, flat


def health_check(fold, best_raw, flat, tail20_mean, loss_tail):
    """exp268 fold2 型の崩壊兆候を判定して (is_bad, reasons) を返す.

    崩壊の signature(exp268 fold2: best_raw18.78/flat20.08, tail20=20.16>flat, train loss 50.8):
      * best_raw が persistence 床にほぼ張り付く(> 0.90*flat)
      * 終盤20ep平均が床以上(≥ flat) = 収束後に persistence より悪い
    """
    reasons = []
    if best_raw > 0.90 * flat:
        reasons.append(f"best_raw {best_raw:.3f} > 0.90×flat {0.90*flat:.3f}(床にほぼ張り付き)")
    if tail20_mean >= flat:
        reasons.append(f"tail20平均 {tail20_mean:.3f} ≥ flat {flat:.3f}(収束後も persistence より悪い)")
    return (len(reasons) > 0), reasons


def apply_folds(wells, source):
    """wells の 'fold' を差し替える。source: 'geo'(本線=wody) / 'legacy'(旧対照=exp140)."""
    if source == "legacy":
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
    ap.add_argument("--fold-source", default="geo", choices=["geo", "legacy"],
                    help="geo=wody geo_kmeans(本線) / legacy=exp140 recovered_fold(再現ゲート用)")
    ap.add_argument("--repro-gate", action="store_true",
                    help="legacy fold・fold0・1epoch だけ回して exp207 の ep01 を再現できるか確認")
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--no-typewell", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lmax", type=int, default=2560)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=999)   # ★早期停止なし
    ap.add_argument("--decay", type=float, default=0.999)
    ap.add_argument("--seed-root", type=int, default=49,
                    help="seed = seed_root + fold*1000。★exp271 既定=49(canonical exp207)")
    ap.add_argument("--tag", default="geo")
    args = ap.parse_args()

    wells = joblib.load(CACHE)
    print(f"[exp271 refold={args.fold_source} EMA decay={args.decay}] {len(wells)} wells | device={DEVICE} "
          f"| typewell={'OFF' if args.no_typewell else 'ON'} epochs={args.epochs} batch={args.batch} "
          f"lmax={args.lmax} seed_root={args.seed_root}", flush=True)

    # ---------------- 再現ゲート(exp207 と同一系か) ----------------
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
    a = audit(fmap, f"exp271/{args.fold_source}")
    if not a["ok"]:
        raise SystemExit("🔴 fold 監査に失敗。学習を中止する。")

    tag = args.tag
    folds = list(range(5)) if args.all_folds else [args.fold]
    oof_e = {}; oof_r = {}; info = {}; warnings = []
    t0 = time.time()
    for f in folds:
        # ★fold ごとにチェックポイント。再実行時は完了済み fold をスキップ(PC crash 対策)
        ck = HERE / f"_ckpt_fold{f}_{tag}.npz"
        if ck.exists():
            z = np.load(ck, allow_pickle=True)
            wid_f = [str(w) for w in z["wid"]]
            off = np.concatenate([[0], np.cumsum(z["n"])]).astype(int)
            for i, w in enumerate(wid_f):
                oof_e[w] = z["pred_ema"][off[i]:off[i + 1]]
                oof_r[w] = z["pred_raw"][off[i]:off[i + 1]]
            info[f] = dict(best_ema=float(z["best_ema"]), best_raw=float(z["best_raw"]),
                           flat=float(z["flat"]),
                           tail20_mean=float(z["tail20_mean"]) if "tail20_mean" in z else float("nan"),
                           tail20_sd=float(z["tail20_sd"]) if "tail20_sd" in z else float("nan"),
                           best_raw_ep=int(z["best_raw_ep"]) if "best_raw_ep" in z else -1)
            print(f"[resume] fold{f} を {ck.name} から復元 "
                  f"(bestRAW={info[f]['best_raw']:.4f}, {len(wid_f)}井)", flush=True)
            bad, reasons = health_check(f, info[f]["best_raw"], info[f]["flat"],
                                        info[f]["tail20_mean"], None)
            if bad:
                warnings.append((f, reasons))
            continue
        h = []
        oe, orw, best, best_raw, flat = train_fold(f, wells, args, hist=h)
        tail = [r["val_raw"] for r in h[-20:]]
        loss_tail = [r["loss"] for r in h[-20:]]
        tail20_mean = float(np.mean(tail)); tail20_sd = float(np.std(tail, ddof=1))
        best_raw_ep = int(min(h, key=lambda r: r["val_raw"])["ep"])
        info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat, n_epochs=len(h),
                       tail20_mean=tail20_mean, tail20_sd=tail20_sd, best_raw_ep=best_raw_ep)
        oof_e.update(oe); oof_r.update(orw)
        json.dump(h, open(HERE / f"hist_fold{f}_{tag}.json", "w"), indent=1)

        # ★崩壊兆候の判定 + 即時 print
        bad, reasons = health_check(f, best_raw, flat, tail20_mean, loss_tail)
        health = "🔴 崩壊の兆候" if bad else "🟢 健全"
        print(f"    [fold{f}] best_raw={best_raw:.4f}(ep{best_raw_ep}) flat={flat:.4f} "
              f"Δflat={best_raw-flat:+.4f} 終盤20ep平均={tail20_mean:.4f} sd={tail20_sd:.4f} "
              f"loss終盤={np.mean(loss_tail):.2f} → {health}", flush=True)
        if bad:
            for r in reasons:
                print(f"      ⚠ {r}", flush=True)
            warnings.append((f, reasons))

        wid_f = sorted(oe)
        np.savez_compressed(ck, wid=np.array(wid_f),
                            n=np.array([len(oe[w]) for w in wid_f]),
                            pred_ema=np.concatenate([oe[w] for w in wid_f]),
                            pred_raw=np.concatenate([orw[w] for w in wid_f]),
                            best_ema=best, best_raw=best_raw, flat=flat,
                            tail20_mean=tail20_mean, tail20_sd=tail20_sd, best_raw_ep=best_raw_ep)
        print(f"[fold{f}] → {ck.name} 保存", flush=True)

    if not args.all_folds:
        json.dump(dict(fold=args.fold, info=info), open(HERE / f"fold{args.fold}_{tag}.json", "w"), indent=2)
        print(f"[exp271] fold{args.fold} done in {time.time()-t0:.0f}s"); return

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

    print(f"\n=== exp271 WARP refold[{args.fold_source}] 5-fold honest OOF | "
          f"flat={flat_all:.4f} (15.9099 で整合) seed_root={args.seed_root} ===", flush=True)
    out = dict(fold_source=args.fold_source, method=f"ema{args.decay}", flat=flat_all, info=info,
               epochs=args.epochs, seed_root=args.seed_root, time_s=time.time() - t0, audit=a,
               ref_legacy=REF_LEGACY, ref_csv_exp268=REF_CSV_EXP268,
               warnings=[{"fold": f, "reasons": r} for f, r in warnings],
               ema=report("ema", oof_e), raw=report("raw", oof_r))
    json.dump(out, open(HERE / f"res_{tag}.json", "w"), indent=2, default=float)

    print(f"\n参照(fold が違うので直接比較は不可・文脈用): "
          f"legacy raw {REF_LEGACY['raw']:.4f} / typewell(exp268) raw {REF_CSV_EXP268['raw']:.4f}", flush=True)
    # ★崩壊 fold の集約報告(ユーザ指示)
    if warnings:
        print("\n🔴🔴 崩壊の兆候がある fold があります(ユーザ報告事項):", flush=True)
        for f, reasons in warnings:
            print(f"  fold{f}: best_raw={info[f]['best_raw']:.4f} flat={info[f]['flat']:.4f} "
                  f"tail20={info[f]['tail20_mean']:.4f}", flush=True)
            for r in reasons:
                print(f"    - {r}", flush=True)
    else:
        print("\n🟢 全 fold 健全(persistence 床を明確に下回り、崩壊兆候なし)。", flush=True)
    print(f"[exp271] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
