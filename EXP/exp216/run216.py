"""
exp216 — 純GR WARP 損失 masked RMSE → masked MSE 化の honest A/B([[exp215]] fable2 案(3))。

土台は exp207 の学習コード(train_ema.py)を **そのまま import** し、`train_ema.warp_ds_loss` を
MSE 版に monkeypatch するだけの clean A/B(損失以外は完全同一 = RMSE 経路は exp207 とパリティ保証)。

modes:
  smoke  … fold0 を 2ep だけ RMSE/MSE 双方で回し、①損失スワップ(スケール差)②train_fold 動作 を確認。
           さらに analyze を exp207 oof_raw に対して回し、③解析ハーネスが既知値(11.3089 / blend−1.60)を再現、を確認。
  scan   … fold0 で LR∈{1e-3,3e-4,1e-4} を 100ep scan(発散LR除外用)。→ scan_results.json
  full   … --lr X で full 5-fold MSE 100ep。→ oof_mse_raw.npz / oof_mse_ema.npz
  analyze… --arm-oof PATH で standalone/PF corr/blend sweep+Δ/bootstrap/帯別/tail + 図。→ res_{tag}.json

  EXP/exp008/.venv/bin/python run216.py --mode smoke
"""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP207 = HERE.parent / "exp207"
EXP201 = HERE.parent / "exp201" / "blend_cache.npz"
BASELINE_OOF = EXP207 / "oof_raw.npz"      # RMSE 100ep raw = exp207 (CV 11.3089)

sys.path.insert(0, str(EXP207))
import train_ema as te                      # exp207 の学習コード(=同一枠組み)
import joblib


# ============ MSE 版 deep-supervision 損失(sqrt を外すだけ) ============
def masked_mse(pred, tgt, mask, eps=1e-8):
    valid = mask.float(); n = valid.sum()
    if n < 1:
        return torch.zeros((), device=pred.device, requires_grad=True)
    return (((pred - tgt) ** 2) * valid).sum() / n     # ★ sqrt 無し(fable の「masked MSE = sum/valid点数」)


def warp_ds_loss_mse(d_fuse, d_sides, target_delta, mask):
    """積分済み delta に対する deep-supervision masked MSE(fuse + 6 sides)。RMSE版と項構成は同一、sqrt のみ除去。"""
    total = masked_mse(d_fuse, target_delta, mask)
    for s in d_sides:
        total = total + masked_mse(s, target_delta, mask)
    return total


def make_args(lr, epochs, decay=0.999, patience=10):
    return SimpleNamespace(lr=lr, epochs=epochs, batch=8, lmax=2560,
                           decay=decay, patience=patience, no_typewell=False)


def set_loss(kind):
    te.warp_ds_loss = warp_ds_loss_mse if kind == "mse" else te._orig_rmse_loss


# ============ 解析ハーネス ============
def per_well_split(arr, n):
    b = np.concatenate([[0], np.cumsum(n)]).astype(int)
    return [arr[b[i]:b[i + 1]] for i in range(len(n))]


def pooled_rmse_pts(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def analyze(arm_oof_path, tag, out_dir=HERE, make_figs=True):
    """arm OOF(wid,pred,true,n)を exp207 RMSE baseline + PF(exp201 base)と比較。"""
    arm = np.load(arm_oof_path, allow_pickle=True)
    base = np.load(BASELINE_OOF, allow_pickle=True)          # RMSE baseline
    pf = np.load(EXP201, allow_pickle=True)
    wid = list(arm["wid"])
    assert wid == list(base["wid"]) == list(pf["wid"]), "wid order mismatch"
    n = arm["n"].astype(int)
    true = arm["true"]; arm_p = arm["pred"]; base_p = base["pred"]; pf_p = pf["base"]
    assert np.allclose(true, base["true"]) and np.allclose(true, pf["true"]), "true mismatch"

    cv_arm = pooled_rmse_pts(arm_p, true)
    cv_base = pooled_rmse_pts(base_p, true)
    cv_pf = pooled_rmse_pts(pf_p, true)
    corr = float(np.corrcoef(arm_p - true, pf_p - true)[0, 1])

    # PF×arm blend sweep
    sweep = {round(float(wb), 2): pooled_rmse_pts(wb * pf_p + (1 - wb) * arm_p, true)
             for wb in np.arange(0.5, 1.0001, 0.05)}
    bw = min(sweep, key=sweep.get)
    blend_best = sweep[bw]; blend_delta = blend_best - cv_pf

    # per-well SSE(bootstrap 用)
    def well_sse(pred):
        return np.array([float(np.sum((p - t) ** 2)) for p, t in
                         zip(per_well_split(pred, n), per_well_split(true, n))])
    sse_arm = well_sse(arm_p); sse_base = well_sse(base_p); sse_pf = well_sse(pf_p)
    blend_pred = bw * pf_p + (1 - bw) * arm_p
    sse_blend = well_sse(blend_pred)
    N = int(n.sum())

    # well-level bootstrap B=3000
    rng = np.random.default_rng(216)
    B = 3000; W = len(n)
    d_standalone = np.empty(B); d_blend = np.empty(B)
    idx_all = np.arange(W)
    for b in range(B):
        s = rng.choice(idx_all, W, replace=True)
        nn = n[s].sum()
        rmse_arm = np.sqrt(sse_arm[s].sum() / nn)
        rmse_base = np.sqrt(sse_base[s].sum() / nn)
        rmse_pf = np.sqrt(sse_pf[s].sum() / nn)
        rmse_bl = np.sqrt(sse_blend[s].sum() / nn)
        d_standalone[b] = rmse_arm - rmse_base       # arm(MSE) − baseline(RMSE); <0 = MSE 良
        d_blend[b] = rmse_bl - rmse_pf               # PF×arm − PF; <0 = blend 改善
    def ci(x):
        return dict(mean=float(x.mean()), lo=float(np.percentile(x, 2.5)),
                    hi=float(np.percentile(x, 97.5)), p_neg=float((x < 0).mean()))

    # 難易度帯別(flat persistence 由来 = baseline well rmse で層別)
    rmse_base_well = np.sqrt(sse_base / n)
    bands = [(0, 8), (8, 12), (12, 18), (18, 999)]
    band_rows = []
    for lo, hi in bands:
        m = (rmse_base_well >= lo) & (rmse_base_well < hi)
        if m.sum() == 0:
            continue
        nn = n[m].sum()
        band_rows.append(dict(band=f"[{lo},{hi})", n_wells=int(m.sum()),
                              rmse_base=float(np.sqrt(sse_base[m].sum() / nn)),
                              rmse_arm=float(np.sqrt(sse_arm[m].sum() / nn)),
                              delta=float(np.sqrt(sse_arm[m].sum() / nn) - np.sqrt(sse_base[m].sum() / nn))))

    # tail 集中(worst-k SSE share)
    order = np.argsort(sse_arm)[::-1]
    tail = {k: float(sse_arm[order[:k]].sum() / sse_arm.sum()) for k in (10, 39, 77)}

    res = dict(tag=tag, cv_arm=cv_arm, cv_base=cv_base, cv_pf=cv_pf, corr=corr,
               blend_best_w=bw, blend_best=blend_best, blend_delta=blend_delta,
               d_standalone=ci(d_standalone), d_blend=ci(d_blend),
               bands=band_rows, tail_share=tail, sweep=sweep, N_points=N)
    json.dump(res, open(out_dir / f"res_{tag}.json", "w"), indent=2)

    print(f"\n=== exp216 analyze [{tag}] ===")
    print(f" standalone: arm(MSE)={cv_arm:.4f}  baseline(RMSE)={cv_base:.4f}  Δ={cv_arm-cv_base:+.4f}")
    print(f"   bootstrap Δstandalone: mean={res['d_standalone']['mean']:+.4f} "
          f"CI[{res['d_standalone']['lo']:+.3f},{res['d_standalone']['hi']:+.3f}] P(MSE良)={res['d_standalone']['p_neg']:.3f}")
    print(f" PF={cv_pf:.4f} corr={corr:.4f} | PF×arm blend w_pf={bw}={blend_best:.4f} (Δ={blend_delta:+.4f})")
    print(f"   bootstrap Δblend vs PF: mean={res['d_blend']['mean']:+.4f} "
          f"CI[{res['d_blend']['lo']:+.3f},{res['d_blend']['hi']:+.3f}] P(改善)={res['d_blend']['p_neg']:.3f}")
    print(f" tail worst10/39/77 share: {tail[10]:.2%}/{tail[39]:.2%}/{tail[77]:.2%}")
    for r in band_rows:
        print(f"   band {r['band']:>8} n={r['n_wells']:3d}: base={r['rmse_base']:.3f} arm={r['rmse_arm']:.3f} Δ={r['delta']:+.3f}")

    if make_figs:
        _figs(tag, sweep, cv_pf, cv_base, d_standalone, d_blend, band_rows, out_dir)
    return res


def _figs(tag, sweep, cv_pf, cv_base, d_standalone, d_blend, band_rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ws = sorted(sweep); ax[0].plot(ws, [sweep[w] for w in ws], "o-")
    ax[0].axhline(cv_pf, ls="--", c="gray", label=f"PF単体 {cv_pf:.3f}")
    ax[0].set_xlabel("w_pf"); ax[0].set_ylabel("pooled RMSE"); ax[0].set_title(f"PF×WARP blend sweep [{tag}]"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].hist(d_standalone, bins=50, color="#2e7d32", alpha=.8); ax[1].axvline(0, c="k")
    ax[1].set_title(f"bootstrap Δstandalone (MSE−RMSE)\nmean={d_standalone.mean():+.3f} P(MSE良)={(d_standalone<0).mean():.2f}")
    ax[1].set_xlabel("Δ RMSE (ft)")
    ax[2].hist(d_blend, bins=50, color="#1565c0", alpha=.8); ax[2].axvline(0, c="k")
    ax[2].set_title(f"bootstrap Δblend vs PF\nmean={d_blend.mean():+.3f} P(改善)={(d_blend<0).mean():.2f}")
    ax[2].set_xlabel("Δ RMSE (ft)")
    fig.tight_layout(); fig.savefig(out_dir / f"fig_exp216_{tag}.png", dpi=120)
    print(f" [fig] {out_dir / f'fig_exp216_{tag}.png'}")


# ============ 学習ドライバ ============
def train_full(kind, lr, epochs=100):
    wells = joblib.load(te.CACHE)
    set_loss(kind)
    wid_order = [w["wid"] for w in wells]
    oof_raw_all = {}; oof_ema_all = {}; info = {}
    t0 = time.time()
    for f in range(5):
        oe, orw, best, best_raw, flat = te.train_fold(f, wells, make_args(lr, epochs))
        oof_ema_all.update(oe); oof_raw_all.update(orw)
        info[f] = dict(best_ema=best, best_raw=best_raw, flat=flat)
        print(f"[exp216 {kind} lr{lr}] fold{f} best_raw={best_raw:.4f} best_ema={best:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    lrtag = f"{lr:.0e}"
    for tagk, oof in (("raw", oof_raw_all), ("ema", oof_ema_all)):
        pred = np.concatenate([oof[w] for w in wid_order])
        n = np.array([len(oof[w]) for w in wid_order])
        true = np.concatenate([w["target_tvt"] for w in wells])
        np.savez_compressed(HERE / f"oof_mse_{tagk}_lr{lrtag}.npz", wid=np.array(wid_order), pred=pred, true=true, n=n)
    json.dump(info, open(HERE / f"info_mse_lr{lrtag}.json", "w"), indent=2)
    print(f"[exp216] full(mse lr{lrtag}) done in {time.time()-t0:.0f}s")


def scan(epochs=100):
    wells = joblib.load(te.CACHE)
    set_loss("mse")
    pf = np.load(EXP201, allow_pickle=True)
    wid_order = [w["wid"] for w in wells]
    results = {}
    for lr in (1e-3, 3e-4, 1e-4):
        t0 = time.time()
        oe, orw, best, best_raw, flat = te.train_fold(0, wells, make_args(lr, epochs))
        # fold0 の standalone(best_raw) と blend(fold0 val 上)を記録
        va_wid = [w["wid"] for w in wells if w["fold"] == 0]
        results[f"{lr:.0e}"] = dict(best_raw=best_raw, best_ema=best, flat=flat, n_val=len(va_wid),
                                    time_s=time.time() - t0)
        print(f"[scan mse lr{lr:.0e}] fold0 best_raw={best_raw:.4f} best_ema={best:.4f} "
              f"flat={flat:.4f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(results, open(HERE / "scan_results.json", "w"), indent=2)
    bestlr = min(results, key=lambda k: results[k]["best_raw"])
    print(f"\n[scan] best fold0 LR = {bestlr} (best_raw={results[bestlr]['best_raw']:.4f}). "
          f"次: --mode full --lr {bestlr}")


# ============ SMOKE ============
def smoke():
    print(f"[smoke] device={te.DEVICE} | cache={te.CACHE.name} | baseline={BASELINE_OOF.name}")
    wells = joblib.load(te.CACHE)
    print(f"[smoke] wells={len(wells)}")

    # (A) 損失スワップ検証: RMSE と MSE を fold0 で 2ep 回し loss スケール差を確認
    for kind in ("rmse", "mse"):
        set_loss(kind)
        assert te.warp_ds_loss.__name__ == ("warp_ds_loss_mse" if kind == "mse" else "warp_ds_loss"), \
            f"loss patch failed for {kind}: {te.warp_ds_loss.__name__}"
        t0 = time.time()
        oe, orw, best, best_raw, flat = te.train_fold(0, wells, make_args(lr=1e-3, epochs=2))
        n_val = len([w for w in wells if w["fold"] == 0])
        print(f"[smoke][{kind}] 2ep OK: best_raw={best_raw:.3f} flat={flat:.3f} "
              f"oof_wells={len(orw)}(==val {n_val}) ({time.time()-t0:.0f}s)")

    # (B) 損失値のスケール差を直接確認(同一 batch で RMSE vs MSE)
    from train_warp import WARPDataset, collate, compute_norm
    from torch.utils.data import DataLoader
    tr = [w for w in wells if w["fold"] != 0]
    norm = compute_norm(tr)
    dl = DataLoader(WARPDataset(tr, norm, L_max=2560, train=True), batch_size=8,
                    shuffle=True, drop_last=True, collate_fn=collate, num_workers=0)
    torch.manual_seed(0)
    model = te.WARP_U2Net(in_ch=15, use_typewell=True).to(te.DEVICE)
    feat, tw, tgt, mask = next(iter(dl))
    feat = feat.transpose(1, 2).to(te.DEVICE); tw = tw.to(te.DEVICE)
    tgt = tgt.to(te.DEVICE); mask = mask.to(te.DEVICE)
    with torch.no_grad():
        d_fuse, d_sides = model(feat, tw)
        l_rmse = float(te._orig_rmse_loss(d_fuse, d_sides, tgt, mask))
        l_mse = float(warp_ds_loss_mse(d_fuse, d_sides, tgt, mask))
    print(f"[smoke][loss-scale] 同一 batch: RMSE損失={l_rmse:.3f}  MSE損失={l_mse:.3f}  "
          f"比≈{l_mse/max(l_rmse,1e-9):.1f}x (MSE≈RMSE²スケールなら数~数十倍 → スワップ有効)")

    # (C) 解析ハーネス検証: exp207 oof_raw を「arm」として analyze → 既知値再現
    print("\n[smoke][analyze] exp207 oof_raw を arm として解析(標準11.3089 / blend−1.60 を再現するはず)")
    res = analyze(BASELINE_OOF, tag="smoke_repro", make_figs=True)
    ok_cv = abs(res["cv_arm"] - 11.3089) < 1e-2
    ok_blend = abs(res["blend_delta"] - (-1.60)) < 0.06
    ok_dstd = abs(res["d_standalone"]["mean"]) < 1e-6   # arm==baseline なので Δ standalone は厳密 0
    print(f"[smoke][analyze] standalone再現={ok_cv}(={res['cv_arm']:.4f}) "
          f"blendΔ再現={ok_blend}(={res['blend_delta']:+.4f}) Δstandalone==0={ok_dstd}")
    assert ok_cv and ok_blend and ok_dstd, "analyze ハーネスが exp207 既知値を再現しない"
    print("\n[smoke] ✅ 全チェック通過(損失スワップ / train_fold 動作 / 解析ハーネス再現)。フル学習は未実行。")


# 元の RMSE 損失を退避(smoke/full の RMSE 側で使用)
te._orig_rmse_loss = te.warp_ds_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "scan", "full", "analyze"], required=True)
    ap.add_argument("--lr", type=str, default="1e-3")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--arm-oof", type=str, default=str(HERE / "oof_mse_raw.npz"))
    ap.add_argument("--tag", type=str, default="mse")
    args = ap.parse_args()
    te.HERE = HERE                      # torch.save 先を exp216 に(exp207 を汚さない)
    if args.mode == "smoke":
        smoke()
    elif args.mode == "scan":
        scan(args.epochs)
    elif args.mode == "full":
        lr = float(args.lr)
        train_full("mse", lr, args.epochs)
        analyze(HERE / f"oof_mse_raw_lr{lr:.0e}.npz", tag=f"mse_lr{lr:.0e}")
    elif args.mode == "analyze":
        analyze(Path(args.arm_oof), tag=args.tag)


if __name__ == "__main__":
    main()
