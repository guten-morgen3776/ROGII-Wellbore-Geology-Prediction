"""
exp217 — Precise BN 診断([[exp215]] fable2 案(1前))。再学習ゼロ。

仮説([[exp215]]): 学習は L_max=2560 の crop(97.9%井が>2560→ほぼ全て2560長にcrop)+ ごく一部の短井で
zero-pad したバッチで BatchNorm1d の running_mean/var を蓄積 → その統計が **crop長(2560) / padding** に汚染され、
推論(`predict_well`=井単体・全長・pad無)と分布がズレる(train/eval mismatch)。

Precise BN: 学習済み exp207 WARP(raw bundle, honest OOF 11.31)の **BN running統計を pad無・全長・井単体の
train 井 forward で取り直す**(重みは不変, model.train()+momentum=None の CMA)。→ honest OOF が改善するか。
  改善 → BN統計汚染は実在=GN 移行の期待大。 不変 → 汚染は非律速=GN 優先度下げ(★ただし Precise BN は
  eval時statのみ修正で学習時の重みは padded batch-stat で最適化済=GN の下界)。leak-free: BN 再計算は各 fold の
  **train 井のみ**(val は評価だけ)。

  EXP/exp008/.venv/bin/python EXP/exp217/run217.py
"""
import os, sys, json, time, copy
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
EXP204 = HERE.parent / "exp204"
EXP207 = HERE.parent / "exp207"
sys.path.insert(0, str(EXP204))
import joblib
from warp_model import WARP_U2Net                     # noqa
from train_warp import predict_well, DEVICE           # noqa

CACHE = EXP204 / "gr_features_cache.pkl"
BUNDLE = EXP207 / "warp_raw_bundle.pt"
BASELINE_OOF = EXP207 / "oof_raw.npz"                  # exp207 raw = 11.3089(外部パリティ)


def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]


def snapshot_bn(model):
    return [(m.running_mean.detach().clone(), m.running_var.detach().clone()) for m in bn_layers(model)]


def _empty_cache():
    if DEVICE.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif DEVICE.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def precise_bn(model, train_wells, norm):
    """BN running統計を train 井の pad無・全長 forward で取り直す(CMA)。"""
    for m in bn_layers(model):
        m.reset_running_stats()      # running_mean=0, running_var=1, num_batches_tracked=0
        m.momentum = None            # cumulative moving average
    model.train()
    for i, w in enumerate(train_wells):
        feat = ((w["features"] - norm["fmean"]) / norm["fstd"]).astype(np.float32)
        tw = ((w["tw_tokens"] - norm["tmean"]) / norm["tstd"]).astype(np.float32)
        x = torch.from_numpy(feat.T).unsqueeze(0).to(DEVICE)
        twt = torch.from_numpy(tw).unsqueeze(0).to(DEVICE)
        model(x, twt)                # forward だけで BN が CMA 蓄積
        del x, twt
        if (i + 1) % 40 == 0:
            _empty_cache()
    model.eval(); _empty_cache()


def bn_shift(before, after):
    """BN 統計の相対シフト(||Δ||/||orig||)を層ごとに集計。"""
    dm, dv = [], []
    for (m0, v0), (m1, v1) in zip(before, after):
        dm.append(float(torch.norm(m1 - m0) / (torch.norm(m0) + 1e-6)))
        dv.append(float(torch.norm(v1 - v0) / (torch.norm(v0) + 1e-6)))
    return dict(mean_shift_med=float(np.median(dm)), mean_shift_max=float(np.max(dm)),
                var_shift_med=float(np.median(dv)), var_shift_max=float(np.max(dv)))


def pooled(wells, preds):
    sse = sum(float(np.sum((w["target_tvt"] - preds[w["wid"]]) ** 2)) for w in wells)
    n = sum(w["n_eval"] for w in wells)
    return float(np.sqrt(sse / n))


def main():
    t0 = time.time()
    wells = joblib.load(CACHE)
    bundle = torch.load(BUNDLE, map_location=DEVICE, weights_only=False)
    print(f"[exp217] device={DEVICE} wells={len(wells)} folds={sorted(bundle.keys())}", flush=True)

    oof_base, oof_pbn = {}, {}
    shifts = {}
    for f in sorted(bundle.keys()):
        e = bundle[f]
        norm = dict(fmean=e["fmean"], fstd=e["fstd"], tmean=e["tmean"], tstd=e["tstd"])
        tr = [w for w in wells if w["fold"] != f]
        va = [w for w in wells if w["fold"] == f]

        model = WARP_U2Net(in_ch=15, use_typewell=True).to(DEVICE)
        model.load_state_dict(e["state"]); model.eval()

        # (1) baseline: 元の BN 統計で val 予測(exp207 raw を再現するはず)
        for w in va:
            oof_base[w["wid"]] = predict_well(model, w, norm, DEVICE)
        before = snapshot_bn(model)

        # (2) Precise BN: train 井で BN 統計を取り直し → val 予測
        precise_bn(model, tr, norm)
        after = snapshot_bn(model)
        model.eval()
        for w in va:
            oof_pbn[w["wid"]] = predict_well(model, w, norm, DEVICE)

        s = bn_shift(before, after); shifts[f] = s
        rb = pooled(va, {w["wid"]: oof_base[w["wid"]] for w in va})
        rp = pooled(va, {w["wid"]: oof_pbn[w["wid"]] for w in va})
        print(f"[fold{f}] base={rb:.4f} preciseBN={rp:.4f} Δ={rp-rb:+.4f} | "
              f"BN shift mean(med/max)={s['mean_shift_med']:.3f}/{s['mean_shift_max']:.3f} "
              f"var(med/max)={s['var_shift_med']:.3f}/{s['var_shift_max']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    # 集計
    cv_base = pooled(wells, oof_base)
    cv_pbn = pooled(wells, oof_pbn)
    flat = pooled(wells, {w["wid"]: np.full(w["n_eval"], w["last_tvt"], np.float32) for w in wells})

    # 外部パリティ: base が exp207 oof_raw(11.3089)と一致するか
    d = np.load(BASELINE_OOF, allow_pickle=True)
    ext = None
    if list(d["wid"]) == [w["wid"] for w in wells] or True:
        # per-point 再構成
        wid_order = [w["wid"] for w in wells]
        true = np.concatenate([w["target_tvt"] for w in wells])
        base_pts = np.concatenate([oof_base[w] for w in wid_order])
        ext = float(np.sqrt(np.mean((base_pts - true) ** 2)))

    # well-level bootstrap Δ(preciseBN − base)
    n = np.array([w["n_eval"] for w in wells])
    sse_base = np.array([float(np.sum((w["target_tvt"] - oof_base[w["wid"]]) ** 2)) for w in wells])
    sse_pbn = np.array([float(np.sum((w["target_tvt"] - oof_pbn[w["wid"]]) ** 2)) for w in wells])
    rng = np.random.default_rng(217); B = 3000; W = len(wells); idx = np.arange(W)
    dd = np.empty(B)
    for b in range(B):
        s = rng.choice(idx, W, replace=True); nn_ = n[s].sum()
        dd[b] = np.sqrt(sse_pbn[s].sum() / nn_) - np.sqrt(sse_base[s].sum() / nn_)
    boot = dict(mean=float(dd.mean()), lo=float(np.percentile(dd, 2.5)),
                hi=float(np.percentile(dd, 97.5)), p_improve=float((dd < 0).mean()))

    # 難易度帯別(base well rmse で層別)
    rmse_base_well = np.sqrt(sse_base / n)
    bands = []
    for lo, hi in [(0, 8), (8, 12), (12, 18), (18, 999)]:
        m = (rmse_base_well >= lo) & (rmse_base_well < hi)
        if m.sum() == 0:
            continue
        nn_ = n[m].sum()
        bands.append(dict(band=f"[{lo},{hi})", n=int(m.sum()),
                          base=float(np.sqrt(sse_base[m].sum() / nn_)),
                          pbn=float(np.sqrt(sse_pbn[m].sum() / nn_)),
                          delta=float(np.sqrt(sse_pbn[m].sum() / nn_) - np.sqrt(sse_base[m].sum() / nn_))))

    res = dict(cv_base=cv_base, cv_pbn=cv_pbn, delta=cv_pbn - cv_base, flat=flat,
               ext_parity_base=ext, exp207_oof_raw=11.3089, bootstrap=boot,
               bn_shift=shifts, bands=bands, time_s=time.time() - t0)
    json.dump(res, open(HERE / "res_precise_bn.json", "w"), indent=2)

    print(f"\n=== exp217 Precise BN 診断(773 honest) ===")
    print(f" base(元BN)={cv_base:.4f}  preciseBN={cv_pbn:.4f}  Δ={cv_pbn-cv_base:+.4f}")
    print(f" 外部パリティ base={ext:.4f} vs exp207 oof_raw=11.3089 (diff={ext-11.3089:+.4f})  flat={flat:.4f}(=15.9099?)")
    print(f" bootstrap Δ(preciseBN−base): mean={boot['mean']:+.4f} CI[{boot['lo']:+.3f},{boot['hi']:+.3f}] "
          f"P(改善)={boot['p_improve']:.3f}")
    for r in bands:
        print(f"   band {r['band']:>8} n={r['n']:3d}: base={r['base']:.3f} preciseBN={r['pbn']:.3f} Δ={r['delta']:+.3f}")
    avg_ms = np.mean([shifts[f]["mean_shift_med"] for f in shifts])
    avg_vs = np.mean([shifts[f]["var_shift_med"] for f in shifts])
    print(f" BN統計シフト(fold平均 median): mean={avg_ms:.3f} var={avg_vs:.3f} "
          f"(大=元統計が汚染, 小=元統計は既に妥当)")

    _fig(res)
    print(f"[exp217] done in {time.time()-t0:.0f}s")


def _fig(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import japanize_matplotlib  # noqa
    bands = res["bands"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(bands)); w = 0.38
    ax[0].bar(x - w/2, [b["base"] for b in bands], w, label="元BN(exp207)", color="#455a64")
    ax[0].bar(x + w/2, [b["pbn"] for b in bands], w, label="Precise BN", color="#00838f")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{b['band']}\n(n={b['n']})" for b in bands], fontsize=9)
    ax[0].set_ylabel("pooled RMSE (ft)"); ax[0].set_title(
        f"帯別 honest RMSE  全体 base={res['cv_base']:.4f}→preciseBN={res['cv_pbn']:.4f} (Δ{res['delta']:+.4f})")
    ax[0].legend(); ax[0].grid(axis="y", alpha=.3)
    folds = sorted(res["bn_shift"].keys())
    ms = [res["bn_shift"][f]["mean_shift_med"] for f in folds]
    vs = [res["bn_shift"][f]["var_shift_med"] for f in folds]
    xf = np.arange(len(folds))
    ax[1].bar(xf - w/2, ms, w, label="running_mean 相対シフト(med)", color="#6a1b9a")
    ax[1].bar(xf + w/2, vs, w, label="running_var 相対シフト(med)", color="#ad1457")
    ax[1].set_xticks(xf); ax[1].set_xticklabels([f"fold{f}" for f in folds])
    ax[1].set_ylabel("||Δstat|| / ||stat||"); ax[1].set_title(
        "BN統計の取り直しシフト量\n(大=crop/padで汚染, 小=元統計は妥当)")
    ax[1].legend(fontsize=9); ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "fig_exp217_precise_bn.png", dpi=130)
    print(f" [fig] {HERE / 'fig_exp217_precise_bn.png'}")


if __name__ == "__main__":
    main()
